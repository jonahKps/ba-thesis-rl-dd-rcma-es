"""Real SB3 tests: run in the project's regular training virtualenv."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer

from ba_thesis_rl_dd_rcma_es.rl.expert_buffer import ExpertRolloutBuffer, original_action_loss
from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO
import test_expert_action


class ExpertPPOTests(unittest.TestCase):
    def test_buffer_preserves_labels_across_shuffling(self):
        buffer = ExpertRolloutBuffer(4, spaces.Box(-100, 100, (1,)),
                                     spaces.MultiDiscrete([3, 3]), n_envs=2)
        for i in range(4):
            obs = np.array([[2*i], [2*i+1]], dtype=np.float32)
            labels = np.hstack([obs % 3, (obs + 1) % 3]).astype(np.int64)
            buffer.add(obs, np.ones((2, 2)), np.zeros(2), np.zeros(2),
                       th.zeros(2), th.zeros(2), expert_actions=labels)
        for _ in range(2):
            for batch in buffer.get(3):
                x = batch.observations[:, 0].long()
                th.testing.assert_close(batch.expert_actions, th.stack([x % 3, (x+1) % 3], 1))

    def test_cross_entropy_has_actor_gradients_and_masks_invalid(self):
        env = test_expert_action.OriginalActionTests().make_env(True)
        try:
            model = OptimizerPPO("MlpPolicy", env, n_steps=8, batch_size=4,
                                 n_epochs=1, expert_loss_coef=.005, device="cpu")
            obs, _ = env.reset(seed=123)
            observations = th.as_tensor(np.stack([obs, obs]))
            labels = th.tensor([[2, 0], [-1, -1]])
            loss, accuracy = original_action_loss(model.policy, observations, labels)
            expected = -model.policy.get_distribution(observations[:1]).log_prob(labels[:1]).mean()
            th.testing.assert_close(loss, expected)
            model.policy.optimizer.zero_grad()
            loss.backward()
            self.assertGreater(model.policy.action_net.bias.grad.abs().sum().item(), 0.)
            self.assertEqual(original_action_loss(model.policy, observations, th.full((2, 2), -1)), (None, None))
        finally:
            env.close()

    def test_train_save_reload_and_zero_default(self):
        env = test_expert_action.OriginalActionTests().make_env(True)
        try:
            model = OptimizerPPO("MlpPolicy", env, n_steps=8, batch_size=4,
                                 n_epochs=1, expert_loss_coef=.005, device="cpu", seed=123)
            model.learn(total_timesteps=16)
            self.assertGreater(model.logger.name_to_value["train/expert_label_fraction"], 0)
            self.assertTrue(np.isfinite(model.logger.name_to_value["train/expert_loss"]))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model"
                model.save(path)
                loaded = OptimizerPPO.load(path, env=env, device="cpu")
                self.assertEqual(loaded.expert_loss_coef, .005)
                self.assertIsInstance(loaded.rollout_buffer, ExpertRolloutBuffer)
                loaded.learn(total_timesteps=8, reset_num_timesteps=False)
                # Loading a standard checkpoint must retain the old PPO path.
                PPO("MlpPolicy", env, n_steps=8, batch_size=4, device="cpu").save(path)
                old = OptimizerPPO.load(path, env=env, device="cpu")
                self.assertEqual(old.expert_loss_coef, 0.)
                self.assertIs(type(old.rollout_buffer), RolloutBuffer)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
