# Adapted from Oedingen et al. (2026)
# https://github.com/MarcOedingen/RL_CMA-ES_Multimodality
# Original: rl_alg/ppo.py
# Modified, Jonah Kapski (2026).

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import obs_as_tensor


class OptimizerPPO(PPO):
    """PPO with optimizer iteration and evaluation counters."""

    def _count_cold_starts(self, env, indices):
        reset_infos = [env.reset_infos[i] for i in indices]
        if self.optimizer_iterations is not None:
            self.optimizer_iterations += sum(int(info["cold_start_iterations"]) for info in reset_infos)
        if self.optimizer_evals is not None:
            self.optimizer_evals += sum(int(info["cold_start_evals"]) for info in reset_infos)

    def _setup_learn(self, total_timesteps, callback=None, reset_num_timesteps=True,
                     tb_log_name="run", progress_bar=False):
        reset = reset_num_timesteps or self._last_obs is None
        result = super()._setup_learn(total_timesteps, callback, reset_num_timesteps,
                                      tb_log_name, progress_bar)
        if not hasattr(self, "optimizer_iterations"):
            self.optimizer_iterations = 0 if self.num_timesteps == 0 else None
        if not hasattr(self, "optimizer_evals"):
            self.optimizer_evals = 0 if self.num_timesteps == 0 else None
        if reset_num_timesteps:
            self.optimizer_iterations = self.optimizer_evals = 0
        if reset:
            self._count_cold_starts(self.env, range(self.env.num_envs))
        return result

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        assert self._last_obs is not None

        if not isinstance(self.action_space, (spaces.Box, spaces.MultiDiscrete)):
            raise TypeError("OptimizerPPO requires a Box or MultiDiscrete action space.")

        # Track actual optimizer evaluations separately from decision timesteps.
        # Old resumed checkpoints have no reliable cumulative count.
        if not hasattr(self, "optimizer_evals"):
            self.optimizer_evals = 0 if self.num_timesteps == 0 else None

        if not hasattr(self, "optimizer_iterations"):
            self.optimizer_iterations = 0 if self.num_timesteps == 0 else None

        self.policy.set_training_mode(False)
        rollout_buffer.reset()

        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        n_steps = 0

        while n_steps < n_rollout_steps:
            if (
                self.use_sde
                and self.sde_sample_freq > 0
                and n_steps % self.sde_sample_freq == 0
            ):
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)

            actions = actions.cpu().numpy()

            if isinstance(self.action_space, spaces.MultiDiscrete):
                clipped_actions = actions.astype(np.int64, copy=False)
            elif self.policy.squash_output:
                clipped_actions = self.policy.unscale_action(actions)
            else:
                clipped_actions = np.clip(
                    actions,
                    self.action_space.low,
                    self.action_space.high,
                )

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs
            if self.optimizer_iterations is not None:
                self.optimizer_iterations += sum(int(info["optimizer_iterations"]) for info in infos)
            if self.optimizer_evals is not None:
                self.optimizer_evals += sum(int(info["step_n_evals"]) for info in infos)
            # SB3 resets finished environments inside vec_env.step(). Count
            # that work now, even if training stops before the next decision.
            self._count_cold_starts(env, np.flatnonzero(dones))

            callback.update_locals(locals())

            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
            )

            self._last_obs = new_obs
            self._last_episode_starts = dones

        # compute advantages using the online rewards
        with th.no_grad():
            last_values = self.policy.predict_values(
                obs_as_tensor(new_obs, self.device)
            )

        rollout_buffer.compute_returns_and_advantage(
            last_values=last_values,
            dones=dones,
        )

        if self.optimizer_iterations is not None:
            self.logger.record("time/optimizer_iterations", self.optimizer_iterations)
        if self.optimizer_evals is not None:
            self.logger.record("time/optimizer_evals", self.optimizer_evals)

        callback.update_locals(locals())
        callback.on_rollout_end()

        return True
