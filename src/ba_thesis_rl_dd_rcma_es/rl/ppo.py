# Adapted from Oedingen et al. (2026)
# https://github.com/MarcOedingen/RL_CMA-ES_Multimodality
# Original: rl_alg/ppo.py
# Modified, Jonah Kapski (2026).

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance, obs_as_tensor

from .expert_buffer import ExpertRolloutBuffer, original_action_loss


class OptimizerPPO(PPO):
    """PPO with optimizer counters and optional original-action supervision."""

    def __init__(self, *args, expert_loss_coef=0.0, **kwargs):
        self.expert_loss_coef = float(expert_loss_coef)
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        # Also called by SB3.load, after the saved configuration is restored.
        if not np.isfinite(self.expert_loss_coef) or self.expert_loss_coef < 0:
            raise ValueError("expert_loss_coef must be finite and non-negative.")
        if self.expert_loss_coef > 0:
            if not isinstance(self.action_space, spaces.MultiDiscrete) or not np.array_equal(
                self.action_space.nvec, [3, 3]
            ):
                raise ValueError("Original-action supervision requires MultiDiscrete([3, 3]).")
            self.rollout_buffer_class = ExpertRolloutBuffer
        super()._setup_model()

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

            expert_kwargs = {}
            if isinstance(rollout_buffer, ExpertRolloutBuffer):
                labels = np.full((env.num_envs, 2), -1, dtype=np.int64)
                for i, info in enumerate(infos):
                    label = info.get("expert_action")
                    if label is not None:
                        labels[i] = label
                expert_kwargs["expert_actions"] = labels
            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                **expert_kwargs,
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

    def train(self):
        if self.expert_loss_coef == 0:
            # Exact original SB3 training path for all existing experiments.
            return super().train()

        # PPO-Clip with the same schedules and optimization safeguards as SB3,
        # plus joint action negative log-likelihood from the original heuristic.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        vf_clip = (None if self.clip_range_vf is None else
                   self.clip_range_vf(self._current_progress_remaining))
        metrics = {name: [] for name in (
            "entropy_loss", "policy_gradient_loss", "value_loss",
            "clip_fraction", "expert_loss", "expert_accuracy",
            "expert_weighted_loss", "loss",
        )}
        label_fraction = np.mean((self.rollout_buffer.expert_actions >= 0).all(axis=-1))
        stop = False

        for epoch in range(self.n_epochs):
            kls = []
            for batch in self.rollout_buffer.get(self.batch_size):
                values, logp, entropy = self.policy.evaluate_actions(
                    batch.observations, batch.actions.long()
                )
                values = values.flatten()
                adv = batch.advantages
                if self.normalize_advantage and adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                log_ratio = logp - batch.old_log_prob
                ratio = log_ratio.exp()
                clipped_ratio = ratio.clamp(1 - clip, 1 + clip)
                pg = -th.minimum(ratio * adv, clipped_ratio * adv).mean()
                predicted = values
                if vf_clip is not None:
                    predicted = batch.old_values + (values - batch.old_values).clamp(-vf_clip, vf_clip)
                vf = (predicted - batch.returns).square().mean()
                ent = logp.mean() if entropy is None else -entropy.mean()

                # Keep the PPO ratio, advantages and rewards tied to the
                # sampled action; expert actions are only supervised targets.
                imitation, accuracy = original_action_loss(
                    self.policy, batch.observations, batch.expert_actions
                )
                loss = pg + self.vf_coef * vf + self.ent_coef * ent
                if imitation is not None:
                    loss = loss + self.expert_loss_coef * imitation
                    metrics["expert_loss"].append(imitation.item())
                    metrics["expert_weighted_loss"].append(self.expert_loss_coef * imitation.item())
                    metrics["expert_accuracy"].append(accuracy)

                with th.no_grad():
                    kl = (ratio - 1 - log_ratio).mean().item()
                    clip_fraction = ((ratio - 1).abs() > clip).float().mean().item()
                kls.append(kl)
                for name, value in (("policy_gradient_loss", pg), ("value_loss", vf),
                                    ("entropy_loss", ent), ("loss", loss)):
                    metrics[name].append(value.item())
                metrics["clip_fraction"].append(clip_fraction)

                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    if self.verbose >= 1:
                        print(f"Early stopping at epoch {epoch}: KL {kl:.4f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if stop:
                break

        for name, values in metrics.items():
            if values:
                self.logger.record("train/" + name, np.mean(values))
        # Explicit zeros for rollouts without teacher labels; accuracy is undefined.
        if not metrics["expert_loss"]:
            self.logger.record("train/expert_loss", 0.0)
            self.logger.record("train/expert_weighted_loss", 0.0)
        self.logger.record("train/expert_label_fraction", label_fraction)
        self.logger.record("train/approx_kl", np.mean(kls))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip)
        if vf_clip is not None:
            self.logger.record("train/clip_range_vf", vf_clip)
        self.logger.record("train/explained_variance", explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        ))
