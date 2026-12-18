import csv
import gzip
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TrainingLogger(BaseCallback):
    """Log optimizer steps and completed episodes to CSV files."""

    def __init__(self, run_dir: Path, feature_names: list[str], resume_state: dict | None = None, *, log_problem: bool = False, log_complexity_reward: bool = False):
        super().__init__()

        self.run_dir = Path(run_dir)
        self.feature_names = list(feature_names)
        self.feature_columns = [f"obs_{name}" for name in feature_names]
        self.resume_state = resume_state
        self.problem_columns = ["function", "k_f", "condition_number", "problem_seed"] if log_problem else []
        self.complexity_columns = (
            ["target_k_plus", "target_k_minus", "mean_complexity_score", "complexity_bonus"]
            if log_complexity_reward else []
        )

        self.step_columns = [
            "global_step", "rollout_id", "env_id", "episode_id", "episode_step",
            *self.problem_columns, *self.feature_columns,
            "action_plus", "action_minus", "k_plus", "k_minus",
            "n_evals", "cold_start_evals", "distance", "reward",
            "reward_ppo_used", "status", *self.complexity_columns,
        ]

        self.episode_columns = [
            "env_id", "episode_id", "status", "success", *self.problem_columns,
            "steps", "n_evals", "distance",
            "mean_k_plus", "mean_k_minus",
            "episode_return", "ppo_used_return",
            "failure_reason", *self.complexity_columns,
        ]

        if log_complexity_reward:
            self.episode_columns.append("base_return")

        self.buffers = []
        self.rollout_rows = []
        self.completed_episodes = []
        self.episode_counts = []
        self.rollout_id = 0

        self.steps_file = None
        self.episodes_file = None

    def _on_training_start(self) -> None:
        if self.steps_file is not None and not self.steps_file.closed:
            return

        self.run_dir.mkdir(parents=True, exist_ok=True)
        resuming = self.resume_state is not None
        mode = "a" if resuming else "w"

        self.steps_file = gzip.open(self.run_dir / "steps.csv.gz", mode + "t", encoding="utf-8", newline="", compresslevel=3)
        self.episodes_file = (self.run_dir / "episodes.csv").open(mode, newline="", encoding="utf-8")

        self.steps_writer = csv.DictWriter(self.steps_file, fieldnames=self.step_columns)
        self.episodes_writer = csv.DictWriter(self.episodes_file, fieldnames=self.episode_columns)

        if not resuming:
            self.steps_writer.writeheader()
            self.episodes_writer.writeheader()

        n_envs = self.training_env.num_envs
        self.buffers = [[] for _ in range(n_envs)]

        if resuming:
            self.episode_counts = list(self.resume_state["episode_counts"])
            self.rollout_id = int(self.resume_state["rollout_id"])

            if len(self.episode_counts) != n_envs:
                raise ValueError("Number of environments differs from checkpoint.")
        else:
            self.episode_counts = [0] * n_envs

    def _on_rollout_start(self) -> None:
        self.rollout_id += 1
        self.rollout_rows = [[] for _ in range(self.training_env.num_envs)]
        self.completed_episodes = []

    def _on_step(self) -> bool:
        observations = np.asarray(self.model._last_obs)
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]

        n_envs = self.training_env.num_envs

        for i in range(n_envs):
            observation = observations[i]
            info = infos[i]
            action = info["action"]

            if len(observation) != len(self.feature_names):
                raise ValueError("Observation size does not match feature names.")

            row = {
                "global_step": self.num_timesteps - n_envs + i + 1,
                "rollout_id": self.rollout_id,
                "env_id": i,
                "episode_id": self.episode_counts[i] + 1,
                "episode_step": len(self.buffers[i]) + 1,
                "action_plus": int(action[0]) if action is not None else "",
                "action_minus": int(action[1]) if action is not None else "",
                "k_plus": info["k_plus"],
                "k_minus": info["k_minus"],
                "n_evals": info["n_evals"],
                "cold_start_evals": info["cold_start_evals"],
                "distance": info["distance"],
                "reward": float(rewards[i]),
                "reward_ppo_used": "",
                "status": "pending",
            }

            row.update({name: info[name] for name in self.problem_columns + self.complexity_columns})
            row.update({
                name: float(value)
                for name, value in zip(self.feature_columns, observation)
            })

            self.buffers[i].append(row)
            self.rollout_rows[i].append(row)

            if dones[i]:
                rows = self.buffers[i]
                for step_row in rows:
                    step_row["status"] = "completed"

                self.completed_episodes.append((i, rows, dict(info)))
                self.buffers[i] = []
                self.episode_counts[i] += 1

        return True

    def _on_rollout_end(self) -> None:
        buffer = self.model.rollout_buffer

        for env_id, rows in enumerate(self.rollout_rows):
            if len(rows) != buffer.pos:
                raise ValueError("Logged steps do not match the PPO rollout buffer.")

            ppo_rewards = buffer.rewards[:buffer.pos, env_id]

            for row, reward in zip(rows, ppo_rewards):
                if not np.isfinite(reward):
                    raise ValueError("PPO reward is not finite.")

                row["reward_ppo_used"] = float(reward)

        for env_id, rows, info in self.completed_episodes:
            self._save_episode(env_id, rows, info)

        self.completed_episodes.clear()
        self.steps_file.flush()
        self.episodes_file.flush()

    def _save_episode(self, env_id: int, rows: list[dict], info: dict | None = None) -> None:
        if not rows:
            return

        completed = info is not None
        status = "completed" if completed else "unfinished"

        if not completed:
            for row in rows:
                row["status"] = status

        self.steps_writer.writerows(rows)

        ppo_rewards = [row["reward_ppo_used"] for row in rows]
        ppo_return = (
            float(sum(ppo_rewards))
            if all(reward != "" for reward in ppo_rewards) else ""
        )

        # During cold start both ranks are one, independent of the first
        # policy action. Include those evaluations at rank one on each side.
        durations = np.diff([0, *[row["n_evals"] for row in rows]])
        cold_start = np.array([row["cold_start_evals"] for row in rows])
        weights = durations - cold_start
        prefix_evals = int(np.sum(cold_start))
        total = int(np.sum(durations))
        mean_k_plus = float((prefix_evals + np.dot(weights, [row["k_plus"] for row in rows])) / total) if total else 0.0
        mean_k_minus = float((prefix_evals + np.dot(weights, [row["k_minus"] for row in rows])) / total) if total else 0.0

        episode = {
            "env_id": env_id,
            "episode_id": rows[0]["episode_id"],
            "status": status,
            "success": (int(info["success"]) if completed else ""),
            "steps": len(rows),
            "n_evals": rows[-1]["n_evals"],
            "distance": rows[-1]["distance"],
            "mean_k_plus": mean_k_plus,
            "mean_k_minus": mean_k_minus,
            "episode_return": float(sum(row["reward"] for row in rows)),
            "ppo_used_return": ppo_return,
            "failure_reason": info.get("failure_reason", "") if completed else "",
        }

        episode.update({name: rows[0][name] for name in self.problem_columns})
        if self.complexity_columns:
            episode.update({name: rows[-1][name] for name in self.complexity_columns})
            episode["complexity_bonus"] = float(sum(row["complexity_bonus"] for row in rows))
            episode["base_return"] = episode["episode_return"] - episode["complexity_bonus"]
        self.episodes_writer.writerow(episode)

    def snapshot(self) -> dict:
        if self.steps_file is None or self.steps_file.closed:
            raise RuntimeError("Training logger is not active.")

        self.steps_file.close()
        self.episodes_file.flush()

        state = {
            "steps_bytes": (self.run_dir / "steps.csv.gz").stat().st_size,
            "episodes_bytes": (self.run_dir / "episodes.csv").stat().st_size,
            "episode_counts": list(self.episode_counts),
            "rollout_id": self.rollout_id,
        }

        self.steps_file = gzip.open(
            self.run_dir / "steps.csv.gz", "at", encoding="utf-8", newline="", compresslevel=3,
        )
        self.steps_writer = csv.DictWriter(self.steps_file, fieldnames=self.step_columns)

        return state

    def close(self) -> None:
        if self.steps_file is None or self.steps_file.closed:
            return

        try:
            # preserve completed episodes from interrupted rollout
            for env_id, rows, info in self.completed_episodes:
                self._save_episode(env_id, rows, info)

            self.completed_episodes.clear()

            # preserve incomplete episodes
            for i in range(len(self.buffers)):
                if self.buffers[i]:
                    self._save_episode(i, self.buffers[i])

            self.buffers = []
            self.steps_file.flush()
            self.episodes_file.flush()

        finally:
            self.steps_file.close()
            self.episodes_file.close()
