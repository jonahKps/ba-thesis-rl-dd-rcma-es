
import json
from pathlib import Path


def load_checkpoint(run_dir: Path) -> dict:
    path = run_dir / "checkpoint_latest.json"

    if not path.exists():
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    with path.open(encoding="utf-8") as file:
        state = json.load(file)

    if not (run_dir / state["model"]).is_file():
        raise FileNotFoundError(f"Checkpoint model not found: {state['model']}")

    return state


def rollback_logs(run_dir: Path, logger_state: dict) -> None:
    # restore CSV files
    for filename, key in (
        ("steps.csv.gz", "steps_bytes"),
        ("episodes.csv", "episodes_bytes"),
    ):
        path = run_dir / filename
        expected_size = int(logger_state[key])

        with path.open("r+b") as file:
            file.seek(0, 2)

            if file.tell() < expected_size:
                raise ValueError(f"{filename} is smaller than the checkpoint state.")

            file.truncate(expected_size)


def save_checkpoint(model, run_dir: Path, training_logger, next_episode_indices: list[int], *, iteration_budget: bool = False) -> Path:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    iterations = getattr(model, "optimizer_iterations", None)
    # Keep the RL step suffix to identify the policy update unambiguously.
    stem = (f"model_iter_{iterations:012d}_step_{model.num_timesteps:012d}"
            if iteration_budget and iterations is not None else f"model_{model.num_timesteps:012d}")
    model_path = checkpoint_dir / f"{stem}.zip"
    temp_model_path = checkpoint_dir / f"{stem}.tmp.zip"

    # save the model after completed PPO update
    model.save(str(temp_model_path))
    temp_model_path.replace(model_path)

    state = {
        "model": str(model_path.relative_to(run_dir)),
        "num_timesteps": model.num_timesteps,
        "optimizer_iterations": iterations,
        "optimizer_evals": getattr(model, "optimizer_evals", None),
        "logger": training_logger.snapshot(),
        "next_episode_indices": list(next_episode_indices),
    }

    state_path = run_dir / "checkpoint_latest.json"
    temp_state_path = run_dir / "checkpoint_latest.tmp.json"

    with temp_state_path.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=4)

    temp_state_path.replace(state_path)

    return model_path
