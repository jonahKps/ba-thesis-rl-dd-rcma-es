"""Read-only summary of an active or completed dd-RCMA-ES PPO training run."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def number(row, name):
    try:
        value = float(row.get(name, ""))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def rows(path):
    """Read a flushed prefix, tolerating an unfinished gzip member."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as file:
        try:
            for row in csv.DictReader(file):
                # A concurrent writer may leave a partial last CSV record.
                if None not in row and all(v is not None for v in row.values()):
                    yield row
        except EOFError:
            print(f"Note: {path.name}: reached an unfinished gzip member; using readable rows.")


def fmt(value):
    return "n/a" if value is None else f"{value:.5g}"


def stat(data, column, func=mean):
    values = [v for row in data if (v := number(row, column)) is not None]
    return func(values) if values else None


def step_path(run):
    for name in ("steps.csv.gz", "steps.csv"):
        path = run / name
        if path.exists():
            return path
    return None


def episode_key(row):
    env, episode = number(row, "env_id"), number(row, "episode_id")
    return (int(env), int(episode)) if env is not None and episode is not None else None


def read_episode_ends(path):
    """Recover episode completion timesteps from the existing step log."""
    ends = {}
    latest = 0
    if path is None:
        return ends, latest
    print(f"Reading episode timesteps from {path.name} ...", flush=True)
    for row in rows(path):
        step = number(row, "global_step")
        if step is None or step < 1:
            continue
        step = int(step)
        latest = max(latest, step)
        if row.get("status") == "completed" and (key := episode_key(row)) is not None:
            ends[key] = max(ends.get(key, 0), step)
    return ends, latest


def problem_defaults(run):
    """Older single-problem runs have no per-episode problem columns."""
    try:
        experiment = json.loads((run / "config.json").read_text())["experiment"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    # Never label a mixed run with its fixed validation reference.
    if experiment.get("training_set") is not None:
        return {}
    return experiment


def problem_key(row, defaults):
    name = row.get("function") or defaults.get("function") or "unknown"
    parameters = {c: row.get(c, defaults.get(c)) for c in ("condition_number", "k_f")}
    return str(name), number(parameters, "condition_number"), number(parameters, "k_f")


def case_sort(key):
    name, condition, k_f = key
    return name, condition if condition is not None else -1, k_f if k_f is not None else -1


def case_label(key):
    name, condition, k_f = key
    return f"{name} | {condition:.0e}" if condition is not None else f"{name} | n/a"


def configuration_label(key):
    return f"{case_label(key)} | {fmt(key[2])}"


def episode_summary(group):
    successes = sum(number(r, "success") == 1 for r in group)
    failures = sum(bool(r.get("failure_reason", "")) for r in group)
    evals = [number(r, "n_evals") for r in group]
    valid = all(v is not None and v >= 0 for v in evals) and all(
        number(r, "success") in (0, 1) for r in group)
    ert = (sum(evals) / successes if successes else math.inf) if valid else None
    values = [ert, stat(group, "n_evals", median), stat(group, "distance", median),
              stat(group, "mean_k_plus"), stat(group, "mean_k_minus"),
              stat(group, "episode_return"), stat(group, "ppo_used_return")]
    if group and "complexity_bonus" in group[0]:
        values.extend(stat(group, col) for col in ("base_return", "mean_complexity_score", "complexity_bonus"))
    return f"{len(group)} | {successes}/{len(group)} | {failures} | " + " | ".join(map(fmt, values))


EPISODE_HEADER = ("episodes | successes | num. failures | ERT | median evals | median distance | "
                  "avg k+ | avg k- | episode return | PPO return")


def episode_header(group):
    extra = " | base return | complexity score | complexity bonus" if group and "complexity_bonus" in group[0] else ""
    return EPISODE_HEADER + extra


def print_problem_episodes(completed, defaults, label):
    print(f"\n=== TRAINING EPISODES BY PROBLEM ({label}) ===")
    families, cases = defaultdict(list), defaultdict(list)
    for row in completed:
        key = problem_key(row, defaults)
        families[key[0]].append(row)
        cases[key].append(row)
    if not cases:
        print("No completed episodes in this interval.")
        return
    print("Function | " + episode_header(completed))
    for name, group in sorted(families.items()):
        print(f"{name} | {episode_summary(group)}")
    print("\nFunction | condition | k_f | " + episode_header(completed))
    for key in sorted(cases, key=case_sort):
        print(f"{configuration_label(key)} | {episode_summary(cases[key])}")


def inspect_episodes(run, bin_size, group_size, recent_steps, ends, latest, defaults):
    path = run / "episodes.csv"
    print("\n=== COMPLETED TRAINING EPISODES (stochastic policy) ===")
    if not path.exists():
        print("No episodes.csv yet.")
        return
    completed = [r for r in rows(path) if r.get("status") == "completed"]
    print(f"Completed episodes: {len(completed)}")
    if not completed:
        return
    print("ERT = sum of recorded evaluation counts / successes (includes failed episodes).")
    print("Pooled ERT across different problems is descriptive, not a case-normalized score.")
    print("Overall | " + episode_header(completed))
    print("All | " + episode_summary(completed))
    groups = defaultdict(list)
    recent = []
    unmatched = 0
    cutoff = max(1, latest - recent_steps + 1)
    for row in completed:
        step = ends.get(episode_key(row))
        if step is None:
            unmatched += 1
            continue
        groups[(step - 1) // bin_size].append(row)
        if step >= cutoff:
            recent.append(row)
    if groups:
        print("\nGrouped by episode completion RL step (not episode start).")
        print("RL steps | " + episode_header(completed))
        for bucket, group in sorted(groups.items()):
            lo, hi = bucket * bin_size + 1, min((bucket + 1) * bin_size, latest)
            print(f"{lo}-{hi} | {episode_summary(group)}")
        if unmatched:
            print(f"Note: {unmatched} episodes could not be matched to the step log; excluded from time bins only.")
    else:
        print("\nNo matched step log; falling back to completion-order episode groups.")
        print("Episode indices | " + episode_header(completed))
        for start in range(0, len(completed), group_size):
            group = completed[start:start + group_size]
            print(f"{start+1}-{start+len(group)} | {episode_summary(group)}")
    print_problem_episodes(completed, defaults, "all")
    if groups:
        print_problem_episodes(recent, defaults, f"last RL steps {cutoff}-{latest}")
    else:
        print("Recent RL-step episode summary unavailable without matched step records.")


def inspect_progress(run, bin_size):
    print("\n=== SB3 TRAINING METRICS ===")
    paths = sorted((run / "sessions").glob("*/sb3/progress.csv"))
    if not paths:
        print("No progress.csv yet.")
        return
    columns = ["train/entropy_loss", "train/approx_kl", "train/clip_fraction",
               "train/explained_variance", "train/value_loss", "train/policy_gradient_loss"]
    print("Timesteps | updates logged | " + " | ".join(c.split("/")[1] for c in columns))
    # Keep resumed sessions separate rather than combining overlapping timesteps.
    for path in paths:
        print(f"Session: {path.parent.parent.name}")
        groups = defaultdict(list)
        for row in rows(path):
            step = number(row, "time/total_timesteps")
            if step is None or not any(number(row, c) is not None for c in columns):
                continue
            groups[(max(1, int(step)) - 1) // bin_size].append(row)
        for _, group in sorted(groups.items()):
            lo = int(number(group[0], "time/total_timesteps"))
            hi = int(number(group[-1], "time/total_timesteps"))
            print(f"{lo}-{hi} | {len(group)} | " + " | ".join(fmt(stat(group, c)) for c in columns))


class StepStats:
    def __init__(self):
        self.count = 0
        self.actions = [[0, 0, 0], [0, 0, 0]]
        self.k_sum = [0.0, 0.0]
        self.k_zero = [0, 0]

    def add(self, row):
        values = [number(row, c) for c in ("action_plus", "action_minus", "k_plus", "k_minus")]
        if any(v is None for v in values):
            return
        ap, am, kp, km = values
        if ap not in (-1, 0, 1) or am not in (-1, 0, 1):
            return
        self.count += 1
        for i, (a, k) in enumerate(((ap, kp), (am, km))):
            self.actions[i][int(a) + 1] += 1
            self.k_sum[i] += k
            self.k_zero[i] += int(k == 0)

    def summary(self):
        if not self.count:
            return "no valid steps"
        n = self.count
        fractions = ["/".join(f"{100*a/n:.1f}" for a in counts) for counts in self.actions]
        return (f"{n} | {self.k_sum[0]/n:.2f} | {self.k_sum[1]/n:.2f} | "
                f"{100*self.k_zero[0]/n:.1f}/{100*self.k_zero[1]/n:.1f} | "
                f"{fractions[0]} | {fractions[1]}")


def inspect_steps(path, bin_size, env_id, recent_steps, latest, defaults):
    print("\n=== TRAINING STEP METRICS ===")
    if path is None:
        print("No step log yet.")
        return
    print(f"Environment: {'all' if env_id is None else env_id}. Streaming {path.name} ...", flush=True)
    groups = defaultdict(StepStats)
    families = defaultdict(StepStats)
    recent_families = defaultdict(StepStats)
    cutoff = max(1, latest - recent_steps + 1)
    for row in rows(path):
        if env_id is not None and number(row, "env_id") != env_id:
            continue
        step = number(row, "global_step")
        if step is None or step < 1 or row.get("status") != "completed":
            continue
        bucket = (int(step) - 1) // bin_size
        name = problem_key(row, defaults)[0]
        groups[bucket].add(row)
        families[name].add(row)
        if step >= cutoff:
            recent_families[name].add(row)
    print("Completed episodes only; statistics are weighted by logged steps, not episodes.")
    print("Bins may be incomplete because the logger writes on episode completion.")
    header = ("steps | mean k+ | mean k- | zero k+/- (%) | action+ dec/hold/inc (%) | "
              "action- dec/hold/inc (%)")
    print("RL steps | " + header)
    for bucket, group in sorted(groups.items()):
        print(f"{bucket*bin_size+1}-{min((bucket+1)*bin_size, latest)} | {group.summary()}")
    for label, stats in (("all", families), (f"last RL steps {cutoff}-{latest}", recent_families)):
        print(f"\nBy problem family ({label}):")
        print("Function | " + header)
        for name, group in sorted(stats.items()):
            print(f"{name} | {group.summary()}")


# Keys follow problem_key plus dimension, independent of case letters.
LEGACY_CASES = {
    ("rotated_cigar", 1e6, 4, 80),
    ("rotated_discus", 1e6, 4, 80),
    *(("rotated_cigar_discus", cond, k, 80)
      for cond in (1e4, 1e8) for k in (2, 8)),
}


def validation_ratios(original, current):
    """Return all-case, old six-case and equal-family ratios, in that order."""
    def by_case(records):
        groups = defaultdict(dict)
        for row in records:
            case = (*problem_key(row, {}), int(row["dimension"]))
            seed = int(row["seed"])
            if seed in groups[case]:
                raise ValueError("Duplicate case/seed")
            groups[case][seed] = (int(row["n_evals"]), int(row["success"]))
        return groups

    def ert(group):
        successes = sum(ok for _, ok in group.values())
        return sum(n for n, _ in group.values()) / successes if successes else math.inf

    base, ppo = by_case(original), by_case(current)
    if not base or base.keys() != ppo.keys() or any(
            base[key].keys() != ppo[key].keys() for key in base):
        raise ValueError("Missing or mismatched validation cases/seeds")
    ratios = {}
    families = defaultdict(list)
    for case in base:
        ref = ert(base[case])
        if not math.isfinite(ref) or ref <= 0:
            raise ValueError("Invalid original ERT")
        ratios[case] = ert(ppo[case]) / ref
        families[case[0]].append(ratios[case])

    def geo(values):
        return math.exp(mean(math.log(x) for x in values))

    legacy = geo(ratios[k] for k in LEGACY_CASES) if LEGACY_CASES <= ratios.keys() else None
    return geo(ratios.values()), legacy, geo(geo(group) for group in families.values())


def inspect_validation(run):
    path = run / "validation.csv"
    if not path.exists():
        return
    original, checkpoints = [], defaultdict(list)
    for row in rows(path):
        if "case_id" not in row:
            return
        if row["method"] == "original":
            original.append(row)
        elif row["method"] == "ppo":
            checkpoints[int(row["validation_index"])].append(row)
    if not checkpoints:
        return
    print("\nValidation ratios | all cases = training metric | legacy = original six 80D cases")
    print("Index | iterations | RL steps | successes | all cases | legacy | family-balanced")
    best = None
    for index, group in sorted(checkpoints.items()):
        try:
            overall, legacy, balanced = validation_ratios(original, group)
        except (ValueError, KeyError) as exc:
            print(f"{index} skipped ({exc})")
            continue
        successes = sum(int(row["success"]) for row in group)
        score = (-successes, overall)
        improved = best is None or score < best
        if improved:
            best = score
        old = "n/a" if legacy is None else f"{legacy:.4f}"
        print(f"{index} | {group[0]['optimizer_iterations']} | {group[0]['timestep']} | "
              f"{successes}/{len(group)} | {overall:.4f} | {old} | {balanced:.4f}"
              + (" *" if improved else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bin-size", type=int, default=50_000)
    parser.add_argument("--episode-group", type=int, default=500, help="Fallback group size when episode timesteps are unavailable.")
    parser.add_argument("--recent-steps", type=int, default=100_000)
    parser.add_argument("--validation-only", action="store_true", help="Read only validation.csv.")
    parser.add_argument("--steps", action="store_true", help="Also stream the potentially large step log.")
    parser.add_argument("--env-id", type=int, default=None, help="Restrict step analysis to one environment.")
    args = parser.parse_args()
    if args.bin_size < 1 or args.episode_group < 1 or args.recent_steps < 1 or (args.env_id is not None and args.env_id < 0):
        parser.error("Invalid bin size, episode group or environment ID.")
    if not args.run.is_dir():
        parser.error(f"Run directory not found: {args.run}")
    inspect_validation(args.run)
    if args.validation_only:
        return
    path = step_path(args.run)
    ends, latest = read_episode_ends(path)
    defaults = problem_defaults(args.run)
    inspect_episodes(args.run, args.bin_size, args.episode_group, args.recent_steps, ends, latest, defaults)
    inspect_progress(args.run, args.bin_size)
    if args.steps:
        inspect_steps(path, args.bin_size, args.env_id, args.recent_steps, latest, defaults)


if __name__ == "__main__":
    main()
