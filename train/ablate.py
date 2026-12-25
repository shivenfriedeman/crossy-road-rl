"""Train every variant of an ablation on every training seed, then write the comparison table.

    python train/ablate.py --smoke          # 50k steps per variant, first seed only
    python train/ablate.py                  # all runs, then the table; rerun to resume after stopping
    python train/ablate.py --table          # only the table, from the runs already logged

Each run is a separate train/ppo.py process with its own results/<run_id>/. Runs that already have a
summary with exactly the same config are not repeated; if there are several, the earliest counts, so
rerunning can't be used to pick a lucky one. The table goes to results/ablation-*/summary.json.

The unit here is a training run, not a game: the difference from the reference variant has a 95% Welch t
interval over the runs' mean evaluation scores, so it includes luck in training. With 3 seeds it is wide.
"""
import argparse
import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from eval.evaluation import RESULTS, ROOT, git_state, new_run_id  # noqa: E402
from train.ppo import load_config  # noqa: E402

CONFIG = ROOT / "train" / "configs" / "ablate_reward.yaml"


def find_run(cfg: dict, smoke: bool, results: Path = RESULTS) -> dict | None:
    """The logged run with exactly this config: the earliest one, or the latest for smoke runs."""
    found = []
    for path in results.glob(f"ppo-{cfg['name']}-*/summary.json"):
        s = json.loads(path.read_text())
        if s["config"] == cfg and s["smoke"] == smoke:
            found.append(s)
    found.sort(key=lambda s: (s["created"], s["run_id"]))
    return found[-1 if smoke else 0] if found else None


def t_critical(df: float, level: float = 0.95) -> float:
    """Two-sided critical value of Student's t: the t with `level` of the probability within +-t."""
    # With x = sqrt(df) tan(a), the density is proportional to cos(a)^(df - 1) on (-pi/2, pi/2).
    a = np.linspace(0, math.pi / 2, 200_001)
    density = np.cos(a) ** (df - 1)
    cdf = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2)])
    return math.sqrt(df) * math.tan(float(np.interp(level, cdf / cdf[-1], a)))


def welch(a: list[float], b: list[float]) -> dict:
    """Mean of a minus mean of b, with a 95% Welch t interval (None with fewer than 2 runs on a side)."""
    diff = float(np.mean(a) - np.mean(b))
    out = {"mean": round(diff, 4), "ci95": None, "ci95_includes_zero": None}
    if min(len(a), len(b)) < 2:
        return out
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    half = 0.0
    if va + vb > 0:
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        half = t_critical(df) * math.sqrt(va + vb)
    low, high = diff - half, diff + half
    return {**out, "ci95": [round(low, 4), round(high, 4)], "ci95_includes_zero": bool(low <= 0 <= high)}


def table(runs: dict[str, list[dict]], targets: dict) -> dict:
    """Per variant: every run's score and steps to each target, and the difference from the first variant."""
    reference = next(iter(runs))
    means = {v: [r["eval"]["summary"]["mean"] for r in rs] for v, rs in runs.items()}
    out = {}
    for v, rs in runs.items():
        steps = {}
        for name, score in targets.items():
            per_run = [r["validation"]["targets_reached"].get(name, {}).get("env_steps") for r in rs]
            hit = [s for s in per_run if s is not None]
            steps[name] = {"score": score, "per_run": per_run, "reached": len(hit), "runs": len(rs),
                           # A mean over only the runs that got there would flatter a bad variant.
                           "mean": round(float(np.mean(hit))) if len(hit) == len(rs) else None}
        deaths = {}
        for r in rs:
            for cause, n in r["eval"]["summary"]["death_causes"].items():
                deaths[cause] = deaths.get(cause, 0) + n
        out[v] = {
            "changes": rs[0]["config"]["ablation"]["changes"],
            "run_ids": [r["run_id"] for r in rs], "training_seeds": [r["config"]["seed"] for r in rs],
            "score_per_run": means[v], "score_mean": round(float(np.mean(means[v])), 4),
            "score_std_across_runs": round(float(np.std(means[v], ddof=1)), 4) if len(rs) > 1 else None,
            "cap_rate": round(float(np.mean([r["eval"]["summary"]["cap_rate"] for r in rs])), 4),
            "death_causes": deaths, "steps_to_target": steps,
            f"minus_{reference}": None if v == reference else welch(means[v], means[reference]),
        }
    return out


def print_table(variants: dict):
    reference = next(iter(variants))
    for v, s in variants.items():
        spread = "" if s["score_std_across_runs"] is None else f" ± {s['score_std_across_runs']:.2f}"
        line = f"{v:<12} score {s['score_mean']:6.2f}{spread}  runs {s['score_per_run']}"
        d = s[f"minus_{reference}"]
        if d:
            line += f"  vs {reference} {d['mean']:+.2f}"
            if d["ci95"]:
                line += f" (95% {d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f})"
        print(line)
        for t in s["steps_to_target"].values():
            mean = f", mean {t['mean']:,} steps" if t["mean"] is not None else ""
            print(f"{'':<12} reached {t['score']} in {t['reached']} of {t['runs']} runs{mean}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="50k steps per variant, first seed only")
    mode.add_argument("--table", action="store_true", help="don't train; the logged runs must be complete")
    args = ap.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    seeds = spec["seeds"][:1] if args.smoke else spec["seeds"]
    # Seed by seed, so stopping early still leaves whole comparisons.
    jobs = [(v, s, load_config(args.config, v, s, args.smoke)) for s in seeds for v in spec["variants"]]
    # Smoke runs test the code as it is now, so they are never reused.
    todo = [j for j in jobs if args.smoke or find_run(j[2], False) is None]

    if args.table and todo:
        sys.exit("not trained yet: " + ", ".join(f"{v} seed {s}" for v, s, _ in todo))
    if todo and not args.smoke and git_state()["git_dirty"]:
        sys.exit("commit your changes first: each run records the commit it was trained from")
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already logged", flush=True)
    for i, (variant, seed, _) in enumerate(todo, 1):
        print(f"\n=== {i} of {len(todo)}: {variant}, training seed {seed} ===", flush=True)
        cmd = [sys.executable, str(ROOT / "train" / "ppo.py"), "--config", str(args.config),
               "--variant", variant, "--seed", str(seed)] + (["--smoke"] if args.smoke else [])
        code = subprocess.run(cmd).returncode
        if code:
            sys.exit(f"{variant} seed {seed} failed (exit code {code}); rerun this command to resume")

    runs: dict[str, list[dict]] = {v: [] for v in spec["variants"]}
    for variant, _, cfg in jobs:
        runs[variant].append(find_run(cfg, args.smoke))
    every = [r for rs in runs.values() for r in rs]
    commits = sorted({r["git_commit"] for r in every})
    result = table(runs, spec["score_targets"])

    run_id = new_run_id("ablation-" + spec["name"].removeprefix("ablate-") + ("-smoke" if args.smoke else ""))
    summary = {"run_id": run_id, "kind": "ablation", "smoke": args.smoke,
               "created": dt.datetime.now().isoformat(timespec="seconds"), **git_state(),
               "experiment": spec["name"], "reference": next(iter(runs)), "training_seeds": seeds,
               "runs_git_commits": commits, "any_run_git_dirty": any(r["git_dirty"] for r in every),
               "variants": result,
               "method": {"score": "each run's mean over the evaluation seeds",
                          "interval": "95% Welch t interval over training runs",
                          "steps_to_target": "env steps at the first validation with a mean at or above the score"}}
    (RESULTS / run_id / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    print_table(result)
    if len(commits) > 1:
        print(f"note: these runs come from {len(commits)} different commits: {', '.join(c[:7] for c in commits)}")
    print(f"wrote results/{run_id}/summary.json")


if __name__ == "__main__":
    main()
