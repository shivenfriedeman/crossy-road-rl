"""Compare two players on the same evaluation seeds, game by game.

    python eval/compare.py --a ppo-grid-cnn-long-20261217-211127-d35ae68 --b baselines-20261217-195709-868793d:human

--a and --b are run IDs in results/. A baselines run holds several players, so name one after a colon:
human, random or always_forward. Differences are a - b, so positive means A went further.

Both players faced the same worlds, so each seed gives one difference in score. The 95% interval is a
percentile bootstrap of the mean difference: resample the seeds with replacement many times and take the
middle 95% of the means. An interval that includes 0 means these games can't tell the two apart. It covers
luck in the evaluation games only, not luck in training: one run per side says nothing about other training
seeds. Writes results/<run_id>/summary.json.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from eval.evaluation import RESULTS, git_state, new_run_id, summarize  # noqa: E402


def load_episodes(spec: str, results: Path = RESULTS) -> list[dict]:
    """The per-game records for "<run_id>" (a PPO run) or "<run_id>:<player>" (a baselines run)."""
    run_id, _, player = spec.partition(":")
    path = results / run_id / "summary.json"
    if not path.is_file():
        raise ValueError(f"no logged run {run_id!r} (looked for {path})")
    summary = json.loads(path.read_text())
    if "baselines" in summary:
        players = summary["baselines"]
        if player not in players:
            raise ValueError(f"{run_id} is a baselines run; add one of: " + ", ".join(f":{p}" for p in players))
        return players[player]["episodes"]
    if "eval" not in summary:
        raise ValueError(f"{run_id} has no evaluation games (kind: {summary.get('kind')})")
    if player:
        raise ValueError(f"{run_id} has a single player; drop ':{player}'")
    return summary["eval"]["episodes"]


def paired_scores(a: list[dict], b: list[dict]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Seeds in order, and each side's scores on them. Both sides must have played exactly the same seeds."""
    by_seed = []
    for name, episodes in (("A", a), ("B", b)):
        scores = {e["seed"]: e["score"] for e in episodes}
        if len(scores) != len(episodes):
            raise ValueError(f"{name} played some seed more than once")
        by_seed.append(scores)
    sa, sb = by_seed
    if sa.keys() != sb.keys():
        raise ValueError(f"the two sides played different seeds: {len(sa.keys() - sb.keys())} only in A, "
                         f"{len(sb.keys() - sa.keys())} only in B")
    if len(sa) < 2:
        raise ValueError("need at least 2 seeds to compare")
    seeds = sorted(sa)
    return seeds, np.array([sa[s] for s in seeds], float), np.array([sb[s] for s in seeds], float)


def paired_bootstrap(diff: np.ndarray, resamples: int = 20_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of diff."""
    picks = np.random.default_rng(seed).integers(0, len(diff), (resamples, len(diff)))
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(diff[picks].mean(axis=1), [tail, 100 - tail])
    return float(low), float(high)


def compare(a: list[dict], b: list[dict], resamples: int = 20_000, seed: int = 0) -> dict:
    seeds, sa, sb = paired_scores(a, b)
    diff = sa - sb
    low, high = paired_bootstrap(diff, resamples, seed)
    varies = sa.std() > 0 and sb.std() > 0
    return {
        "a": summarize(a), "b": summarize(b),
        "difference": {
            "mean": round(float(diff.mean()), 4), "std": round(float(diff.std(ddof=1)), 4),
            "ci95": [round(low, 4), round(high, 4)], "ci95_includes_zero": low <= 0 <= high,
            "ratio_of_means": round(float(sa.mean() / sb.mean()), 4) if sb.mean() > 0 else None,
        },
        "games": {"count": len(seeds), "a_higher": int((diff > 0).sum()), "b_higher": int((diff < 0).sum()),
                  "ties": int((diff == 0).sum()),
                  "score_correlation": round(float(np.corrcoef(sa, sb)[0, 1]), 4) if varies else None},
        "method": {"interval": "percentile bootstrap of the mean paired difference", "resamples": resamples,
                   "bootstrap_seed": seed,
                   "covers": "luck in the evaluation games, not luck in training"},
    }


def verdict(result: dict) -> str:
    low, high = result["difference"]["ci95"]
    if result["difference"]["ci95_includes_zero"]:
        return "The interval includes 0: these games can't tell A and B apart."
    return f"The interval excludes 0: {'A' if low > 0 else 'B'} scored higher on these seeds."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="run ID, or <run ID>:<player> for a baselines run")
    ap.add_argument("--b", required=True, help="what to compare it with")
    ap.add_argument("--resamples", type=int, default=20_000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    args = ap.parse_args()
    if args.resamples < 1000:
        ap.error("--resamples must be at least 1000")
    try:
        result = compare(load_episodes(args.a), load_episodes(args.b), args.resamples, args.bootstrap_seed)
    except ValueError as e:
        sys.exit(f"error: {e}")

    run_id = new_run_id("compare")
    summary = {"run_id": run_id, "kind": "compare", "created": dt.datetime.now().isoformat(timespec="seconds"),
               **git_state(), "a_run": args.a, "b_run": args.b, **result, "verdict": verdict(result)}
    out = RESULTS / run_id
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    for side in "ab":
        s = result[side]
        print(f"{side.upper()}: {s['mean']:6.2f} ± {s['std']:.2f}, median {s['median']:.1f}, max {s['max']}   "
              f"{getattr(args, side)}")
    d, g = result["difference"], result["games"]
    print(f"A - B: {d['mean']:+.2f} rows, 95% interval {d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f}")
    print(f"A higher on {g['a_higher']} of {g['count']} seeds, B on {g['b_higher']}, {g['ties']} tied")
    print(summary["verdict"])
    print(f"wrote {(out / 'summary.json').relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
