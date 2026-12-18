"""Baselines on the evaluation seeds: random agent, always-forward agent, and my recorded games.

    python eval/baselines.py --episodes 100

Writes results/<run_id>/summary.json. Human games come from results/human/runs.jsonl (recorded with
eval/record_human.py); each one is replayed on the game rules first and must reproduce its score.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from env.crossy_env import CrossyEnv  # noqa: E402
from env.seeds import EVAL_SEEDS  # noqa: E402
from eval.evaluation import (RESULTS, git_state, load_human_runs, new_run_id, run_episodes,  # noqa: E402
                             summarize, verify_human_runs)

FORWARD = 1


def human_baseline(episodes: int) -> dict | None:
    runs = [r for r in load_human_runs() if r["eval_index"] < episodes]
    if not runs:
        return None
    problems = verify_human_runs(runs, EVAL_SEEDS)
    if problems:
        sys.exit("Human recordings failed verification:\n  " + "\n  ".join(problems))
    eps = [{"seed": r["seed"], "eval_index": r["eval_index"], "score": r["score"], "death_cause": r["death_cause"],
            "ticks": r["ticks"], "coins": r["coins"], "hit_cap": False} for r in sorted(runs, key=lambda r: r["eval_index"])]
    return {"summary": summarize(eps),
            "note": "Replay-verified. No episode cap, and moves are not limited to one per 0.2 s step.",
            "episodes": eps}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100, help="eval seeds to use (max %(default)s)")
    ap.add_argument("--policy-seed", type=int, default=0, help="seed for the random agent's choices")
    args = ap.parse_args()
    seeds = EVAL_SEEDS[:args.episodes]

    run_id = new_run_id("baselines")
    env = CrossyEnv()
    rng = np.random.default_rng(args.policy_seed)
    agents = {
        "random": lambda obs, info: int(rng.integers(env.action_space.n)),
        "always_forward": lambda obs, info: FORWARD,
    }
    results = {}
    for name, policy in agents.items():
        eps = run_episodes(env, policy, seeds)
        results[name] = {"summary": summarize(eps), "episodes": eps}
    env_config = env.game_config
    env.close()
    results["random"]["policy_seed"] = args.policy_seed

    human = human_baseline(args.episodes)
    if human:
        results["human"] = human

    summary = {"run_id": run_id, "kind": "baselines", "created": dt.datetime.now().isoformat(timespec="seconds"),
               **git_state(), "eval_seeds": {"first": seeds[0], "count": len(seeds)},
               "env_config": env_config, "baselines": results}
    out = RESULTS / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"run {run_id}  ({len(seeds)} eval seeds)")
    print(f"{'baseline':<16}{'n':>5}{'mean':>8}{'std':>8}{'median':>8}{'max':>6}{'cap %':>7}  deaths")
    for name, r in results.items():
        s = r["summary"]
        print(f"{name:<16}{s['episodes']:>5}{s['mean']:>8.2f}{s['std']:>8.2f}{s['median']:>8.1f}{s['max']:>6}"
              f"{100 * s['cap_rate']:>7.1f}  {s['death_causes']}")
    if not human:
        print("human: no recorded games yet (python eval/record_human.py)")
    print(f"wrote {(out / 'summary.json').relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
