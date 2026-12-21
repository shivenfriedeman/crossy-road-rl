"""Shared evaluation code: play episodes on fixed seeds, summarize scores, describe the run."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
HUMAN_RUNS = RESULTS / "human" / "runs.jsonl"

# A policy gets (obs, info) and returns an action.
Policy = Callable[[np.ndarray, dict], int]


def run_episodes(env, policy: Policy, seeds) -> list[dict]:
    """One episode per seed. Returns one record per episode."""
    episodes = []
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        ret, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, info = env.step(policy(obs, info))
            ret += reward
        episodes.append({"seed": int(seed), "score": info["score"], "death_cause": info["death_cause"],
                         "steps": info["steps"], "coins": info["coins"], "return": round(ret, 6),
                         "hit_cap": bool(truncated)})
    return episodes


def run_episodes_batched(policy, seeds, env_kwargs: dict | None = None, browser=None,
                         record_actions: bool = False) -> list[dict]:
    """One episode per seed, all played at once in one page. policy(obs_batch) -> actions, where
    obs_batch has one row per seed (rows of finished games are ignored). Same records as run_episodes;
    an episode depends only on its seed and actions, so batching doesn't change results.
    With record_actions, each record also lists the actions taken, so the game can be replayed."""
    from env.browser import RlPage

    seeds = [int(s) for s in seeds]
    page = RlPage(len(seeds), **(env_kwargs or {}), browser=browser)
    try:
        obs, _ = page.reset(seeds)
        alive = np.ones(len(seeds), dtype=bool)
        returns = np.zeros(len(seeds))
        episodes: list[dict | None] = [None] * len(seeds)
        taken: list[list[int]] = [[] for _ in seeds]
        while alive.any():
            actions = np.asarray(policy(obs)).reshape(-1)
            if record_actions:
                for i in np.flatnonzero(alive):
                    taken[i].append(int(actions[i]))
            out = page.step([int(a) if alive[i] else None for i, a in enumerate(actions)])
            obs = out["obs"]
            returns += np.where(alive, out["reward"], 0)
            for i in np.flatnonzero(alive & (out["terminated"] | out["truncated"])):
                info = out["info"][i]
                episodes[i] = {"seed": seeds[i], "score": info["score"], "death_cause": info["death_cause"],
                               "steps": info["steps"], "coins": info["coins"], "return": round(float(returns[i]), 6),
                               "hit_cap": bool(out["truncated"][i])}
                if record_actions:
                    episodes[i]["actions"] = taken[i]
                alive[i] = False
        return episodes
    finally:
        page.close()


def summarize(episodes: list[dict]) -> dict:
    """Score statistics. std is the sample standard deviation (ddof=1)."""
    scores = np.array([e["score"] for e in episodes], dtype=float)
    return {
        "episodes": len(episodes),
        "mean": round(float(scores.mean()), 4),
        "std": round(float(scores.std(ddof=1)), 4) if len(scores) > 1 else 0.0,
        "median": float(np.median(scores)),
        "min": int(scores.min()),
        "max": int(scores.max()),
        "cap_rate": round(sum(e.get("hit_cap", False) for e in episodes) / len(episodes), 4),
        "death_causes": dict(Counter(e["death_cause"] for e in episodes).most_common()),
    }


def git_state() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    return {"git_commit": commit, "git_dirty": dirty}


def new_run_id(kind: str, results: Path = RESULTS) -> str:
    """<kind>-<date>-<time>-<commit>, and creates results/<run_id>/. Taking the folder is atomic, so two runs
    started in the same second never share one: the second waits for the next second."""
    commit = git_state()["git_commit"][:7]
    results.mkdir(parents=True, exist_ok=True)
    while True:
        now = dt.datetime.now()
        run_id = f"{kind}-{now:%Y%m%d-%H%M%S}-{commit}"
        try:
            (results / run_id).mkdir()
            return run_id
        except FileExistsError:
            time.sleep(1 - now.microsecond / 1e6 + 0.01)


def load_human_runs(path: Path = HUMAN_RUNS) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_human_runs(runs: list[dict]) -> list[dict]:
    """Replays recorded games on game.js (eval/replay_human.js); returns what the rules produced.
    A run with "stop" is cut off after that many ticks, as the env does at its step cap."""
    if not runs:
        return []
    keys = ("seed", "moves", "ticks", "stop")
    out = subprocess.run([shutil.which("node") or "node", str(ROOT / "eval" / "replay_human.js")],
                         input=json.dumps([{k: r[k] for k in keys if k in r} for r in runs]),
                         capture_output=True, text=True, check=True, timeout=300)
    return json.loads(out.stdout)


def verify_human_runs(runs: list[dict], eval_seeds) -> list[str]:
    """Problems with the recordings: wrong seed, repeated seed, or a replay that doesn't match."""
    problems, seen = [], set()
    for r, rep in zip(runs, replay_human_runs(runs)):
        i = r["eval_index"]
        if r["seed"] != eval_seeds[i]:
            problems.append(f"eval_index {i}: seed {r['seed']} is not EVAL_SEEDS[{i}]")
        if i in seen:
            problems.append(f"eval_index {i}: recorded more than once")
        seen.add(i)
        got = (rep["score"], rep["death_cause"], rep["ticks"])
        want = (r["score"], r["death_cause"], r["ticks"])
        if got != want:
            problems.append(f"eval_index {i}: replay gives (score, death, ticks) {got}, recording says {want}")
    return problems
