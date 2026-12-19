"""Throughput: env steps per second for 1 and N games, and where training time goes.

    python eval/benchmark.py --envs 1 16 64 --workers 0 2 4 6
    python eval/benchmark.py --envs 16 --workers 4 --train train/configs/grid_cnn_long.yaml

Env-only numbers use a random policy chosen in advance, so nothing but the env is timed. One step is
0.2 s of play, so steps/s x 0.2 is how many times faster than real time the games run. Each setting is
timed --repeats times; the median is the result. --train runs real PPO updates and splits the time
between the env, choosing actions, and the update. Writes results/<run_id>/summary.json.

Run it with Low Power Mode off (it roughly halves the speed) and nothing else busy. The summary records
the power state; say so when citing a run made on battery.
"""
import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from env.crossy_env import CrossyEnv  # noqa: E402
from env.vec import BrowserVecEnv  # noqa: E402
from eval.evaluation import RESULTS, git_state, new_run_id  # noqa: E402

POLICY_SEED = 0


def command_output(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine() -> dict:
    """What the numbers depend on besides the code. Power fields are None where pmset doesn't exist."""
    batt, settings = command_output("pmset", "-g", "batt"), command_output("pmset", "-g")
    low_power = [line.split()[1] == "1" for line in settings.splitlines() if line.split()[:1] == ["lowpowermode"]]
    return {"cpu": command_output("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "cores": os.cpu_count(), "platform": platform.platform(),
            "on_ac_power": "AC Power" in batt if batt else None,
            "low_power_mode": low_power[0] if low_power else None,
            "load_average_1min": round(os.getloadavg()[0], 2)}


def timed(step, games: int, seconds: float, repeats: int, warmup: float = 1.0) -> dict:
    """Calls step() over and over; env steps/s per repeat, after an untimed warm-up."""
    def rate(duration):
        calls, t0 = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - t0) < duration:
            step()
            calls += 1
        return calls * games / elapsed
    if warmup > 0:
        rate(warmup)
    rates = [rate(seconds) for _ in range(repeats)]
    return {"steps_per_sec": round(statistics.median(rates), 1), "all_repeats": [round(r, 1) for r in rates]}


def bench_single(seconds, repeats) -> dict:
    """CrossyEnv through the plain Gymnasium API, resets included."""
    env = CrossyEnv()
    env.reset(seed=0)
    actions = iter(np.random.default_rng(POLICY_SEED).integers(5, size=2_000_000).tolist())

    def step():
        _, _, terminated, truncated, _ = env.step(next(actions))
        if terminated or truncated:
            env.reset()
    out = timed(step, 1, seconds, repeats)
    env.close()
    return out


def bench_vec(num_envs, workers, seconds, repeats) -> dict:
    env = BrowserVecEnv(num_envs, seed=0, workers=workers)
    env.reset()
    actions = np.random.default_rng(POLICY_SEED).integers(5, size=(1000, num_envs))
    k = 0

    def step():
        nonlocal k
        env.step(actions[k % len(actions)])
        k += 1
    out = timed(step, num_envs, seconds, repeats)
    env.close()
    return out


def bench_training(config: Path, iterations: int) -> dict:
    """Real PPO iterations (collect, then update), with the time split by part. The first is warm-up."""
    import torch
    import yaml

    from train.ppo import build

    cfg = yaml.safe_load(config.read_text())
    env, model = build(cfg)
    spent = {"env": 0.0, "policy": 0.0, "update": 0.0}

    def track(obj, method, part):
        inner = getattr(obj, method)

        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            result = inner(*args, **kwargs)
            if part != "env" and cfg["device"] == "mps":
                torch.mps.synchronize()            # the GPU works in the background; wait so its time lands here
            spent[part] += time.perf_counter() - t
            return result
        setattr(obj, method, wrapper)
    track(env, "step", "env")
    track(model.policy, "forward", "policy")
    track(model, "train", "update")

    per_iteration = model.n_steps * env.num_envs
    model.learn(per_iteration)
    spent.update(dict.fromkeys(spent, 0.0))
    t0 = time.perf_counter()
    model.learn(iterations * per_iteration, reset_num_timesteps=False)
    total = time.perf_counter() - t0
    env.close()
    spent["other"] = total - sum(spent.values())
    rate = iterations * per_iteration / total
    return {"config_file": str(config), "num_envs": env.num_envs, "workers": cfg["env"].get("workers", 0),
            "device": cfg["device"], "iterations": iterations, "env_steps": iterations * per_iteration,
            "steps_per_sec": round(rate, 1), "minutes_per_3m_steps": round(3e6 / rate / 60, 2),
            "seconds_per_iteration": {k: round(v / iterations, 4) for k, v in spent.items()},
            "share_of_time": {k: round(v / total, 3) for k, v in spent.items()},
            "note": "No validation games included; a real run also spends time on those."}


def step_seconds() -> float:
    """Seconds of play in one env step (ticks x dt from the game's own config)."""
    env = CrossyEnv()
    cfg = env.game_config
    env.close()
    return round(cfg["ticksPerStep"] * cfg["dt"], 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 16, 64], help="numbers of games")
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 6],
                    help="worker processes to try (0 = one page in this process); counts above --envs are skipped")
    ap.add_argument("--seconds", type=float, default=5, help="length of each timed repeat")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--train", type=Path, nargs="*", default=[], help="configs to time real PPO iterations for")
    ap.add_argument("--iterations", type=int, default=15, help="PPO iterations per --train config")
    args = ap.parse_args()

    git, run_id, host = git_state(), new_run_id("benchmark"), machine()
    throttled = bool(host["low_power_mode"])
    print(f"run {run_id}  ({host['cpu']}, {host['cores']} cores)")
    if throttled:
        print("WARNING: Low Power Mode is on, so these numbers are throttled; not for reporting.")
    elif host["on_ac_power"] is False:
        print("Note: running on battery (Low Power Mode off); say so when citing these numbers.")

    step_s = step_seconds()
    rows = []
    print(f"{'games':>6}{'workers':>9}{'steps/s':>10}{'x real time':>13}")
    for n in args.envs:
        settings = [("gym", None)] if n == 1 else []
        settings += [("vec", w) for w in args.workers if w <= n]
        for api, w in settings:
            r = bench_single(args.seconds, args.repeats) if api == "gym" else bench_vec(n, w, args.seconds, args.repeats)
            r = {"api": "CrossyEnv" if api == "gym" else "BrowserVecEnv", "num_envs": n, "workers": w, **r,
                 "x_real_time": round(r["steps_per_sec"] * step_s, 1)}
            rows.append(r)
            print(f"{n:>6}{'gym' if w is None else w:>9}{r['steps_per_sec']:>10,.0f}{r['x_real_time']:>13,.0f}", flush=True)

    training = []
    for config in args.train:
        t = bench_training(config, args.iterations)
        training.append(t)
        shares = ", ".join(f"{k} {100 * v:.0f}%" for k, v in t["share_of_time"].items())
        print(f"{config.name}: {t['steps_per_sec']:,.0f} steps/s training ({t['minutes_per_3m_steps']} min per 3M): {shares}",
              flush=True)

    summary = {"run_id": run_id, "kind": "benchmark", "created": dt.datetime.now().isoformat(timespec="seconds"), **git,
               "machine": host, "throttled": throttled, "policy": f"random, seed {POLICY_SEED}",
               "seconds_per_repeat": args.seconds, "repeats": args.repeats, "game_seconds_per_step": step_s,
               "env_only": rows, "training": training}
    out = RESULTS / run_id
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {(out / 'summary.json').relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
