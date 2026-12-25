"""Train PPO on Lane Hopper's grid observation.

    python train/ppo.py --config train/configs/grid_cnn.yaml
    python train/ppo.py --config train/configs/grid_cnn.yaml --smoke     # 50k steps, to catch bugs first

Training episodes use training seeds only. Every validation.every_steps, the policy plays the 100
validation seeds and the best checkpoint so far is kept. At the end, that checkpoint plays the 100
evaluation seeds once; that is the reported score. Everything lands in results/<run_id>/:
summary.json (tracked in git), TensorBoard logs in tb/, and the models (git-ignored).
"""
import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.utils import set_random_seed  # noqa: E402

from env.seeds import EVAL_SEEDS, VALIDATION_SEEDS  # noqa: E402
from env.vec import BrowserVecEnv  # noqa: E402
from eval.evaluation import RESULTS, git_state, new_run_id, run_episodes_batched, summarize  # noqa: E402
from train.policies import policy_kwargs  # noqa: E402

SMOKE = {"total_timesteps": 50_000, "validation": {"every_steps": 25_000}}


def human_mean(run_id: str) -> float:
    summary = json.loads((RESULTS / run_id / "summary.json").read_text())
    human = summary["baselines"]["human"]["summary"]
    if human["episodes"] != len(EVAL_SEEDS):
        raise SystemExit(f"{run_id} has {human['episodes']} human games, not {len(EVAL_SEEDS)}")
    return human["mean"]


def greedy(model, deterministic):
    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


class Monitor(BaseCallback):
    """Logs episode scores and deaths from training, validates on a schedule, keeps the best checkpoint,
    and notes when validation first reaches the human average and twice it."""

    def __init__(self, cfg, out: Path, targets: dict):
        super().__init__()
        self.cfg, self.out, self.targets = cfg, out, targets
        self.every = cfg["validation"]["every_steps"]
        self.next_val = self.every
        self.scores, self.deaths = [], Counter()
        self.curve, self.reached = [], {}
        self.best = {"mean": -np.inf, "step": None}
        self.t0 = time.time()

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.scores.append(info["score"])
                self.deaths[info["death_cause"]] += 1
        if self.num_timesteps >= self.next_val:
            self.next_val += self.every
            self.validate()
        return True

    def _on_rollout_end(self):
        if self.scores:
            self.logger.record("train/score_mean", float(np.mean(self.scores)))
            self.logger.record("train/score_max", float(np.max(self.scores)))
            n = sum(self.deaths.values())
            for cause, k in self.deaths.items():
                self.logger.record(f"train/death_{cause}", k / n)
            self.scores, self.deaths = [], Counter()
        self.logger.record("time/env_steps_per_sec_overall", self.num_timesteps / (time.time() - self.t0))

    def validate(self):
        t = time.time()
        eps = run_episodes_batched(greedy(self.model, self.cfg["validation"]["deterministic"]), VALIDATION_SEEDS,
                                   env_kwargs=env_kwargs(self.cfg))
        s = summarize(eps)
        wall = time.time() - self.t0
        point = {"env_steps": self.num_timesteps, "wall_s": round(wall, 1), "validate_s": round(time.time() - t, 1),
                 **{k: s[k] for k in ("mean", "std", "median", "max", "cap_rate", "death_causes")}}
        self.curve.append(point)
        for k in ("mean", "median", "max", "cap_rate"):
            self.logger.record(f"val/score_{k}" if k != "cap_rate" else "val/cap_rate", s[k])
        for name, target in self.targets.items():
            if name not in self.reached and s["mean"] >= target:
                self.reached[name] = {"target": target, "env_steps": self.num_timesteps, "wall_s": round(wall, 1)}
        if s["mean"] > self.best["mean"]:
            self.best = {"mean": s["mean"], "step": self.num_timesteps}
            self.model.save(self.out / "best_model.zip")
        print(f"[val] {self.num_timesteps:>9,} steps  {wall:6.0f}s  mean {s['mean']:6.2f}  median {s['median']:5.1f}"
              f"  max {s['max']:4}  cap {100 * s['cap_rate']:.0f}%  {s['death_causes']}", flush=True)


def ppo_kwargs(cfg):
    """The config's ppo section, with any schedules (e.g. learning_rate: linear) turned into functions."""
    kw = dict(cfg["ppo"])
    for name, kind in cfg.get("schedules", {}).items():
        if kind != "linear":
            raise ValueError(f"unknown schedule {kind!r} for {name}")
        start = kw[name]
        kw[name] = lambda progress_remaining, start=start: start * progress_remaining   # SB3: 1 -> 0
    return kw


def env_kwargs(cfg):
    e = cfg["env"]
    return {"ticks_per_step": e["ticks_per_step"], "max_steps": e["max_steps"], "reward": e["reward"]}


def build(cfg, tensorboard_log=None):
    """The training env and the untrained PPO model a config describes."""
    torch.set_num_threads(cfg["torch_threads"])
    set_random_seed(cfg["seed"])
    env = BrowserVecEnv(cfg["env"]["num_envs"], seed=cfg["seed"], workers=cfg["env"].get("workers", 0), **env_kwargs(cfg))
    model = PPO("MlpPolicy", env, **ppo_kwargs(cfg), policy_kwargs=policy_kwargs(cfg["network"]), seed=cfg["seed"],
                device=cfg["device"], tensorboard_log=tensorboard_log, verbose=0)
    return env, model


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load_config(path: Path, variant: str | None = None, seed: int | None = None, smoke: bool = False) -> dict:
    """The full config of one run. A file with variants (an ablation) names a base config, and the chosen
    variant's changes go on top of it; the result records which variant it is."""
    cfg = yaml.safe_load(path.read_text())
    if "variants" in cfg:
        if variant not in cfg["variants"]:
            raise ValueError(f"{path.name} needs a variant, one of: " + ", ".join(cfg["variants"]))
        changes = cfg["variants"][variant]
        out = merge(yaml.safe_load((path.parent / cfg["base"]).read_text()), changes)
        out["seed"] = cfg["seeds"][0] if seed is None else seed
        out["name"] = f"{cfg['name']}-{variant.replace('_', '-')}-s{out['seed']}"
        out["score_targets"] = cfg["score_targets"]
        out["ablation"] = {"experiment": cfg["name"], "variant": variant, "changes": changes}
        cfg = out
    elif variant is not None:
        raise ValueError(f"{path.name} has no variants")
    elif seed is not None:
        cfg["seed"] = seed
    return merge(cfg, SMOKE) if smoke else cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true", help="50k steps, validating every 25k")
    ap.add_argument("--seed", type=int, help="override the config's seed")
    ap.add_argument("--variant", help="which variant to train, for a config that has them (an ablation)")
    args = ap.parse_args()

    try:
        cfg = load_config(args.config, args.variant, args.seed, args.smoke)
    except ValueError as e:
        ap.error(str(e))
    hm = human_mean(cfg["human_baseline_run"])
    targets = {"human_mean": hm, "twice_human_mean": 2 * hm, **cfg.get("score_targets", {})}

    git = git_state()   # recorded now: the code the run trains with, even if commits happen meanwhile
    run_id = new_run_id(f"ppo-{cfg['name']}" + ("-smoke" if args.smoke else ""))
    out = RESULTS / run_id   # new_run_id created it
    env, model = build(cfg, tensorboard_log=str(out / "tb"))
    params = sum(p.numel() for p in model.policy.parameters())
    print(f"run {run_id}: {cfg['network']['type']} policy, {params:,} parameters, "
          f"{cfg['total_timesteps']:,} steps, targets {targets}", flush=True)

    monitor = Monitor(cfg, out, targets)
    t0 = time.time()
    model.learn(cfg["total_timesteps"], callback=monitor, tb_log_name="ppo")
    train_s = time.time() - t0
    if monitor.next_val - monitor.every < model.num_timesteps:   # validate the final policy too
        monitor.validate()
    model.save(out / "final_model.zip")

    # The one look at the evaluation seeds: the checkpoint chosen on validation.
    best = PPO.load(out / "best_model.zip", device=cfg["device"])
    eval_eps = run_episodes_batched(greedy(best, cfg["validation"]["deterministic"]), EVAL_SEEDS,
                                    env_kwargs=env_kwargs(cfg))
    env.close()
    ev = summarize(eval_eps)

    summary = {
        "run_id": run_id, "kind": "ppo", "smoke": args.smoke, "created": dt.datetime.now().isoformat(timespec="seconds"),
        **git, "config_file": str(args.config), "config": cfg,
        "versions": {"torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__},
        "device": cfg["device"],
        "parameters": params,
        "human_baseline": {"run_id": cfg["human_baseline_run"], "mean": hm},
        "training": {"env_steps": int(model.num_timesteps), "wall_s": round(train_s, 1),
                     "env_steps_per_sec_overall": round(model.num_timesteps / train_s, 1)},
        "validation": {"seeds": f"VALIDATION_SEEDS ({len(VALIDATION_SEEDS)})", "curve": monitor.curve,
                       "best": monitor.best, "targets_reached": monitor.reached},
        "eval": {"seeds": f"EVAL_SEEDS ({len(EVAL_SEEDS)})", "checkpoint": "best_model (chosen on validation)",
                 "deterministic": cfg["validation"]["deterministic"], "summary": ev,
                 "vs_human_mean": round(ev["mean"] / hm, 3), "episodes": eval_eps},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"eval (best checkpoint, step {monitor.best['step']:,}): mean {ev['mean']:.2f} ± {ev['std']:.2f}, "
          f"median {ev['median']}, max {ev['max']}, cap {100 * ev['cap_rate']:.0f}%, {ev['death_causes']}  "
          f"= {ev['mean'] / hm:.2f}x human mean")
    print(f"trained {model.num_timesteps:,} steps in {train_s:.0f}s; wrote {out.relative_to(RESULTS.parent)}/summary.json")


if __name__ == "__main__":
    main()
