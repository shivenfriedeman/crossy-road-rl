"""Watch an agent's games, or save them as videos, by replaying them in the real game page.

    python eval/replay.py --run <ppo run id> --death drown --count 10 --watch --last 5
    python eval/replay.py --run <ppo run id> --seed 1073741824 --video
    python eval/replay.py --run <ppo run id> --eval-seeds --count 3 --video    # only to show reported games

The run's model plays the chosen seeds the way evaluation does (all at once, deterministic actions), and
every action is kept. Seeds are the validation seeds unless --seed names others; --death keeps only games
that ended that way, and --count takes the first that many in seed order, never the best-looking ones.

Before a game is shown, it is checked twice: replayed on the bare rules (game.js in Node), then in
index.html's replay mode, which reports what it played. Both must reproduce the env's score, coins, death
and length, or the script stops. Without --watch or --video it only runs these checks (quickly, unseen).
--last N fast-forwards each game until N seconds before its end, to see how it ended. Games and videos go
to results/replays/<run_id>/ (git-ignored).

Evaluation seeds are for reported scores only. Watching how the agent dies on them and then changing
anything would be choosing with them, so they need --eval-seeds, which is meant for the demo video.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from playwright.sync_api import Error as PlaywrightError  # noqa: E402

from env.browser import shared_playwright  # noqa: E402
from env.seeds import EVAL_SEEDS, VALIDATION_SEEDS, is_eval_seed  # noqa: E402
from eval.evaluation import RESULTS, ROOT, replay_human_runs, run_episodes_batched  # noqa: E402

GAME_PAGE = ROOT / "lane-hopper" / "index.html"
DIRS = [None, "up", "down", "left", "right"]   # the env's actions, as game.move() directions
VIDEO_SIZE = {"width": 1280, "height": 720}
DEATH_PAUSE_MS = 2500                           # keep filming the death animation after the game ends
# Headless Chromium draws WebGL in software by default (about 28 fps on an M5, so choppy video and a busy CPU);
# on a Mac, ANGLE's Metal backend uses the GPU instead (60 fps).
GPU_ARGS = ["--use-angle=metal", "--enable-gpu"] if sys.platform == "darwin" else []


def to_moves(actions: list[int], ticks_per_step: int) -> list[list]:
    """The env applies action k, then runs ticks k*ticks_per_step onward; as recorded moves that is a move
    applied before tick k*ticks_per_step. No-ops are not moves."""
    return [[k * ticks_per_step, DIRS[a]] for k, a in enumerate(actions) if DIRS[a]]


def game_record(ep: dict, ticks_per_step: int) -> dict:
    """What the page and the bare rules need to replay an env episode, plus what they must reproduce."""
    ticks = ep["steps"] * ticks_per_step
    rec = {"seed": ep["seed"], "moves": to_moves(ep["actions"], ticks_per_step), "ticks": ticks,
           "truncated": ep["hit_cap"]}
    if ep["hit_cap"]:
        rec["stop"] = ticks   # the env stopped here; the rules must not play on
    return rec


def check_rules(ep: dict, rec: dict, rules: dict, ticks_per_step: int) -> list[str]:
    """Does the bare-rules replay match the env? A death lands inside the episode's last step."""
    problems = []
    death = rules["death_cause"] or "timeout"
    if (rules["score"], rules["coins"], death) != (ep["score"], ep["coins"], ep["death_cause"]):
        problems.append(f"rules gave score {rules['score']}, coins {rules['coins']}, {death}; "
                        f"env gave {ep['score']}, {ep['coins']}, {ep['death_cause']}")
    lo = rec["ticks"] if ep["hit_cap"] else rec["ticks"] - ticks_per_step + 1
    if not lo <= rules["ticks"] <= rec["ticks"]:
        problems.append(f"rules ended at tick {rules['ticks']}, outside the env's last step ({lo}-{rec['ticks']})")
    return problems


def play(run_id: str, seeds: list[int], which: str = "best") -> tuple[dict, list[dict]]:
    """The run's model plays each seed; returns the run's config and the episodes, with their actions."""
    import torch  # noqa: F401  (loads before stable_baselines3, as in training)
    from stable_baselines3 import PPO

    from train.ppo import env_kwargs, greedy

    summary = json.loads((RESULTS / run_id / "summary.json").read_text())
    if summary.get("kind") != "ppo":
        raise SystemExit(f"{run_id} is not a PPO run")
    cfg = summary["config"]
    model = PPO.load(RESULTS / run_id / f"{which}_model.zip", device=cfg["device"])
    episodes = run_episodes_batched(greedy(model, cfg["validation"]["deterministic"]), seeds,
                                    env_kwargs=env_kwargs(cfg), record_actions=True)
    return cfg, episodes


def render(games: list[dict], mode: str, speed: float, out: Path) -> list[dict]:
    """Plays each game in index.html's replay mode and returns what the page reported. mode is 'check'
    (unseen), 'watch' (a visible window) or 'video' (one .webm per game in out/). Closing the window while
    watching stops there: the games played so far are returned."""
    pw = shared_playwright()
    browser = pw.chromium.launch(headless=mode != "watch", args=GPU_ARGS)
    results = []
    try:
        for g in games:
            ctx_args = {"viewport": VIDEO_SIZE}
            if mode == "video":
                ctx_args.update(record_video_dir=str(out / "tmp-video"), record_video_size=VIDEO_SIZE)
            ctx = browser.new_context(**ctx_args)
            page = ctx.new_page()
            rep = {k: g[k] for k in ("seed", "moves", "ticks", "truncated", "label")}
            rep |= {"speed": speed, "slowFrom": g.get("slow_from", 0)}
            page.add_init_script(f"window.__replay = {json.dumps(rep)};")
            # Generous: a slow renderer runs the game slower than real time (each frame advances at most 0.05 s).
            timeout_ms = 60_000 + 20 * 1000 * g["ticks"] / 60 / speed
            try:
                page.goto(GAME_PAGE.as_uri())
                page.wait_for_function("() => window.__replayResult", timeout=timeout_ms)
                results.append(page.evaluate("window.__replayResult"))
                if mode != "check":
                    page.wait_for_timeout(DEATH_PAUSE_MS / speed)
            except PlaywrightError:
                if mode == "watch" and (page.is_closed() or not browser.is_connected()):
                    break   # the window was closed
                raise
            video = page.video
            ctx.close()   # finishes writing the video
            if video:
                target = out / f"seed-{g['seed']}.webm"
                Path(video.path()).replace(target)
                g["video"] = str(target.relative_to(ROOT))
    finally:
        if browser.is_connected():
            browser.close()
        tmp = out / "tmp-video"
        if tmp.exists() and not any(tmp.iterdir()):
            tmp.rmdir()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a PPO run ID in results/")
    ap.add_argument("--model", choices=["best", "final"], default="best")
    ap.add_argument("--seed", type=int, nargs="+", help="these seeds instead of the validation seeds")
    ap.add_argument("--eval-seeds", action="store_true",
                    help="allow evaluation seeds; only for showing reported games, never for deciding changes")
    ap.add_argument("--death", choices=["squash", "train", "drown", "drift", "eagle", "timeout"])
    ap.add_argument("--count", type=int, default=5, help="games to replay (default 5)")
    ap.add_argument("--watch", action="store_true", help="play them in a visible window")
    ap.add_argument("--video", action="store_true", help="save each as results/replays/<run>/seed-<seed>.webm")
    ap.add_argument("--speed", type=float, help="playback speed (default 1; 10 when only checking)")
    ap.add_argument("--last", type=float, metavar="SECONDS",
                    help="fast-forward each game until this many seconds of play before its end")
    args = ap.parse_args()
    if args.watch and args.video:
        ap.error("choose --watch or --video")

    if args.seed:
        seeds = args.seed
        if any(is_eval_seed(s) for s in seeds) and not args.eval_seeds:
            ap.error("those include evaluation seeds; pass --eval-seeds, and only to show reported games")
    else:
        seeds = list(EVAL_SEEDS if args.eval_seeds else VALIDATION_SEEDS)

    cfg, episodes = play(args.run, seeds, args.model)
    tps = cfg["env"]["ticks_per_step"]
    chosen = [e for e in episodes if args.death in (None, e["death_cause"])][: args.count]
    if not chosen:
        raise SystemExit(f"none of the {len(episodes)} games ended in {args.death}")

    games = []
    for ep in chosen:
        g = game_record(ep, tps)
        g.update(run_id=args.run, model=args.model, score=ep["score"], coins=ep["coins"],
                 death_cause=ep["death_cause"], steps=ep["steps"], actions=ep["actions"],
                 label=f"AGENT {cfg['name']} · seed {ep['seed']}")
        games.append(g)

    problems = []
    for g, ep, rules in zip(games, chosen, replay_human_runs(games)):
        g["rules_check"] = rules
        problems += [f"seed {g['seed']}: {p}" for p in check_rules(ep, g, rules, tps)]
    if problems:
        raise SystemExit("the bare rules don't reproduce the env:\n  " + "\n  ".join(problems))

    if args.last:
        for g in games:   # the rules check gave the exact tick each game ends on
            g["slow_from"] = max(0, g["rules_check"]["ticks"] - round(args.last * 60))
    out = RESULTS / "replays" / args.run
    out.mkdir(parents=True, exist_ok=True)
    mode = "watch" if args.watch else "video" if args.video else "check"
    speed = args.speed or (1.0 if mode != "check" else 10.0)
    seen = render(games, mode, speed, out)
    if len(seen) < len(games):
        print(f"window closed: stopped after {len(seen)} of {len(games)} games")
        games = games[: len(seen)]
    for g, page in zip(games, seen):
        rules = g["rules_check"]
        want = {"score": rules["score"], "coins": rules["coins"], "ticks": rules["ticks"],
                "death_cause": rules["death_cause"] or "timeout"}
        g["page_check"] = page
        if page != want:
            problems.append(f"seed {g['seed']}: the page played {page}, the rules {want}")
        (out / f"seed-{g['seed']}.json").write_text(json.dumps(g) + "\n")
    if problems:
        raise SystemExit("the page doesn't reproduce the env:\n  " + "\n  ".join(problems))

    print(f"{len(games)} of {len(episodes)} games ({args.death or 'any death'}), {args.run} {args.model} model; "
          "each reproduced by the rules and by the page")
    for g in games:
        extra = f"  {g['video']}" if "video" in g else ""
        print(f"  seed {g['seed']}: score {g['score']:4d}, {g['death_cause']:8s} after {g['steps']} steps{extra}")
    print(f"wrote {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
