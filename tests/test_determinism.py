"""Determinism of the Lane Hopper rules (lane-hopper/game.js).

Same seed + same moves + same fixed dt must give the identical run, tick for tick.
The runs are played in Node by tests/js/trace_game.js, which hashes the full game
state after every tick and makes Math.random and the clock throw if the rules use them.
"""
import json
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TRACER = ROOT / "tests" / "js" / "trace_game.js"
GAME_JS = ROOT / "lane-hopper" / "game.js"
DT = 1 / 60


def case(seed, policy, ticks=6000, dt=DT, move_prob=None, warmup=None):
    if move_prob is None:
        move_prob = {"random": 0.12, "peek": 0.5, "wait": 1.0}[policy]
    c = {"seed": seed, "ticks": ticks, "dt": dt, "policy": policy,
         "policySeed": seed * 7 + 3, "moveProb": move_prob}
    if warmup:
        c["warmup"] = warmup
    return c


# Mixed on purpose: 'peek' runs go far (difficulty ramp, log rides, cars, trains),
# 'random' runs mostly drown, 'wait' runs end with the eagle.
CASES = (
    [case(s, "peek") for s in range(1, 13)]
    + [case(s, "random") for s in range(100, 108)]
    + [case(s, "wait") for s in (200, 201)]
    + [case(300, "peek", dt=1 / 30), case(301, "peek", dt=1 / 120)]
)


def trace(cases):
    node = shutil.which("node")
    if node is None:
        pytest.fail("node is not on PATH; the game rules are tested in Node")
    out = subprocess.run([node, str(TRACER)], input=json.dumps({"cases": cases}),
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        pytest.fail("trace_game.js failed:\n" + out.stderr)
    return json.loads(out.stdout)


@lru_cache(maxsize=None)
def first_trace():
    return tuple(trace(CASES))


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def test_same_seed_and_moves_replay_exactly():
    """Two separate Node processes play the same cases and must match on every tick."""
    again = trace(CASES)
    for run_a, run_b in zip(first_trace(), again):
        tick = first_difference(run_a["hashes"], run_b["hashes"])
        assert tick is None, f"seed {run_a['seed']}: game state differs from tick {tick}"
        assert run_a["events"] == run_b["events"], f"seed {run_a['seed']}: events differ"


def test_reset_gives_same_run_as_new_game():
    """game.reset(seed) on a used Game must match a fresh Game, so envs can be reused."""
    fresh = first_trace()[:4]
    reused = trace([dict(c, warmup={"seed": 9000 + i, "ticks": 1500})
                    for i, c in enumerate(CASES[:4])])
    for run_a, run_b in zip(fresh, reused):
        tick = first_difference(run_a["hashes"], run_b["hashes"])
        assert tick is None, f"seed {run_a['seed']}: reset game differs from fresh game at tick {tick}"
        assert run_a["events"] == run_b["events"]


def test_different_seeds_give_different_worlds():
    """Guards against the hash ignoring the world: every seed must start differently."""
    starts = [run["hashes"][0] for run in first_trace()]
    assert len(set(starts)) == len(starts)


def test_runs_cover_the_game():
    """The replay check only means something if the runs reach the varied parts of the game."""
    runs = first_trace()
    assert max(run["maxRow"] for run in runs) >= 60
    causes = {run["deathCause"] for run in runs}
    assert {"squash", "drown", "eagle"} <= causes, causes
    assert any(e.startswith("coin") for run in runs for e in run["events"])
    assert any(e.startswith("train") for run in runs for e in run["events"])


def test_rules_never_mention_clock_or_unseeded_random():
    """Static check on top of the runtime traps in trace_game.js."""
    source = GAME_JS.read_text()
    for name in ("Math.random", "Date.now", "performance.now", "requestAnimationFrame",
                 "setTimeout", "setInterval", "new Date"):
        assert name not in source, f"game.js uses {name}"
    assert not re.search(r"\b(document|window)\.", source), "game.js touches the DOM"


def test_seed_is_required():
    node = shutil.which("node")
    script = ("const { Game } = require(%s);"
              "for (const s of [undefined, -1, 1.5, 2 ** 32, '3']) {"
              "  try { new Game({ seed: s }); console.log('accepted', s); } catch (e) {}"
              "}") % json.dumps(str(GAME_JS))
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout == "", out.stdout
