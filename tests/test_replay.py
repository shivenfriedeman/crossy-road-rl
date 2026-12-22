"""The replay tool: env games converted to moves must replay exactly on the bare rules and in index.html."""
import subprocess
import sys

import numpy as np
import pytest

from eval.evaluation import ROOT, load_human_runs, replay_human_runs, run_episodes_batched
from eval.replay import check_rules, game_record, render, to_moves

TPS = 12


def test_actions_become_moves_before_the_first_tick_of_their_step():
    assert to_moves([1, 0, 3, 0, 0, 4, 2], TPS) == [[0, "up"], [24, "left"], [60, "right"], [72, "down"]]


def env_games(policy, seeds, max_steps=2000):
    eps = run_episodes_batched(policy, seeds, env_kwargs={"ticks_per_step": TPS, "max_steps": max_steps},
                               record_actions=True)
    games = []
    for ep in eps:
        g = game_record(ep, TPS) | {"label": f"test · seed {ep['seed']}"}
        games.append((ep, g))
    return games


def mostly_forward(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.choice(5, size=len(obs), p=[0.2, 0.5, 0.05, 0.125, 0.125])


def test_env_games_replay_on_the_rules_and_in_the_page(tmp_path):
    games = env_games(mostly_forward(), [11, 12, 13])
    assert all(ep["actions"] and len(ep["actions"]) == ep["steps"] for ep, _ in games)
    rules = replay_human_runs([g for _, g in games])
    for (ep, g), r in zip(games, rules):
        assert check_rules(ep, g, r, TPS) == []
    seen = render([g for _, g in games], "check", 30.0, tmp_path)
    for r, page in zip(rules, seen):
        assert page == {"score": r["score"], "coins": r["coins"], "ticks": r["ticks"], "death_cause": r["death_cause"]}


def test_a_game_cut_off_at_the_step_cap_stops_there(tmp_path):
    side_to_side = lambda obs: np.array([3, 4] * len(obs))[: len(obs)]   # noqa: E731
    [(ep, g)] = env_games(side_to_side, [21], max_steps=15)
    assert ep["hit_cap"] and ep["death_cause"] == "timeout" and g["stop"] == g["ticks"] == 15 * TPS
    [r] = replay_human_runs([g])
    assert check_rules(ep, g, r, TPS) == [] and r["death_cause"] is None
    [page] = render([g], "check", 30.0, tmp_path)
    assert page == {"score": ep["score"], "coins": ep["coins"], "ticks": 15 * TPS, "death_cause": "timeout"}


def test_a_changed_game_fails_the_check():
    [(ep, g)] = env_games(mostly_forward(1), [31])
    assert ep["score"] > 0
    g["moves"] = [m for m in g["moves"] if m[1] != "up"]
    [r] = replay_human_runs([g])
    assert check_rules(ep, g, r, TPS)


def test_my_recorded_games_replay_in_the_page_too(tmp_path):
    runs = load_human_runs()
    if not runs:
        pytest.skip("no recorded games")
    run = min(runs, key=lambda r: r["ticks"])
    g = {"seed": run["seed"], "moves": run["moves"], "ticks": run["ticks"], "truncated": False, "label": "me"}
    [page] = render([g], "check", 30.0, tmp_path)
    assert (page["score"], page["death_cause"], page["ticks"]) == (run["score"], run["death_cause"], run["ticks"])


def test_eval_seeds_need_the_flag():
    out = subprocess.run([sys.executable, str(ROOT / "eval" / "replay.py"), "--run", "x", "--seed", str(2**31)],
                         capture_output=True, text=True)
    assert out.returncode != 0 and "--eval-seeds" in out.stderr


def test_fast_forwarding_changes_nothing_but_speed(tmp_path):
    [(ep, g)] = env_games(mostly_forward(2), [41])
    [r] = replay_human_runs([g])
    g["slow_from"] = max(0, r["ticks"] - 60)
    [page] = render([g], "check", 1.0, tmp_path)
    assert page == {"score": r["score"], "coins": r["coins"], "ticks": r["ticks"], "death_cause": r["death_cause"]}


def test_closing_the_watch_window_stops_quietly(tmp_path, monkeypatch):
    import eval.replay as replay
    from env.browser import shared_playwright

    class Chromium:   # a headless stand-in for the visible window, which "you" close before the game starts
        def launch(self, headless, args):
            browser = shared_playwright().chromium.launch(headless=True, args=args)
            new_context = browser.new_context

            def closing_context(**kw):
                ctx = new_context(**kw)
                ctx.add_init_script("setTimeout(() => console.log('close-me'), 300)")
                ctx.on("page", lambda pg: pg.on("console", lambda m: m.text == "close-me" and pg.close()))
                return ctx
            browser.new_context = closing_context
            return browser

    monkeypatch.setattr(replay, "shared_playwright", lambda: type("PW", (), {"chromium": Chromium()})())
    games = [g for _, g in env_games(mostly_forward(3), [51, 52])]
    assert render(games, "watch", 1.0, tmp_path) == []
