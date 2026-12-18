"""Recording mode in the human-play page (index.html), end to end: play real games in headless
Chromium, then check the recordings replay on the game rules with the same score and death."""
import json
import time

import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from env.seeds import EVAL_SEEDS
from eval.evaluation import ROOT, verify_human_runs

GAME_PAGE = (ROOT / "lane-hopper" / "index.html").as_uri()
KEYS = ["ArrowUp"] * 6 + ["ArrowLeft", "ArrowRight", "ArrowDown"]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


def test_recorded_games_replay_exactly(browser):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    todo = [{"index": 5, "seed": EVAL_SEEDS[5]}, {"index": 6, "seed": EVAL_SEEDS[6]}]
    page.add_init_script(f"window.__recordSeeds = {json.dumps(todo)};")
    page.goto(GAME_PAGE)
    page.wait_for_timeout(1500)
    assert "eval seed #6" in page.inner_text("#recStatus")

    rng = np.random.default_rng(0)
    records, deadline = [], time.time() + 90
    while len(records) < 2 and time.time() < deadline:
        page.keyboard.press(KEYS[rng.integers(len(KEYS))])
        page.wait_for_timeout(int(rng.integers(60, 260)))
        records += page.evaluate("window.__records.splice(0)")
    page.close()

    assert not errors, errors
    assert [r["eval_index"] for r in records] == [5, 6]
    assert [r["seed"] for r in records] == [EVAL_SEEDS[5], EVAL_SEEDS[6]]
    # From the menu, the arrow that starts the game is also the first hop, at tick 0. After a death
    # a key only starts the next game, so its first hop comes later, like an agent's no-ops.
    assert records[0]["moves"][0][0] == 0
    assert verify_human_runs(records, EVAL_SEEDS) == []


def test_tampered_recording_fails_verification(browser):
    good = {"eval_index": 0, "seed": EVAL_SEEDS[0], "moves": [[0, "up"]], "ticks": 0,
            "score": 0, "death_cause": None}
    # A game that never ended is not a valid recording; neither is a made-up score.
    assert verify_human_runs([good], EVAL_SEEDS)
    fake = dict(good, score=50)
    assert any("replay gives" in p for p in verify_human_runs([fake], EVAL_SEEDS))
    wrong_seed = dict(good, seed=123)
    assert any("not EVAL_SEEDS" in p for p in verify_human_runs([wrong_seed], EVAL_SEEDS))


def test_normal_play_does_not_record(browser):
    page = browser.new_page()
    page.goto(GAME_PAGE)
    page.wait_for_timeout(1000)
    page.keyboard.press("ArrowUp")
    page.wait_for_timeout(500)
    assert page.evaluate("typeof window.__records") == "undefined"
    assert page.locator("#recStatus").count() == 0
    assert page.inner_text("#score") == "1"
    page.close()
