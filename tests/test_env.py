"""CrossyEnv: the Gymnasium env driven through headless Chromium (lane-hopper/rl.html)."""
import json
import shutil
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from playwright.sync_api import sync_playwright

import env  # noqa: F401  registers LaneHopper-v0
from env.crossy_env import CrossyEnv
from env.seeds import EVAL_SEEDS, TRAIN_SEED_LIMIT

ROOT = Path(__file__).resolve().parent.parent
FORWARD, BACK, NOOP = 1, 2, 0
ROWS_FWD, MARGIN, COLS = 10, 5, 11   # observation layout, see rl_api.js


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture
def make_env(browser):
    envs = []

    def make(**kw):
        e = CrossyEnv(browser=browser, **kw)
        envs.append(e)
        return e
    yield make
    for e in envs:
        e.close()


def play(e, seed, actions):
    obs, info = e.reset(seed=seed)
    trace = [(obs, 0.0, False, False, info)]
    for a in actions:
        step = e.step(a)
        trace.append(step)
        if step[2] or step[3]:
            break
    return trace


def random_actions(seed, n=400):
    rng = np.random.default_rng(seed)
    # forward-leaning so episodes get somewhere
    return [int(a) for a in rng.choice(5, size=n, p=[0.2, 0.4, 0.1, 0.15, 0.15])]


# The checker can only test render modes on an env made without a shared browser; there are none yet.
@pytest.mark.filterwarnings("ignore:.*alternative render modes")
def test_passes_gymnasium_env_checker(make_env):
    check_env(make_env())


def test_gym_make(browser):
    e = gym.make("LaneHopper-v0", browser=browser)
    obs, _ = e.reset(seed=1)
    assert obs.shape == (13, 15, 21) and obs.dtype == np.float32
    e.close()


def test_same_seed_and_actions_replay_exactly(make_env):
    a, b = make_env(), make_env()
    for seed in (1, 2, 3):
        actions = random_actions(seed)
        ta, tb = play(a, seed, actions), play(b, seed, actions)
        assert len(ta) == len(tb)
        for i, (sa, sb) in enumerate(zip(ta, tb)):
            assert np.array_equal(sa[0], sb[0]), f"seed {seed}: obs differ at step {i}"
            assert sa[1:] == sb[1:], f"seed {seed}: reward/done/info differ at step {i}"


def test_env_plays_by_the_same_rules_as_the_game(make_env):
    """Replays the env's actions on game.js in Node, with no RL code involved, and compares."""
    e = make_env()
    for seed in (11, 12, 13, 14):
        actions = random_actions(seed)
        trace = play(e, seed, actions)
        used = actions[:len(trace) - 1]
        out = subprocess.run([shutil.which("node"), str(ROOT / "tests/js/replay_actions.js")],
                             input=json.dumps({"seed": seed, "actions": used, "ticksPerStep": 12, "dt": 1 / 60}),
                             capture_output=True, text=True, timeout=60, check=True)
        node = json.loads(out.stdout)
        env_side = [[s[4]["max_row"], s[4]["coins"], s[4]["death_cause"]] for s in trace[1:]]
        assert [n[:3] for n in node] == env_side, f"seed {seed}"


def test_observation_layout_at_start(make_env):
    e = make_env()
    obs, _ = e.reset(seed=5)
    ch = {name: obs[i] for i, name in enumerate(e.channels)}
    assert ch["player"][ROWS_FWD, MARGIN + 5] == 1.0           # starts in column 5, row 0
    assert ch["player"].sum() == 1.0
    assert (ch["blocked"][:, :MARGIN] == 1).all() and (ch["blocked"][:, MARGIN + COLS:] == 1).all()
    assert (ch["blocked"][-1] == 1).all()                      # 4 rows behind the start is solid wall
    assert (ch["grass"][ROWS_FWD] == 1).all()                  # the start row is grass
    # the eagle line starts 4.3 rows behind: the bottom row (4 behind) is 0.3 rows from being taken
    assert ch["eagle"][-1] == pytest.approx(0.7, abs=1 / 255) and ch["eagle"][:-1].max() == 0


def test_new_max_row_pays_once_no_farming(make_env):
    e = make_env(reward={"idle": 0})
    e.reset(seed=5)                                            # start rows 1-4 are clear in columns 3-7
    rewards = [e.step(a)[1] for a in (FORWARD, BACK, FORWARD, BACK, FORWARD, FORWARD)]
    assert rewards == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_idle_penalty_after_k_steps_without_progress(make_env):
    e = make_env(reward={"idle": -0.5, "idle_after": 3})
    e.reset(seed=5)
    terms = [e.step(NOOP)[4]["reward_terms"]["idle"] for _ in range(4)]
    assert terms == [0, 0, -0.5, -0.5]
    assert e.step(FORWARD)[4]["reward_terms"]["idle"] == 0     # progress clears it


def test_death_penalty_and_cause(make_env):
    e = make_env(reward={"death": -3, "idle": 0})
    e.reset(seed=5)
    e.step(FORWARD)                                            # the camera starts creeping after the first hop
    for _ in range(500):
        obs, reward, terminated, truncated, info = e.step(NOOP)
        if terminated:
            break
    assert terminated and not truncated
    assert info["death_cause"] == "eagle"
    assert reward == -3 and info["reward_terms"]["death"] == -3


def test_timeout_truncates_without_death_penalty(make_env):
    e = make_env(max_steps=5)
    e.reset(seed=5)
    for _ in range(5):
        _, _, terminated, truncated, info = e.step(NOOP)       # no hop, so the camera never moves
    assert truncated and not terminated
    assert info["death_cause"] == "timeout" and info["reward_terms"]["death"] == 0


def test_reward_terms_switch_off(make_env):
    e = make_env(reward={"progress": 0, "idle": 0})
    e.reset(seed=5)
    assert e.step(FORWARD)[1] == 0.0
    assert e.game_config["reward"]["coin"] == 0                # coins are off by default


def test_step_after_episode_end_raises(make_env):
    e = make_env(max_steps=1)
    e.reset(seed=5)
    e.step(NOOP)
    with pytest.raises(Exception, match="reset"):
        e.step(NOOP)


def test_training_resets_never_use_eval_seeds(make_env):
    e = make_env()
    e.reset(seed=123)
    seeds = [e.reset()[1]["seed"] for _ in range(300)]
    assert all(0 <= s < TRAIN_SEED_LIMIT for s in seeds)
    assert not set(seeds) & set(EVAL_SEEDS)
    assert len(set(seeds)) == len(seeds)
