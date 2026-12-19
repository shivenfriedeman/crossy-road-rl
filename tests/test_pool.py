"""RlPagePool: games split over worker processes must behave exactly like games in one page."""
import os
import signal

import numpy as np
import pytest

from env.pool import RlPagePool
from env.vec import BrowserVecEnv


def rollout(workers, num_envs=7, steps=150):
    """Everything a training run would see from the env, over enough steps for many auto-resets."""
    v = BrowserVecEnv(num_envs, max_steps=40, seed=3, workers=workers)
    obs, rewards, dones, infos = [v.reset()], [], [], [v.reset_infos]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        o, r, d, i = v.step(rng.integers(5, size=num_envs))
        obs.append(o), rewards.append(r), dones.append(d), infos.append(i)
    v.close()
    return np.stack(obs), np.stack(rewards), np.stack(dones), infos


def without_obs(infos):
    return [[{k: v for k, v in i.items() if k != "terminal_observation"} for i in step] for step in infos]


@pytest.fixture(scope="module")
def one_page():
    return rollout(0)


@pytest.mark.parametrize("workers", [1, 3, 7])       # 3 doesn't divide 7, so the split is uneven
def test_number_of_workers_never_changes_results(one_page, workers):
    obs, rewards, dones, infos = rollout(workers)
    assert obs.dtype == np.float32 and dones.dtype == bool
    assert np.array_equal(obs, one_page[0])
    assert np.array_equal(rewards, one_page[1])
    assert np.array_equal(dones, one_page[2]) and dones.sum() > 7
    assert without_obs(infos) == without_obs(one_page[3])
    for t, i in zip(*np.nonzero(dones)):
        assert np.array_equal(infos[t + 1][i]["terminal_observation"], one_page[3][t + 1][i]["terminal_observation"])


def test_returned_observations_are_not_overwritten_by_later_steps():
    v = BrowserVecEnv(4, seed=0, workers=2)
    first = v.reset()
    kept = first.copy()
    for _ in range(5):
        v.step(np.ones(4, dtype=int))
    v.close()
    assert np.array_equal(first, kept)


def test_game_errors_reach_the_caller():
    pool = RlPagePool(4, 2)
    with pytest.raises(RuntimeError, match="finished episode"):
        pool.step([0] * 4)                            # never reset
    with pytest.raises(RuntimeError, match="closed"):
        pool.reset([1, 2, 3, 4])
    pool.close()                                      # closing twice is fine


def test_a_dead_worker_raises_instead_of_hanging():
    pool = RlPagePool(4, 2)
    pool.reset([1, 2, 3, 4])
    os.kill(pool._procs[1].pid, signal.SIGKILL)
    pool._procs[1].join()
    with pytest.raises(RuntimeError, match="worker 1 died"):
        pool.step([0] * 4)
    assert pool._procs == []


def test_bad_worker_counts_are_rejected():
    for workers in (0, 5):
        with pytest.raises(ValueError):
            RlPagePool(4, workers)
