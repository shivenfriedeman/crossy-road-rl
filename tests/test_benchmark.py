"""The benchmark's arithmetic and plumbing (not its numbers, which depend on the machine)."""
import time

from eval.benchmark import bench_single, bench_vec, step_seconds, timed


def test_timed_counts_env_steps_not_calls():
    r = timed(lambda: time.sleep(0.01), games=8, seconds=0.2, repeats=3, warmup=0)
    assert len(r["all_repeats"]) == 3
    assert 200 < r["steps_per_sec"] <= 800                # at most 100 calls/s x 8 games
    assert r["steps_per_sec"] == sorted(r["all_repeats"])[1]


def test_one_step_is_a_fifth_of_a_second_of_play():
    assert step_seconds() == 0.2


def test_env_benchmarks_run():
    assert bench_single(0.2, 1)["steps_per_sec"] > 0
    assert bench_vec(4, 2, 0.2, 1)["steps_per_sec"] > 0
