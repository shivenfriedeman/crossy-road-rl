"""eval/compare.py: pairing by seed, the bootstrap interval, and the intervals quoted in the README."""
import numpy as np
import pytest

from eval.compare import compare, load_episodes, paired_bootstrap, paired_scores, verdict

BASELINES = "baselines-20261217-195709-868793d"
LONG = "ppo-grid-cnn-long-20261217-211127-d35ae68"
RUN_30M = "ppo-grid-cnn-30m-20261221-134920-2478545"
CNN = "ppo-grid-cnn-20261217-202442-7795310"
HALF = "ppo-grid-cnn-half-20261219-133736-fa4af98"


def games(scores, first_seed=0):
    return [{"seed": first_seed + i, "score": s, "death_cause": "squash"} for i, s in enumerate(scores)]


def test_scores_are_paired_by_seed_not_by_order():
    a = games([1, 2, 3])
    seeds, sa, sb = paired_scores(a, list(reversed(games([10, 20, 30]))))
    assert seeds == [0, 1, 2] and sa.tolist() == [1, 2, 3] and sb.tolist() == [10, 20, 30]


def test_different_or_repeated_seeds_are_rejected():
    with pytest.raises(ValueError, match="different seeds"):
        paired_scores(games([1, 2, 3]), games([1, 2, 3], first_seed=1))
    with pytest.raises(ValueError, match="more than once"):
        paired_scores(games([1, 2]) + games([3]), games([1, 2]))


def test_comparing_a_player_with_itself_finds_nothing():
    r = compare(games([3, 8, 5, 9]), games([3, 8, 5, 9]))
    assert r["difference"]["mean"] == 0 and r["difference"]["ci95"] == [0, 0]
    assert r["games"]["ties"] == 4 and "can't tell" in verdict(r)


def test_a_clear_difference_has_the_right_sign_either_way_round():
    low, high = games([1, 2, 3, 4, 5, 6]), games([21, 23, 22, 25, 24, 28])
    up, down = compare(high, low), compare(low, high)
    assert up["difference"]["ci95"][0] > 0 and "A scored higher" in verdict(up)
    assert down["difference"]["ci95"][1] < 0 and "B scored higher" in verdict(down)
    assert up["games"]["a_higher"] == down["games"]["b_higher"] == 6


def test_interval_matches_theory_on_well_behaved_data():
    diff = np.random.default_rng(1).normal(2, 10, 400)
    low, high = paired_bootstrap(diff)
    margin = 1.96 * diff.std(ddof=1) / 20                    # normal approximation: mean ± 1.96 s / sqrt(n)
    assert low == pytest.approx(diff.mean() - margin, abs=0.1)
    assert high == pytest.approx(diff.mean() + margin, abs=0.1)


@pytest.mark.parametrize("a, b, mean, ci", [
    (LONG, f"{BASELINES}:human", 2.4, (-11.8, 16.3)),
    (HALF, CNN, 3.4, (-1.6, 8.4)),
    (RUN_30M, f"{BASELINES}:human", 72.7, (57.7, 87.1)),
    (RUN_30M, LONG, 70.3, (56.1, 84.3)),
])
def test_reproduces_the_published_intervals(a, b, mean, ci):
    d = compare(load_episodes(a), load_episodes(b))["difference"]
    assert round(d["mean"], 1) == mean
    assert (round(d["ci95"][0], 1), round(d["ci95"][1], 1)) == ci


def test_helpful_errors_for_bad_run_names():
    with pytest.raises(ValueError, match=":human"):
        load_episodes(BASELINES)
    with pytest.raises(ValueError, match="single player"):
        load_episodes(f"{LONG}:human")
    with pytest.raises(ValueError, match="no logged run"):
        load_episodes("ppo-does-not-exist")
    with pytest.raises(ValueError, match="no evaluation games"):
        load_episodes("benchmark-20261219-132354-6d753a4")
