"""The reward ablation: variants change only their reward term, and the table is honest about missing data."""
import json

import pytest
import yaml

from env.crossy_env import CrossyEnv
from train.ablate import CONFIG, find_run, t_critical, table, welch
from train.ppo import load_config

SPEC = yaml.safe_load(CONFIG.read_text())
BASE = yaml.safe_load((CONFIG.parent / SPEC["base"]).read_text())
OFF = {"full": None, "no_idle": "idle", "no_death": "death", "no_progress": "progress"}


def test_each_variant_only_switches_off_its_own_reward_term():
    assert list(SPEC["variants"]) == list(OFF)
    for variant, term in OFF.items():
        cfg = load_config(CONFIG, variant, seed=2)
        assert cfg.pop("name") == f"ablate-reward-{variant.replace('_', '-')}-s2" and cfg.pop("seed") == 2
        assert cfg.pop("ablation")["variant"] == variant and cfg.pop("score_targets") == SPEC["score_targets"]
        want = {k: v for k, v in BASE.items() if k not in ("name", "seed")}
        if term:
            want = {**want, "env": {**want["env"], "reward": {**want["env"]["reward"], term: 0.0}}}
        assert cfg == want


def test_bad_variants_are_rejected():
    with pytest.raises(ValueError, match="needs a variant"):
        load_config(CONFIG)
    with pytest.raises(ValueError, match="has no variants"):
        load_config(CONFIG.parent / SPEC["base"], "no_idle")


@pytest.mark.parametrize("variant", OFF)
def test_the_removed_term_pays_nothing_and_the_others_still_do(variant):
    env = CrossyEnv(reward=load_config(CONFIG, variant)["env"]["reward"])
    seen = {"progress": 0.0, "death": 0.0, "idle": 0.0}
    try:
        for seed in range(3):   # hop forward until something stops it, then wait for the end
            env.reset(seed=seed)
            done, steps = False, 0
            while not done:
                _, _, terminated, truncated, info = env.step(1 if steps < 4 else 0)
                steps += 1
                done = terminated or truncated
                for k in seen:
                    seen[k] += info["reward_terms"][k]
    finally:
        env.close()
    assert {k for k, v in seen.items() if v == 0} == ({OFF[variant]} - {None})


def test_t_critical_matches_published_values():
    for df, t in ((1, 12.706), (2, 4.303), (4, 2.776), (30, 2.042)):
        assert t_critical(df) == pytest.approx(t, abs=2e-3)


def test_welch_interval():
    d = welch([10, 12, 14], [1, 3, 5])      # equal variances: df 4, standard error sqrt(8/3)
    assert d["mean"] == 9 and d["ci95"] == pytest.approx([9 - 4.534, 9 + 4.534], abs=2e-3)
    assert not d["ci95_includes_zero"] and welch([1, 9, 5], [2, 8, 6])["ci95_includes_zero"]
    assert welch([10], [1])["ci95"] is None


def run(variant, seed, mean, reached):
    return {"run_id": f"{variant}-{seed}", "config": load_config(CONFIG, variant, seed),
            "eval": {"summary": {"mean": mean, "cap_rate": 0.0, "death_causes": {"squash": 100}}},
            "validation": {"targets_reached": {k: {"env_steps": v} for k, v in reached.items()}}}


def test_table_does_not_average_steps_when_a_run_missed_the_target():
    t = table({"full": [run("full", 1, 30, {"score_15": 500}), run("full", 2, 34, {"score_15": 700})],
               "no_idle": [run("no_idle", 1, 10, {"score_15": 900}), run("no_idle", 2, 12, {})]}, {"score_15": 15})
    assert t["full"]["steps_to_target"]["score_15"]["mean"] == 600 and t["full"]["minus_full"] is None
    missed = t["no_idle"]["steps_to_target"]["score_15"]
    assert missed["mean"] is None and missed["reached"] == 1 and missed["per_run"] == [900, None]
    assert t["no_idle"]["minus_full"]["mean"] == -21


def test_only_a_run_with_the_same_config_counts_and_the_earliest_wins(tmp_path):
    cfg = load_config(CONFIG, "no_idle", 1)
    other = {**cfg, "total_timesteps": 5}
    for name, c, created, smoke in (("b", cfg, "2026-01-02", False), ("a", cfg, "2026-01-01", False),
                                    ("c", other, "2025-01-01", False), ("d", cfg, "2025-01-01", True)):
        out = tmp_path / f"ppo-{cfg['name']}-{name}"
        out.mkdir()
        (out / "summary.json").write_text(json.dumps({"run_id": name, "config": c, "created": created, "smoke": smoke}))
    assert find_run(cfg, False, tmp_path)["run_id"] == "a"
    assert find_run(load_config(CONFIG, "no_idle", 2), False, tmp_path) is None
