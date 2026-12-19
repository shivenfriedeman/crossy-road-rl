"""BrowserVecEnv (many games per page), batched evaluation, seed sets, and the training networks."""
import numpy as np
import pytest
import torch
import yaml
from gymnasium import spaces

from env.crossy_env import CrossyEnv
from env.seeds import EVAL_SEEDS, TRAIN_SEED_LIMIT, VALIDATION_SEEDS
from env.vec import BrowserVecEnv
from eval.evaluation import ROOT, run_episodes, run_episodes_batched
from train.policies import GridCNN, policy_kwargs

FORWARD = 1


def test_seed_sets_are_disjoint():
    assert max(VALIDATION_SEEDS) < min(EVAL_SEEDS)
    assert min(VALIDATION_SEEDS) >= TRAIN_SEED_LIMIT
    assert len(set(VALIDATION_SEEDS)) == len(set(EVAL_SEEDS)) == 100


@pytest.fixture(scope="module")
def vec():
    v = BrowserVecEnv(4, max_steps=30, seed=0)
    yield v
    v.close()


def test_vec_env_auto_resets_with_training_seeds(vec):
    obs = vec.reset()
    assert obs.shape == (4, 13, 15, 21) and obs.dtype == np.float32
    seeds = [i["seed"] for i in vec.reset_infos]
    ends = 0
    for _ in range(200):
        vec.step_async(np.full(4, FORWARD))
        obs, rewards, dones, infos = vec.step_wait()
        assert rewards.shape == (4,)
        for i in np.flatnonzero(dones):
            ends += 1
            term = infos[i]["terminal_observation"]
            assert term.shape == (13, 15, 21)
            assert not np.array_equal(term, obs[i])                # obs is already the next episode's
            new = infos[i]["reset_info"]
            assert new["steps"] == 0 and new["score"] == 0
            seeds.append(new["seed"])
            assert infos[i]["TimeLimit.truncated"] == (infos[i]["death_cause"] == "timeout")
    assert ends >= 4
    assert all(0 <= s < TRAIN_SEED_LIMIT for s in seeds)


def test_vec_env_is_reproducible():
    def roll(seed):
        v = BrowserVecEnv(3, seed=seed)
        out = [v.reset()]
        rng = np.random.default_rng(0)
        for _ in range(60):
            v.step_async(rng.integers(5, size=3))
            out.append(v.step_wait()[0])
        v.close()
        return np.stack(out)
    assert np.array_equal(roll(7), roll(7))
    assert not np.array_equal(roll(7), roll(8))


def test_batched_evaluation_matches_one_at_a_time():
    seeds = EVAL_SEEDS[:15]
    batched = run_episodes_batched(lambda obs: np.full(len(obs), FORWARD), seeds)
    env = CrossyEnv()
    single = run_episodes(env, lambda obs, info: FORWARD, seeds)
    env.close()
    assert batched == single


@pytest.mark.parametrize("config", ["grid_cnn", "grid_mlp"])
def test_networks_build_and_run(config):
    cfg = yaml.safe_load((ROOT / "train" / "configs" / f"{config}.yaml").read_text())
    kw = policy_kwargs(cfg["network"])
    space = spaces.Box(0.0, 1.0, (13, 15, 21), np.float32)
    if cfg["network"]["type"] == "cnn":
        net = GridCNN(space, **kw["features_extractor_kwargs"])
        assert net(torch.zeros(5, 13, 15, 21)).shape == (5, cfg["network"]["features"])


def test_configs_differ_only_in_network_and_device():
    a, b = (yaml.safe_load((ROOT / "train" / "configs" / f"{n}.yaml").read_text()) for n in ("grid_cnn", "grid_mlp"))
    for key in ("name", "network", "device"):
        a.pop(key), b.pop(key)
    assert a == b


def test_long_cnn_config_changes_only_what_it_says():
    base, long = (yaml.safe_load((ROOT / "train" / "configs" / f"{n}.yaml").read_text())
                  for n in ("grid_cnn", "grid_cnn_long"))
    assert long.pop("schedules") == {"learning_rate": "linear"}
    changed = {("name",): "grid-cnn-long", ("total_timesteps",): 10_000_000, ("env", "num_envs"): 64,
               ("ppo", "batch_size"): 2048, ("validation", "every_steps"): 500_000}
    for path, value in changed.items():
        *parents, key = path
        a, b = base, long
        for p in parents:
            a, b = a[p], b[p]
        assert b.pop(key) == value
        a.pop(key)
    assert base == long


def test_half_precision_config_changes_only_the_precision():
    base, half = (yaml.safe_load((ROOT / "train" / "configs" / f"{n}.yaml").read_text())
                  for n in ("grid_cnn", "grid_cnn_half"))
    assert half.pop("name") == "grid-cnn-half" and half["network"].pop("half_precision") is True
    base.pop("name")
    assert base == half


def test_30m_config_changes_only_the_length_and_precision():
    long, big = (yaml.safe_load((ROOT / "train" / "configs" / f"{n}.yaml").read_text())
                 for n in ("grid_cnn_long", "grid_cnn_30m"))
    assert big.pop("name") == "grid-cnn-30m" and big.pop("total_timesteps") == 30_000_000
    assert big["network"].pop("half_precision") is True
    long.pop("name"), long.pop("total_timesteps")
    assert long == big


def test_half_precision_keeps_float32_weights_outputs_and_gradients():
    space = spaces.Box(0.0, 1.0, (13, 15, 21), np.float32)
    torch.manual_seed(0)
    full = GridCNN(space)
    half = GridCNN(space, half_precision=True)
    half.load_state_dict(full.state_dict())
    obs = torch.rand(8, 13, 15, 21)
    a, b = full(obs), half(obs)
    assert b.dtype == torch.float32 and not torch.equal(a, b)          # it really ran in float16
    assert torch.allclose(a, b, atol=5e-3)
    b.mean().backward()
    assert all(p.dtype == p.grad.dtype == torch.float32 for p in half.parameters())


def test_linear_learning_rate_schedule():
    from train.ppo import ppo_kwargs
    lr = ppo_kwargs({"ppo": {"learning_rate": 3e-4}, "schedules": {"learning_rate": "linear"}})["learning_rate"]
    assert lr(1.0) == 3e-4 and lr(0.5) == 1.5e-4 and lr(0.0) == 0
    assert ppo_kwargs({"ppo": {"learning_rate": 3e-4}})["learning_rate"] == 3e-4
