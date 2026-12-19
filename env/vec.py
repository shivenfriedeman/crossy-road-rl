"""BrowserVecEnv: N Lane Hopper games as a Stable-Baselines3 VecEnv.

With workers=0 all N games share one headless page in this process and each step is one page.evaluate
call. With workers=K they are split over K processes (env/pool.py). The seeds are drawn here either
way, so the number of workers changes the speed and nothing else. Finished games are reset inside that call with
a fresh training seed, and the last observation of the finished episode goes in
info["terminal_observation"], as SB3 expects.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from env.browser import RlPage
from env.pool import RlPagePool
from env.seeds import TRAIN_SEED_LIMIT


class BrowserVecEnv(VecEnv):
    def __init__(self, num_envs: int, ticks_per_step: int = 12, max_steps: int = 2000,
                 reward: dict | None = None, seed: int | None = None, workers: int = 0):
        if workers:
            self.page = RlPagePool(num_envs, workers, ticks_per_step, max_steps, reward)
        else:
            self.page = RlPage(num_envs, ticks_per_step, max_steps, reward)
        self.game_config = self.page.config
        self._rng = np.random.default_rng(seed)
        self._actions = None
        super().__init__(num_envs, spaces.Box(0.0, 1.0, self.page.obs_shape, np.float32),
                         spaces.Discrete(self.page.num_actions))

    def _draw_seeds(self) -> list[int]:
        return [int(s) for s in self._rng.integers(0, TRAIN_SEED_LIMIT, self.num_envs)]

    def seed(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def reset(self):
        obs, infos = self.page.reset(self._draw_seeds())
        self.reset_infos = infos
        return obs

    def step_async(self, actions):
        self._actions = [int(a) for a in actions]

    def step_wait(self):
        out = self.page.step(self._actions, reset_seeds=self._draw_seeds())
        dones = out["terminated"] | out["truncated"]
        infos = out["info"]
        for i in np.flatnonzero(dones):
            infos[i]["terminal_observation"] = out["terminal_obs"][int(i)]
            infos[i]["TimeLimit.truncated"] = bool(out["truncated"][i] and not out["terminated"][i])
        return out["obs"], out["reward"], dones, infos

    def close(self):
        self.page.close()

    # SB3 asks for these; there are no wrapped sub-envs to forward to.
    def get_attr(self, attr_name, indices=None):
        n = len(self._get_indices(indices))
        if attr_name == "render_mode":
            return [None] * n
        raise AttributeError(attr_name)

    def set_attr(self, attr_name, value, indices=None):
        raise AttributeError(attr_name)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise AttributeError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
