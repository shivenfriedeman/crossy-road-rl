"""Gymnasium environment for Lane Hopper, driven through headless Chromium.

The game runs in lane-hopper/rl.html (the rules plus window.rlEnv, no graphics). Each step is one
page.evaluate call; observations come back as bytes and are scaled to float32 in [0, 1].

    env = CrossyEnv()
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(1)   # 1 = forward
    env.close()

info: score (= max_row), max_row, coins, steps, seed, death_cause
      ('squash' | 'train' | 'drown' | 'drift' | 'eagle' | 'timeout' | None), and after a step reward_terms.

Seeds: reset(seed=s) plays the world with game seed s and reseeds the env's RNG, which then picks the
seed of every later reset() from the training range (see env/seeds.py). Pass evaluation seeds explicitly.
For training many games at once, use env.vec.BrowserVecEnv.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from playwright.sync_api import Browser

from env.browser import RlPage
from env.seeds import TRAIN_SEED_LIMIT

ACTION_NAMES = ("noop", "forward", "back", "left", "right")


class CrossyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ticks_per_step: int = 12, max_steps: int = 2000, reward: dict | None = None,
                 *, browser: Browser | None = None):
        """reward: any of progress, death, idle, idle_after, coin (see rl_api.js); 0 turns a term off.
        browser: the Playwright browser to use; by default the process's shared one."""
        self._page = RlPage(1, ticks_per_step, max_steps, reward, browser=browser)
        self.game_config = self._page.config
        self.channels = self._page.channels
        self.observation_space = spaces.Box(0.0, 1.0, self._page.obs_shape, np.float32)
        self.action_space = spaces.Discrete(self._page.num_actions)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            game_seed = int(seed)
        else:
            game_seed = int(self.np_random.integers(0, TRAIN_SEED_LIMIT))
        if not 0 <= game_seed < 2**32:
            raise ValueError(f"seed must be in [0, 2**32), got {game_seed}")
        obs, info = self._page.reset([game_seed])
        return obs[0], info[0]

    def step(self, action):
        out = self._page.step([int(action)])
        return (out["obs"][0], float(out["reward"][0]), bool(out["terminated"][0]),
                bool(out["truncated"][0]), out["info"][0])

    def close(self):
        self._page.close()
