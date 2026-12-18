"""Gymnasium environment for Lane Hopper, driven through headless Chromium.

The game runs in lane-hopper/rl.html (the rules plus window.rlEnv, no graphics). Each step is one
page.evaluate call; observations come back as base64 bytes and are scaled to float32 in [0, 1].

    env = CrossyEnv()
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(1)   # 1 = forward
    env.close()

info: score (= max_row), max_row, coins, steps, seed, death_cause
      ('squash' | 'train' | 'drown' | 'drift' | 'eagle' | 'timeout' | None), and after a step reward_terms.

Seeds: reset(seed=s) plays the world with game seed s and reseeds the env's RNG, which then picks the
seed of every later reset() from the training range (see env/seeds.py). Pass evaluation seeds explicitly.
"""
from __future__ import annotations

import base64
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from playwright.sync_api import Browser, sync_playwright

from env.seeds import TRAIN_SEED_LIMIT

RL_PAGE = Path(__file__).resolve().parent.parent / "lane-hopper" / "rl.html"

# Python names for the reward terms in lane-hopper/rl_api.js
REWARD_KEYS = {"progress": "progress", "death": "death", "idle": "idle", "idle_after": "idleAfter", "coin": "coin"}
ACTION_NAMES = ("noop", "forward", "back", "left", "right")


class CrossyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ticks_per_step: int = 12, max_steps: int = 2000, reward: dict | None = None,
                 *, browser: Browser | None = None):
        """reward: any of progress, death, idle, idle_after, coin (see rl_api.js); 0 turns a term off.
        browser: share one Playwright browser between envs; otherwise each env launches its own."""
        unknown = set(reward or {}) - set(REWARD_KEYS)
        if unknown:
            raise ValueError(f"unknown reward terms: {sorted(unknown)}")
        self._playwright = None
        if browser is None:
            self._playwright = sync_playwright().start()
            browser = self._playwright.chromium.launch(headless=True)
        self._browser = browser
        self._page = browser.new_page()
        self._page.goto(RL_PAGE.as_uri())
        opts = {"ticksPerStep": ticks_per_step, "maxSteps": max_steps,
                "reward": {REWARD_KEYS[k]: v for k, v in (reward or {}).items()}}
        self.game_config = self._page.evaluate("opts => rlEnv.config(opts)", opts)
        spec = self._page.evaluate("rlEnv.spec()")
        self.channels = tuple(spec["channels"])
        self._shape = tuple(spec["shape"])
        self.observation_space = spaces.Box(0.0, 1.0, self._shape, np.float32)
        self.action_space = spaces.Discrete(spec["numActions"])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            game_seed = int(seed)
        else:
            game_seed = int(self.np_random.integers(0, TRAIN_SEED_LIMIT))
        if not 0 <= game_seed < 2**32:
            raise ValueError(f"seed must be in [0, 2**32), got {game_seed}")
        out = self._page.evaluate("s => rlEnv.resetBatch([s])", game_seed)
        return self._decode(out["obs"]), out["info"][0]

    def step(self, action):
        out = self._page.evaluate("a => rlEnv.stepBatch([a])", int(action))
        return (self._decode(out["obs"]), float(out["reward"][0]), bool(out["terminated"][0]),
                bool(out["truncated"][0]), out["info"][0])

    def _decode(self, b64: str) -> np.ndarray:
        raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(self._shape)
        return raw.astype(np.float32) / np.float32(255)

    def close(self):
        if self._page is not None:
            self._page.close()
            self._page = None
        if self._playwright is not None:
            self._browser.close()
            self._playwright.stop()
            self._playwright = None
