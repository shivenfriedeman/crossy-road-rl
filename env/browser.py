"""One headless Chromium page running N Lane Hopper games (lane-hopper/rl.html + window.rlEnv).

Everything that talks to the browser goes through RlPage: CrossyEnv (N = 1), BrowserVecEnv
(training, N games stepped in one call) and batched evaluation. Pages share one headless browser
per process (Playwright's sync API allows only one instance per process); each page is its own tab.
"""
from __future__ import annotations

import atexit
import base64
import json
from pathlib import Path

import numpy as np
from playwright.sync_api import Browser, sync_playwright

RL_PAGE = Path(__file__).resolve().parent.parent / "lane-hopper" / "rl.html"

# Python names for the reward terms in lane-hopper/rl_api.js
REWARD_KEYS = {"progress": "progress", "death": "death", "idle": "idle", "idle_after": "idleAfter", "coin": "coin"}

# One call for a whole batch step. Arguments and results cross as strings because Playwright walks nested
# objects value by value, which cost more than stepping the games. JSON keeps numbers exact.
STEP_JS = """msg => {
  const [actions, resetSeeds] = JSON.parse(msg);
  const { obs, ...rest } = rlEnv.stepBatch(actions, resetSeeds);
  return obs + '\\n' + JSON.stringify(rest);
}"""

_playwright = None
_browser: Browser | None = None


def shared_playwright():
    """The process's one Playwright instance (the sync API allows only one), started on first use and
    stopped at exit. Use it to launch any other browser, such as a visible one."""
    global _playwright
    if _playwright is None:
        _playwright = sync_playwright().start()
        atexit.register(_close_shared)
    return _playwright


def shared_browser() -> Browser:
    """The process's headless Chromium, started on first use and closed at exit."""
    global _browser
    if _browser is None or not _browser.is_connected():
        _browser = shared_playwright().chromium.launch(headless=True)
    return _browser


def _close_shared():
    global _playwright, _browser
    try:
        if _browser is not None and _browser.is_connected():
            _browser.close()
        if _playwright is not None:
            _playwright.stop()
    finally:
        _playwright = _browser = None


class RlPage:
    def __init__(self, num_envs: int = 1, ticks_per_step: int = 12, max_steps: int = 2000,
                 reward: dict | None = None, *, browser: Browser | None = None):
        """reward: any of progress, death, idle, idle_after, coin (see rl_api.js); 0 turns a term off.
        browser: the Playwright browser to open the page in; by default the process's shared one."""
        unknown = set(reward or {}) - set(REWARD_KEYS)
        if unknown:
            raise ValueError(f"unknown reward terms: {sorted(unknown)}")
        self.browser = browser or shared_browser()
        self._page = self.browser.new_page()
        self._page.goto(RL_PAGE.as_uri())
        opts = {"numEnvs": num_envs, "ticksPerStep": ticks_per_step, "maxSteps": max_steps,
                "reward": {REWARD_KEYS[k]: v for k, v in (reward or {}).items()}}
        self.config = self._page.evaluate("opts => rlEnv.config(opts)", opts)
        spec = self._page.evaluate("rlEnv.spec()")
        self.num_envs = num_envs
        self.channels = tuple(spec["channels"])
        self.obs_shape = tuple(spec["shape"])
        self.num_actions = spec["numActions"]

    def decode(self, b64: str, n: int | None = None, out: np.ndarray | None = None) -> np.ndarray:
        """base64 uint8 observations -> float32 array in [0, 1], shape (n, *obs_shape); into `out` if given."""
        raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return np.divide(raw.reshape((n or self.num_envs, *self.obs_shape)), np.float32(255), out=out, dtype=np.float32)

    def reset(self, seeds: list[int | None], obs_out: np.ndarray | None = None) -> tuple[np.ndarray, list[dict | None]]:
        out = self._page.evaluate("s => rlEnv.resetBatch(s)", [None if s is None else int(s) for s in seeds])
        return self.decode(out["obs"], out=obs_out), out["info"]

    def step(self, actions: list[int | None], reset_seeds: list[int | None] | None = None,
             obs_out: np.ndarray | None = None) -> dict:
        """Steps every env whose action isn't None. Returns obs (n, ...), reward, terminated, truncated
        (numpy arrays), info (list), and terminal_obs {env index: obs} for envs that were auto-reset.
        obs_out: write the observations into this array instead of a new one."""
        acts = [None if a is None else int(a) for a in actions]
        seeds = None if reset_seeds is None else [None if s is None else int(s) for s in reset_seeds]
        obs, rest = self._page.evaluate(STEP_JS, json.dumps([acts, seeds])).split("\n", 1)
        out = json.loads(rest)
        return {
            "obs": self.decode(obs, out=obs_out),
            "reward": np.asarray(out["reward"], dtype=np.float32),
            "terminated": np.asarray(out["terminated"], dtype=bool),
            "truncated": np.asarray(out["truncated"], dtype=bool),
            "info": out["info"],
            "terminal_obs": {int(i): self.decode(b, 1)[0] for i, b in out["terminal_obs"].items()},
        }

    def close(self):
        if self._page is not None:
            self._page.close()
            self._page = None
