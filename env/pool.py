"""RlPagePool: N games split over K worker processes, each with its own headless Chromium.

Same reset/step interface as RlPage, and the same results bit for bit: a game depends only on its seed
and actions, and both come from the caller. Observations come back through shared memory, everything
else over a pipe. Playwright's sync API allows one browser per process, hence processes, not threads.
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import traceback
from multiprocessing.shared_memory import SharedMemory

import numpy as np


def _worker(conn, num_envs: int, page_args: tuple):
    """Owns one RlPage. Answers ("ok", result) or ("error", traceback) to each request until told to close."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # on Ctrl-C the parent decides when to stop
    from env.browser import RlPage

    page = shm = obs = None
    try:
        page = RlPage(num_envs, *page_args)
        conn.send(("ok", {"config": page.config, "channels": page.channels, "obs_shape": page.obs_shape,
                          "num_actions": page.num_actions}))
        while True:
            cmd, *args = conn.recv()
            if cmd == "close":
                break
            if cmd == "attach":
                name, total, lo = args
                shm = SharedMemory(name=name)
                obs = np.ndarray((total, *page.obs_shape), np.float32, buffer=shm.buf)[lo:lo + num_envs]
                conn.send(("ok", None))
            elif cmd == "reset":
                conn.send(("ok", page.reset(*args, obs_out=obs)[1]))
            elif cmd == "step":
                out = page.step(*args, obs_out=obs)
                del out["obs"]
                conn.send(("ok", out))
    except (EOFError, BrokenPipeError):
        pass                                       # the parent is gone
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        del obs
        if shm is not None:
            shm.close()
        if page is not None:
            page.close()


class RlPagePool:
    def __init__(self, num_envs: int, workers: int, ticks_per_step: int = 12, max_steps: int = 2000,
                 reward: dict | None = None):
        if not 1 <= workers <= num_envs:
            raise ValueError(f"workers must be between 1 and num_envs ({num_envs}), got {workers}")
        self.num_envs = num_envs
        sizes = [num_envs // workers + (k < num_envs % workers) for k in range(workers)]
        ends = np.cumsum(sizes).tolist()
        self._slices = [slice(e - n, e) for n, e in zip(sizes, ends)]
        self._shm = None
        self._conns, self._procs = [], []
        ctx = mp.get_context("spawn")
        try:
            for n in sizes:
                ours, theirs = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(theirs, n, (ticks_per_step, max_steps, reward)), daemon=True)
                proc.start()
                theirs.close()
                self._conns.append(ours)
                self._procs.append(proc)
            spec = self._collect()[0]
            self.config = {**spec["config"], "numEnvs": num_envs}
            self.channels, self.obs_shape = spec["channels"], spec["obs_shape"]
            self.num_actions = spec["num_actions"]
            self._shm = SharedMemory(create=True, size=num_envs * int(np.prod(self.obs_shape)) * 4)
            self._obs = np.ndarray((num_envs, *self.obs_shape), np.float32, buffer=self._shm.buf)
            self._request(lambda s: ("attach", self._shm.name, num_envs, s.start))
        except BaseException:
            self.close()
            raise

    def _collect(self) -> list:
        replies = []
        for k, conn in enumerate(self._conns):
            try:
                replies.append(conn.recv())
            except (EOFError, ConnectionResetError):
                replies.append(("error", f"worker {k} died"))
        errors = [r for status, r in replies if status == "error"]
        if errors:
            self.close()
            raise RuntimeError("env worker failed:\n" + "\n".join(errors))
        return [r for _, r in replies]

    def _request(self, message) -> list:
        """Sends message(slice) to every worker, then waits for all the answers."""
        if not self._conns:
            raise RuntimeError("the pool is closed")
        for conn, s in zip(self._conns, self._slices):
            try:
                conn.send(message(s))
            except BrokenPipeError:
                pass                               # _collect reports the dead worker
        return self._collect()

    def reset(self, seeds: list[int | None]) -> tuple[np.ndarray, list[dict | None]]:
        self._check_count(seeds, "seeds")
        infos = self._request(lambda s: ("reset", seeds[s]))
        return self._obs.copy(), [i for part in infos for i in part]

    def step(self, actions: list[int | None], reset_seeds: list[int | None] | None = None) -> dict:
        self._check_count(actions, "actions")
        if reset_seeds is not None:
            self._check_count(reset_seeds, "reset seeds")
        parts = self._request(lambda s: ("step", actions[s], None if reset_seeds is None else reset_seeds[s]))
        return {
            "obs": self._obs.copy(),               # a copy: the workers overwrite theirs on the next step
            **{k: np.concatenate([p[k] for p in parts]) for k in ("reward", "terminated", "truncated")},
            "info": [i for p in parts for i in p["info"]],
            "terminal_obs": {s.start + i: o for p, s in zip(parts, self._slices) for i, o in p["terminal_obs"].items()},
        }

    def _check_count(self, items, name):
        if len(items) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} {name}, got {len(items)}")

    def close(self):
        for conn in self._conns:
            try:
                conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        for conn in self._conns:
            conn.close()
        self._conns, self._procs = [], []
        if self._shm is not None:
            self._obs = None
            self._shm.close()
            self._shm.unlink()
            self._shm = None
