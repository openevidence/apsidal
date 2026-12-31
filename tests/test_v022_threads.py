"""The threads of the native code: no more than asked for, none left behind, and none in the way of a fork."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import apsidal
from apsidal import FactoredLD, _native

pytestmark = pytest.mark.skipif(not _native.native_available() or not sys.platform.startswith("linux"), reason="counts threads in /proc")


def _region(p: int) -> tuple[np.ndarray, np.ndarray]:
    R = np.kron(np.eye(p // 100), 0.9 ** np.abs(np.subtract.outer(np.arange(100), np.arange(100))))
    return 7.0 * R[:, 50] - 6.0 * R[:, p - 40] + np.linalg.cholesky(R) @ np.random.default_rng(3).standard_normal(p), R


def _extra_threads(call) -> tuple[int, int]:
    """Largest number of threads during a call beyond those before it, and the number after it."""
    tasks, seen, stop = Path("/proc/self/task"), [0], threading.Event()

    def watch() -> None:
        while not stop.is_set():
            seen[0] = max(seen[0], len(os.listdir(tasks)))

    watcher = threading.Thread(target=watch)
    watcher.start()
    before = len(os.listdir(tasks))
    call()
    after = len(os.listdir(tasks))
    stop.set()
    watcher.join()
    return seen[0] - before, after - before


def test_native_code_uses_the_threads_asked_for_and_leaves_none(monkeypatch):
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    z, R = _region(600)
    for call in (lambda n: apsidal.finemap_insample(z, R, seed=1, n_threads=n), lambda n: apsidal.finemap(z, R, seed=1, n_threads=n)):
        call(1)
        assert _extra_threads(lambda: call(1)) == (0, 0)
        for n in (2, 3):
            most, left = _extra_threads(lambda: call(n))
            assert 1 <= most <= n and left == 0  # threads of the chains, or of the pool that runs two chains of finemap()
        monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
        assert _extra_threads(lambda: call(3)) == (0, 0)
        monkeypatch.delenv("OMP_THREAD_LIMIT")


def test_factored_ld_does_not_depend_on_the_threads():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((200, 5000))
    for j in range(1, X.shape[1]):
        X[:, j] = 0.95 * X[:, j - 1] + 0.312 * X[:, j]
    X = (X - X.mean(0)) / X.std(0)
    y = 0.6 * X[:, 1200] + rng.standard_normal(200)
    z = X.T @ (y - y.mean()) / y.std() / np.sqrt(200)
    one, four = (apsidal.finemap(z, FactoredLD(X), seed=1, n_threads=n) for n in (1, 4))
    assert np.array_equal(one.pip, four.pip)


def test_native_code_runs_in_a_forked_process():
    """A thread pool that outlives its call does not exist in a forked child, which then waits for it forever."""
    code = """
import os, numpy as np, apsidal
R = 0.9 ** np.abs(np.subtract.outer(np.arange(200), np.arange(200)))
z = 7 * R[:, 50] + np.linalg.cholesky(R) @ np.random.default_rng(1).standard_normal(200)
run = lambda: apsidal.finemap_insample(z, R, seed=1, n_threads=4).pip
first = run()
pid = os.fork()
if pid == 0:
    os._exit(0 if np.array_equal(run(), first) else 1)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), OPENBLAS_NUM_THREADS="1")
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, check=True).stdout.strip() == "0"
