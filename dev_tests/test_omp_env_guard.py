"""Unit tests for OpenMP affinity / thread-count guards in ``dynamite``."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dynamite.model_iterator import PooledModelIterator, _init_weight_worker, _safe_mp_context

_REPO_ROOT = str(Path(__file__).resolve().parents[1])


def _run_import_probe(env: dict[str, str]) -> dict[str, str | None]:
    code = (
        "import json, os, dynamite; "
        "print(json.dumps({k: os.environ.get(k) for k in ('OMP_PROC_BIND', 'GOMP_SPINCOUNT')}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    # Use last non-empty stdout line in case optional dependencies log at import time.
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def test_import_dynamite_sets_safe_omp_defaults_when_unset() -> None:
    """Importing ``dynamite`` sets safe OpenMP defaults before ``adelie`` can set ``OMP_PROC_BIND=TRUE``."""
    env = os.environ.copy()
    env.pop("OMP_PROC_BIND", None)
    env.pop("GOMP_SPINCOUNT", None)
    env["PYTHONPATH"] = _REPO_ROOT

    got = _run_import_probe(env)
    assert got["OMP_PROC_BIND"] == "false"
    assert got["GOMP_SPINCOUNT"] == "0"


def test_import_dynamite_respects_explicit_omp_env() -> None:
    """Explicit caller values for ``OMP_PROC_BIND`` / ``GOMP_SPINCOUNT`` are preserved."""
    env = os.environ.copy()
    env["OMP_PROC_BIND"] = "spread"
    env["GOMP_SPINCOUNT"] = "100"
    env["PYTHONPATH"] = _REPO_ROOT

    got = _run_import_probe(env)
    assert got["OMP_PROC_BIND"] == "spread"
    assert got["GOMP_SPINCOUNT"] == "100"


def test_spawn_chunk_forces_unbound_single_thread_omp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_spawn_chunk`` pins chunk workers to 1 unbound OMP thread without mutating parent env."""
    mod_dir = tmp_path / "orblib_000_000"
    (mod_dir / "infil").mkdir(parents=True)
    (mod_dir / "datfil").mkdir(parents=True)
    (mod_dir / "infil" / "orblib_c0.in").write_text("dummy\n")

    monkeypatch.setenv("OMP_PROC_BIND", "TRUE")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setenv("OMP_PLACES", "cores")
    monkeypatch.delenv("GOMP_SPINCOUNT", raising=False)

    captured: dict[str, Any] = {}

    class _DummyPopen:
        def __init__(self, args: list[str], **kwargs: Any) -> None:
            captured["args"] = args
            captured["env"] = kwargs["env"]

    monkeypatch.setattr(subprocess, "Popen", _DummyPopen)

    it = PooledModelIterator.__new__(PooledModelIterator)
    it.config = SimpleNamespace(
        settings=SimpleNamespace(
            multiprocessing_settings={"qgrid_light_only": True},
            orblib_settings={"integrator": "dprkn8"},
        )
    )
    state = {"mod_dir": str(mod_dir), "kinds": (), "exe": "/bin/true"}
    _proc, log_file = it._spawn_chunk(state, ("orblib", "_c0", 1.0))

    assert log_file.endswith("orblib_c0.log")
    env = captured["env"]
    assert env["OMP_PROC_BIND"] == "false"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["GOMP_SPINCOUNT"] == "0"
    assert "OMP_PLACES" not in env
    assert env["DYNAMITE_QGRID_LIGHT_ONLY"] == "1"
    assert env["DYNAMITE_INTEGRATOR"] == "dprkn8"
    # Parent process env (used by ic_threads / NNLS workers) must remain untouched.
    assert os.environ["OMP_NUM_THREADS"] == "16"
    assert os.environ["OMP_PROC_BIND"] == "TRUE"


def _worker_probe(val: int) -> tuple[int, int, str | None, str | None, str | None]:
    return (
        val,
        os.getpid(),
        os.environ.get("MKL_NUM_THREADS"),
        os.environ.get("OMP_NUM_THREADS"),
        os.environ.get("OMP_PROC_BIND"),
    )


def test_safe_mp_context_never_uses_fork() -> None:
    """Pool context must use ``forkserver`` (or ``spawn``) so workers never ``fork()`` after threads start."""
    ctx = _safe_mp_context()
    assert ctx.get_start_method() in ("forkserver", "spawn")


def test_forkserver_pool_recycles_workers_under_active_threads() -> None:
    """``maxtasksperchild=1`` recycles workers cleanly while ThreadPoolExecutor + BLAS threads run."""
    stop = threading.Event()
    rng = np.random.default_rng(7)

    def _churn() -> None:
        a = rng.standard_normal((64, 64))
        while not stop.is_set():
            _ = a @ a.T

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as tpe:
        futs = [tpe.submit(_churn) for _ in range(4)]
        try:
            with _safe_mp_context().Pool(
                2,
                initializer=_init_weight_worker,
                initargs=(2,),
                maxtasksperchild=1,
            ) as pool:
                handles = [pool.apply_async(_worker_probe, (i,)) for i in range(6)]
                results = [h.get(timeout=30) for h in handles]
        finally:
            stop.set()
            for fut in futs:
                fut.result()

    assert [r[0] for r in results] == list(range(6))
    assert len({r[1] for r in results}) >= 4  # workers actually recycled under maxtasksperchild=1
    for _val, _pid, mkl_t, omp_t, bind in results:
        assert mkl_t == "2"
        assert omp_t == "2"
        assert bind == "false"
