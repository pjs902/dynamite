"""Lint gate for OUR code in this fork (the turbo-round additions), never upstream's.

Two scopes, both ratchets (add to them, never remove):

* ``CLEAN``: whole files we added. ruff (check + format), ty and vulture must be clean.
* ``OURS_FUNCS``: functions and classes we added inside upstream files, by qualified
  name. Only diagnostics inside their line ranges count, and only those ranges are
  format-checked (``ruff format --range``), so upstream code is never linted or
  reformatted. Line ranges are resolved with ``ast`` at test time.

The strict configs live in lint/ (ruff_ours.toml, ty_ours.toml, vulture_whitelist.py)
and are passed explicitly, so plain ``ruff``/``ty`` runs on the repo are unaffected.
The repo does not use uv, so the tools run pinned through uvx:

    uvx ruff@0.17.7 check --no-cache --config lint/ruff_ours.toml <files>
    uvx ruff@0.17.7 format --check --config lint/ruff_ours.toml <files>
    uvx ty@1.2.0 check --config-file lint/ty_ours.toml --python <python> <files>
    uvx vulture@2.16 dynamite/ dev_tests/ scripts/ lint/vulture_whitelist.py --min-confidence 0

ty resolves imports from the interpreter given by DYNAMITE_LINT_PYTHON (default: the
one running pytest); it needs numpy, scipy, astropy, h5py, pyyaml, matplotlib, pytest
and jaxtyping installed. Run from the repo root: pytest dev_tests/test_lint_ours.py
"""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUFF = ("uvx", "ruff@0.17.7")
TY = ("uvx", "ty@1.2.0")
VULTURE = ("uvx", "vulture@2.16")
RUFF_CFG = "lint/ruff_ours.toml"
TY_CFG = "lint/ty_ours.toml"

CLEAN: tuple[str, ...] = (
    "dev_tests/test_admm_mixed_precision.py",
    "dev_tests/test_admm_relaxation.py",
    "dev_tests/test_array_contracts.py",
    "dev_tests/test_combine_mirror_aperture_locality.py",
    "dev_tests/test_fit_exclude_sets.py",
    "dev_tests/test_gram_aperture_groups.py",
    "dev_tests/test_hold_across_passes.py",
    "dev_tests/test_laplace_fused.py",
    "dev_tests/test_laplace_pm.py",
    "dev_tests/test_laplace_rowspace.py",
    "dev_tests/test_laplace_working_set.py",
    "dev_tests/test_lint_ours.py",
    "dev_tests/test_matvec_and_mirror.py",
    "dev_tests/test_o6_hist_lifetime.py",
    "dev_tests/test_orblib_io_speedups.py",
    "dev_tests/test_orblib_ml_reuse.py",
    "dev_tests/test_pooled_chunking.py",
    "dev_tests/test_relative_pm.py",
    "dev_tests/test_start_grid.py",
    "dynamite/_array_types.py",
    "dynamite/_fast_orblib.py",
    "dynamite/fitstat_pm.py",
    "dynamite/start_grid.py",
    "dynamite/vp_polish.py",
)

OURS_FUNCS: dict[str, tuple[str, ...]] = {}


def _run(cmd: tuple[str, ...], *args: str) -> subprocess.CompletedProcess[str]:
    if shutil.which(cmd[0]) is None:
        pytest.skip(f"{cmd[0]} not installed")
    return subprocess.run([*cmd, *args], cwd=ROOT, capture_output=True, text=True, check=False)


def _ranges(path: str) -> dict[str, tuple[int, int]]:
    """{qualname: (first line incl. decorators, last line)} for OURS_FUNCS[path]."""
    found: dict[str, tuple[int, int]] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = prefix + ch.name
                start = min([d.lineno for d in ch.decorator_list] + [ch.lineno])
                found[q] = (start, ch.end_lineno or ch.lineno)
                walk(ch, q + ".")

    walk(ast.parse((ROOT / path).read_text()), "")
    want = OURS_FUNCS[path]
    missing = [q for q in want if q not in found]
    assert not missing, f"{path}: OURS_FUNCS names not found (renamed?): {missing}"
    return {q: found[q] for q in want}


def _in_ours(path: str, row: int, cache: dict[str, dict[str, tuple[int, int]]]) -> bool:
    if path in CLEAN:
        return True
    if path not in OURS_FUNCS:
        return False
    rng = cache.setdefault(path, _ranges(path))
    return any(a <= row <= b for a, b in rng.values())


def test_ruff_check() -> None:
    res = _run(RUFF, "check", "--no-cache", "--config", RUFF_CFG, *CLEAN)
    assert res.returncode == 0, res.stdout + res.stderr
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    for path in OURS_FUNCS:
        res = _run(RUFF, "check", "--no-cache", "--config", RUFF_CFG, "--output-format", "json", path)
        diags = json.loads(res.stdout)
        bad = [d for d in diags if _in_ours(path, d["location"]["row"], cache)]
        lines = [f"{path}:{d['location']['row']}: {d['code']} {d['message']}" for d in bad]
        assert not bad, "\n".join(lines)


def test_ruff_format() -> None:
    res = _run(RUFF, "format", "--check", "--config", RUFF_CFG, *CLEAN)
    assert res.returncode == 0, res.stdout + res.stderr
    for path in OURS_FUNCS:
        for q, (a, b) in _ranges(path).items():
            res = _run(RUFF, "format", "--check", "--config", RUFF_CFG, "--range", f"{a}-{b}", path)
            assert res.returncode == 0, f"{path}::{q}\n" + res.stdout + res.stderr


def test_ty_check() -> None:
    python = os.environ.get("DYNAMITE_LINT_PYTHON", sys.executable)
    files = [*CLEAN, *OURS_FUNCS]
    res = _run(TY, "check", "--config-file", TY_CFG, "--python", python, "--output-format", "concise", *files)
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    bad = []
    for line in res.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit() and _in_ours(parts[0], int(parts[1]), cache):
            bad.append(line)
    assert not bad, "\n".join(bad)
    assert "error" not in res.stderr.lower(), res.stderr


def test_vulture() -> None:
    res = _run(VULTURE, "dynamite/", "dev_tests/", "scripts/", "lint/vulture_whitelist.py", "--min-confidence", "0")
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    bad = []
    for line in res.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit() and _in_ours(parts[0], int(parts[1]), cache):
            bad.append(line)
    assert not bad, "\n".join(bad)
