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
one running pytest). It needs DYNAMITE's requirements.txt (botorch and adelie may be left
out) plus pytest, jaxtyping and beartype; the ty baseline was made with numpy 2.3.5,
scipy 1.18.1, astropy 8.0.3, Python 3.12, and other stub versions can move its counts.
Run from the repo root: pytest dev_tests/test_lint_ours.py
"""

import ast
import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUFF = ("uvx", "ruff@0.17.7")
TY = ("uvx", "ty@1.2.0")
VULTURE = ("uvx", "vulture@2.16")
RUFF_CFG = "lint/ruff_ours.toml"
TY_CFG = "lint/ty_ours.toml"
TY_BASELINE = "lint/ty_baseline_ours.json"

CLEAN: tuple[str, ...] = (
    "dev_tests/test_admm_mixed_precision.py",
    "dev_tests/test_admm_polish.py",
    "dev_tests/test_admm_relaxation.py",
    "dev_tests/test_array_contracts.py",
    "dev_tests/test_combine_mirror_aperture_locality.py",
    "dev_tests/test_dprkn8_config.py",
    "dev_tests/test_fast_orblib_bounds.py",
    "dev_tests/test_fit_exclude_sets.py",
    "dev_tests/test_gram_aperture_groups.py",
    "dev_tests/test_hold_across_passes.py",
    "dev_tests/test_intrinsic_mass_mode.py",
    "dev_tests/test_laplace_fused.py",
    "dev_tests/test_laplace_pm.py",
    "dev_tests/test_laplace_rowspace.py",
    "dev_tests/test_laplace_working_set.py",
    "dev_tests/test_lint_ours.py",
    "dev_tests/test_matvec_and_mirror.py",
    "dev_tests/test_nnls_wseqp.py",
    "dev_tests/test_o6_hist_lifetime.py",
    "dev_tests/test_omp_env_guard.py",
    "dev_tests/test_orblib_io_speedups.py",
    "dev_tests/test_orblib_ml_reuse.py",
    "dev_tests/test_pm_float32_reader.py",
    "dev_tests/test_pooled_chunking.py",
    "dev_tests/test_psf_rng_chunk_invariance.py",
    "dev_tests/test_relative_pm.py",
    "dev_tests/test_ridge_kl.py",
    "dev_tests/test_start_grid.py",
    "dynamite/_array_types.py",
    "dynamite/_fast_orblib.py",
    "dynamite/_mf_nnls.py",
    "dynamite/_qp_gram.py",
    "dynamite/fitstat_pm.py",
    "dynamite/start_grid.py",
    "dynamite/vp_polish.py",
)

OURS_FUNCS: dict[str, tuple[str, ...]] = {
    "dynamite/config_reader.py": ("_check_weight_solver_keys", "_validate_orblib_integrator"),
    "dynamite/kinematics.py": (
        "pm_shift_matrix",
        "pm_shift_basis",
        "LaplaceStatistic",
        "ProperMotions._init_laplace",
        "ProperMotions.shift_histograms",
        "ProperMotions.shift_data",
        "ProperMotions.shifted_data",
        "RotationRows",
    ),
    "dynamite/mges.py": ("MGE._intrin_spher_gl",),
    "dynamite/model.py": ("AllModels.get_orblib_parameters",),
    "dynamite/model_iterator.py": (
        "_safe_mp_context",
        "_init_omp_threads",
        "_init_weight_worker",
        "PooledModelIterator",
    ),
    "dynamite/orblib.py": (
        "_bzip2_cmd",
        "_pid_tmp",
        "_atomic_savez",
        "_walk_cache_path",
        "LegacyOrbitLibrary.compress_deferred_files",
        "LegacyOrbitLibrary.get_orbit_ics_start_grid",
        "LegacyOrbitLibrary.prepare_chunked_build",
        "LegacyOrbitLibrary.finalize_chunked_build",
        "LegacyOrbitLibrary.abort_chunked_build",
        "LegacyOrbitLibrary.is_chunked",
        "LegacyOrbitLibrary.family_chunk_bounds",
        "LegacyOrbitLibrary._decompress_held",
        "LegacyOrbitLibrary._remove_unless_held",
        "LegacyOrbitLibrary.hold_decompressed",
        "_concat_chunk_logs",
        "LegacyOrbitLibrary._ensure_chunked_start_files",
        "LegacyOrbitLibrary._install_merged_chunks",
        "LegacyOrbitLibrary._stamp_ics_parset",
        "LegacyOrbitLibrary._refuse_stale_merged",
        "LegacyOrbitLibrary._integrator_env_prefix",
    ),
    "dynamite/orblib_chunks.py": (
        "_named_profile_weights",
        "_resolve_orbit_weights",
        "weighted_chunk_bounds",
        "chunk_costs",
        "_check_interpolgrid_file",
        "interpolgrid_ready",
    ),
    "dynamite/physical_system.py": (
        "StellarBlackHolesMGE.validate_parset",
        "StellarBlackHolesMGE.scaled_mge",
    ),
    "dynamite/weight_solvers.py": (
        "laplace_reexpand_mix",
        "_admm_info",
        "_feed_kin_chunks",
        "NormalEquationAccumulator.__init__",
        "NormalEquationAccumulator._get_g_sub",
        "NormalEquationAccumulator.add",
        "NormalEquationAccumulator.add_b_only",
        "NormalEquationAccumulator.add_diag_carry",
        "NormalEquationAccumulator.add_linear",
        "_aperture_major",
        "_row_feeder",
        "_select_rows_cols",
        "_kkt_gap_bounds",
        "_chol_matvec",
        "_ridge_kl_settings",
        "_intrinsic_mass_settings",
        "_mrad_orbit_prior",
        "NNLS._ridge_kl_diag",
        "NNLS._intrinsic_shell_edges_arcsec",
        "NNLS._build_intrinsic_mass_obs_and_err",
        "NNLS._build_intrinsic_mass_orb_block",
        "_potrs_upper",
        "_solve_on_support",
        "_AdmmPolish",
        "NNLS._solve_mf_wseqp",
        "NNLS._solve_wseqp",
        "_lap_rowspace_kappa",
        "NNLS._laplace_pm_block",
        "NNLS._solve_laplace",
        "NNLS._lap_working_set",
        "NNLS._relative_pm_block",
        "NNLS._rotation_blocks",
        "NNLS._rotation_mass",
        "NNLS._pm_model_mean",
        "NNLS._pm_dsq_over_sigsq",
        "NNLS._vp_fit_centres",
        "NNLS._solve_relative_vp",
        "NNLS._solve_relative_vp_laplace",
        "NNLS._vp_polish_problem",
        "NNLS._pm_fit_shift",
        "NNLS._pm_shift_factor",
        "NNLS._relative_rank_update",
        "NNLS._relative_build",
        "NNLS._relative_chi2_total",
        "NNLS._relative_qp",
        "NNLS._relative_chi2",
        "NNLS._solve_relative",
    ),
}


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

    with warnings.catch_warnings():  # upstream docstrings with invalid escapes
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse((ROOT / path).read_text())
    walk(tree, "")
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


def _owner(path: str, row: int, cache: dict[str, dict[str, tuple[int, int]]]) -> str | None:
    """The OURS_FUNCS qualname whose range holds row (None: not ours)."""
    rng = cache.setdefault(path, _ranges(path))
    return next((q for q, (a, b) in rng.items() if a <= row <= b), None)


def _ty_counts() -> tuple[list[str], dict[str, int]]:
    """(diagnostics in CLEAN files, {path::qualname::rule: count} inside OURS_FUNCS)."""
    python = os.environ.get("DYNAMITE_LINT_PYTHON", sys.executable)
    files = [*CLEAN, *OURS_FUNCS]
    res = _run(TY, "check", "--config-file", TY_CFG, "--python", python, "--output-format", "concise", *files)
    assert "error:" not in res.stderr.lower(), res.stderr
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    clean_bad: list[str] = []
    counts: dict[str, int] = {}
    for line in res.stdout.splitlines():
        parts = line.split(":", 3)
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        path, row = parts[0], int(parts[1])
        if path in CLEAN:
            clean_bad.append(line)
        elif path in OURS_FUNCS and (q := _owner(path, row, cache)) is not None:
            rule = parts[3].split("[", 1)[1].split("]", 1)[0]
            key = f"{path}::{q}::{rule}"
            counts[key] = counts.get(key, 0) + 1
    return clean_bad, counts


def test_ty_check() -> None:
    """CLEAN files: zero diagnostics. OURS_FUNCS: at most the committed baseline per
    function and rule (lint/ty_baseline_ours.json). Those diagnostics come from the
    untyped upstream classes our methods live in (attributes initialised to None,
    dicts of mixed values) and would need upstream edits to clear; the baseline
    only ever goes down. DYNAMITE_LINT_UPDATE_BASELINE=1 rewrites it after a fix."""
    clean_bad, counts = _ty_counts()
    assert not clean_bad, "\n".join(clean_bad)
    baseline_path = ROOT / TY_BASELINE
    if os.environ.get("DYNAMITE_LINT_UPDATE_BASELINE", ""):
        baseline_path.write_text(json.dumps(dict(sorted(counts.items())), indent=1) + "\n")
    baseline = json.loads(baseline_path.read_text())
    worse = [f"{k}: {n} > {baseline.get(k, 0)}" for k, n in sorted(counts.items()) if n > baseline.get(k, 0)]
    assert not worse, "new ty diagnostics in our functions:\n" + "\n".join(worse)


def test_vulture() -> None:
    res = _run(VULTURE, "dynamite/", "dev_tests/", "scripts/", "lint/vulture_whitelist.py", "--min-confidence", "0")
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    bad = []
    for line in res.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1].isdigit() and _in_ours(parts[0], int(parts[1]), cache):
            bad.append(line)
    assert not bad, "\n".join(bad)
