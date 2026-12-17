"""ridge_mode: pearson_kl_mrad (quadratic KL to the M_rad prior) and the weight_solver_settings key check."""

import subprocess
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import yaml
from astropy.table import Table

from dynamite import config_reader
from dynamite import weight_solvers as ws

ROOT = Path(__file__).resolve().parents[1]


def test_unknown_weight_solver_key_raises() -> None:
    with pytest.raises(ValueError, match="ridge_mu"):
        config_reader._check_weight_solver_keys({"type": "NNLS", "ridge_mu": 1.0})
    config_reader._check_weight_solver_keys({"type": "NNLS", "maxiter_factor": 3})  # ignored, warned


def test_shipped_configs_pass_the_key_check() -> None:
    files = subprocess.run(
        ["git", "grep", "-l", "weight_solver_settings:", "--", "*.yaml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert files
    for f in files:
        ws_set = (yaml.safe_load((ROOT / f).read_text()) or {}).get("weight_solver_settings") or {}
        config_reader._check_weight_solver_keys(ws_set)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"ridge_mode": "uniform_w", "ridge_kl_lambda": 1.0}, "only 'pearson_kl_mrad'"),
        ({"ridge_mode": "pearson_kl_mrad", "ridge_kl_lambda": "TODO_lambda_rule"}, "could not convert"),
        ({"ridge_mode": "pearson_kl_mrad"}, "ridge_kl_lambda"),
        ({"ridge_mode": "pearson_kl_mrad", "ridge_kl_lambda": 0.0}, "must be > 0"),
        ({"ridge_mode": "pearson_kl_mrad", "ridge_kl_lambda": 1.0, "ridge_kl_prior": "flat"}, "mass_radmass"),
    ],
)
def test_ridge_kl_settings_reject(settings: dict[str, object], match: str) -> None:
    with pytest.raises((ValueError, KeyError), match=match):
        ws._ridge_kl_settings(settings, 0.0, "admm")


def test_ridge_kl_off_and_exclusive() -> None:
    assert ws._ridge_kl_settings({}, 0.03, "admm") is None
    on = {"ridge_mode": "pearson_kl_mrad", "ridge_kl_lambda": 10.0}
    with pytest.raises(ValueError, match="not both"):
        ws._ridge_kl_settings(on, 0.03, "admm")
    with pytest.raises(ValueError, match="admm or cvxopt"):
        ws._ridge_kl_settings(on, 0.0, "scipy")
    assert ws._ridge_kl_settings(on, 0.0, "admm") == {"lambda": 10.0, "floor": 1e-5}


def test_prior_layout_and_floor() -> None:
    m_rad = np.array([0.5, 0.3, 0.0, 0.2])  # shell 3 below the floor, last shell above the cap
    p = ws._mrad_orbit_prior(m_rad, n_ang=6, floor=1e-5)
    assert p.size == 3 * 4 * 6
    assert np.isclose(p.sum(), 1.0)
    tube, box = p[: 2 * 24], p[2 * 24 :]
    assert np.allclose(tube.reshape(4, 12)[:, 0], box.reshape(4, 6)[:, 0])  # same per-orbit value per shell
    assert tube[2 * 6 * 2] > 0  # floored shell


def test_ridge_kl_diag_is_the_physical_penalty(tmp_path: Path) -> None:
    """x'diag x * b_max^2 == lambda * sum w^2 / p with w = x b_max / col (the chi2-unit penalty)."""
    nE, nI2, nI3 = 3, 2, 2
    n = 3 * nE * nI2 * nI3
    (tmp_path / "datfil").mkdir()
    Table([np.array([0.6, 0.3, 0.1])], names=("mass_radmass",)).write(
        tmp_path / "datfil" / "mass_radmass.ecsv", format="ascii.ecsv"
    )
    r = np.random.default_rng(0)
    col, b_max, total_mass = r.random(n) + 0.2, 3.7, 2.0
    fake = SimpleNamespace(
        ridge_kl={"lambda": 7.0, "floor": 1e-5}, total_mass=total_mass, logger=ws.logging.getLogger("t")
    )
    orblib = SimpleNamespace(settings={"nE": nE, "nI2": nI2, "nI3": nI3}, mod_dir=str(tmp_path))
    d = ws.NNLS._ridge_kl_diag(cast("Any", fake), orblib, col)
    x = r.random(n)
    w = x * b_max / col
    assert np.isclose(b_max**2 * np.sum(d * x * x), 7.0 * np.sum(w**2 / fake._ridge_kl_p))
    assert np.isclose(fake._ridge_kl_p.sum(), total_mass)
    with pytest.raises(ValueError, match="do not match"):
        ws.NNLS._ridge_kl_diag(cast("Any", fake), orblib, col[:-1])


def test_vector_ridge_quadratic_form_and_gap() -> None:
    """gram_quadratic_form and _kkt_gap_bounds accept a per-column ridge; the scalar path is unchanged."""
    r = np.random.default_rng(1)
    X = r.random((50, 20))
    P0 = X.T @ X
    shift = r.random(20) + 0.1
    s = ws.AdmmNonNegSolver(P0 + np.diag(shift), -r.random(20), eq_coeff=np.ones(20), eq_rhs=1.0, max_iters=5)
    w = r.random(20)
    assert np.isclose(s.gram_quadratic_form(w, extra_shift=shift), w @ P0 @ w)
    g, col = r.standard_normal(20), r.random(20) + 0.5
    a = ws._kkt_gap_bounds(g, w, col, 0.3, 1.0)
    b = ws._kkt_gap_bounds(g, w, col, np.full(20, 0.3), 1.0)
    assert np.isclose(a[0], b[0])
    assert a[1] == b[1]


def _toy_solve(tmp_path: Path, gram: bool, free_p: bool, lam: float | None) -> tuple[np.ndarray, dict[str, Any], Any]:
    """NNLS.solve() on the relative-PM toy (absolute sets) with ridge_mode on (lam) or off (None)."""
    import test_relative_pm as trp  # sibling test module

    tmp_path.mkdir(parents=True, exist_ok=True)
    fake, lib, *_ = trp._toy(tmp_path, relative=False, solver="admm", gram=gram)
    for name in (
        "construct_nnls_matrix_and_rhs",
        "construct_gram_and_rhs_blockwise",
        "_prepare_kinematic_block",
        "_econ_divide_block",
        "apply_CR_cut",
        "solve",
        "_relative_pm_block",
        "_rotation_blocks",
        "_ridge_kl_diag",
    ):
        setattr(fake, name, MethodType(getattr(ws.NNLS, name), fake))
    fake.stream_reads, fake.admm_free_p, fake.admm_tol, fake.admm_max_iters = False, free_p, 1e-14, 200000
    fake.weight_file = str(tmp_path / "w.ecsv")
    fake.weight_file_exists = lambda: False
    fake.config = SimpleNamespace(
        copy_config_file=lambda _: None,
        config_file_name=str(tmp_path / "c.yaml"),
        settings=SimpleNamespace(io_settings={"output_directory": str(tmp_path)}),
    )
    fake.chi2_kinmap = lambda *_a, **_k: float("nan")
    fake._ridge_shift, fake.ridge_lambda = 0.0, 0.0
    fake.ridge_kl = None if lam is None else {"lambda": lam, "floor": 1e-5}
    lib.read_vel_histograms = lambda *_a, **_k: None
    (tmp_path / "datfil").mkdir()
    Table([np.array([0.7, 0.3])], names=("mass_radmass",)).write(
        tmp_path / "datfil" / "mass_radmass.ecsv", format="ascii.ecsv"
    )
    lib.settings, lib.mod_dir = {"nE": 2, "nI2": 1, "nI3": 1}, str(tmp_path)  # 6 orbits = 3 * 2 shells
    fake.solve(lib, ignore_existing_weights=True)
    t = Table.read(fake.weight_file, format="ascii.ecsv")
    fake.lib = lib
    return np.asarray(t["weights"]), dict(t.meta), fake


def test_ridge_kl_end_to_end(tmp_path: Path) -> None:
    """Three solve() paths agree; chi2 is the unregularised one; the result is the raw-space KKT point."""
    out = {
        k: _toy_solve(tmp_path / f"{k[0]}{k[1]}", *k, lam=5.0) for k in ((False, False), (True, False), (True, True))
    }
    w0, m0, fake = out[False, False]
    for w, m, _ in out.values():
        assert np.abs(w - w0).max() <= 1e-12
        assert np.isclose(m["chi2_tot"], m0["chi2_tot"], rtol=1e-12)
        assert np.isclose(m["ridge_kl_penalty"], m0["ridge_kl_penalty"], rtol=1e-12)
    A, b = fake.construct_nnls_matrix_and_rhs(fake.lib)
    r = A[1:] @ w0 - b[1:]
    assert np.isclose(m0["chi2_tot"], float(r @ r) + float(A[0] @ w0 - b[0]) ** 2, rtol=1e-10)  # unregularised
    g = A[1:].T @ r + 5.0 * w0 / fake._ridge_kl_p  # half-gradient of chi2 + penalty
    act = w0 > 0
    nu = float(np.median(g[act]))
    assert np.ptp(g[act]) <= 1e-9 * abs(nu)
    assert np.all(g[~act] - nu >= 0)
    assert np.isclose(m0["ridge_kl_penalty"], 5.0 * np.sum(w0**2 / fake._ridge_kl_p))
    w_off, m_off, _ = _toy_solve(tmp_path / "off", gram=True, free_p=True, lam=None)
    assert not any("ridge" in k for k in m_off)
    assert np.abs(w_off - w0).max() > 1e-6  # the penalty does change the solution
