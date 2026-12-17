"""Unit tests for Option-B MassSegregationMGE component and _TidalEscapeWrapper parity."""
from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

import dynamite as dyn
from dynamite import mges, physical_system as physys


def _make_mge(rows, tmp_path=None, fname="mge.ecsv"):
    tbl = Table(
        rows=rows,
        names=["I", "sigma", "q", "PA_twist"],
        dtype=[float, float, float, float],
    )
    if tmp_path is not None:
        p = Path(tmp_path) / fname
        tbl.write(p, format="ascii.ecsv", overwrite=True)
        return mges.MGE(input_directory=str(tmp_path) + "/", datafile=fname, config=None)
    m = mges.MGE.__new__(mges.MGE)
    m.data = tbl
    return m


def test_mass_segregation_mge_scaling_and_zero_limit():
    mge_seg = _make_mge(
        [
            (12.345678, 120.0, 0.9999, 0.0),
            (0.087654, 1500.0, 0.9999, 0.0),
        ]
    )
    p_alpha = dyn.parameter_space.Parameter(
        name="alpha-seg",
        value=1.0,
        fixed=False,
        logarithmic=False,
        par_generator_settings={"lo": 0.0, "hi": 1.5, "step": 0.25, "minstep": 0.05},
    )
    seg = physys.MassSegregationMGE(name="seg", mge_pot=mge_seg, parameters=[p_alpha])
    seg.validate()

    # alpha = 0 is valid and returns None (exact constant M/L)
    assert seg.validate_parset({"alpha-seg": 0.0})
    assert seg.validate_parset({"alpha-seg": 1.5})
    assert not seg.validate_parset({"alpha-seg": -0.1})
    assert seg.scaled_mge({"alpha-seg": 0.0}) is None

    # alpha > 0 scales I linearly without mutating self.mge_pot
    s1 = seg.scaled_mge({"alpha-seg": 1.25})
    assert s1 is not None
    assert np.allclose(s1.data["I"], 1.25 * mge_seg.data["I"])
    assert np.allclose(s1.data["sigma"], mge_seg.data["sigma"])
    assert np.allclose(s1.data["q"], mge_seg.data["q"])
    assert np.allclose(mge_seg.data["I"], [12.345678, 0.087654])


def test_system_seg_component_is_not_dark_halo():
    mge_lum = _make_mge([(1000.0, 50.0, 0.766, 0.0), (50.0, 300.0, 0.95, 0.0)])
    mge_seg = _make_mge([(1.5, 400.0, 0.9999, 0.0)])
    stars = physys.TriaxialVisibleComponent(
        name="stars", mge_pot=copy.deepcopy(mge_lum), mge_lum=mge_lum
    )
    stars.qobs = float(np.amin(stars.mge_pot.data["q"]))
    bh = physys.Plummer(name="bh")
    seg = physys.MassSegregationMGE(name="seg", mge_pot=mge_seg)
    sys_obj = physys.System()
    sys_obj.distMPc = 5.494
    sys_obj.cmp_list = [bh, stars, seg]

    assert sys_obj.get_seg_component() is seg
    assert sys_obj.get_halo_component() is None
    assert sys_obj.get_sbh_component() is None
    assert not isinstance(seg, physys.DarkComponent)
    # Triaxial stars.qobs is untouched by spherical seg component
    assert np.isclose(stars.qobs, 0.766)


def test_parameters_pot_byte_identity_at_alpha_zero_and_precision_at_alpha_one(tmp_path):
    """Verify alpha=0 writes byte-identical parameters_pot.in, and alpha>0 preserves 6-decimal I."""
    mge_lum = _make_mge([(2897.77, 92.54, 0.94938, 0.0), (1405.01, 192.11, 0.76604, 0.0)], tmp_path, "lum.ecsv")
    mge_seg = _make_mge([(0.045678, 1800.0, 0.9999, 0.0)], tmp_path, "seg.ecsv")

    mge_sbh = _make_mge([(812.3456, 0.8, 0.9999, 0.0), (15.25, 6.5, 0.9999, 0.0)], tmp_path, "sbh.ecsv")

    def make_sys(with_seg: bool, with_sbh: bool = False):
        stars = physys.TriaxialVisibleComponent(
            name="stars",
            mge_pot=copy.deepcopy(mge_lum),
            mge_lum=copy.deepcopy(mge_lum),
            parameters=[
                dyn.parameter_space.Parameter(name="q-stars", value=0.5),
                dyn.parameter_space.Parameter(name="p-stars", value=0.95),
                dyn.parameter_space.Parameter(name="u-stars", value=0.99),
            ],
        )
        bh = physys.Plummer(
            name="bh",
            parameters=[
                dyn.parameter_space.Parameter(name="m-bh", value=2e4),
                dyn.parameter_space.Parameter(name="a-bh", value=0.01),
            ],
        )
        cmps = [bh, stars]
        if with_sbh:  # the production system has one; ddd9a96 changed the stars + sBH (+ seg) branch
            cmps.append(
                physys.StellarBlackHolesMGE(
                    name="sbh",
                    mge_pot=copy.deepcopy(mge_sbh),
                    parameters=[
                        dyn.parameter_space.Parameter(name="mscale-sbh", value=1.3),
                        dyn.parameter_space.Parameter(name="rscale-sbh", value=0.8),
                    ],
                )
            )
        if with_seg:
            cmps.append(
                physys.MassSegregationMGE(
                    name="seg",
                    mge_pot=copy.deepcopy(mge_seg),
                    parameters=[dyn.parameter_space.Parameter(name="alpha-seg", value=1.0)],
                )
            )
        sys_obj = physys.System()
        sys_obj.distMPc = 5.494
        sys_obj.H = 67.0
        sys_obj.logger = logging.getLogger("test_sys")
        stars.qobs = float(np.amin(stars.mge_pot.data["q"]))
        sys_obj.cmp_list = cmps
        return sys_obj

    def write_pot(sys_obj, parset, sub):
        d = tmp_path / sub
        (d / "infil").mkdir(parents=True)
        ol = dyn.orblib.LegacyOrbitLibrary.__new__(dyn.orblib.LegacyOrbitLibrary)
        ol.system = sys_obj
        ol.stars = sys_obj.cmp_list[1]
        ol.parset = parset
        ol.logger = logging.getLogger("test_ol")
        ol.settings = {
            "nE": 20,
            "logrmin": 0.0,
            "logrmax": 3.5,
            "nI2": 10,
            "nI3": 10,
            "dithering": 3,
            "quad_nr": 40,
            "quad_nth": 8,
            "quad_nph": 8,
            "random_seed": 123,
            "starting_orbit_mirror": False,
        }
        ol.mod_dir = str(d) + "/"
        try:
            ol.create_fortran_input_orblib(path=str(d / "infil") + "/")
        except Exception as exc:
            if not (d / "infil" / "parameters_pot.in").exists():
                raise RuntimeError(f"parameters_pot.in not written: {exc}") from exc
        return (d / "infil" / "parameters_pot.in").read_bytes()

    base_ps = {
        "ml": 2.9,
        "m-bh": 2e4,
        "a-bh": 0.01,
        "q-stars": 0.5,
        "p-stars": 0.95,
        "u-stars": 0.99,
    }
    raw_no_seg = write_pot(make_sys(False), base_ps, "no_seg")
    raw_a0 = write_pot(make_sys(True), {**base_ps, "alpha-seg": 0.0}, "a0")
    assert raw_a0 == raw_no_seg, "alpha-seg=0 must produce byte-identical parameters_pot.in"
    sbh_ps = {**base_ps, "mscale-sbh": 1.3, "rscale-sbh": 0.8}
    raw_sbh = write_pot(make_sys(False, with_sbh=True), sbh_ps, "sbh_no_seg")
    raw_sbh_a0 = write_pot(make_sys(True, with_sbh=True), {**sbh_ps, "alpha-seg": 0.0}, "sbh_a0")
    assert raw_sbh_a0 == raw_sbh, "with an sBH too, alpha-seg=0 must be byte-identical"
    assert raw_sbh != raw_no_seg  # the sBH Gaussians are really in the file

    raw_a1 = write_pot(make_sys(True), {**base_ps, "alpha-seg": 1.0}, "a1")
    lines = raw_a1.decode().splitlines()
    assert lines[0].strip() == "3"
    # Check 3rd Gaussian preserved 0.045678 to 6 decimals (not rounded to 0.05!)
    vals = [float(x) for x in lines[3].split()]
    assert np.isclose(vals[0], 0.045678, rtol=1e-5)
    assert np.isclose(vals[1], 1800.0, rtol=1e-5)
    assert np.isclose(vals[2], 0.9999, rtol=1e-5)


def test_tidal_escape_wrapper_spherical_mge_potential_exact():
    """Verify _TidalEscapeWrapper._spherical_mge_psi matches direct 3D Gauss quadrature."""
    sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference")
    from scipy.integrate import quad
    import pytest

    agp = pytest.importorskip("active_gp_inference_v2")  # node-only inference module

    I_arr = np.array([15.2, 1.45, 0.08])
    sig_pc = np.array([3.0, 12.0, 45.0])
    q_arr = np.array([0.9999, 0.9999, 0.9999])
    r_test = np.array([0.0, 0.05, 1.0, 10.0, 74.6])

    psi_analytic = agp._TidalEscapeWrapper._spherical_mge_psi(r_test, I_arr, sig_pc, q_arr)

    G = agp._TidalEscapeWrapper.G_KMS2_PC_MSUN
    sig_eff = sig_pc * np.sqrt(q_arr)
    L_j = 2.0 * np.pi * I_arr * q_arr * (sig_pc**2)
    rho0 = L_j / ((2.0 * np.pi) ** 1.5 * sig_eff**3)

    def rho(rp):
        return float(np.sum(rho0 * np.exp(-0.5 * (rp / sig_eff) ** 2)))

    psi_quad = []
    for rv in r_test:
        inner = (
            0.0
            if rv == 0.0
            else quad(lambda rp: rp * rp * rho(rp), 0.0, rv, epsrel=1e-11)[0] / rv
        )
        outer = quad(lambda rp: rp * rho(rp), rv, np.inf, epsrel=1e-11)[0]
        psi_quad.append(4.0 * np.pi * G * (inner + outer))
    psi_quad = np.array(psi_quad)

    rel_err = np.max(np.abs(psi_analytic - psi_quad) / psi_quad)
    assert rel_err < 1e-10, f"Spherical MGE potential mismatch: {rel_err:.2e}"
