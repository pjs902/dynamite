#!/usr/bin/env python
"""Diagnostic for orbit truncation in Jeans IC sampler.

Traces the double-truncation chain:
  1. Regime split:  share = n_bundles // n_regimes
  2. Shell split:    per-shell = share // nE, returns (per-shell * nE) per regime
Both use floor division silently, so the total can be < n_bundles.
"""

import sys

sys.path.insert(0, "/Users/pesmith/research/dynamite")

import numpy as np
import agama


# ---------------------------------------------------------------------------
# Shared test density / potential
# ---------------------------------------------------------------------------
def make_test_potential(
    mass=1e11,
    scale_radius=1.0,
    lmax=0,
    mmax=0,
    grid_r=20.0,
):
    """Plummer density + Multipole (spherical) potential."""
    agama.setUnits(length=1, velocity=1, mass=1)
    density = agama.Density(type="Plummer", mass=mass, scaleRadius=scale_radius)
    potential = agama.Potential(
        type="Multipole",
        density=density,
        lmax=lmax,
        mmax=mmax,
        gridSizeR=grid_r,
    )
    return density, potential


# ---------------------------------------------------------------------------
# Part 1 -- print the math with numbers
# ---------------------------------------------------------------------------
n_bundles = 480
n_regimes = 5
nE = 10

print("=" * 60)
print("NUMERIC DIAGNOSTIC: n_bundles=480, n_regimes=5, nE=10")
print("=" * 60)
print()
print(f"n_bundles               = {n_bundles}")
print(f"n_regimes               = {n_regimes}")
print(f"nE (shells)             = {nE}")

per_regime_raw = n_bundles // n_regimes
print(f"\nRegime split: share = {n_bundles} // {n_regimes} = {per_regime_raw}")

per_regime_shell = per_regime_raw // nE
total_per_regime_after_shell = per_regime_shell * nE
loss_per_regime = per_regime_raw - total_per_regime_after_shell

print(f"\nShell split per regime: {per_regime_raw} // {nE} = {per_regime_shell} per shell")
print(
    f"Return per regime      = {per_regime_shell} * {nE} = {total_per_regime_after_shell}  (loss of {loss_per_regime})"
)

total_returned = total_per_regime_after_shell * n_regimes
total_expected = n_bundles
total_loss = total_expected - total_returned

print(f"\nTotal returned          = {n_regimes} * {total_per_regime_after_shell} = {total_returned}")
print(f"Total expected          = {n_bundles}")
print(f"Total loss              = {total_loss}")
print()


# ---------------------------------------------------------------------------
# Part 2  -- sample_seed_points (single-call path, no regimes)
# ---------------------------------------------------------------------------
def test_single_call():
    """random_ic.sample_seed_points with n_bundles=480 should return 480."""
    import dynamite.random_ic as random_ic

    density, potential = make_test_potential()
    n = 480
    result = random_ic.sample_seed_points(
        density=density,
        potential=potential,
        n_bundles=n,
        beta=0.0,
        random_seed=4242,
    )
    returned = len(result["x"])
    ok = returned == n
    print("=" * 60)
    print(f"TEST: sample_seed_points (n_bundles={n}, no regimes)")
    print("=" * 60)
    print(f"  Returned: {returned},  Expected: {n}")
    mark = "PASS" if ok else "FAIL -- single-call path truncated!"
    print(f"  {mark}")
    print()
    # Also test that 480 is not divisible by 10 to confirm shell truncation
    print("  (for reference: 480 is divisible by 5 but NOT by 10)")
    print()
    return ok


# ---------------------------------------------------------------------------
# Part 3 -- sample_jeans_regimes with equivalent params
# ---------------------------------------------------------------------------
def test_jeans_regimes():
    """sample_jeans_regimes(5 regimes, 480 total) verifies double truncation."""
    import dynamite.random_ic_jeans as jeans

    density, potential = make_test_potential(mass=2e11, scale_radius=1.5, grid_r=30.0)
    n_b = 480
    n_e = 10  # deliberately 10 so 96 // 10 = 9 truncates
    logr_min = -0.5
    logr_max = 1.5

    # 5 regimes: center + 2 streaming + 2 anisotropy
    perturbation_scales = {
        "streaming": [0.5, 1.5],
        "anisotropy_b": [0.5, 2.0],
    }
    anisotropy_b = 1.0

    result = jeans.sample_jeans_regimes(
        potential=potential,
        density=density,
        p=0.9,
        q=0.7,
        n_bundles=n_b,
        nE=n_e,
        logrmin=logr_min,
        logrmax=logr_max,
        anisotropy_b=anisotropy_b,
        perturbation_scales=perturbation_scales,
        random_seed=4242,
    )
    returned = len(result["x"])
    ok = returned == n_b
    delta = n_b - returned

    print("=" * 60)
    print(
        f"TEST: sample_jeans_regimes (n_bundles={n_b}, {len(perturbation_scales['streaming']) + len(perturbation_scales['anisotropy_b']) + 1} regimes, nE={n_e})"
    )
    print("=" * 60)
    print(f"  Returned: {returned},  Expected: {n_b},  Delta: {delta}")
    if ok:
        mark = "PASS"
    else:
        mark = "FAIL -- truncation confirmed"
    print(f"  {mark}  (truncated by {delta} bundles)")
    if not ok:
        print(
            f"  Expected truncated count: "
            f"5 * (480 // 5 // 10) * 10 = 5 * {(480 // 5) // 10} * 10 = "
            f"{5 * ((480 // 5) // 10) * 10}"
        )
    print()
    return ok


# ---------------------------------------------------------------------------
# Part 4 -- sample_multi_regime_seeds with equivalent params
# ---------------------------------------------------------------------------
def test_multi_regime_seeds():
    """sample_multi_regime_seeds (5 regimes, 480 total) -- no shell trunc."""
    import dynamite.random_ic as random_ic

    density, potential = make_test_potential(mass=1e11, scale_radius=1.0)
    n_b = 480
    # 5 regimes matching the Jeans perturbation spec
    regimes = [
        (0.0, None),
        (0.3, 0.6),
        (-0.4, 0.6),
        (0.0, -0.6),
        (0.0, 0.6),
    ]

    result = random_ic.sample_multi_regime_seeds(
        density=density,
        potential=potential,
        n_bundles=n_b,
        regimes=regimes,
        random_seed=4242,
    )
    returned = len(result["x"])
    ok = returned == n_b

    print("=" * 60)
    print(f"TEST: sample_multi_regime_seeds (n_bundles={n_b}, {len(regimes)} regimes)")
    print("=" * 60)
    print(f"  Returned: {returned},  Expected: {n_b},  Delta: {n_b - returned}")
    mark = "PASS" if ok else f"FAIL -- truncated by {n_b - returned}"
    print(f"  {mark}")
    print()
    return ok


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    r1 = test_single_call()
    r2 = test_jeans_regimes()
    r3 = test_multi_regime_seeds()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    results = [
        ("sample_seed_points (n=480, no regimes)      ", r1),
        ("sample_jeans_regimes (5 regimes, nE=10)      ", r2),
        ("sample_multi_regime_seeds (5 regimes)        ", r3),
    ]
    for label, ok in results:
        # pad to equal width
        status = "PASS" if ok else "FAIL"
        print(f"  {label}  {status}")
