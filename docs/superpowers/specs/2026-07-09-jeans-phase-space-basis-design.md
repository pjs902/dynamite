# Jeans-Based Phase-Space Basis for Random Orbit IC Generation — Design

## Context

`dynamite/random_ic.py` (branch `feature/agama-random-ic`) implements an
opt-in `ic_generator: random` path that replaces the classic grid-based
orbit initial-condition scheme with Agama's density-weighted Jeans sampler.
Validation this session (real end-to-end runs on the NGC6278 mock,
documented in `docs/superpowers/plans/2026-07-09-random-ic-go-forward-plan.md`
and this session's kinematic-map comparisons) found two independent,
unresolved coverage gaps:

1. **Rotation is barely captured.** Grid's fitted model spans a v-range of
   814 km/s (`[-448, 366]`); the Agama-kappa random path, even at
   `kappa=1.0` (Agama's documented physical maximum, "maximum streaming
   motion" per `galaxymodel_jeans.h:58-60`), only reaches ~126 km/s
   (`[-76, 50]`) — roughly 15% of the grid's amplitude. Going from
   `kappa=0.6` to `kappa=1.0` moved the number by only ~3%, which rules out
   "kappa is too weak" as the explanation: `kappa` only controls how much
   of Agama's own computed `vphi2` gets assigned to streaming vs.
   dispersion at a given position, and Agama's `vphi2` (from its simplified
   epicyclic-approximation Jeans solve, `galaxymodel_jeans.cpp:309`)
   appears to be intrinsically small for this potential, independent of
   the kappa split.
2. **Box-orbit fraction gap (Open Item #1, already tracked in the
   go-forward doc, not newly discovered this session).** Random-IC box
   fraction is 7.7% vs. grid's 27.9% at matched orbit count — hypothesized
   to be density-weighted position sampling under-populating large radii
   (low density) relative to grid's deliberate log-uniform radial
   coverage.

Reading SchwarMax (`~/research/SchwarMax/jeans.py`, `docs/LLM_GUIDE.md`
§9) showed a structurally different, more physically complete approach to
both position and velocity sampling for orbit-library initial conditions.
This design adapts that approach into `dynamite/random_ic.py`.

## Goal

Build a genuinely complete phase-space basis for the general-purpose
`ic_generator: random*` capability (not omega-Cen-specific) that closes
both gaps: radial/position coverage comparable to grid's, and rotation
capture that isn't capped by a global scalar knob.

## Non-goals

- Fully matching grid's chi2 or rotation amplitude exactly. Even
  matched-N grid-vs-random comparisons show a persistent 4-6x chi2 gap
  attributed to genuine sampling-noise/coverage-philosophy differences
  (log-uniform deterministic grid vs. continuous random draws) — this
  design targets *meaningfully better* coverage, not parity.
- A full Osipkov-Merritt or otherwise fully general anisotropy solve.
  `anisotropy_b` (the `σ_R²/σ_z²` ratio) remains one global scalar
  assumption, matching SchwarMax's own simplification — a documented
  limitation, not something this design removes.
- Removing or changing the existing `ic_generator: grid` or
  `ic_generator: random` (Agama-kappa) paths. Both remain fully available,
  untouched, byte-for-byte unchanged default behavior — this design is
  purely additive, consistent with this branch's established discipline.
- JAX. This is IC generation — it runs once per model, not per-timestep
  like the orbit integrator — so plain numpy/scipy is sufficient and
  avoids a new dependency. (A separate, unrelated effort is already
  building a JAX orbit *integrator* — `dynamite/jax_orblib/` — this design
  does not depend on or feed into that work.)

## Architecture

A new `ic_generator: random_jeans` option, selected the same way
`ic_generator: random` is today (`orblib_settings.ic_generator`), wired
into `LegacyOrbitLibrary.get_orbit_ics()` alongside the existing branches.

Pipeline per orbit bundle, replacing `sample_seed_points`/
`sample_multi_regime_seeds` for this path only:

1. **Position** — radius drawn from the same log-uniform radial shells
   the grid method already computes (`logrmin`, `logrmax`, `nE`), with
   continuous (non-grid-quantized) random angles on the system's
   intrinsic ellipsoidal shape at each shell. Guarantees radial coverage
   provably matches grid's scheme, addressing Open Item #1 directly.
2. **Velocity, center regime** — a numpy/scipy reimplementation of
   SchwarMax's asymmetric-drift Jeans decomposition
   (`~/research/SchwarMax/jeans.py`'s `get_jeans_moments`), evaluated
   against dynamite's own Agama `potential`/`density` objects (already
   built in `generate_ic_files`), giving each sampled position a
   physically self-consistent `(v_streaming, σ_R, σ_z, σ_φ)` — no global
   `kappa` knob, streaming naturally scales with how much rotation the
   actual potential supports at that position.
3. **Velocity, perturbation regimes** — a small fixed set of scaled
   variants of the center regime (streaming × {0.5, 1.5}, `anisotropy_b` ×
   {0.5, 2.0}), each an equal-share sub-population at the same sampled
   positions, concatenated via the same "equal shares" philosophy
   `sample_multi_regime_seeds` already uses (the sampling primitive
   changes; the equal-share concatenation pattern doesn't). Gives NNLS
   room to correct for the fixed `anisotropy_b` assumption in the center
   regime.
4. **Box orbits** — unchanged. `make_box_seeds` builds them from the new
   tube seed positions exactly as it does today; no changes to box-orbit
   seeding logic itself.

## Config surface

```yaml
orblib_settings:
    ic_generator: random_jeans
    anisotropy_b: 1.0            # sigma_R^2 / sigma_z^2; default = SchwarMax's default
    jeans_perturbation_scales:   # optional; omitted = center-regime-only, no perturbations
        streaming: [0.5, 1.5]
        anisotropy_b: [0.5, 2.0]
    # nE, logrmin, logrmax, nI2, nI3, dithering, random_seed: reused,
    # same meaning as today (radial shell structure + bundle count)
```

`ic_generator_kappa` / `ic_generator_regimes` (belonging to the existing
`ic_generator: random` path) are simply unused under `random_jeans` — no
conflict, no interaction.

## Testing & validation plan

**Fast unit tests** (no Fortran; mirrors `dev_tests/test_random_ic/test_sampling.py`'s pattern):
- Radial-shell position sampler: sampled radii fall within each shell's
  bounds; shell counts are equal; angular distribution's empirical
  covariance matches the system's `(p, q)` ellipsoid shape, not a sphere.
- Jeans-moment solver: verified against a closed-form case (isotropic
  spherical Plummer sphere) — must produce `σ_R = σ_z` and
  `v_streaming ≈ 0` everywhere, confirming the numerical integration
  doesn't introduce spurious rotation/anisotropy where none should exist.
- Perturbation-regime concatenation: equal-share verification, same style
  as the existing `test_sample_multi_regime_seeds_*` tests.

**Slow end-to-end tests** (real Fortran; mirrors
`dev_tests/test_random_ic/test_end_to_end.py`'s pattern):
- Box-orbit fraction: assert `random_jeans`'s box fraction is closer to
  grid's 27.9% than the existing Agama-kappa path's 7.7% — the concrete,
  falsifiable check for Open Item #1.
- Rotation capture: repeat this session's `v_range` comparison against
  `random_jeans` — the bar to clear is meaningfully closing more of the
  814 km/s grid gap than the ~126 km/s ceiling hit by kappa tuning, not
  parity with grid.
- chi2 sanity bound: order-of-magnitude guard, matching existing tests'
  style (not a tight threshold).

## Success criteria

- Box-orbit fraction measurably closer to grid's than the current
  Agama-kappa path's 7.7%.
- Fitted v-range measurably wider than the ~126 km/s ceiling observed
  with kappa tuning (kappa=0.6 and kappa=1.0 both saturated near this
  value).
- Default `ic_generator: grid` and `ic_generator: random` paths remain
  byte-for-byte unchanged (verified the same way this branch already
  verifies it: `git diff master -- dynamite/orblib.py` limited to the
  new additive branch, `git diff master -- legacy_fortran/` empty).
- All new tests pass; existing `dev_tests/test_random_ic/` suite
  (currently 37 fast + 4 slow) unaffected.
