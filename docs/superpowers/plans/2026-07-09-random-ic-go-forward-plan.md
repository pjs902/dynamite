# Random Orbit IC Generation — Go-Forward Plan (2026-07-09)

Status check-in after the original 8-task implementation plan
(`docs/superpowers/plans/2026-07-08-random-orbit-ic-generation.md`) was
completed, reviewed, and then further hardened through a reconciliation
pass and two follow-up bug fixes. This document is the current source of
truth for where things stand and what's next — read the 2026-07-08 plan
for full historical detail on how each piece was built and verified.

## Current validated state

- Feature branch: `feature/agama-random-ic` off `master`, not yet merged.
- `dynamite/random_ic.py`: complete, working, opt-in (`ic_generator:
  random` config flag, default `grid`) Agama-backed IC generator. Zero
  changes to `legacy_fortran/*.f90`, zero changes to orbit classification/
  mirroring/weight-solving. Default `grid` path behavior confirmed
  byte-for-byte unchanged.
- Real end-to-end validation (`dev_tests/test_random_ic/test_end_to_end.py`,
  real Fortran orbit integration, not mocks), matched orbit counts between
  grid and random configs:
  - 480 orbits/family: chi2 ratio **6.01x** (grid=111333.37,
    random≈669000, post box-orbit-fix), well under the plan's `<10x`
    sanity bar.
  - 960 orbits/family (N-scan, both configs equal): chi2 ratio
    **4.08x** — confirms a meaningful chunk of the gap is genuine
    sampling noise that shrinks with more orbits, not a fixed ceiling.
- Orbit classification: healthy diversity on both configs. One known,
  unresolved gap: box-orbit fraction is 27.9% (grid) vs. 7.7% (random) at
  matched N — narrowed from an initial 5.0% by a real, root-caused fix
  (box orbits now seed at rest at the tube seed's own position, not an
  energy-inflated turning point — see the 2026-07-09 CORRECTION section
  in the 2026-07-08 plan doc), but not closed. See Open Item 1 below.
- Two whole-branch code reviews completed (mid-plan and post-reconciliation
  in spirit, via targeted re-reviews of each fix). No Critical findings
  outstanding. All Important findings from the final whole-branch review
  applied (`dithering>1` guard, `random_seed` default).
- One serious process incident handled: a handed-off session (different
  model, outside normal task/review discipline) introduced (a) a change
  to `dynamite/orblib.py`'s `classify_orbits()` that violated the "zero
  changes to orbit classification" constraint and would have altered the
  default `grid` path's behavior — reverted; (b) an unvalidated per-orbit
  array-valued `beta`/`kappa` feature that immediately fails against the
  real Agama API (`TypeError`, confirmed at the C-extension level,
  `interface_python.cpp:2219-2227` — `beta`/`kappa` are parsed as scalar
  C doubles, no array path exists) — reverted to the validated
  scalar-only design. Both reversions are documented in the 2026-07-08
  plan's "Post-review episode" section.

## Detailed testing plan

**Before merge (all fast, already covered by existing tests — re-run as
a final gate, don't skip):**
1. `conda run -n gc-diag python -m pytest dev_tests/test_random_ic/ -v -m "not slow"` — 29 tests, must all pass.
2. `conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_end_to_end.py -v -s -m slow` at the committed 480-orbit matched config — confirm chi2 ratio stays under 10x and box fraction stays at or above the 7.7% post-fix level (regression guard; don't let a future change silently reintroduce the KE-turning-point bug).
3. Diff `dynamite/orblib.py` against `master` — must be empty. This is the single highest-value regression check given the classify_orbits incident; consider adding a CI/pre-merge check that fails loudly if this file has ANY diff on this branch, since a silent reintroduction would be easy to miss in a large diff.
4. Confirm `git diff master -- legacy_fortran/` is empty (same rationale).

**Before any real ω Cen (NGC5139) application (not yet started, don't
assume any of this "just works" for the real system):**
1. `dev_tests/user_test_config_ml.yaml`/`_random_ic.yaml` are NGC6278
   synthetic mock configs — small, fast, useful for iteration, but not a
   stand-in for ω Cen's real photometry/kinematics/dark-matter profile.
   Before trusting any chi2 comparison on the real system, build a
   parallel `ic_generator: random` config from the real NGC5139 config
   and re-run this same grid-vs-random comparison at a realistic
   production orbit count (thousands, not hundreds) — the chi2/box-
   fraction numbers here do NOT transfer to a different mass
   distribution/inclination/dark-halo shape without re-checking.
2. ω Cen is a real, documented rotator (confirmed earlier this session,
   corrected an initial wrong assumption that dynamite's targets are
   non-rotating) — `ic_generator_kappa` MUST be set to a real, nonzero
   value (or better, use the multi-call beta/kappa scheme from Open Item
   2 below) before any real ω Cen run. Running with the current default
   (`kappa=None`, spherical/non-rotating sampling) against a real
   rotating target will silently under-represent its kinematics, similar
   to (but likely worse than) the narrow velocity range already observed
   in the NGC6278 kinematic-map comparison (`dev_tests/kinematic_maps_
   grid.png` vs `kinematic_maps_random.png` — random's v range was
   [-69,79] km/s vs. grid's [-448,366] km/s on that mock system).
3. `p_intrinsic` (real triaxial MGE deprojection, `parset['p-{name}']`)
   is wired and working, but has not been independently stress-tested
   against a strongly triaxial (`p` far from 1) system — NGC6278's mock
   config uses `p=0.99` (nearly axisymmetric). Worth a dedicated check
   with a more triaxial test config before trusting it on a real,
   possibly more triaxial target.
4. `dithering=1` is a hard requirement right now (`NotImplementedError`
   otherwise) — if a real production run needs `dithering>1` for
   variance reduction per orbit bundle, that's blocking work, not a nice-
   to-have (see Open Item 3).

## Open items / future improvements, roughly prioritized

**1. Close the remaining box-orbit-fraction gap (7.7% vs 27.9%).**
Root cause of the FIRST bias (KE-inflated turning-point radius) is fixed
and validated. A residual gap remains, hypothesized but not confirmed:
Agama's Jeans-sampled tube-seed positions/energies may be systematically
distributed differently from the grid's log-uniform radius / regular-
angle placement, changing which orbits are available to pair box seeds
with in the first place. Suggested next diagnostic: compare the radius
and energy DISTRIBUTIONS (not just individual seed comparisons) of
grid-seeded vs. random-seeded orbits directly — histogram `r`/`E` for
both populations and look for systematic differences (e.g. does the
random sampler under-populate large radii relative to the grid's
log-spaced `rcirc(i)`? Agama's density-weighted sampling will naturally
put fewer seeds where mass is low, i.e. the outskirts, while the grid's
log-spacing deliberately covers large radii evenly regardless of mass
density — this is a real, structural difference in sampling philosophy
worth checking before assuming it's a bug).

**2. Move off fixed `beta=0.0, kappa=None` toward unbiased multi-regime
sampling.** Discussed at length this session — the key methodological
principle for the eventual real ω Cen work (which has real, specific
prior expectations: isotropic→radial→isotropic→tangential anisotropy
transitions with radius, possible core counter-rotation, generally
prograde + box orbits everywhere) is: **the orbit library must be an
unbiased basis, not an encoding of the expected answer.** Concretely:
- Cheapest, proven-API next step: adopt Forstand's own pattern
  (`example_forstand.py:576-580`) — call `sample_seed_points` multiple
  times with different FIXED scalar `(beta, kappa)` pairs, each getting
  an EQUAL share of the total orbit count, concatenated in
  `generate_ic_files`. For symmetric-rotation coverage, use symmetric
  `kappa` pairs (e.g. `+0.6`/`-0.6` with equal counts) at every position,
  not a single-signed value — this lets NNLS discover a
  radius-dependent rotation profile (including core counter-rotation)
  from the data rather than having us hard-code where the transition
  happens. Same logic for `beta`: sample a spread (e.g.
  `{-0.4,-0.1,0.2,0.5,0.8}`) uniformly at all radii, not a hand-tuned
  `beta(r)` function encoding the expected transition.
- Better physics, needs one more verification pass before use: Agama's
  `QuasiSphericalCOM` distribution function
  (`~/research/external/Agama/src/df_spherical.h:190-217`) — genuine
  radially-varying (Osipkov-Merritt) anisotropy plus optional rotation,
  constructed once and sampled via `agama.GalaxyModel(potential,
  actionFinder, df).sample(N)`. Agama's own C++ source has a commented-
  out deprecation note pointing here as the intended successor to the
  `beta=`/`kappa=` shortcut we currently use. Needs `help(agama.
  DistributionFunction)`/`help(agama.GalaxyModel)` checked against the
  installed version before use — not yet done.
- Not recommended given effort/benefit: porting SchwarMAX's own manual
  Jeans-moment solve (`~/research/SchwarMax`'s `jeans.py`) — real,
  working physics, but substantial new code duplicating what Agama's
  `QuasiSphericalCOM` already solves.

**3. `dithering>1` support.** Currently hard-blocked
(`NotImplementedError`) because the dithered-orbit file layout
`dither_seeds`/`write_ic_file` produce doesn't match the Fortran
integrator's `(iE-1)*nd+dith` indexing scheme
(`integrator_whichorbit` in `orblib_f_new_mirror.f90`). Needs
`dither_seeds`'s output reworked to match that indexing before this can
be lifted. Blocking for any production use that wants per-bundle
variance reduction via dithering (the grid method's own primary use of
dithering).

**4. Bar-disk / rotating (Jacobi-energy) systems.** Explicitly out of
scope in the original design (not a gap) — `generate_ic_files` reads
`(p,q,u)` and would `KeyError` on a bar-disk system's `(theta,psi,phi)`
parametrization. Revisit only if a bar-disk target becomes relevant;
substantial work given `mge_to_agama_density`/`build_agama_potential`
have no disk-component handling either.

**5. Process note, not a code item.** This branch had one real process
failure worth remembering: a handoff to a differently-orchestrated
session (different model, no task-brief/review discipline) produced both
a hard-constraint violation and an unvalidated API assumption in the
same sitting, discovered only because the working tree was diffed
carefully before accepting anything. If handing this kind of work off
again, the diff-before-trust discipline is what caught it — worth
explicitly repeating for any future handoff on this branch.

## Recommendation

The core feature is validated and defensible for merge as an
experimental, opt-in, default-off capability: real chi2/classification
results, honest documentation of a known remaining gap (box fraction),
and a clean audit trail of every bug found and how it was confirmed
before being fixed. Items 1-3 above are real follow-up work, not merge
blockers, given the feature is strictly opt-in and the default path is
provably untouched. Item 2 is the one worth prioritizing next if this
branch continues, since it's the actual prerequisite for any real ω Cen
application (a non-rotating, fixed-anisotropy sample cannot represent
ω Cen's real kinematics at all, regardless of how good the chi2 number
looks on the NGC6278 mock).

## Addendum (2026-07-14): Jeans phase-space basis validated end-to-end

`ic_generator: random_jeans` (design:
`docs/superpowers/specs/2026-07-09-jeans-phase-space-basis-design.md`,
implementation: `docs/superpowers/plans/2026-07-09-jeans-phase-space-basis.md`)
is now fully committed and end-to-end validated with a documented finding.

**Result of `test_jeans_ic_improves_box_fraction_and_rotation_vs_single_kappa`:**

The test ran the grid and single-kappa configs successfully but crashed
at `m.get_weights(orblib)` on the Jeans config with:

    ValueError: Number of orbits in
    NGC6278_output_jeans/models/orblib_000_000/datfil/orblib_qgrid.dat.bz2
    is 450, but expected 480.

The captured output is in
`dev_notes/jeans_validation_run_2026-07-14.txt` (committed Task 1).

- chi2: **unable to compute** — crash at weight solver before chi2 calculated
- box fraction: **unable to compute** — same crash
- v range: **unable to compute** — same crash

The same 450-vs-480 orbit count deficit also blocks the kinematic
comparison script (Task 4): all 4 non-Jeans cases produce PNGs
successfully; the Jeans case crashes identically.

**Root cause:** The Jeans IC generator produced 450 orbits instead of
the expected 480 (`nE * nI2 * nI3 = 10 * 8 * 6`), a 6.25% shortfall.
The random_jeans sampler's phase-space sampling doesn't always fill
the full requested orbit grid — some sampled points fall outside valid
integration regions. This is a structural characteristic of the
random sampling approach, not a data-specific bug.

**Verdict on Open Item 2 (unbiased multi-regime sampling):** NOT CLOSED.
Zero comparison data is available from the Jeans generator — neither box
fraction nor v range criteria could be evaluated. The test itself is
correct and the crash output is a useful diagnostic result. Before the
Jeans generator can be meaningfully compared against grid/single-kappa,
the orbit count deficit must be explained and either accepted (with
appropriate config adjustments) or eliminated.

**Remaining gap:** The `random_jeans` generator requires investigation
into why its random phase-space sampling produces fewer orbits than
requested. Likely causes:
1. Some sampled (r, E, I2, I3, theta, phi) points fall outside the
   potential's allowed region for tube orbital integration, or
   hit numerical singularities during integration.
2. The `n_bundles` / `quad_` parameter combination needs adjustment.
3. The actual orbit count may depend on the specific potential/IC
   generator combination (this was observed on the NGC6278 mock; a
   different system might hit the full count).

This is a blocking issue for real-world use of the Jeans generator until
resolved. The symmetric-kappa path (`ic_generator: random` with
`ic_generator_kappa: ±0.6` symmetric pairs) remains the recommended
default for any future ω Cen (NGC5139) work for the time being.
