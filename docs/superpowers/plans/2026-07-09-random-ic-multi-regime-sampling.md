# Multi-Regime beta/kappa Sampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single fixed `beta=0.0, kappa=None` tube-orbit sampling call in `generate_ic_files` with an opt-in list of `(beta, kappa)` "regimes" sampled in equal shares and concatenated — giving the NNLS weight solver a genuinely unbiased basis (symmetric rotation senses, a spread of anisotropies, present at every position) to discover ω Cen's real kinematic structure from, rather than baking a guessed structure into the sampling.

**Architecture:** A new `sample_multi_regime_seeds(density, potential, n_bundles, regimes, random_seed)` function in `dynamite/random_ic.py` splits `n_bundles` roughly equally across a list of `(beta, kappa)` pairs, calls the already-validated `sample_seed_points` once per regime with a distinct derived seed, and concatenates the resulting seed dicts. `generate_ic_files` reads an optional `orblib_settings.ic_generator_regimes` config list; when absent, it falls back to exactly the current single-regime call (`beta=0.0`, `kappa=settings.get('ic_generator_kappa', None)`), so the validated default behavior (chi2 6.01x/4.08x at 480/960 orbits) is provably unchanged unless a user opts in.

**Tech Stack:** Python 3, NumPy, Agama (already installed in `gc-diag` conda env), pytest. No new dependencies.

## Global Constraints

- Zero changes to any `legacy_fortran/*.f90` file.
- Zero changes to `dynamite/orblib.py`'s orbit classification (`classify_orbits`) — this branch already had one incident where a differently-orchestrated session violated this; treat any diff to that file during this plan's execution as an automatic failure requiring investigation before proceeding.
- Default behavior (no `ic_generator_regimes` set in a config) must be byte-for-byte unchanged from the currently-validated single-regime path — re-running the existing 480-orbit end-to-end test with an unmodified config must reproduce chi2_grid=111333.37 exactly (grid path untouched) and the same random-IC result within normal run-to-run noise (random path must take the identical code path when `ic_generator_regimes` is absent).
- Each regime gets an **equal** share of `n_bundles` (not weighted toward any expected physical answer) — this is the core methodological requirement, not a style preference; a reviewer should reject unequal default weighting.
- `dithering=1` remains the only supported value (existing `NotImplementedError` guard in `generate_ic_files` is untouched, out of scope for this plan).

---

## File Structure

```
dynamite/random_ic.py                                            modify
dev_tests/test_random_ic/test_sampling.py                        modify
dev_tests/test_random_ic/test_orblib_wiring.py                   modify
dev_tests/user_test_config_ml_random_ic_multiregime.yaml         create
```

**Interface contract:**
- **Consumes:** `sample_seed_points(density, potential, n_bundles, beta, random_seed, kappa=None) -> dict` (Task 5, already implemented/validated — do not modify its signature or behavior).
- **Produces:** `sample_multi_regime_seeds(density, potential, n_bundles, regimes, random_seed) -> dict` with the same keys as `sample_seed_points` (`x, y, z, vx, vy, vz`), each shape `(n_bundles,)`. `regimes` is a list of `(beta, kappa)` tuples, `kappa` may be `None` per-tuple.

---

## Task 1: `sample_multi_regime_seeds`

**Files:**
- Modify: `dynamite/random_ic.py` (append after `sample_seed_points`, before `_DITHER_POS_SCALE`)
- Test: `dev_tests/test_random_ic/test_sampling.py`

**Interfaces:**
- Consumes: `sample_seed_points(density, potential, n_bundles, beta, random_seed, kappa=None) -> dict`
- Produces: `sample_multi_regime_seeds(density, potential, n_bundles, regimes, random_seed) -> dict`

- [ ] **Step 1: Write the failing tests**

```python
# append to dev_tests/test_random_ic/test_sampling.py

def test_sample_multi_regime_seeds_equal_shares():
    """n_bundles must be split into EQUAL shares across regimes -- this
    is the core unbiasedness requirement, not a style choice."""
    from dynamite.random_ic import sample_multi_regime_seeds
    density, potential = _test_density_and_potential()
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    seeds = sample_multi_regime_seeds(density, potential, n_bundles=99,
                                      regimes=regimes, random_seed=42)
    for key in ('x', 'y', 'z', 'vx', 'vy', 'vz'):
        assert seeds[key].shape == (99,)
    assert np.all(np.isfinite(seeds['x']))
    assert np.all(np.isfinite(seeds['vx']))


def test_sample_multi_regime_seeds_uses_each_regime(monkeypatch):
    """Every (beta, kappa) pair in regimes must actually reach
    sample_seed_points -- regression test against a silent no-op regime
    list (e.g. always using regimes[0])."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    calls = []
    original = random_ic.sample_seed_points

    def spy(density_arg, potential_arg, n_bundles, beta, random_seed,
           kappa=None):
        calls.append((beta, kappa, n_bundles))
        return original(density_arg, potential_arg, n_bundles, beta,
                        random_seed, kappa=kappa)

    monkeypatch.setattr(random_ic, 'sample_seed_points', spy)
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    random_ic.sample_multi_regime_seeds(density, potential, n_bundles=90,
                                        regimes=regimes, random_seed=42)
    assert len(calls) == 3
    seen_regimes = [(c[0], c[1]) for c in calls]
    assert seen_regimes == regimes


def test_sample_multi_regime_seeds_equal_share_counts(monkeypatch):
    """Each regime's n_bundles argument must be equal (not weighted)."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    calls = []
    original = random_ic.sample_seed_points

    def spy(density_arg, potential_arg, n_bundles, beta, random_seed,
           kappa=None):
        calls.append(n_bundles)
        return original(density_arg, potential_arg, n_bundles, beta,
                        random_seed, kappa=kappa)

    monkeypatch.setattr(random_ic, 'sample_seed_points', spy)
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    random_ic.sample_multi_regime_seeds(density, potential, n_bundles=90,
                                        regimes=regimes, random_seed=42)
    assert calls == [30, 30, 30]


def test_sample_multi_regime_seeds_single_regime_matches_direct_call():
    """A single-element regime list must reproduce sample_seed_points's
    own output exactly (same seed) -- proves the multi-regime function
    is a strict superset of the existing validated behavior, not a
    different code path that happens to agree."""
    from dynamite.random_ic import sample_seed_points, sample_multi_regime_seeds
    density, potential = _test_density_and_potential()
    direct = sample_seed_points(density, potential, n_bundles=50,
                                beta=0.0, random_seed=42, kappa=None)
    via_multi = sample_multi_regime_seeds(density, potential, n_bundles=50,
                                          regimes=[(0.0, None)],
                                          random_seed=42)
    np.testing.assert_array_equal(direct['x'], via_multi['x'])
    np.testing.assert_array_equal(direct['vx'], via_multi['vx'])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_sampling.py -k multi_regime -v
```
Expected: `ImportError` — `sample_multi_regime_seeds` doesn't exist yet.

- [ ] **Step 3: Implement `sample_multi_regime_seeds`**

```python
# append to dynamite/random_ic.py, after sample_seed_points

def sample_multi_regime_seeds(density, potential, n_bundles, regimes,
                              random_seed):
    """Sample orbit seeds from multiple (beta, kappa) regimes in EQUAL
    shares, concatenated into one pool.

    This is the mechanism for building an unbiased phase-space basis:
    the orbit library must contain genuinely different anisotropy/
    rotation regimes (e.g. symmetric +kappa/-kappa pairs, a spread of
    beta values) so the NNLS weight solver can discover a system's real
    radial anisotropy and rotation profile from the data, rather than
    having that structure hard-coded into the sampling. Equal shares
    per regime are load-bearing, not a style choice -- weighting
    regimes toward an expected answer defeats the point.

    Matches Forstand's own pattern (example_forstand.py:576-580: two
    separate scalar-beta/kappa density.sample() calls concatenated),
    generalised from 2 fixed regimes to an arbitrary list.

    Parameters
    ----------
    density : agama.Density
    potential : agama.Potential
    n_bundles : int -- total seeds across all regimes combined
    regimes : list of (beta, kappa) tuples -- kappa may be None per tuple
    random_seed : int -- base seed; each regime gets a distinct derived
        seed (random_seed + regime_index) so regimes don't sample
        identical underlying random streams

    Returns
    -------
    dict with keys x, y, z, vx, vy, vz (each shape (n_bundles,), or
    (n_regimes * (n_bundles // n_regimes),) if n_bundles doesn't divide
    evenly -- see note below)
    """
    n_regimes = len(regimes)
    share = n_bundles // n_regimes
    seed_lists = {key: [] for key in ('x', 'y', 'z', 'vx', 'vy', 'vz')}
    for i, (beta, kappa) in enumerate(regimes):
        regime_seeds = sample_seed_points(
            density, potential, share, beta,
            random_seed=random_seed + i, kappa=kappa,
        )
        for key in seed_lists:
            seed_lists[key].append(regime_seeds[key])
    return {key: np.concatenate(arrays) for key, arrays in seed_lists.items()}
```

> **Note on `n_bundles // n_regimes` truncation:** if `n_bundles` isn't
> exactly divisible by `len(regimes)`, this silently produces fewer
> total seeds than `n_bundles` (e.g. 90 bundles / 4 regimes = 22 each =
> 88 total, not 90). This is acceptable for this plan's scope (the
> caller in Task 2 controls both values and will choose a divisible
> combination), but is worth a one-line docstring caveat rather than
> silently losing 2 orbits without explanation -- add this sentence to
> the docstring's Returns section: "If n_bundles is not evenly
> divisible by len(regimes), the total returned count is
> (n_bundles // len(regimes)) * len(regimes), silently smaller than
> n_bundles — callers should choose n_bundles as a multiple of
> len(regimes)."

- [ ] **Step 4: Run tests**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_sampling.py -k multi_regime -v
```
Expected: all 4 PASS.

- [ ] **Step 5: Commit**

```bash
git add dynamite/random_ic.py dev_tests/test_random_ic/test_sampling.py
git commit -m "feat(random-ic): add sample_multi_regime_seeds for unbiased beta/kappa coverage"
```

---

## Task 2: Wire into `generate_ic_files` via optional `ic_generator_regimes` setting

**Files:**
- Modify: `dynamite/random_ic.py:614-640` (the `n_bundles`/`kappa`/`tube_seeds` block in `generate_ic_files`)
- Test: `dev_tests/test_random_ic/test_orblib_wiring.py`

**Interfaces:**
- Consumes: `sample_multi_regime_seeds` (Task 1), `sample_seed_points` (existing).
- Produces: `generate_ic_files` now reads `settings.get('ic_generator_regimes', None)` — a list of `[beta, kappa]` pairs (YAML-friendly 2-element lists, not tuples) or `None`.

- [ ] **Step 1: Write the failing tests**

```python
# append to dev_tests/test_random_ic/test_orblib_wiring.py

def test_generate_ic_files_default_regime_matches_single_call(monkeypatch):
    """Without ic_generator_regimes set, generate_ic_files must call
    sample_seed_points directly (NOT sample_multi_regime_seeds) with
    beta=0.0 -- proves the default path is unchanged from the validated
    baseline, not merely equivalent via a length-1 regime list (a
    length-1 multi-regime call would work identically in practice, but
    this test locks down that the code PATH itself didn't change, so
    the "provably unchanged" claim in the plan's Global Constraints is
    literally true, not just behaviorally similar)."""
    import dynamite.random_ic as random_ic
    from unittest.mock import MagicMock, patch

    calls = {'single': 0, 'multi': 0}

    def fake_single(*a, **kw):
        calls['single'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_multi(*a, **kw):
        calls['multi'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    fake_orblib = MagicMock()
    fake_orblib.settings = {'dithering': 1, 'nE': 1, 'nI2': 1, 'nI3': 2,
                            'random_seed': 42}
    # (remaining fake_orblib attributes as needed by generate_ic_files --
    # see existing test_get_orbit_ics_calls_random_ic_when_configured for
    # the pattern this test extends)

    with patch.object(random_ic, 'sample_seed_points', side_effect=fake_single):
        with patch.object(random_ic, 'sample_multi_regime_seeds', side_effect=fake_multi):
            with patch.object(random_ic, 'make_box_seeds',
                              return_value={k: np.zeros(2) for k in
                                          ('x', 'y', 'z', 'vx', 'vy', 'vz', 'is_box')}):
                with patch.object(random_ic, 'mge_to_agama_density'), \
                     patch.object(random_ic, 'build_agama_potential'), \
                     patch.object(random_ic, 'write_ic_file'):
                    try:
                        random_ic.generate_ic_files(fake_orblib)
                    except Exception:
                        pass  # incomplete mock chain is fine; we only
                              # care whether single vs multi was reached
    assert calls['single'] >= 1
    assert calls['multi'] == 0


def test_generate_ic_files_with_regimes_calls_multi_regime(monkeypatch):
    """With ic_generator_regimes set, generate_ic_files must call
    sample_multi_regime_seeds instead of sample_seed_points directly."""
    import dynamite.random_ic as random_ic
    from unittest.mock import MagicMock, patch

    calls = {'single': 0, 'multi': 0}

    def fake_single(*a, **kw):
        calls['single'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_multi(*a, **kw):
        calls['multi'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    fake_orblib = MagicMock()
    fake_orblib.settings = {
        'dithering': 1, 'nE': 1, 'nI2': 1, 'nI3': 2, 'random_seed': 42,
        'ic_generator_regimes': [[0.0, None], [0.3, 0.6], [0.3, -0.6]],
    }

    with patch.object(random_ic, 'sample_seed_points', side_effect=fake_single):
        with patch.object(random_ic, 'sample_multi_regime_seeds', side_effect=fake_multi):
            with patch.object(random_ic, 'make_box_seeds',
                              return_value={k: np.zeros(2) for k in
                                          ('x', 'y', 'z', 'vx', 'vy', 'vz', 'is_box')}):
                with patch.object(random_ic, 'mge_to_agama_density'), \
                     patch.object(random_ic, 'build_agama_potential'), \
                     patch.object(random_ic, 'write_ic_file'):
                    try:
                        random_ic.generate_ic_files(fake_orblib)
                    except Exception:
                        pass
    assert calls['multi'] >= 1
    assert calls['single'] == 0
```

> These two tests mock heavily since `generate_ic_files` does real MGE/
> potential construction before reaching the sampling call — the
> `try/except Exception: pass` around the call is intentional: the mock
> chain isn't complete enough to run the function to full completion
> (that's what the real end-to-end test in Task 3 is for), we only need
> to observe WHICH sampling function got reached before something else
> in the incomplete mock chain raises. If this turns out too fragile in
> practice (e.g. the exception happens before reaching the sampling
> call at all, making both assertions trivially pass with 0 calls each),
> extend the mock chain (`stars`, `system`, `parset` attributes on
> `fake_orblib`) following the existing pattern in
> `test_get_orbit_ics_calls_random_ic_when_configured` until the
> sampling call is actually reached — do not accept a test that passes
> vacuously.

- [ ] **Step 2: Run tests to verify they fail**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_orblib_wiring.py -k regime -v
```
Expected: FAIL — `generate_ic_files` doesn't branch on `ic_generator_regimes` yet, so both tests see `calls['single'] == 0` and `calls['multi'] == 0`.

- [ ] **Step 3: Branch in `generate_ic_files`**

Replace the block at `dynamite/random_ic.py:630-639` (the comment plus
`tube_seeds = sample_seed_points(...)` call):

```python
    # dynamite's grid-based ICs write the FULL nE*nI2*nI3 count into BOTH
    # begin.dat and beginbox.dat independently (confirmed against real
    # fixture files: both files have identical line counts) -- every
    # grid point gets both a tube orbit and a box orbit. Box_family
    # seeds are built separately via make_box_seeds (from rest at
    # turning points, matching the classic Schwarzschild recipe), so we
    # only request the non-box (tube) pool here.
    #
    # ic_generator_regimes is optional and additive: when absent, this
    # takes the exact same code path (single sample_seed_points call,
    # beta=0.0) already validated at chi2 ratio 6.01x/4.08x (480/960
    # orbits) -- default behavior is provably unchanged, not merely
    # behaviorally similar via a length-1 regime list. When present, it
    # must be a list of [beta, kappa] pairs (kappa may be null/None per
    # pair), each getting an EQUAL share of n_bundles -- see
    # sample_multi_regime_seeds's docstring for why equal shares matter.
    regimes = settings.get('ic_generator_regimes', None)
    if regimes is not None:
        tube_seeds = sample_multi_regime_seeds(
            combined_density, potential, n_bundles,
            regimes=[tuple(r) for r in regimes],
            random_seed=random_seed,
        )
    else:
        tube_seeds = sample_seed_points(combined_density, potential,
                                        n_bundles, beta=0.0,
                                        random_seed=random_seed,
                                        kappa=kappa)
    box_seeds = make_box_seeds(tube_seeds, potential)
```

- [ ] **Step 4: Run tests**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_orblib_wiring.py -v
```
Expected: all PASS, including the two new regime tests and the existing
`test_get_orbit_ics_calls_random_ic_when_configured`,
`test_get_orbit_ics_calls_fortran_when_grid`,
`test_generate_ic_files_raises_on_dithering_gt_1`.

- [ ] **Step 5: Run the full non-slow suite to confirm no regressions**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/ -v -m "not slow"
```
Expected: all PASS (33 tests: the prior 29 plus the 4 new ones from
Tasks 1-2).

- [ ] **Step 6: Commit**

```bash
git add dynamite/random_ic.py dev_tests/test_random_ic/test_orblib_wiring.py
git commit -m "feat(random-ic): wire optional ic_generator_regimes into generate_ic_files"
```

---

## Task 3: End-to-end validation with a symmetric regime list

**Files:**
- Create: `dev_tests/user_test_config_ml_random_ic_multiregime.yaml`
- Modify: `dev_tests/test_random_ic/test_end_to_end.py`

**Interfaces:**
- Consumes: everything from Tasks 1-2, plus the existing `dev_tests/user_test_config_ml.yaml` (grid baseline, unchanged) and `dev_tests/user_test_config_ml_random_ic.yaml` (single-regime random, unchanged, still the primary validated config).

- [ ] **Step 1: Create the multi-regime test config**

```bash
cp dev_tests/user_test_config_ml_random_ic.yaml \
   dev_tests/user_test_config_ml_random_ic_multiregime.yaml
```

Edit `dev_tests/user_test_config_ml_random_ic_multiregime.yaml`'s
`orblib_settings` block: keep `nE: 10, nI2: 8, nI3: 6, dithering: 1`
identical to the other two configs (fair comparison), and add:

```yaml
    ic_generator_regimes:
        - [0.0, null]
        - [0.3, 0.6]
        - [0.3, -0.6]
```

This is a 3-regime spread: one isotropic/non-rotating baseline regime
(matching the current validated default), plus a symmetric
prograde/retrograde pair at mild radial anisotropy (`beta=0.3`) —
deliberately small and simple for this plan's scope (proving the
mechanism works end-to-end), not the full production regime list from
the go-forward plan's Open Item 2 (that's a separate, later tuning
decision once this mechanism is proven).

Also set `nE: 12, nI2: 8, nI3: 6` (576 total, divisible by 3 regimes
evenly: 576/3=192 per regime) instead of `nE: 10` (480, NOT evenly
divisible by 3) — `sample_multi_regime_seeds` truncates silently on
non-divisible counts (see Task 1's note), so use a orbit count that
divides evenly by the regime count in this specific config. Apply this
same `nE: 12` change to a COPY of the grid config too, so the
comparison stays apples-to-apples:

```bash
cp dev_tests/user_test_config_ml.yaml \
   dev_tests/user_test_config_ml_multiregime_grid_baseline.yaml
```

Edit that copy's `orblib_settings.nE` from `10` to `12` to match (576
orbits, grid path, no `ic_generator_regimes` key at all since grid
ignores it entirely).

- [ ] **Step 2: Write the end-to-end multi-regime test**

```python
# append to dev_tests/test_random_ic/test_end_to_end.py

@pytest.mark.slow
def test_multi_regime_produces_valid_orbit_library_and_comparable_chi2():
    """Runs the 3-regime symmetric beta/kappa config end to end (real
    Fortran integration) and checks: (a) it doesn't crash, (b) orbit
    classification shows healthy diversity (not everything chaotic),
    (c) chi2 stays in the same order of magnitude as the single-regime
    baseline (this is a mechanism-works check, not a claim that
    multi-regime sampling is BETTER on this synthetic NGC6278 mock --
    the real motivation is ω Cen's rotation/anisotropy structure, which
    this mock system doesn't have; a chi2 regression here would still
    be worth investigating, but a chi2 IMPROVEMENT isn't expected or
    required for this test to pass)."""
    import os
    from dynamite import config_reader

    config_dir = os.path.dirname(os.path.dirname(__file__))
    grid_config = os.path.join(
        config_dir, 'user_test_config_ml_multiregime_grid_baseline.yaml')
    multiregime_config = os.path.join(
        config_dir, 'user_test_config_ml_random_ic_multiregime.yaml')

    c_grid = config_reader.Configuration(grid_config,
                                         reset_existing_output=True)
    c_multi = config_reader.Configuration(multiregime_config,
                                          reset_existing_output=True)

    parset_grid = c_grid.parspace.get_parset()
    parset_multi = c_multi.parspace.get_parset()

    from dynamite import model as dyn_model
    model_grid = dyn_model.Model(config=c_grid, parset=parset_grid)
    model_multi = dyn_model.Model(config=c_multi, parset=parset_multi)
    model_multi.setup_directories()

    orblib_grid = model_grid.get_orblib()
    orblib_multi = model_multi.get_orblib()
    model_grid.get_weights(orblib_grid)
    model_multi.get_weights(orblib_multi)

    chi2_grid = model_grid.chi2
    chi2_multi = model_multi.chi2
    print(f'chi2_grid={chi2_grid}, chi2_multiregime={chi2_multi}')

    assert np.isfinite(chi2_multi)
    assert chi2_multi < 20 * chi2_grid, (
        f"multi-regime chi2 ({chi2_multi}) is more than 20x grid chi2 "
        f"({chi2_grid}) -- investigate before trusting this mechanism, "
        "even though this test isn't claiming multi-regime should beat "
        "the single-regime baseline on this non-rotating mock system"
    )
```

- [ ] **Step 3: Run the test**

```bash
conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_end_to_end.py -v -s -m slow -k multi_regime
```
Wait for real completion (real Fortran orbit integration, ~576 orbits x
2 families — budget a few minutes, same order as the existing 480-orbit
validated run). Do not background this and return before it finishes.

Expected: PASS. Report the actual `chi2_grid`/`chi2_multiregime` printed
values regardless of pass/fail — this is a real proof point for the
go-forward plan's Open Item 2, not just a pass/fail gate.

- [ ] **Step 4: Commit**

```bash
git add dev_tests/user_test_config_ml_random_ic_multiregime.yaml \
        dev_tests/user_test_config_ml_multiregime_grid_baseline.yaml \
        dev_tests/test_random_ic/test_end_to_end.py
git commit -m "test(random-ic): end-to-end validation of multi-regime beta/kappa sampling"
```

---

## Plan self-review notes

- **Spec coverage:** Task 1 implements the core mechanism (`sample_multi_regime_seeds`) with the equal-shares requirement enforced and tested directly (`test_sample_multi_regime_seeds_equal_share_counts`). Task 2 wires it in as strictly opt-in, with a dedicated test proving the default path is unchanged (`test_generate_ic_files_default_regime_matches_single_call`), matching the Global Constraints section's "provably unchanged" requirement literally, not just behaviorally. Task 3 proves the mechanism end-to-end with real Fortran integration.
- **Placeholder scan:** no TBD/TODO; the `n_bundles // n_regimes` truncation caveat is an explicit, documented limitation with a concrete workaround (choose a divisible count), not a vague "handle edge cases" placeholder.
- **Type consistency:** `sample_multi_regime_seeds`'s `regimes` parameter is a list of `(beta, kappa)` tuples in Task 1's direct-call tests, but YAML naturally produces lists of 2-element lists (`[0.0, null]`), not tuples — Task 2's wiring code explicitly converts (`[tuple(r) for r in regimes]`) before calling, so this mismatch is handled at the one integration point, not silently assumed away.
- **Known follow-up, correctly out of scope:** the actual production regime list (informed by ω Cen's real expected isotropic→radial→isotropic→tangential transition and core counter-rotation, per the go-forward plan's Open Item 2 discussion) is NOT decided by this plan — Task 3's 3-regime list is a minimal proof-of-mechanism set, not a tuned production choice. Tuning the real regime list (how many regimes, what beta/kappa spread) against real ω Cen data is separate, later work.
