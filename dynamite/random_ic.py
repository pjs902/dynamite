"""Agama-backed orbit initial-condition generation.

Drop-in replacement for the Fortran orbitstart/orbitstart_bar binaries:
produces begin.dat/beginbox.dat in the exact same fixed-width format,
so the unmodified Fortran orbit integrator (orblib/orblibbox) can read
them without any changes.
"""

import numpy as np
import agama
from scipy.optimize import brentq

# Column widths matching Fortran format (3I5, 9ES30.10, I4)
_INT_WIDTH = 5
_FLOAT_WIDTH = 30
_NOREG_WIDTH = 4

_FLOAT_FIELDS = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'rcirc', 'tcirc', 'vcirc')
_INT_FIELDS = ('iE', 'iI2', 'iI3')


def parse_ic_header(header_line):
    """Parse the 'nE nI2 nI3' header line of an IC file.

    Returns
    -------
    (nE, nI2, nI3) : tuple of int
    """
    parts = header_line.split()
    return int(parts[0]), int(parts[1]), int(parts[2])


def _format_fortran_float(value):
    """Format a float as Fortran ES30.10: sign, mantissa, E, exponent sign+2 digits."""
    formatted = f"{value:.10E}"
    mantissa, exponent = formatted.split('E')
    exp_sign = '+' if exponent[0] != '-' else '-'
    exp_digits = exponent.lstrip('+-').zfill(2)
    return f"{mantissa}E{exp_sign}{exp_digits}"


def parse_ic_line(line):
    """Parse one fixed-width IC data line into a dict of field values."""
    pos = 0
    result = {}
    for name in _INT_FIELDS:
        result[name] = int(line[pos:pos + _INT_WIDTH])
        pos += _INT_WIDTH
    for name in _FLOAT_FIELDS:
        result[name] = float(line[pos:pos + _FLOAT_WIDTH])
        pos += _FLOAT_WIDTH
    result['noreg'] = int(line[pos:pos + _NOREG_WIDTH])
    return result


def format_ic_line(iE, iI2, iI3, x, y, z, vx, vy, vz, rcirc, tcirc, vcirc, noreg):
    """Format one IC data line matching Fortran's (3I5, 9ES30.10, I4)."""
    parts = [f"{iE:5d}", f"{iI2:5d}", f"{iI3:5d}"]
    for value in (x, y, z, vx, vy, vz, rcirc, tcirc, vcirc):
        parts.append(f"{_format_fortran_float(value):>{_FLOAT_WIDTH}}")
    parts.append(f"{noreg:{_NOREG_WIDTH}d}")
    return ''.join(parts)


def circular_velocity(potential, r):
    """Circular velocity at radius r [length units] for a spherically-
    averaged potential, via enclosed mass (Agama 1.0.159 has no
    circularVelocity() method).

    v_circ(r) = sqrt(G * M(<r) / r)

    Uses agama.G (not 1) since this project's potentials are built in
    real astronomical units (Msun, kpc-derived length, km/s), where G is
    not 1 -- unlike a toy all-ones unit system.
    """
    return np.sqrt(agama.G * potential.enclosedMass(r) / r)


def _mge_gaussian_to_spheroid_params(mass, Sx, Sy, Sz):
    """One MGE Gaussian component's Agama Density parameters.

    Matches schwarzlib.getDensityParamsMGE: approximates a 3D Gaussian
    via Agama's generic 'Spheroid' density profile with gamma=beta=0,
    alpha=1 (flat core, no outer power-law tail) and a Gaussian-matched
    cutoff (outerCutoffRadius = sqrt(2)*Sx, cutoffStrength=2).
    """
    return dict(
        density='Spheroid',
        axisRatioY=Sy / Sx,
        axisRatioZ=Sz / Sx,
        scaleRadius=1,
        gamma=0,
        beta=0,
        alpha=1,
        outerCutoffRadius=2 ** 0.5 * Sx,
        cutoffStrength=2,
        densityNorm=mass / ((2 * np.pi) ** 1.5 * Sx * Sy * Sz),
    )


def mge_to_agama_density(mge_pot_data, distance_kpc, inclination_rad, ml=1.0,
                          p_intrinsic=1.0):
    """Deproject dynamite's observed MGE into an Agama Density object.

    Parameters
    ----------
    mge_pot_data : structured array with fields 'I' (Lsun/pc^2), 'sigma'
        (arcsec), 'q' (observed axis ratio) -- dynamite's ``stars.mge_pot.data``
    distance_kpc : float -- distance to the system [kpc]
    inclination_rad : float -- inclination angle (dynamite's viewing angle
        theta) [radians]
    ml : float -- mass-to-light ratio, default 1.0. **Found missing by
        Task 8's diagnostic investigation**: dynamite's own
        ``physical_system.py``'s ``get_M_stars_tot`` multiplies stellar
        mass by ``parset['ml']``, but this function's mass formula
        originally didn't -- a real, independently-confirmed bug (not the
        primary driver of Task 8's chi2/classification collapse, but
        wrong regardless and must be fixed).
    p_intrinsic : float -- intrinsic B/A axis ratio (intermediate axis
        scale length relative to major, A). Default 1.0 preserves the
        old axisymmetric (Sx=Sy) behaviour. Set to a value < 1.0 to
        construct a genuinely triaxial MGE (Sy = p_intrinsic * Sx),
        matching dynamite's parset ``p-{name}`` parameter.

    Returns
    -------
    agama.Density
    """
    arcsec_to_kpc = distance_kpc * np.pi / 648000.0
    if 1 - np.min(mge_pot_data['q']) ** 2 > np.sin(inclination_rad) ** 2:
        raise ValueError('Deprojection is impossible for the given '
                         'inclination -- check theta/q consistency.')
    components = []
    for row in mge_pot_data:
        I_row, sigma_arcsec, q_row = row['I'], row['sigma'], row['q']
        I_row = I_row * ml
        Sx = sigma_arcsec * arcsec_to_kpc
        Sy = p_intrinsic * Sx
        Sz = Sx * (1 - (1 - q_row ** 2) / np.sin(inclination_rad) ** 2) ** 0.5
        # mass = 2*pi*I*sigma^2*q (Cappellari 2002's MGE total-luminosity
        # formula), NOT 2*pi*I*q alone -- verified against schwarzlib.py's
        # makeDensityMGE: `2*pi*t[0]*(1000*arcsec2kpc*t[1])**2*t[2]` where
        # t[1] is sigma_arcsec, i.e. the (1000*arcsec_to_kpc*sigma_arcsec)
        # term is squared as a whole, not just the unit-conversion factor.
        mass = 2 * np.pi * I_row * (1000 * Sx) ** 2 * q_row
        components.append(_mge_gaussian_to_spheroid_params(mass, Sx, Sy, Sz))
    return agama.Density(*components)


def build_agama_potential(stellar_density, dh_density, bh_mass, bh_scale):
    """Compose the full Agama Potential: stars + optional dark halo,
    solved via a Multipole expansion, plus an optional BH added directly.

    Parameters
    ----------
    stellar_density : agama.Density (from mge_to_agama_density)
    dh_density : agama.Density or None (from Task 4b's NFW translation)
    bh_mass : float -- BH mass [Msun], 0 to omit
    bh_scale : float -- BH softening/scale radius, should be tiny (e.g. 1e-4
        in the system's length unit) relative to the smallest orbit radii
        of interest -- not a physical size, just numerical softening

    Returns
    -------
    agama.Potential
    """
    combined_density = agama.Density(stellar_density, dh_density) \
        if dh_density is not None else stellar_density
    pot_galaxy = agama.Potential(type='Multipole', density=combined_density,
                                 lmax=8, mmax=0, gridSizeR=25)
    if bh_mass and bh_mass > 0:
        pot_bh = agama.Potential(type='Plummer', mass=bh_mass,
                                 scaleRadius=max(bh_scale, 1e-8))
        return agama.Potential(pot_galaxy, pot_bh)
    return pot_galaxy


def nfw_to_agama_density(rho_c, r_c, rcutoff=None):
    """Build an Agama Density for an NFW halo from dynamite's own
    (rho_c, r_c) parametrization (legacy_fortran/dmpotent.f90's NFW case).

    Note: dynamite's NFW *parset* keys are actually ``c`` (concentration)
    and ``f`` (dark-matter fraction) -- see physical_system.py's NFW class,
    par_names = ['c', 'f']. rho_c and r_c are derived from those (and from
    the system's stellar mass / critical density) inside
    legacy_fortran/dmpotent.f90, not stored directly in the parset. This
    function takes the already-derived (rho_c, r_c) as plain floats;
    whichever caller assembles them from a parset (Task 7) must replicate
    dmpotent.f90's c,f -> rho_c,r_c conversion first.

    Agama's literal `type='NFW'` potential has infinite total mass and
    cannot be used directly for density sampling (`.sample()` needs a
    finite-mass density) -- so this instead builds NFW as a truncated
    `'spheroid'` Density (alpha=1, beta=3, gamma=1, the classic NFW
    power-law slopes), cut off at large radius so the mass converges.
    Verified against Agama's own reference implementation,
    schwarzlib.makeDensityNFWHalo.

    dynamite's NFW density profile is
    rho(r) = rho_c / [(r/r_c)(1+r/r_c)^2],
    which is exactly the density implied by alpha=1, beta=3, gamma=1 in
    Agama's generic Spheroid profile with densityNorm=rho_c and
    scaleRadius=r_c -- no conversion needed for these two parameters, only
    the truncation radius must be chosen.

    Parameters
    ----------
    rho_c : float -- NFW characteristic density [Msun/pc^3]
    r_c : float -- NFW scale radius [pc]
    rcutoff : float or None -- outer truncation radius; default 100*r_c,
        matching Forstand's makeDensityNFWHalo.

    Returns
    -------
    agama.Density
    """
    if rcutoff is None:
        rcutoff = 100 * r_c
    return agama.Density(type='spheroid', alpha=1, beta=3, gamma=1,
                         densitynorm=rho_c, scaleradius=r_c,
                         outercutoffradius=rcutoff)


def sample_seed_points(density, potential, n_bundles, beta,
                       random_seed, kappa=None):
    """Sample orbit seed positions and velocities via Agama's Jeans sampler.

    NOTE: an earlier draft of this function attempted to accept per-orbit
    beta/kappa arrays (to build a phase-space-complete basis library in
    one call, analogous to varying (E,I2,I3) systematically in the
    classic grid scheme). This does NOT work: the installed Agama
    version's ``Density.sample(..., beta=..., kappa=...)`` only accepts
    SCALAR beta/kappa and raises ``TypeError: only length-1 arrays can
    be converted to Python scalars`` on array input -- confirmed by
    running the actual test suite, not assumed. beta/kappa here are
    scalar-only, applied uniformly to the whole sampled batch, matching
    the originally validated Task 5 design. Building a phase-space-
    complete library with varying anisotropy/rotation would need
    multiple scalar-beta/kappa calls to this function, concatenated --
    not attempted in this plan; flagged as a real follow-up idea.

    Parameters
    ----------
    density : agama.Density -- the combined stellar+halo density to draw
        positions from (same object passed into build_agama_potential)
    potential : agama.Potential -- full potential (stars+halo+BH), used
        by Agama internally to solve the Jeans equations self-
        consistently
    n_bundles : int -- number of distinct orbit bundles to seed
    beta : float -- velocity anisotropy passed to Agama's Jeans solver
        (0 = isotropic)
    random_seed : int
    kappa : float or None -- rotation sense passed to Agama's Jeans
        solver (None = spherical/no rotation, nonzero = axisymmetric
        with rotation in that sense)

    Returns
    -------
    dict with keys x, y, z, vx, vy, vz (each shape (n_bundles,))
    """
    agama.setRandomSeed(random_seed)
    sample_kwargs = dict(potential=potential, beta=beta)
    if kappa is not None:
        sample_kwargs['kappa'] = kappa
    points, _ = density.sample(n_bundles, **sample_kwargs)
    x, y, z, vx, vy, vz = points.T

    return {'x': x, 'y': y, 'z': z, 'vx': vx, 'vy': vy, 'vz': vz}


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

    If n_bundles is not evenly divisible by len(regimes), the total
    returned count is (n_bundles // len(regimes)) * len(regimes),
    silently smaller than n_bundles -- callers should choose n_bundles
    as a multiple of len(regimes).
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


_DITHER_POS_SCALE = 0.1   # kpc-equivalent internal-unit spread; adjust to match rcirc scale
_DITHER_VEL_FRAC = 0.05   # fraction of local circular velocity


def dither_seeds(seeds, dithering, random_seed):
    """Expand each seed into dithering**3 nearby realisations.

    Perturbs position on a small, deterministic, zero-centred grid (an
    `dithering`-point linspace per axis, cartesian-producted across x/y/z)
    and velocity by a small random fraction of the seed's own velocity
    magnitude -- matching the "small uniform grid centred on its initial
    6D phase-space coordinates" approach SchwarMAX/Forstand use, rather
    than dynamite's classic heavier per-grid-cell dithering.

    A deterministic (rather than random) position grid is used so that
    `dithering=1` -- a single realisation per seed -- reproduces the
    seed's original position exactly (grid of one point, centred at zero
    offset), instead of introducing spurious jitter when no dithering
    was actually requested.

    Parameters
    ----------
    seeds : dict with keys x, y, z, vx, vy, vz, is_box (each shape (n,))
    dithering : int
    random_seed : int

    Returns
    -------
    dict, same keys, each shape (n * dithering**3,)
    """
    rng = np.random.default_rng(random_seed)
    n = len(seeds['x'])
    n_dith = dithering ** 3

    result = {key: np.repeat(seeds[key], n_dith) for key in seeds}

    if dithering > 1:
        grid_1d = np.linspace(-_DITHER_POS_SCALE, _DITHER_POS_SCALE, dithering)
    else:
        grid_1d = np.array([0.0])
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing='ij')
    offsets_per_seed = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pos_offsets = np.tile(offsets_per_seed, (n, 1))
    result['x'] = result['x'] + pos_offsets[:, 0]
    result['y'] = result['y'] + pos_offsets[:, 1]
    result['z'] = result['z'] + pos_offsets[:, 2]

    vel_mag = np.repeat(
        np.sqrt(seeds['vx']**2 + seeds['vy']**2 + seeds['vz']**2), n_dith,
    )
    vel_mag = np.where(vel_mag > 0, vel_mag, 1.0)  # avoid zero-scale noise
    if dithering > 1:
        vel_offsets = rng.normal(0.0, _DITHER_VEL_FRAC, size=(n * n_dith, 3))
    else:
        vel_offsets = np.zeros((n * n_dith, 3))
    result['vx'] = result['vx'] + vel_offsets[:, 0] * vel_mag
    is_box = result.get('is_box')
    if is_box is not None:
        result['vy'] = np.where(is_box, 0.0,
                               result['vy'] + vel_offsets[:, 1] * vel_mag)
    else:
        result['vy'] = result['vy'] + vel_offsets[:, 1] * vel_mag
    result['vz'] = result['vz'] + vel_offsets[:, 2] * vel_mag

    return result


def write_ic_file(path, seeds, potential, nE, nI2, nI3):
    """Write one IC file (begin.dat or beginbox.dat) in Fortran fixed-width
    format, sequentially grouped so the Fortran integrator's own bundling
    (every dithering**3 consecutive lines = one bundle) lines up correctly.

    Parameters
    ----------
    path : str -- output file path
    seeds : dict with keys x, y, z, vx, vy, vz (post-dithering, each
        shape (n_total,), already in the sequential bundle order
        produced by dither_seeds)
    potential : agama.Potential -- used to compute rcirc/vcirc/tcirc
    nE, nI2, nI3 : int -- header integers; their product must equal
        len(seeds['x'])
    """
    n_total = len(seeds['x'])
    if nE * nI2 * nI3 != n_total:
        raise ValueError(
            f"header product {nE}*{nI2}*{nI3}={nE*nI2*nI3} != n_total={n_total}"
        )

    # r (and vcirc via circular_velocity/enclosedMass) must stay in kpc
    # here -- that's the potential's own internal unit, set up by
    # mge_to_agama_density/nfw_to_agama_density. Only the WRITTEN
    # x/y/z/rcirc need converting to km, which is what the Fortran
    # integrator actually reads. Velocities need no conversion -- Agama's
    # sampled velocities and the Fortran integrator's expected units are
    # both km/s already.
    KM_PER_KPC = 3.0856775814913673e16
    r_kpc = np.sqrt(seeds['x']**2 + seeds['y']**2 + seeds['z']**2)
    vcirc = np.array([circular_velocity(potential, ri) for ri in r_kpc])
    x_km = seeds['x'] * KM_PER_KPC
    y_km = seeds['y'] * KM_PER_KPC
    z_km = seeds['z'] * KM_PER_KPC
    rcirc = r_kpc * KM_PER_KPC
    tcirc = 2.0 * np.pi * rcirc / np.where(vcirc > 0, vcirc, 1.0)

    with open(path, 'w') as f:
        f.write(f"{nE:12d}{nI2:12d}{nI3:12d}\n")
        for i in range(n_total):
            iE = i // (nI2 * nI3) + 1
            iI2 = (i // nI3) % nI2 + 1
            iI3 = i % nI3 + 1
            line = format_ic_line(
                iE=iE, iI2=iI2, iI3=iI3,
                x=x_km[i], y=y_km[i], z=z_km[i],
                vx=seeds['vx'][i], vy=seeds['vy'][i], vz=seeds['vz'][i],
                rcirc=rcirc[i], tcirc=tcirc[i], vcirc=vcirc[i], noreg=0,
            )
            f.write(line + '\n')


def compute_orbit_energy(potential, x, y, z, vx, vy, vz):
    """Total (specific) orbital energy: potential + kinetic, in the
    potential's own units (kpc/km/s-consistent internally -- this value
    is only ever compared to itself, so no unit conversion is needed
    here regardless of what units downstream file-writing uses)."""
    return potential.potential(x, y, z) + 0.5 * (vx**2 + vy**2 + vz**2)


def find_turning_point_radius(potential, direction, energy,
                              r_max_kpc=1e4):
    """Find r such that potential.potential(r*direction) == energy, via
    bisection. For any physically sensible mass distribution (density
    peak at/near the origin, Phi monotonically increasing outward from
    a negative value toward 0 at infinity), and a bound orbit's energy
    (energy < 0), Phi(r=0-ish) <= energy <= Phi(r_max) for a sufficiently
    large r_max, so brentq has a valid bracket.

    Parameters
    ----------
    potential : agama.Potential
    direction : (3,) unit vector
    energy : float -- the orbit's total energy (from compute_orbit_energy)
    r_max_kpc : float -- outer bracket for the root-find; must be large
        enough that potential.potential(r_max_kpc*direction) > energy
        for every orbit energy this system produces -- 1e4 kpc is a very
        generous default for a stellar system.

    Returns
    -------
    float -- turning-point radius
    """
    def f(r):
        pos = r * direction
        return potential.potential(pos[0], pos[1], pos[2]) - energy
    return brentq(f, 1e-8, r_max_kpc)


def make_box_seeds(tube_seeds, potential):
    """Classic Schwarzschild box-orbit seeding: for each tube seed, launch
    a box orbit AT REST at the SAME position as that tube seed, along the
    same direction and radius.

    v=0 at any position trivially has zero angular momentum (L = r x v =
    r x 0 = 0) regardless of what energy that position corresponds to --
    so this still guarantees exactly zero angular momentum at all times
    (L is conserved and starts at zero), exactly like the previous
    turning-point-search recipe, but without the outward bias that
    recipe introduced.

    CORRECTION (2026-07-09, see plan doc dated section): the previous
    version of this function searched for the position where a particle
    AT REST has the same TOTAL energy (potential + kinetic) as its
    paired tube orbit. Since kinetic energy >= 0, that pushed the box
    turning-point radius strictly outward of the tube seed's own radius
    (confirmed: r_turn > r_seed for 100% of a real sampled population,
    mean ratio 2.23x, median 1.36x -- see diagnostic in the plan doc).
    Outer-radius box orbits are more exposed to triaxial-torque-driven
    angular-momentum growth during integration (confirmed: correlation
    of final |L| with seed radius is higher, 0.48 vs 0.18, when using
    the grid-equivalent potential-only radius vs. the old KE-inclusive
    radius), which was root-caused as the reason random-IC box
    classification (5.0%) fell far short of the grid method's (27.9%)
    at matched orbit counts.

    The classic Fortran grid method (legacy_fortran/orbitstart_f.f90)
    never adds a kinetic-energy term to its reference energy for box
    seeding: Epot(i) = ip_potent(rcirc(i)) is potential energy ONLY, at
    a fixed on-axis radius grid, with no KE offset. Using the tube
    seed's own potential energy (i.e. its own position, at rest) instead
    of its total energy reproduces that convention exactly, and by
    construction requires no root-find at all: the turning point of a
    particle at rest with target energy Phi(r_seed) IS r_seed.

    Parameters
    ----------
    tube_seeds : dict with keys x, y, z, vx, vy, vz (output of
        sample_seed_points with box_fraction=0.0) -- only the position
        (not velocity) of each tube seed is used; the box orbit is
        launched from that same position, at rest.
    potential : agama.Potential
        Unused directly (position is reused verbatim, no potential
        evaluation needed), kept as a parameter for interface
        compatibility with callers and tests.

    Returns
    -------
    dict with keys x, y, z, vx, vy, vz, is_box (each shape matching
    tube_seeds -- vx/vy/vz are all zero, is_box is all True)
    """
    n = len(tube_seeds['x'])
    return {
        'x': np.array(tube_seeds['x'], dtype=float),
        'y': np.array(tube_seeds['y'], dtype=float),
        'z': np.array(tube_seeds['z'], dtype=float),
        'vx': np.zeros(n), 'vy': np.zeros(n), 'vz': np.zeros(n),
        'is_box': np.ones(n, dtype=bool),
    }


def generate_ic_files(orblib_instance):
    """Generate begin.dat/beginbox.dat using the Agama-backed sampler.

    Parameters
    ----------
    orblib_instance : dynamite.orblib.OrbitLibrary
        Must already have .stars, .system, .parset, .settings, .mod_dir
        set (true for any OrbitLibrary at the point get_orbit_ics is
        called).
    """
    settings = orblib_instance.settings
    # dithering > 1 is unsupported: the unmodified Fortran integrator's
    # dither-reconstruction (orblib_f_new_mirror.f90's
    # integrator_whichorbit) computes I3 = modulo((orbit-1), nI3/nd)
    # with nd=integrator_dithering; write_ic_file always writes with
    # nI3=1, so nI3/nd becomes integer 0 for nd>1, causing a Fortran
    # divide-by-zero crash (not just mis-seeding). This only works today
    # because the validation config uses dithering=1 (nd=1 makes the
    # modulo arithmetic trivially safe). Found in final whole-branch
    # review; checked here, first, before any Agama/potential work, so
    # it fails fast and cheaply rather than after real computation.
    # Supporting dithering>1 needs dither_seeds' output layout reworked
    # to match the Fortran's (iE-1)*nd+dith indexing scheme.
    if settings['dithering'] > 1:
        raise NotImplementedError(
            "ic_generator: random currently only supports dithering=1. "
            f"Got dithering={settings['dithering']}. The dithered-orbit "
            "file layout dither_seeds/write_ic_file produce isn't "
            "compatible with the Fortran integrator's grid-based dither "
            "reconstruction (integrator_whichorbit in "
            "orblib_f_new_mirror.f90), which would otherwise crash with "
            "a divide-by-zero. Set dithering=1 or use ic_generator: grid."
        )

    from dynamite import physical_system as physys
    stars = orblib_instance.stars
    system = orblib_instance.system
    parset = orblib_instance.parset

    bh = system.get_component_from_class(physys.Plummer)
    dh_list = system.get_all_dark_non_plummer_components()
    if len(dh_list) > 1:
        raise ValueError('Zero or one non-plummer dark component should be '
                         f'present, not {len(dh_list)}.')
    dh_component = dh_list[0] if dh_list else None

    # NOTE: bar/disk systems store viewing angles directly in the parset
    # (theta-/psi-/phi-{name}) rather than via (p,q,u), since
    # BarDiskComponent's par = ['theta', 'psi', 'phi']
    # (physical_system.py:1006), unlike plain TriaxialVisibleComponent's
    # par = ['q', 'p', 'u']. This function only implements the
    # (p, q, u) -> triax_pqu2tpp() path used for non-bar triaxial systems
    # (matching this plan's synthetic validation target); a bar/disk
    # system would KeyError on parset[f'q-{stars.name}'] below. Flagging
    # rather than fixing since no bar/disk-aware density/potential
    # construction exists elsewhere in this module either (e.g.
    # mge_to_agama_density has no disk_pot handling) -- wiring up
    # ic_generator='random' for bar/disk systems is a separate, larger
    # piece of work.
    q = parset[f'q-{stars.name}']
    p = parset[f'p-{stars.name}']
    u = parset[f'u-{stars.name}']
    # triax_pqu2tpp returns theta/psi/phi in DEGREES (physical_system.py
    # explicitly does `* 180/np.pi`) -- found by Task 8's end-to-end run:
    # mge_to_agama_density's inclination_rad expects radians, and passing
    # degrees straight through fails its deprojection sanity check (or,
    # worse, silently produces a wrong deprojection if it happened not to
    # trip that check). Convert before use.
    theta, psi, phi = stars.triax_pqu2tpp(p, q, u)
    theta_rad = np.radians(theta)

    stellar_density = mge_to_agama_density(
        stars.mge_pot.data, distance_kpc=system.distMPc * 1e3,
        inclination_rad=theta_rad, ml=parset['ml'],
        p_intrinsic=p,
    )
    dh_density = None
    if dh_component is not None:
        # Task 4b found: dynamite's NFW component is parametrized by
        # (c, f) -- concentration and dark-matter mass fraction -- NOT
        # (rho_c, r_c) directly. The conversion happens only inside
        # legacy_fortran/dmpotent.f90's dm_setup(), case(1):
        #   rho_c = (200/3) * rho_crit * c^3 / (ln(1+c) - c/(1+c))
        #   r_c = (3 / (800*pi*rho_crit*c^3) * f * M_stars_tot) ** (1/3)
        # replicated here in Python. system.RHO_CRIT (set in
        # config_reader.py:474-475) is numerically identical to the
        # Fortran's rho_crit, in the SAME units (Msun/km^3, r_c in km --
        # confirmed by the Fortran's own print statement) -- NOT the
        # kpc-based units mge_to_agama_density/nfw_to_agama_density use
        # elsewhere in this module. Convert before passing in.
        #
        # Correction vs. the plan brief: dynamite also supports an
        # NFW_m200_c dark-halo class (physical_system.py:1156) whose
        # parset has no 'c-{name}' key at all -- only 'f-{name}' -- with
        # c derived from the m200-c relation via dh.get_c200(system,
        # parset) (see physical_system.py:1172-1197, and the same branch
        # already handled in orblib.py's create_fortran_input_orblib,
        # lines ~206-211). Reading parset[f'c-{dh_component.name}']
        # unconditionally, as the brief's literal code does, would raise
        # a KeyError for any model using NFW_m200_c. Branch on the
        # component class to match the existing Fortran-path precedent.
        if isinstance(dh_component, physys.NFW_m200_c):
            c = dh_component.get_c200(system, parset)
        else:
            c = parset[f'c-{dh_component.name}']
        f = parset[f'f-{dh_component.name}']
        M_stars_tot = stars.get_M_stars_tot(system.distMPc, parset)
        rho_crit_km = system.RHO_CRIT  # Msun/km^3
        rho_c_km = (200.0 / 3.0) * rho_crit_km * c ** 3 \
            / (np.log(1 + c) - c / (1 + c))
        r_c_km = (3.0 / (800.0 * np.pi * rho_crit_km * c ** 3)
                 * f * M_stars_tot) ** (1.0 / 3.0)
        km_per_kpc = 3.0856775814913673e16  # 1 kpc in km
        rho_c_kpc = rho_c_km * km_per_kpc ** 3  # Msun/km^3 -> Msun/kpc^3
        r_c_kpc = r_c_km / km_per_kpc  # km -> kpc
        dh_density = nfw_to_agama_density(rho_c=rho_c_kpc, r_c=r_c_kpc)
    combined_density = agama.Density(stellar_density, dh_density) \
        if dh_density is not None else stellar_density
    potential = build_agama_potential(
        stellar_density=stellar_density,
        dh_density=dh_density,
        bh_mass=parset[f"m-{bh.name}"],
        bh_scale=parset[f"a-{bh.name}"],
    )

    n_bundles = (settings['nE'] * settings['nI2'] * settings['nI3']) \
        // (settings['dithering'] ** 3)
    # random_seed has no default elsewhere in config_reader.py's
    # validation (unlike ic_generator/quad_nr) -- found in final
    # whole-branch review. Default to 4242 (matching this plan's own
    # validation configs) rather than KeyError on a missing setting.
    random_seed = settings.get('random_seed', 4242)
    # kappa=None (spherical, non-rotating) is correct for this plan's
    # small synthetic validation config, but NOT for a real rotating
    # system like omega Centauri -- a production application of this
    # feature to omega Cen needs a nonzero ic_generator_kappa config
    # value here. Not wiring up that config knob in this plan since the
    # validation target doesn't need it; flagging so it isn't silently
    # forgotten.
    kappa = settings.get('ic_generator_kappa', None)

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
    # NOTE: dither_seeds (Task 6, unchanged) adds a small velocity
    # perturbation for dithering>1 that isn't aware box orbits should
    # stay exactly at rest -- for dithering=1 (this plan's validation
    # config) that branch is already a no-op, so it's not exercised
    # here, but a real dithering>1 use would need dither_seeds updated
    # to keep vx=vy=vz=0 for is_box seeds. Flagging as known follow-up,
    # not fixing now since it doesn't affect this validation run.

    dithered_tube = dither_seeds(tube_seeds, settings['dithering'],
                                random_seed)
    dithered_box = dither_seeds(box_seeds, settings['dithering'],
                               random_seed + 1)

    n_tube = len(dithered_tube['x'])
    n_box = len(dithered_box['x'])
    write_ic_file(orblib_instance.mod_dir + 'datfil/begin.dat',
                 dithered_tube, potential, nE=n_tube, nI2=1, nI3=1)
    write_ic_file(orblib_instance.mod_dir + 'datfil/beginbox.dat',
                 dithered_box, potential, nE=n_box, nI2=1, nI3=1)
