"""Agama-backed orbit initial-condition generation.

Drop-in replacement for the Fortran orbitstart/orbitstart_bar binaries:
produces begin.dat/beginbox.dat in the exact same fixed-width format,
so the unmodified Fortran orbit integrator (orblib/orblibbox) can read
them without any changes.
"""

import numpy as np
import agama

# Column widths matching Fortran format (3I5, 9ES30.10, I4)
_INT_WIDTH = 5
_FLOAT_WIDTH = 30
_FLOAT_PRECISION = 10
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
    if not mantissa.startswith('-'):
        mantissa = mantissa  # keep positive sign implicit, matches fixture (no leading '+')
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


def mge_to_agama_density(mge_pot_data, distance_kpc, inclination_rad):
    """Deproject dynamite's observed MGE into an Agama Density object.

    Parameters
    ----------
    mge_pot_data : structured array with fields 'I' (Lsun/pc^2), 'sigma'
        (arcsec), 'q' (observed axis ratio) -- dynamite's ``stars.mge_pot.data``
    distance_kpc : float -- distance to the system [kpc]
    inclination_rad : float -- inclination angle (dynamite's viewing angle
        theta) [radians]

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
        Sx = sigma_arcsec * arcsec_to_kpc
        Sy = Sx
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


def sample_seed_points(density, potential, n_bundles, box_fraction, beta,
                       random_seed, kappa=None):
    """Sample orbit seed positions and velocities via Agama's native
    Jeans density sampling -- spherical if kappa is None, axisymmetric
    with net rotation if kappa is a nonzero float (Agama's `kappa=1/-1`
    convention for rotation sense).

    **kappa must be exposed, not hardcoded away.** An earlier draft of
    this function assumed dynamite's targets (e.g. omega Centauri) are
    non-rotating and omitted kappa entirely -- omega Cen is in fact a
    well-documented rotating cluster, so any real application of this
    function to it needs kappa set to a nonzero value. This plan's own
    tests still exercise the kappa=None/spherical default, since the
    small synthetic validation config used in Task 8 has no rotation to
    model -- but the parameter itself must exist.

    A `box_fraction` of seeds get vy forced to zero after sampling
    (box-family), matching dynamite's existing a priori box-orbit
    convention -- Agama/Forstand itself has no such split (confirmed:
    no "box" orbit family anywhere in Agama's schwarzlib.py or
    example_forstand.py), this is purely to keep feeding dynamite's
    existing two-Fortran-integrator-binary architecture unchanged.

    Parameters
    ----------
    density : agama.Density -- the combined stellar+halo density to draw
        positions from (same object passed into build_agama_potential)
    potential : agama.Potential -- full potential (stars+halo+BH), used
        by Agama internally to solve the Jeans equations self-
        consistently
    n_bundles : int -- number of distinct orbit bundles to seed
    box_fraction : float in [0, 1) -- fraction seeded as box-family
    beta : float -- velocity anisotropy passed to Agama's Jeans solver
        (0 = isotropic)
    random_seed : int
    kappa : float or None -- rotation sense passed to Agama's Jeans
        solver (None = spherical/no rotation, nonzero = axisymmetric
        with rotation in that sense)

    Returns
    -------
    dict with keys x, y, z, vx, vy, vz, is_box (each shape (n_bundles,))
    """
    agama.setRandomSeed(random_seed)  # Agama has its own RNG (see
                                      # example_forstand.py's agama.setRandomSeed)
    sample_kwargs = dict(potential=potential, beta=beta)
    if kappa is not None:
        sample_kwargs['kappa'] = kappa
    points, _ = density.sample(n_bundles, **sample_kwargs)
    x, y, z, vx, vy, vz = points.T

    rng = np.random.default_rng(random_seed)
    is_box = rng.random(n_bundles) < box_fraction
    vy = np.where(is_box, 0.0, vy)

    return {'x': x, 'y': y, 'z': z, 'vx': vx, 'vy': vy, 'vz': vz,
           'is_box': is_box}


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
    result['vy'] = np.where(result['is_box'], 0.0,
                           result['vy'] + vel_offsets[:, 1] * vel_mag)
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
    assert nE * nI2 * nI3 == n_total, (
        f"header product {nE}*{nI2}*{nI3}={nE*nI2*nI3} != n_total={n_total}"
    )

    r = np.sqrt(seeds['x']**2 + seeds['y']**2 + seeds['z']**2)
    vcirc = np.array([circular_velocity(potential, ri) for ri in r])
    rcirc = r
    tcirc = 2.0 * np.pi * rcirc / np.where(vcirc > 0, vcirc, 1.0)

    with open(path, 'w') as f:
        f.write(f"{nE:12d}{nI2:12d}{nI3:12d}\n")
        for i in range(n_total):
            iE = i // (nI2 * nI3) + 1
            iI2 = (i // nI3) % nI2 + 1
            iI3 = i % nI3 + 1
            line = format_ic_line(
                iE=iE, iI2=iI2, iI3=iI3,
                x=seeds['x'][i], y=seeds['y'][i], z=seeds['z'][i],
                vx=seeds['vx'][i], vy=seeds['vy'][i], vz=seeds['vz'][i],
                rcirc=rcirc[i], tcirc=tcirc[i], vcirc=vcirc[i], noreg=0,
            )
            f.write(line + '\n')
