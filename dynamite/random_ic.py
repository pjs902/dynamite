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
