"""Agama-backed orbit initial-condition generation.

Drop-in replacement for the Fortran orbitstart/orbitstart_bar binaries:
produces begin.dat/beginbox.dat in the exact same fixed-width format,
so the unmodified Fortran orbit integrator (orblib/orblibbox) can read
them without any changes.
"""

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
