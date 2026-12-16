"""Merging orbit libraries that were integrated in chunks.

When an orbit library is built by several processes covering disjoint orbit
ranges, each process writes its own output files. This module stitches those
back into the single files the rest of DYNAMITE expects.

Both orbit library streams are sequences of Fortran unformatted records: a
fixed header describing the library, then a body with one group of records per
orbit (``_qgrid.dat``) or per orbit and aperture (``_losvd_hist.dat``), then a
one-byte record closing the file. Chunks cover consecutive, disjoint orbit
ranges written in the same format, so merging is a byte-level operation: keep
the first chunk's header, concatenate every chunk's body in order, and append a
single closing record.

Merged files are byte-identical to the output of a single-process run.
"""

import os
import shutil
import struct

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dynamite import _fast_orblib
from collections.abc import Sequence

ChunkWeights = str | Sequence[float] | np.ndarray | None

# number of Fortran records making up each file's header.
#
# Only the two streams that have a setup writer have a header: qgrid gets
# integrator_setup_write + qgrid_setup_write, and losvd_hist gets
# histogram_setup_write. `output_setup` creates the proper-motion file with
# nothing but `status="new"` ("no setup, just create file"), so orblib_pm_hist
# is pure body -- which is also why `read_orbit_base` guards its one header
# read behind `any(i == 1 for i in hist_dim)` and never skips one on the pm
# file. Zero is therefore a real entry, not a missing one.
HEADER_RECORDS = {'qgrid': 5, 'losvd_hist': 1, 'pm_hist': 0}

# records integrator_write/qgrid_write emit per orbit, and therefore what
# _read_individual_orbit consumes per orbit
QGRID_RECORDS_PER_ORBIT = 3


def header_length(buf, n_records):
    """Byte offset just past the first ``n_records`` Fortran records.

    Parameters
    ----------
    buf : 1d numpy array of uint8
        the file contents
    n_records : int
        number of records making up the header

    Returns
    -------
    int
        offset of the first byte after the header

    Raises
    ------
    ValueError
        if the file is truncated, or a record's leading and trailing length
        markers disagree, which means it is not the expected format.

    """
    pos = 0
    for _ in range(n_records):
        if pos + 4 > buf.nbytes:
            raise ValueError('truncated file while reading the header')
        n = int(np.frombuffer(buf[pos:pos + 4], dtype=np.int32)[0])
        trail = int(np.frombuffer(buf[pos + 4 + n:pos + 8 + n],
                                  dtype=np.int32)[0])
        if trail != n:
            raise ValueError('record length markers disagree '
                             f'({n} vs {trail}) - not an orbit library file?')
        pos += 8 + n
    return pos


def count_records(buf, start, end):
    """Number of Fortran records between two byte offsets.

    Walks the length markers, so the cost is one hop per record rather than one
    per byte.

    Parameters
    ----------
    buf : 1d numpy array of uint8
        the file contents
    start, end : int
        byte offsets bounding the region to walk

    Returns
    -------
    int
        number of records found

    Raises
    ------
    ValueError
        if a record's length markers disagree or a record crosses ``end``,
        either of which means the region is not a whole number of records.

    """
    fast = _fast_orblib.count_records(buf, start, end)
    if fast is not None:
        return fast
    pos, n_records = start, 0
    while pos < end:
        n = int(np.frombuffer(buf[pos:pos + 4], dtype=np.int32)[0])
        if pos + 8 + n > end:
            raise ValueError('a record runs past the end of the body - '
                             'the file is truncated or not an orbit library')
        trail = int(np.frombuffer(buf[pos + 4 + n:pos + 8 + n],
                                  dtype=np.int32)[0])
        if trail != n:
            raise ValueError('record length markers disagree '
                             f'({n} vs {trail}) - not an orbit library file?')
        pos += 8 + n
        n_records += 1
    return n_records


def footer_offset(buf):
    """Byte offset of the one-byte record that closes an orbit library file.

    Every chunk writes this record, so a merged file must carry exactly one of
    them rather than one per chunk. It is located from the file's trailing
    length marker, so this costs nothing on a large file.

    Parameters
    ----------
    buf : 1d numpy array of uint8
        the file contents

    Returns
    -------
    int
        offset of the first byte of the closing record

    Raises
    ------
    ValueError
        if the closing record's length markers disagree.

    """
    if buf.nbytes < 8:
        raise ValueError(f'file is {buf.nbytes} bytes - too short to hold any '
                         'record; the writing process probably died')
    n = int(np.frombuffer(buf[-4:], dtype=np.int32)[0])
    start = buf.nbytes - 8 - n
    if not 0 <= start <= buf.nbytes - 8:
        # a negative start would index from the end of the buffer and could
        # read a plausible-looking marker from unrelated bytes
        raise ValueError(f'trailing record length {n} does not fit in a '
                         f'{buf.nbytes}-byte file - it is truncated')
    lead = int(np.frombuffer(buf[start:start + 4], dtype=np.int32)[0])
    if lead != n:
        raise ValueError('trailing record length markers disagree '
                         f'({lead} vs {n}) - file may be incomplete')
    return start


def merge_files(chunk_files, out_file, kind, n_orbits=None):
    """Concatenate chunk files of one kind into a single orbit library file.

    Parameters
    ----------
    chunk_files : list of string
        the chunks' file names, **in ascending orbit order**
    out_file : string
        file to write
    kind : string
        ``'qgrid'`` or ``'losvd_hist'``, selecting the header length
    n_orbits : int, optional
        total number of orbits. Both the ``qgrid`` header, which records it,
        and the number of orbits actually present in the body are checked
        against it; ignored for other kinds. The default is None.

    Returns
    -------
    string
        ``out_file``

    Raises
    ------
    ValueError
        if the chunks do not together hold ``n_orbits`` orbits.

    """
    # memmap, not np.fromfile: a heap read costs the full merged library in
    # RSS. The framing helpers below touch only a few bytes each.
    bufs = [np.memmap(f, dtype=np.uint8, mode='r') for f in chunk_files]
    head_len = header_length(bufs[0], HEADER_RECORDS[kind])
    header = bytearray(bufs[0][:head_len].tobytes())
    if kind == 'qgrid' and n_orbits is not None:
        # the first record's payload begins at byte 4 and starts with n_orbits.
        # Check rather than overwrite: patching the header only defers the
        # failure to the reader, which then runs off the end of the body.
        written = struct.unpack_from('<i', header, 4)[0]
        if written != n_orbits:
            raise ValueError(
                f'{out_file}: the orbit library header says {written} orbits '
                f'but {n_orbits} were expected - the chunk ranges do not '
                'cover the library')
        # The header alone is not enough: the Fortran writes it from
        # begin.dat, so it states the full library size whatever range the
        # process was asked for. Only counting the bodies catches chunk ranges
        # that are individually valid but do not add up.
        found = sum(count_records(b, header_length(b, HEADER_RECORDS[kind]),
                                  footer_offset(b)) for b in bufs)
        if found != QGRID_RECORDS_PER_ORBIT * n_orbits:
            raise ValueError(
                f'{out_file}: the chunks hold '
                f'{found / QGRID_RECORDS_PER_ORBIT:g} orbits but {n_orbits} '
                'were expected - the chunk ranges do not cover the library')
    ranges = [(header_length(b, HEADER_RECORDS[kind]), footer_offset(b)) for b in bufs]
    footer = bytes(bufs[-1][ranges[-1][1]:])
    for b in bufs:
        b._mmap.close()
    del bufs
    buf_bytes = 8 * 1024 * 1024
    with open(out_file, 'wb', buffering=buf_bytes) as dst:
        dst.write(header)
        for path, (lo, hi) in zip(chunk_files, ranges):
            rem = hi - lo
            if rem <= 0:
                continue
            with open(path, 'rb', buffering=buf_bytes) as src:
                src.seek(lo)
                while rem > 0:
                    chunk = src.read(min(buf_bytes, rem))
                    if not chunk:
                        raise ValueError(
                            f'{out_file}: {path} ended {rem} bytes before its '
                            'framed length - it changed during the merge')
                    dst.write(chunk)
                    rem -= len(chunk)
        dst.write(footer)
    return out_file


def _count_orbclass_entries(path):
    """Whitespace-separated value count of an orbclass file.

    Counted line by line, so memory is bounded by the longest line rather
    than the file (26 MB at p=45000). Counting VALUES rather than bytes or
    lines keeps this independent of the Fortran's field widths and line
    wrapping - only the number of quantities per orbit is contractual.
    """
    with open(path, 'rb') as f:
        return sum(len(line.split()) for line in f)


#: values written per orbit bundle per dithered orbit: the five quantities
#: integrator_moments emits (see analysis.Decomposition's reader, which
#: indexes orbclass[0..4]).
ORBCLASS_VALUES_PER_ORBIT = 5


def merge_orbclass(datfil, fileroot, chunk_tags, n_orbits=None, dithering=None):
    """Concatenate one orbit family's ``orbclass.out`` chunks.

    Unlike the two binary streams this one is text and has no header: the line
    ``integrator_setup_write`` writes to unit 30 is discarded, because
    ``output_setup`` reopens unit 30 with ``status="replace"`` afterwards. So
    the file is nothing but one ``integrator_moments`` block per orbit, and
    merging is a concatenation in ascending orbit order.

    Parameters
    ----------
    datfil : string
        the model's ``datfil`` directory
    fileroot : string
        ``'orblib'`` or ``'orblibbox'``
    chunk_tags : list of string
        per-chunk file name suffixes, in ascending orbit order
    n_orbits : int, optional
        orbit starting points in the library (``nE*nI2*nI3``). Given with
        ``dithering``, the merged file is checked for
        ``5 * dithering**3 * n_orbits`` values before it is installed.
    dithering : int, optional
        see ``n_orbits``.

    Returns
    -------
    string
        the merged file name

    Raises
    ------
    FileNotFoundError
        if any chunk file is missing, naming the first one.
    ValueError
        if the merged file does not hold the expected number of values,
        which means at least one chunk was truncated - an integrator killed
        mid-write leaves a SHORT chunk, not a missing one, so the existence
        check above passes and the short merge would otherwise be installed
        atomically under the final name and look perfectly valid. Nothing
        downstream reads this file until orbit classification runs, so
        without this check the corruption surfaces weeks later, long after
        the library has been used for weight solves.

    """
    parts = [os.path.join(datfil, f'{fileroot}{tag}.dat_orbclass.out')
             for tag in chunk_tags]
    for p in parts:
        if not os.path.isfile(p):
            raise FileNotFoundError(f'missing orbit class chunk: {p}')
    out_file = os.path.join(datfil, f'{fileroot}.dat_orbclass.out')
    # write to a temporary name and rename, so a concurrently evaluated model
    # sharing this library never sees a half-written file
    tmp = f'{out_file}.tmp{os.getpid()}'
    with open(tmp, 'wb') as out:
        for p in parts:
            with open(p, 'rb') as f:
                shutil.copyfileobj(f, out)
    if n_orbits is not None and dithering is not None:
        expected = ORBCLASS_VALUES_PER_ORBIT * int(dithering) ** 3 * int(n_orbits)
        found = _count_orbclass_entries(tmp)
        if found != expected:
            os.remove(tmp)   # never install a short file under the real name
            raise ValueError(
                f'{out_file}: merged orbit class file holds {found} values '
                f'but {expected} were expected '
                f'(5 x dithering^3={dithering ** 3} x n_orbits={n_orbits}) - '
                'at least one chunk is truncated, which happens when an '
                'integrator is killed mid-write. The chunks have been kept; '
                're-run the integration for this library.'
            )
    os.replace(tmp, out_file)
    return out_file


def remove_chunks(datfil, fileroot, chunk_tags,
                  kinds=('qgrid', 'losvd_hist')):
    """Delete one orbit family's chunk files, ignoring any already gone.

    Used to discard a process' chunks when another process has already merged
    the library, so that concurrently evaluated models sharing an orbit library
    do not leave a full extra copy of it on disk.

    Parameters
    ----------
    datfil : string
        the model's ``datfil`` directory
    fileroot : string
        ``'orblib'`` or ``'orblibbox'``
    chunk_tags : list of string
        per-chunk file name suffixes
    kinds : tuple of string, optional
        which output streams to delete. The default is
        ``('qgrid', 'losvd_hist')``.

    """
    for kind in kinds:
        for tag in chunk_tags:
            for suffix in ('', '.tmp'):
                path = os.path.join(
                    datfil, f'{fileroot}{tag}_{kind}.dat{suffix}')
                if os.path.isfile(path):
                    os.remove(path)
    for tag in chunk_tags:
        path = os.path.join(datfil, f'{fileroot}{tag}.dat_orbclass.out')
        if os.path.isfile(path):
            os.remove(path)


def merge_chunks(datfil, fileroot, chunk_tags, n_orbits,
                 kinds=('qgrid', 'losvd_hist'), out_tag='', dithering=None):
    """Merge one orbit family's chunk files, and delete the chunks.

    Parameters
    ----------
    datfil : string
        the model's ``datfil`` directory
    fileroot : string
        ``'orblib'`` or ``'orblibbox'``
    chunk_tags : list of string
        per-chunk file name suffixes, in ascending orbit order, as used when
        the chunks' input files were written
    n_orbits : int
        total number of orbits in the merged library
    kinds : tuple of string, optional
        which output streams to merge. The default is
        ``('qgrid', 'losvd_hist')``.
    out_tag : string, optional
        suffix for the merged file names. Concurrently evaluated models sharing
        an orbit library would otherwise merge into the same file at the same
        time; giving each its own name and renaming afterwards keeps that safe.
        The default is '', i.e. the plain names.

    Returns
    -------
    list of string
        the merged file names

    Raises
    ------
    FileNotFoundError
        if any chunk file is missing, naming the first one.

    """
    kind_parts = []
    for kind in kinds:
        parts = [os.path.join(datfil, f'{fileroot}{tag}_{kind}.dat')
                 for tag in chunk_tags]
        for p in parts:
            if not os.path.isfile(p):
                raise FileNotFoundError(f'missing orbit library chunk: {p}')
        kind_parts.append((kind, parts))
    # Merge all binary streams and orbclass concurrently across threads
    # (file I/O + C record walk release the GIL).
    max_w = min(len(kind_parts) + 1, 2)
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        futs = [
            ex.submit(
                merge_files, parts,
                os.path.join(datfil, f'{fileroot}_{kind}.dat{out_tag}'),
                kind, n_orbits,
            )
            for kind, parts in kind_parts
        ]
        orb_fut = ex.submit(
            merge_orbclass, datfil, fileroot, chunk_tags,
            n_orbits=n_orbits, dithering=dithering,
        )
        merged = [f.result() for f in futs]
        orb_fut.result()
    remove_chunks(datfil, fileroot, chunk_tags, kinds)
    return merged


# Empirical relative CPU cost per energy shell for plunging box orbits in an
# IMBH potential, calibrated from NGC 5139 DR4 30-shell timing & retry profiles
# across M_BH = 3.5e3 - 8.8e4 Msun (2026-12-11):
#   - inner shells (u <= 0.27, shells 1-8): ~3.0x outer cost (~2 retries/orb)
#   - IMBH retry peak (0.27 < u <= 0.54, shells 9-16): ~4.5x outer cost
#     (peaks around shells 9-10 at low M_BH and shells 11-15 at high M_BH)
#   - transition (0.54 < u <= 0.67, shells 17-20): ~2.0x outer cost
#   - outer shells (u > 0.67, shells 21-30): 1.0x baseline
# Stored as (upper_u_fraction, relative_weight) breakpoints in ascending u.
BOX_ENERGY_GRADED_PROFILE = (
    (0.27, 3.0),
    (0.54, 4.5),
    (0.67, 2.0),
    (1.00, 1.0),
)

# Empirical per-shell CPU profile for the C1 cubic / analytic-BH integrator
# with dither-inherited RTOL: nearly flat across all energy shells.
BOX_MILD_GRADED_PROFILE = (
    (0.35, 1.45),
    (0.65, 1.35),
    (1.00, 1.00),
)


def _named_profile_weights(weights: str, n_orbits: int, nE: int | None) -> np.ndarray:
    """:func:`_resolve_orbit_weights` for a named profile (``weights`` a str)."""
    key = weights.strip().lower()
    if key in ("energy_graded", "imbh_box"):
        profile = BOX_ENERGY_GRADED_PROFILE
    elif key in ("mild_graded", "cubic_box"):
        profile = BOX_MILD_GRADED_PROFILE
    else:
        raise ValueError(
            f"Unknown chunk weight profile {weights!r}; expected "
            "'energy_graded', 'imbh_box', 'mild_graded', or a sequence of positive floats."
        )
    # assign each energy shell (or orbit when nE is unknown) its weight
    n_bins = int(nE) if (nE and n_orbits % int(nE) == 0) else n_orbits
    shell_w = np.empty(n_bins, dtype=np.float64)
    for s in range(n_bins):
        u = (s + 0.5) / n_bins
        for u_hi, val in profile:
            if u <= u_hi:
                shell_w[s] = val
                break
        else:
            shell_w[s] = profile[-1][1]
    if n_bins == n_orbits:
        return shell_w
    return np.repeat(shell_w, n_orbits // n_bins)


def _resolve_orbit_weights(n_orbits: int, weights: ChunkWeights, nE: int | None = None) -> np.ndarray:
    """Return a positive float64 weight array of length ``n_orbits``.

    Parameters
    ----------
    n_orbits : int
        total number of orbit starting points.
    weights : None, str, or sequence of float
        ``None`` for uniform weights; ``'energy_graded'`` or ``'imbh_box'``
        for :data:`BOX_ENERGY_GRADED_PROFILE`; or a sequence of positive
        floats (either one per energy shell when ``len == nE`` and ``nE``
        divides ``n_orbits``, one per orbit when ``len == n_orbits``, or
        resampled piecewise-constantly across ``[0, 1]``).
    nE : int, optional
        number of energy shells (outermost loop in ``begin*.dat``).

    Returns
    -------
    numpy.ndarray
        shape ``(n_orbits,)`` positive float64 weights.

    """
    n_orbits = int(n_orbits)
    if weights is None:
        return np.ones(n_orbits, dtype=np.float64)

    if isinstance(weights, str):
        return _named_profile_weights(weights, n_orbits, nE)

    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"Chunk weights must be a non-empty 1-D sequence of finite positive numbers, got {weights!r}.")
    if arr.size == n_orbits:
        return arr.copy()
    if nE and arr.size == int(nE) and n_orbits % int(nE) == 0:
        return np.repeat(arr, n_orbits // int(nE))
    # map arbitrary-length weight sequence across [0, 1)
    idx = np.minimum((np.arange(n_orbits) * arr.size) // n_orbits, arr.size - 1)
    return arr[idx]


def weighted_chunk_bounds(
    n_orbits: int, n_chunks: int, weights: ChunkWeights = None, nE: int | None = None, tag_prefix: str = ""
) -> list[tuple[int, int, str]]:
    """Partition ``1..n_orbits`` into ``n_chunks`` contiguous slices.

    When ``weights is None``, slices have equal orbit counts (differing by at
    most 1), matching the legacy uniform split exactly. When ``weights`` is
    provided, slice boundaries equalize cumulative weight so expensive
    low-energy shells get narrower chunks while preserving strict contiguity
    required by :func:`merge_chunks`.

    Parameters
    ----------
    n_orbits : int
        total number of orbit starting points.
    n_chunks : int
        requested number of chunks (clamped to ``[1, n_orbits]``).
    weights : None, str, or sequence of float, optional
        see :func:`_resolve_orbit_weights`.
    nE : int, optional
        number of energy shells.
    tag_prefix : str, optional
        prefix placed before ``_c{k}`` in each chunk tag.

    Returns
    -------
    list of tuple
        ``(start, number, tag)`` in ascending 1-based orbit order.

    """
    n_orbits = int(n_orbits)
    n_chunks = max(1, min(int(n_chunks), n_orbits))
    if weights is None or n_chunks == 1:
        base, rem = divmod(n_orbits, n_chunks)
        bounds, start = [], 1
        for k in range(n_chunks):
            number = base + (1 if k < rem else 0)
            bounds.append((start, number, f"{tag_prefix}_c{k}"))
            start += number
        return bounds

    w = _resolve_orbit_weights(n_orbits, weights, nE=nE)
    cum = np.cumsum(w)
    total = float(cum[-1])
    bounds: list[tuple[int, int, str]] = []
    prev_end = 0  # 0-based exclusive end of previous chunk
    for k in range(n_chunks):
        if k == n_chunks - 1:
            end = n_orbits
        else:
            target = total * (k + 1) / n_chunks
            cand = int(np.searchsorted(cum, target, side="left")) + 1
            # pick whichever of cand-1 or cand lands closer to target
            if cand > prev_end + 1 and abs(cum[cand - 2] - target) < abs(cum[min(cand - 1, n_orbits - 1)] - target):
                cand -= 1
            # guarantee every chunk has at least 1 orbit and leaves >=1 for each remaining chunk
            lo = prev_end + 1
            hi = n_orbits - (n_chunks - 1 - k)
            end = max(lo, min(cand, hi))
        bounds.append((prev_end + 1, end - prev_end, f"{tag_prefix}_c{k}"))
        prev_end = end
    return bounds


def chunk_costs(
    bounds: Sequence[tuple[int, int, str]], n_orbits: int, weights: ChunkWeights = None, nE: int | None = None
) -> list[float]:
    """Estimate relative CPU cost for each chunk in ``bounds``.

    Used by pooled schedulers to dispatch costliest chunks first (LPT).
    """
    w = _resolve_orbit_weights(n_orbits, weights, nE=nE)
    costs = []
    for start, number, _ in bounds:
        costs.append(float(np.sum(w[start - 1 : start - 1 + number])))
    return costs


def _check_interpolgrid_file(path: str, magic: int, rec2_total: int, ghost_pad: int = 0) -> bool:
    try:
        sz = os.path.getsize(path)
        if sz < 24 + rec2_total + 8:
            return False
        with open(path, "rb") as f:
            r1_len, hdr_magic, d1, d2, d3, r1_end = struct.unpack("<iiiiii", f.read(24))
            if r1_len != 16 or r1_end != 16 or hdr_magic != magic or d1 <= 0 or d2 <= 0 or d3 <= 0:  # noqa: PLR2004  # 16-byte Fortran record 1
                return False
            rec3_bytes = 3 * (d1 + ghost_pad) * (d2 + ghost_pad) * (d3 + ghost_pad) * 8
            expected_sz = 24 + rec2_total + 8 + rec3_bytes
            if sz != expected_sz:
                return False
            f.seek(-4, os.SEEK_END)
            trail = struct.unpack("<i", f.read(4))[0]
            return trail == rec3_bytes
    except (OSError, struct.error):
        return False


def interpolgrid_ready(mod_dir: str) -> bool:
    """Return True iff ``<mod_dir>/interpolgrid_v3`` or ``<mod_dir>/interpolgrid``
    is complete on disk.

    Checks exact byte size and trailing Fortran record marker for both:
      - v3 C2 tricubic B-spline format (``interpolgrid_v3``): magic 315,
        rec2 = 68 B (4+7*8+8), rec3 = ``3 * (nrad+2)*(ntheta+2)*(nphi+2)*8`` B
      - legacy format (``interpolgrid``): magic 3, rec2 = 60 B (4+6*8+8),
        rec3 = ``3 * nphi * ntheta * nrad * 8`` B
    """
    return _check_interpolgrid_file(
        os.path.join(mod_dir, "interpolgrid_v3"), 315, 68, ghost_pad=2
    ) or _check_interpolgrid_file(os.path.join(mod_dir, "interpolgrid"), 3, 60, ghost_pad=0)
