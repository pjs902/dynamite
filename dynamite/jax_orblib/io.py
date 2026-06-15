# dynamite/jax_orblib/io.py
import numpy as np


def read_ic_file(path: str) -> dict:
    """Parse a begin.dat / beginbox.dat IC file written by orbitstart.

    Format: header line 'nE nI2 nI3', then one line per orbit with
    Fortran format (3I5, 9ES30.10, I4).
    """
    with open(path, 'r') as f:
        header = f.readline().split()
        nE, nI2, nI3 = int(header[0]), int(header[1]), int(header[2])

        iE_list, iI2_list, iI3_list = [], [], []
        x_list, y_list, z_list = [], [], []
        vx_list, vy_list, vz_list = [], [], []
        rcirc_list, tcirc_list, vcirc_list = [], [], []
        noreg_list = []

        for line in f:
            if len(line.strip()) == 0:
                continue
            iE_list.append(int(line[0:5]))
            iI2_list.append(int(line[5:10]))
            iI3_list.append(int(line[10:15]))
            x_list.append(float(line[15:45]))
            y_list.append(float(line[45:75]))
            z_list.append(float(line[75:105]))
            vx_list.append(float(line[105:135]))
            vy_list.append(float(line[135:165]))
            vz_list.append(float(line[165:195]))
            rcirc_list.append(float(line[195:225]))
            tcirc_list.append(float(line[225:255]))
            vcirc_list.append(float(line[255:285]))
            noreg_list.append(int(line[285:289]))

    return {
        'nE': nE, 'nI2': nI2, 'nI3': nI3,
        'iE':    np.array(iE_list,    dtype=np.int32),
        'iI2':   np.array(iI2_list,   dtype=np.int32),
        'iI3':   np.array(iI3_list,   dtype=np.int32),
        'x':     np.array(x_list,     dtype=np.float64),
        'y':     np.array(y_list,     dtype=np.float64),
        'z':     np.array(z_list,     dtype=np.float64),
        'vx':    np.array(vx_list,    dtype=np.float64),
        'vy':    np.array(vy_list,    dtype=np.float64),
        'vz':    np.array(vz_list,    dtype=np.float64),
        'rcirc': np.array(rcirc_list, dtype=np.float64),
        'tcirc': np.array(tcirc_list, dtype=np.float64),
        'vcirc': np.array(vcirc_list, dtype=np.float64),
        'noreg': np.array(noreg_list, dtype=np.int32),
    }


import bz2 as _bz2
import os as _os
from scipy.io import FortranFile


def write_qgrid_file(path, n_orbits, nr, nth, nph, n_dith,
                     r_edges, th_edges, ph_edges, orbits_data):
    """Write orblib_qgrid.dat in Fortran unformatted binary format.

    Matches the format written by integrator_setup_write + output_write in
    orblib_f_new_mirror.f90, so that read_orbit_base() in orblib.py can read it.

    orbits_data : list of dicts with keys:
        iE, iI2, iI3, noreg : int
        orbtypes : (n_dith**3,) int32 array
        qgrid    : (16, nph, nth, nr) float64 array
    """
    with FortranFile(path, 'w') as ff:
        # Header record 1: norb, nE_per_dith, nI2_per_dith, nI3_per_dith, dithering
        # For the JAX path we set nE_per_dith=nI2_per_dith=nI3_per_dith=1
        ff.write_record(np.array([n_orbits, 1, 1, 1, n_dith], dtype=np.int32))
        # Header record 2: grid dimensions [16, nph, nth, nr]
        ff.write_record(np.array([16, nph, nth, nr], dtype=np.int32))
        # Header records 3-5: bin edges
        ff.write_record(np.asarray(r_edges,  dtype=np.float64))
        ff.write_record(np.asarray(th_edges, dtype=np.float64))
        ff.write_record(np.asarray(ph_edges, dtype=np.float64))

        for i, orb in enumerate(orbits_data):
            # Per-orbit record A: orbit_idx (1-based), iE, iI2, iI3, noreg
            ff.write_record(np.array(
                [i + 1, int(orb.get('iE', 1)), int(orb.get('iI2', 1)),
                 int(orb.get('iI3', i + 1)), int(orb.get('noreg', 0))],
                dtype=np.int32,
            ))
            # Per-orbit record B: orbit types (one per dithering sub-orbit)
            ff.write_record(np.asarray(orb['orbtypes'], dtype=np.int32))
            # Per-orbit record C: quadrant_light
            # Python array is (16, nph, nth, nr); Fortran is column-major (nr, nth, nph, 16)
            ql = np.asarray(orb['qgrid'], dtype=np.float64)   # (16, nph, nth, nr)
            ff.write_record(ql.transpose(3, 2, 1, 0).ravel())

        # Footer
        ff.write_record(np.frombuffer(b' ', dtype=np.uint8))


def write_losvd_hist_file(path, n_ap_total, n_vbins, dv, orbits_losvd,
                          n_sample_points_per_orbit=None):
    """Write orblib_losvd_hist.dat in the sparse Fortran binary format.

    orbits_losvd : list of (n_ap_total, n_vbins) float64 arrays, one per orbit.
    The format encodes only the non-zero span of each row to save space.

    n_sample_points_per_orbit : int or None
        Total number of trajectory sample points projected per orbit (including
        points that miss all apertures). This is the denominator used by Fortran:
        Fortran's h_n_stored(ap) accumulates the TOTAL projected count (not just
        the per-aperture count), then normalises all aperture rows by this same
        scalar. If None, falls back to losvd.sum() (hits only), which gives the
        correct relative shape but a slightly different absolute scale.
    """
    n_vhalf = n_vbins // 2
    # Fortran writer uses 1-based k = n_vhalf+1 because its array is 1-indexed.
    # Reader uses nv0 = (bins-1)//2 = n_vhalf (0-based). Our array is 0-based,
    # so we must also use k = n_vhalf to match the reader's nv0.
    k = n_vhalf   # 0-based centre index

    with FortranFile(path, 'w') as ff:
        # Header: mixed record — h_nconstr (int32), nvcube (int32), dvcube (float64)
        # FortranFile.write_record concatenates multiple arrays into one record
        ff.write_record(
            np.array([n_ap_total, n_vhalf], dtype=np.int32),
            np.array([dv], dtype=np.float64),
        )

        for losvd in orbits_losvd:
            losvd = np.asarray(losvd, dtype=np.float64)
            # Normalise ALL aperture rows by the SAME denominator, matching Fortran:
            #   h_n_stored(ap) += tot  (tot = total projected points, same for all aps)
            #   histogram *= 1.0 / h_n_stored(ap)  → same scalar for every row
            # So projected_masses[orbit, ap] = fraction of time orbit spends in ap.
            if n_sample_points_per_orbit is not None:
                total_counts = float(n_sample_points_per_orbit)
            else:
                total_counts = float(losvd.sum())
            if total_counts > 0:
                losvd_norm = losvd / total_counts
            else:
                losvd_norm = losvd

            for ap in range(n_ap_total):
                row = losvd_norm[ap]
                nonzero = np.where(row > 0)[0]
                if len(nonzero) == 0:
                    bout, eout = 0, -1
                else:
                    bout = int(nonzero[0])  - k
                    eout = int(nonzero[-1]) - k
                ff.write_record(np.array([bout, eout], dtype=np.int32))
                if bout <= eout:
                    b_abs = int(nonzero[0])
                    e_abs = int(nonzero[-1])
                    ff.write_record(row[b_abs : e_abs + 1].astype(np.float64))

        # Footer
        ff.write_record(np.frombuffer(b' ', dtype=np.uint8))


def bzip2_file(path):
    """Compress path in-place to path.bz2, remove the original, return path.bz2."""
    bz2_path = path + '.bz2'
    with open(path, 'rb') as f_in, _bz2.open(bz2_path, 'wb') as f_out:
        f_out.write(f_in.read())
    _os.remove(path)
    return bz2_path
