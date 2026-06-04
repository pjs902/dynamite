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
