# conftest.py — numpy 2.x compatibility shim for astropy <7.x builds
# that reference the removed np.in1d at module load time.
import numpy as np
if not hasattr(np, 'in1d'):
    np.in1d = np.isin
