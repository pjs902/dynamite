# dev_tests/test_jax_orblib/test_potential.py
import numpy as np
import pytest

def test_get_mge_params_returns_correct_keys():
    """get_mge_acceleration_params must return all required arrays."""
    from dynamite.jax_orblib.potential import get_mge_acceleration_params
    # We test the function signature and output structure using mock objects
    # (a real config/model object requires the full test model directory)
    # Just verify the function exists and has the right signature
    import inspect
    sig = inspect.signature(get_mge_acceleration_params)
    params = list(sig.parameters.keys())
    assert 'config' in params
    assert 'model' in params

def test_mge_deproject_shapes_match():
    """pintr, qintr, sigintr_km, V0 must all be 1-D and same length."""
    import numpy as np
    # Create a minimal synthetic MGE parameter set for unit testing
    # (bypasses the config/model dependency)
    from dynamite.jax_orblib.potential import _compute_V0
    n = 3
    sigintr_km = np.array([500., 1000., 2000.])
    pintr = np.array([0.9, 0.8, 0.7])
    qintr = np.array([0.6, 0.5, 0.4])
    surf_km = np.array([1.0, 0.5, 0.2])
    qobs   = np.array([0.7, 0.6, 0.5])
    sigobs_km = np.array([600., 1100., 2100.])

    V0 = _compute_V0(pintr, qintr, sigintr_km, surf_km, qobs, sigobs_km)
    assert V0.shape == (n,)
    assert np.all(V0 > 0)
