import numpy as np


def test_agama_imports():
    import agama
    agama.setUnits(length=1, velocity=1, mass=1)  # arbitrary internal units for this smoke test


def test_agama_builds_plummer_potential_and_evaluates_density():
    import agama
    agama.setUnits(length=1, velocity=1, mass=1)
    pot = agama.Potential(type='Plummer', mass=1.0, scaleRadius=1.0)
    # density at the center of a unit-mass, unit-scale-radius Plummer sphere
    # is a known finite positive value
    rho0 = pot.density(0.0, 0.0, 0.0)
    assert rho0 > 0
    assert np.isfinite(rho0)


def test_agama_circular_velocity_positive():
    import agama
    agama.setUnits(length=1, velocity=1, mass=1)
    pot = agama.Potential(type='Plummer', mass=1.0, scaleRadius=1.0)
    # Agama doesn't have circularVelocity(), so compute from enclosed mass
    # v_circ(r) = sqrt(M(<r) / r)
    M_enclosed = pot.enclosedMass(1.0)
    vcirc = np.sqrt(M_enclosed / 1.0)
    assert vcirc > 0
    assert np.isfinite(vcirc)


def test_agama_sample_returns_points_and_masses():
    import agama
    agama.setUnits(length=1, velocity=1, mass=1)
    pot = agama.Potential(type='Plummer', mass=1.0, scaleRadius=1.0)
    xyz, mass = pot.sample(100)
    assert xyz.shape == (100, 3)
    assert mass.shape == (100,)
    assert np.all(np.isfinite(xyz))
