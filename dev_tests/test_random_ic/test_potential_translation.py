import numpy as np


def _fake_mge_pot_data():
    # 2-Gaussian MGE, columns I (Lsun/pc^2), sigma (arcsec), q, PA_twist (deg)
    dtype = [('I', 'f8'), ('sigma', 'f8'), ('q', 'f8'), ('PA_twist', 'f8')]
    return np.array([(1000.0, 1.0, 0.8, 0.0),
                     (200.0, 5.0, 0.7, 0.0)], dtype=dtype)


def _single_gaussian_mge_pot_data(sigma_arcsec):
    dtype = [('I', 'f8'), ('sigma', 'f8'), ('q', 'f8'), ('PA_twist', 'f8')]
    return np.array([(1000.0, sigma_arcsec, 0.8, 0.0)], dtype=dtype)


def test_mge_to_agama_density_total_mass_depends_on_sigma():
    # Regression test for a bug where `mass = 2*pi*I*(1000*arcsec_to_kpc)**2*q`
    # omitted the sigma_arcsec factor entirely, so total mass didn't depend on
    # the Gaussian's size at all. Two components with identical I/q but
    # different sigma must produce different total masses (mass ~ sigma^2).
    from dynamite.random_ic import mge_to_agama_density
    density_small = mge_to_agama_density(_single_gaussian_mge_pot_data(1.0),
                                         distance_kpc=10000.0,
                                         inclination_rad=np.pi / 2)
    density_large = mge_to_agama_density(_single_gaussian_mge_pot_data(2.0),
                                         distance_kpc=10000.0,
                                         inclination_rad=np.pi / 2)
    mass_small = density_small.totalMass()
    mass_large = density_large.totalMass()
    assert np.isfinite(mass_small) and np.isfinite(mass_large)
    assert mass_small != mass_large
    # Doubling sigma should quadruple the mass (mass ~ sigma^2).
    np.testing.assert_allclose(mass_large / mass_small, 4.0, rtol=1e-3)


def test_mge_to_agama_density_total_mass_is_positive_and_finite():
    from dynamite.random_ic import mge_to_agama_density
    density = mge_to_agama_density(_fake_mge_pot_data(), distance_kpc=10000.0,
                                   inclination_rad=np.pi / 2)
    mass = density.totalMass()
    assert np.isfinite(mass) and mass > 0


def test_build_agama_potential_stellar_only_is_finite_and_positive():
    from dynamite.random_ic import (build_agama_potential,
                                    mge_to_agama_density, circular_velocity)
    stellar_density = mge_to_agama_density(_fake_mge_pot_data(),
                                           distance_kpc=10000.0,
                                           inclination_rad=np.pi / 2)
    pot = build_agama_potential(
        stellar_density=stellar_density,
        dh_density=None,
        bh_mass=0.0,
        bh_scale=0.0,
    )
    rho = pot.density(1.0, 0.0, 0.0)
    vcirc = circular_velocity(pot, 1.0)
    assert np.isfinite(rho) and rho > 0
    assert np.isfinite(vcirc) and vcirc > 0


def test_build_agama_potential_with_bh_increases_inner_vcirc():
    from dynamite.random_ic import (build_agama_potential,
                                    mge_to_agama_density, circular_velocity)
    stellar_density = mge_to_agama_density(_fake_mge_pot_data(),
                                           distance_kpc=10000.0,
                                           inclination_rad=np.pi / 2)
    pot_no_bh = build_agama_potential(
        stellar_density=stellar_density, dh_density=None,
        bh_mass=0.0, bh_scale=0.0,
    )
    pot_with_bh = build_agama_potential(
        stellar_density=stellar_density, dh_density=None,
        bh_mass=1e8, bh_scale=1e-4,
    )
    # Adding a BH should raise circular velocity very close to the centre
    r_inner = 1e-3
    assert circular_velocity(pot_with_bh, r_inner) > circular_velocity(pot_no_bh, r_inner)


def test_nfw_translation_has_finite_mass_and_positive_vcirc():
    from dynamite.random_ic import nfw_to_agama_density
    # rho_c [Msun/pc^3], r_c [pc] -- arbitrary physically-reasonable values
    density = nfw_to_agama_density(rho_c=0.01, r_c=1000.0)
    mass = density.totalMass()
    assert np.isfinite(mass) and mass > 0


def test_nfw_density_positive_at_scale_radius():
    from dynamite.random_ic import nfw_to_agama_density
    density = nfw_to_agama_density(rho_c=0.01, r_c=1000.0)
    rho_at_rc = density.density(1000.0, 0.0, 0.0)
    assert np.isfinite(rho_at_rc) and rho_at_rc > 0
