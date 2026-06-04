# dynamite/jax_orblib/library.py
import logging
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from dynamite.jax_orblib.io import (
    read_ic_file, write_qgrid_file, write_losvd_hist_file, bzip2_file,
)
from dynamite.jax_orblib.potential import (
    get_mge_acceleration_params, build_accel_grid, make_accel_fn,
)
from dynamite.jax_orblib.integrator import integrate_orbit_batch
from dynamite.jax_orblib.accumulator import (
    project_trajectory, find_apertures_box,
    accumulate_losvd, accumulate_qgrid,
)


class JAXOrbitLibrary:
    """Drop-in replacement for the Fortran orbit integration subprocess.

    Reads begin.dat / beginbox.dat IC files written by orbitstart, integrates
    orbits in JAX, and writes orblib_qgrid.dat.bz2 + orblib_losvd_hist.dat.bz2
    in the same format that read_orbit_base() expects.

    Parameters
    ----------
    config : dynamite.config_reader.Configuration
    model  : dynamite.model.Model
    n_periods : int — number of orbital periods to integrate per orbit
    n_steps   : int — fixed step count per orbit (uniform for vmap)
    batch_size : int — number of orbits per vmap call
    """

    def __init__(self, config, model, n_periods=200, n_steps=2000, batch_size=100):
        self.logger     = logging.getLogger(f'{__name__}.{self.__class__.__name__}')
        self.config     = config
        self.model      = model
        self.n_periods  = n_periods
        self.n_steps    = n_steps
        self.batch_size = batch_size

        self.datfil = model.directory_noml + 'datfil/'

    # ------------------------------------------------------------------
    def _build_potential(self):
        self.logger.info('JAXOrbitLibrary: deprojecting MGE and building accel grid...')
        params = get_mge_acceleration_params(self.config, self.model)

        sigobs_km = self.config.system.get_unique_triaxial_visible_component() \
                        .mge_pot.data['sigma'].data
        from dynamite import constants
        arcsec_to_km = constants.ARC_KM(self.config.system.distMPc)
        sigobs_km_phys = sigobs_km * arcsec_to_km

        r_min = float(sigobs_km_phys.min()) * 0.001
        r_max = float(sigobs_km_phys.max()) * 500.0

        grid = build_accel_grid(
            params['pintr'], params['qintr'],
            params['sigintr_km'], params['V0'],
            r_min, r_max,
        )
        self.logger.info(f'JAXOrbitLibrary: accel grid built '
                         f'r=[{r_min:.2f}, {r_max:.2f}] km')
        return make_accel_fn(grid), grid

    # ------------------------------------------------------------------
    def _get_viewing_angles(self):
        stars = self.config.system.get_unique_triaxial_visible_component()
        mge   = stars.mge_pot
        theta_deg, psi_deg, phi_deg = mge._get_viewing_angles_deg(self.model)
        return (np.radians(theta_deg),
                np.radians(phi_deg),
                np.radians(psi_deg))

    # ------------------------------------------------------------------
    def _get_aperture_params(self):
        """Read aperture geometry from the first kinematic set."""
        stars   = self.config.system.get_unique_triaxial_visible_component()
        kin     = stars.kinematic_data[0]
        inp_dir = self.config.settings.io_settings['input_directory']
        ap_data = np.loadtxt(inp_dir + kin.aperturefile)
        # Standard DYNAMITE aperture file: x, y, dx, dy, angle (arcsec / deg)
        centres     = jnp.array(ap_data[:, :2],      dtype=jnp.float64)
        half_widths = jnp.array(ap_data[:, 2:4] / 2, dtype=jnp.float64)
        pa          = jnp.array(np.radians(ap_data[:, 4]), dtype=jnp.float64)

        # Compute velocity bin edges from hist_width and hist_bins attributes.
        # hist_bins is always odd; bin edges are centred at hist_center (default 0).
        width  = float(kin.hist_width)
        bins   = int(kin.hist_bins)
        center = float(kin.hist_center) if hasattr(kin, 'hist_center') else 0.0
        dv     = width / bins
        v_edges = np.arange(bins + 1) * dv
        v_cent  = (v_edges[1:] + v_edges[:-1]) / 2.0
        v_edges -= v_cent[(bins - 1) // 2] - center

        v_edges = jnp.array(v_edges, dtype=jnp.float64)
        return centres, half_widths, pa, v_edges

    # ------------------------------------------------------------------
    def _integrate_library(self, ic_file, accel_fn, accel_grid, label,
                           theta_rad, phi_rad, psi_rad,
                           centres, half_widths, pa, v_edges):
        """Integrate one orbit library (tube or box) and return output lists."""
        ics      = read_ic_file(ic_file)
        n_orbits = len(ics['x'])
        n_ap     = int(centres.shape[0])
        n_vbins  = int(v_edges.shape[0]) - 1

        nr  = accel_grid['ax'].shape[0]
        nth = accel_grid['ax'].shape[1]
        nph = accel_grid['ax'].shape[2]
        r_edges_q  = jnp.array(accel_grid['r_edges'],  dtype=jnp.float64)
        th_edges_q = jnp.array(accel_grid['th_edges'], dtype=jnp.float64)
        ph_edges_q = jnp.array(accel_grid['ph_edges'], dtype=jnp.float64)

        theta_j = jnp.float64(theta_rad)
        phi_j   = jnp.float64(phi_rad)
        psi_j   = jnp.float64(psi_rad)

        all_qgrids = []
        all_losvds = []

        for batch_start in range(0, n_orbits, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n_orbits)
            self.logger.info(f'JAXOrbitLibrary [{label}]: orbits '
                             f'{batch_start}–{batch_end}/{n_orbits}')

            sl = slice(batch_start, batch_end)
            q0s = jnp.array(
                np.stack([ics['x'][sl], ics['y'][sl], ics['z'][sl]], axis=1),
                dtype=jnp.float64,
            )
            p0s = jnp.array(
                np.stack([ics['vx'][sl], ics['vy'][sl], ics['vz'][sl]], axis=1),
                dtype=jnp.float64,
            )
            tcirc = jnp.array(ics['tcirc'][sl], dtype=jnp.float64)

            positions, momenta = integrate_orbit_batch(
                q0s, p0s, tcirc,
                n_periods=self.n_periods,
                n_steps=self.n_steps,
                accel_fn=accel_fn,
            )
            # positions: (batch, n_steps, 3)

            for b in range(batch_end - batch_start):
                pos = positions[b]   # (n_steps, 3)
                vel = momenta[b]

                sky_xy, los_vel = project_trajectory(
                    pos, vel, theta_j, phi_j, psi_j,
                )
                ap_idx = find_apertures_box(sky_xy, centres, half_widths, pa)
                losvd  = accumulate_losvd(ap_idx, los_vel, v_edges, n_ap)

                qg = accumulate_qgrid(pos, vel,
                                      r_edges_q, th_edges_q, ph_edges_q)

                all_qgrids.append(np.array(qg))
                all_losvds.append(np.array(losvd))

        return all_qgrids, all_losvds, ics

    # ------------------------------------------------------------------
    def run(self):
        """Build potential, integrate all orbits, write binary output files."""
        accel_fn, accel_grid = self._build_potential()
        theta_rad, phi_rad, psi_rad = self._get_viewing_angles()
        centres, half_widths, pa, v_edges = self._get_aperture_params()

        n_ap    = int(centres.shape[0])
        n_vbins = int(v_edges.shape[0]) - 1
        dv      = float(v_edges[1] - v_edges[0])

        nr  = accel_grid['ax'].shape[0]
        nth = accel_grid['ax'].shape[1]
        nph = accel_grid['ax'].shape[2]

        for label, ic_file, prefix in [
            ('tube', self.datfil + 'begin.dat',    self.datfil + 'orblib'),
            ('box',  self.datfil + 'beginbox.dat', self.datfil + 'orblibbox'),
        ]:
            self.logger.info(f'JAXOrbitLibrary: integrating {label} orbits...')
            qgrids, losvds, ics = self._integrate_library(
                ic_file, accel_fn, accel_grid, label,
                theta_rad, phi_rad, psi_rad,
                centres, half_widths, pa, v_edges,
            )
            n_orbits = len(qgrids)

            orbits_data = [
                {
                    'iE':    int(ics['iE'][i]),
                    'iI2':   int(ics['iI2'][i]),
                    'iI3':   int(ics['iI3'][i]),
                    'noreg': int(ics['noreg'][i]),
                    'orbtypes': np.array([0], dtype=np.int32),
                    'qgrid': qgrids[i],
                }
                for i in range(n_orbits)
            ]

            qgrid_path = prefix + '_qgrid.dat'
            write_qgrid_file(
                qgrid_path, n_orbits, nr, nth, nph, 1,
                accel_grid['r_edges'], accel_grid['th_edges'],
                accel_grid['ph_edges'], orbits_data,
            )
            bzip2_file(qgrid_path)

            losvd_path = prefix + '_losvd_hist.dat'
            write_losvd_hist_file(losvd_path, n_ap, n_vbins, dv, losvds)
            bzip2_file(losvd_path)

            self.logger.info(f'JAXOrbitLibrary [{label}]: wrote '
                             f'{prefix}_qgrid.dat.bz2 and '
                             f'{prefix}_losvd_hist.dat.bz2')
