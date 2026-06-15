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
    get_mge_acceleration_params, get_dm_bh_params, build_accel_grid, make_accel_fn,
)
from dynamite.jax_orblib.integrator import integrate_orbit_batch, integrate_orbit_batch_adaptive
from dynamite.jax_orblib.accumulator import (
    project_trajectory, make_aperture_finder,
    accumulate_losvd, accumulate_qgrid, classify_orbit_type,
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

    def __init__(self, config, model, n_periods=200, n_steps=2000, batch_size=100,
                 n_steps_adaptive=None, adaptive_max_steps=512 * 1024,
                 adaptive_rtol=1e-8, adaptive_atol=1e-10,
                 qgrid_nr=10, qgrid_nth=6, qgrid_nph=6):
        self.logger     = logging.getLogger(f'{__name__}.{self.__class__.__name__}')
        self.config     = config
        self.model      = model
        self.n_periods  = n_periods
        self.n_steps    = n_steps
        # For box orbits: adaptive DOP853 vmap.  n_steps_adaptive controls output
        # snapshot count; must match Fortran's `sampling` value for correct LOSVD
        # normalisation (n_sample = 8 × n_steps_adaptive is the denominator).
        # adaptive_max_steps is the internal diffrax step budget per orbit.
        self.n_steps_adaptive   = n_steps_adaptive if n_steps_adaptive is not None \
                                  else n_steps
        self.adaptive_max_steps = adaptive_max_steps
        self.adaptive_rtol      = adaptive_rtol
        self.adaptive_atol      = adaptive_atol
        self.batch_size = batch_size
        self.qgrid_nr   = qgrid_nr
        self.qgrid_nth  = qgrid_nth
        self.qgrid_nph  = qgrid_nph

        self.datfil = model.directory_noml + 'datfil/'

    # ------------------------------------------------------------------
    def _build_potential(self):
        self.logger.info('JAXOrbitLibrary: deprojecting MGE and building accel grid...')
        params    = get_mge_acceleration_params(self.config, self.model)
        dm_params = get_dm_bh_params(self.config, self.model)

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
        self.logger.info(
            f'JAXOrbitLibrary: accel grid built r=[{r_min:.2f}, {r_max:.2f}] km; '
            f'NFW rhoc={dm_params["rhoc_nfw"]:.3e} rc={dm_params["rc_nfw"]:.3e} km; '
            f'BH m={dm_params["m_bh"]:.0f} Msun'
        )
        return make_accel_fn(grid, dm_params), grid

    # ------------------------------------------------------------------
    def _get_viewing_angles(self):
        stars = self.config.system.get_unique_triaxial_visible_component()
        mge   = stars.mge_pot
        theta_deg, psi_deg, phi_deg = mge._get_viewing_angles_deg(self.model)
        return (np.radians(theta_deg),
                np.radians(phi_deg),
                np.radians(psi_deg))

    # ------------------------------------------------------------------
    def _get_aperture_params(self, psi_rad):
        """Parse aperture.dat and bins.dat, return aperture lookup dict and v_edges.

        Implements the counter_rotation_boxed_aperturefile_version_2 format.
        The combined rotation angle matches aperture_boxed_find in orblib_f.f90:
            angle = -rot_PA + pi/2 - psi_proj
        """
        stars   = self.config.system.get_unique_triaxial_visible_component()
        kin     = stars.kinematic_data[0]
        inp_dir = self.config.settings.io_settings['input_directory']

        # --- Parse aperture.dat ---
        # Format (counter_rotation_boxed_aperturefile_version_2):
        #   line 1: comment header (skip)
        #   line 2: min_x  min_y   (lower-left pixel edge, arcsec)
        #   line 3: x_rng  y_rng   (total width/height, arcsec)
        #   line 4: rot_PA          (position angle, degrees)
        #   line 5: nx  ny          (pixel grid dimensions)
        with open(inp_dir + kin.aperturefile) as fh:
            data_lines = [l for l in fh if l.strip() and not l.strip().startswith('#')]
        min_x_arcsec, min_y_arcsec = (float(v) for v in data_lines[0].split())
        x_rng_arcsec, y_rng_arcsec = (float(v) for v in data_lines[1].split())
        rot_PA_deg  = float(data_lines[2].split()[0])
        nx, ny      = int(data_lines[3].split()[0]), int(data_lines[3].split()[1])

        # Convert arcsec → km
        from dynamite import constants
        arcsec_to_km = constants.ARC_KM(self.config.system.distMPc)
        min_x_km = min_x_arcsec * arcsec_to_km
        min_y_km = min_y_arcsec * arcsec_to_km
        x_rng_km = x_rng_arcsec * arcsec_to_km
        y_rng_km = y_rng_arcsec * arcsec_to_km

        # Combined rotation matching Fortran:  r1=cos(-PA+π/2-ψ), r2=sin(...)
        rot_PA_rad = np.radians(rot_PA_deg)
        combined   = -rot_PA_rad + np.pi / 2.0 - psi_rad
        r1 = float(np.cos(combined))
        r2 = float(np.sin(combined))

        # --- Parse bins.dat ---
        # Format (Counterrotation_binning_version_1):
        #   line 1: comment header
        #   line 2: n_pixels (= nx*ny)
        #   rest:   tab-separated 1-based bin IDs (0 = outside galaxy)
        # Written as grid.T.flatten() (C order), so index ix + iy*nx → bin_id
        binfile = getattr(kin, 'binfile', 'bins.dat')
        with open(inp_dir + binfile) as fh:
            bin_lines = fh.readlines()
        bins_vals = []
        for line in bin_lines[2:]:
            bins_vals.extend(int(v) for v in line.split())
        bins_flat = np.array(bins_vals, dtype=np.int32)
        n_ap = int(bins_flat.max())  # max 1-based bin ID = number of kinematic bins

        # --- PSF sigma (arcsec → km, isotropic Gaussian blur applied to sky positions) ---
        # Fortran psf_gaussian does: gaus = vec + normal(0,1) * psf_sigma_km  (per fold)
        # Condition: psf_sigma > 1.0 km (always true for real galaxies since sigma >> 1 km)
        psf_sigmas_km = [float(s) * arcsec_to_km for s in kin.PSF['sigma']]
        psf_weights   = [float(w) for w in kin.PSF['weight']]

        ap_params = dict(
            min_x_km=min_x_km, min_y_km=min_y_km,
            x_rng_km=x_rng_km, y_rng_km=y_rng_km,
            nx=nx, ny=ny, r1=r1, r2=r2,
            bins_flat=bins_flat, n_ap=n_ap,
            psf_sigmas_km=psf_sigmas_km, psf_weights=psf_weights,
        )

        # --- Velocity bin edges ---
        width  = float(kin.hist_width)
        bins   = int(kin.hist_bins)
        center = float(kin.hist_center) if hasattr(kin, 'hist_center') else 0.0
        dv     = width / bins
        v_edges = np.arange(bins + 1) * dv
        v_cent  = (v_edges[1:] + v_edges[:-1]) / 2.0
        v_edges -= v_cent[(bins - 1) // 2] - center
        v_edges = jnp.array(v_edges, dtype=jnp.float64)

        return ap_params, v_edges

    # ------------------------------------------------------------------
    def _get_qgrid_edges(self, qnr, qnth, qnph):
        """Compute qgrid edges matching mges.get_intrinsic_masses() exactly.

        Uses logrmin/logrmax from orblib_settings so the orbit density grid
        and the MGE mass grid have identical bin edges.
        """
        import math
        from dynamite import constants
        settings = self.config.settings.orblib_settings
        arcsec_to_km = constants.ARC_KM(self.config.system.distMPc)
        stars = self.config.system.get_unique_triaxial_visible_component()
        sigobs_km = stars.mge_pot.data['sigma'].data * arcsec_to_km

        rlogmin = settings['logrmin'] + math.log10(arcsec_to_km)
        rlogmax = settings['logrmax'] + math.log10(arcsec_to_km)

        # Radial edges: matches mges.py lines 999-1004
        qr_edges = np.zeros(qnr + 1)
        qr_edges[0] = 0.0
        for i in range(1, qnr):
            qr_edges[i] = 10.0 ** (
                rlogmin + (rlogmax - rlogmin + math.log10(0.5)) * i / qnr
            )
        qr_edges[qnr] = max(10.0 ** rlogmax * 100.0, float(sigobs_km.max()) * 10.0)

        # Angular edges: uniformly spaced from 0 to π/2 (matches mges.py 1006-1015)
        qth_edges = np.zeros(qnth + 1)
        for i in range(1, qnth):
            qth_edges[i] = np.pi / 2.0 * i / qnth
        qth_edges[qnth] = np.pi / 2.0

        qph_edges = np.zeros(qnph + 1)
        for i in range(1, qnph):
            qph_edges[i] = np.pi / 2.0 * i / qnph
        qph_edges[qnph] = np.pi / 2.0

        return qr_edges, qth_edges, qph_edges

    # ------------------------------------------------------------------
    def _integrate_library(self, ic_file, accel_fn, label,
                           theta_rad, phi_rad, psi_rad,
                           ap_finder, n_ap, v_edges,
                           r_edges_q, th_edges_q, ph_edges_q,
                           psf_sigmas_km=None, psf_weights=None,
                           adaptive=False):
        """Integrate one orbit library (tube or box) and return output lists.

        Parameters
        ----------
        adaptive : bool
            If True, use adaptive Dopri8 vmap (``integrate_orbit_batch_adaptive``)
            with ``self.n_steps_adaptive`` output snapshots.  Set for box orbits
            whose pericentre crossing time is << fixed Yoshida4 step size.
            If False (default), use fixed-step Yoshida4 vmap.
        """
        ics      = read_ic_file(ic_file)
        n_orbits = len(ics['x'])
        n_steps  = self.n_steps_adaptive if adaptive else self.n_steps

        theta_j = jnp.float64(theta_rad)
        phi_j   = jnp.float64(phi_rad)
        psi_j   = jnp.float64(psi_rad)

        all_qgrids = []
        all_losvds = []

        for batch_start in range(0, n_orbits, self.batch_size):
            batch_end = min(batch_start + self.batch_size, n_orbits)
            self.logger.info(
                f'JAXOrbitLibrary [{label}] {"(adaptive)" if adaptive else "(Yoshida4)"}: '
                f'orbits {batch_start}–{batch_end}/{n_orbits}'
            )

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

            if adaptive:
                positions, momenta = integrate_orbit_batch_adaptive(
                    q0s, p0s, tcirc,
                    n_periods=self.n_periods,
                    n_steps=n_steps,
                    accel_fn=accel_fn,
                    rtol=self.adaptive_rtol,
                    atol=self.adaptive_atol,
                    max_steps=self.adaptive_max_steps,
                    use_dop853=True,  # DOP853 matches Fortran Butcher tableau
                )
            else:
                positions, momenta = integrate_orbit_batch(
                    q0s, p0s, tcirc,
                    n_periods=self.n_periods,
                    n_steps=n_steps,
                    accel_fn=accel_fn,
                )
            # positions: (batch, n_steps, 3)

            for b in range(batch_end - batch_start):
                pos = positions[b]   # (n_steps, 3)
                vel = momenta[b]
                orbit_global_idx = batch_start + b

                # Classify orbit type for correct velocity-sign convention.
                # Fortran uses orbit-type-dependent vsgn tables that may differ
                # from psgn for tube orbits.  Box/Stochastic (type 4/5) have
                # vsgn == psgn; tube orbits need some projections flipped.
                orbit_type = classify_orbit_type(np.array(pos), np.array(vel))

                sky_xy, los_vel = project_trajectory(
                    pos, vel, theta_j, phi_j, psi_j,
                    orbit_type=orbit_type,
                )

                # Apply PSF smearing: adds independent Gaussian offsets to each sky
                # position, matching Fortran psf_gaussian (random_gauss + psf_sigma_km).
                # Fortran applies this per projection fold with independent random draws;
                # we apply it once to all 8*n_steps points (statistically equivalent).
                if psf_sigmas_km is not None and len(psf_sigmas_km) > 0:
                    sky_np = np.array(sky_xy)
                    rng = np.random.default_rng(orbit_global_idx)
                    if len(psf_sigmas_km) == 1:
                        noise = rng.standard_normal(sky_np.shape) * psf_sigmas_km[0]
                    else:
                        # Mixture-of-Gaussians PSF: sample component per point by weight
                        w = np.array(psf_weights, dtype=np.float64)
                        w /= w.sum()
                        comp = rng.choice(len(psf_sigmas_km), size=sky_np.shape[0], p=w)
                        sigmas = np.array(psf_sigmas_km)[comp]
                        noise = rng.standard_normal(sky_np.shape) * sigmas[:, None]
                    sky_xy = jnp.array(sky_np + noise)

                ap_idx = ap_finder(sky_xy)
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
        ap_params, v_edges = self._get_aperture_params(psi_rad)

        n_ap    = ap_params['n_ap']
        n_vbins = int(v_edges.shape[0]) - 1
        dv      = float(v_edges[1] - v_edges[0])

        ap_finder = make_aperture_finder(
            ap_params['bins_flat'],
            ap_params['min_x_km'], ap_params['min_y_km'],
            ap_params['x_rng_km'], ap_params['y_rng_km'],
            ap_params['nx'],       ap_params['ny'],
            ap_params['r1'],       ap_params['r2'],
        )

        # Build qgrid edges matching the formula in mges.get_intrinsic_masses()
        # so the orbit density grid and MGE mass grid are identical (required for
        # the intrinsic mass constraints in the weight solver to make sense).
        qnr, qnth, qnph = self.qgrid_nr, self.qgrid_nth, self.qgrid_nph
        qr_edges, qth_edges, qph_edges = self._get_qgrid_edges(qnr, qnth, qnph)
        r_edges_q  = jnp.array(qr_edges,  dtype=jnp.float64)
        th_edges_q = jnp.array(qth_edges, dtype=jnp.float64)
        ph_edges_q = jnp.array(qph_edges, dtype=jnp.float64)

        # Both tube and box orbits use adaptive DOP853, matching Fortran.
        # Yoshida4 fixed-step fails for eccentric tube orbits near a massive BH
        # because dt=tcirc/250 can't resolve fast pericentre passages.
        for label, ic_file, prefix, use_adaptive in [
            ('tube', self.datfil + 'begin.dat',    self.datfil + 'orblib',    True),
            ('box',  self.datfil + 'beginbox.dat', self.datfil + 'orblibbox', True),
        ]:
            self.logger.info(
                f'JAXOrbitLibrary: integrating {label} orbits (adaptive DOP853)...'
            )
            qgrids, losvds, ics = self._integrate_library(
                ic_file, accel_fn, label,
                theta_rad, phi_rad, psi_rad,
                ap_finder, n_ap, v_edges,
                r_edges_q, th_edges_q, ph_edges_q,
                psf_sigmas_km=ap_params['psf_sigmas_km'],
                psf_weights=ap_params['psf_weights'],
                adaptive=use_adaptive,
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
                qgrid_path, n_orbits, qnr, qnth, qnph, 1,
                qr_edges, qth_edges, qph_edges, orbits_data,
            )
            bzip2_file(qgrid_path)

            losvd_path = prefix + '_losvd_hist.dat'
            # n_sample = 8 × n_steps_adaptive matches Fortran's h_n_stored denominator
            # (proj_number=8, projection_symmetry=1, sampling=50000).
            n_steps_used = self.n_steps_adaptive if use_adaptive else self.n_steps
            n_sample = 8 * n_steps_used
            write_losvd_hist_file(losvd_path, n_ap, n_vbins, dv, losvds,
                                  n_sample_points_per_orbit=n_sample)
            bzip2_file(losvd_path)

            self.logger.info(f'JAXOrbitLibrary [{label}]: wrote '
                             f'{prefix}_qgrid.dat.bz2 and '
                             f'{prefix}_losvd_hist.dat.bz2')
