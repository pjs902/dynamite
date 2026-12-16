import math
import numpy as np
from scipy import special, stats
from scipy.optimize import curve_fit
from astropy import table
import logging
import os
import copy
import h5py

from dynamite import data
from collections.abc import Mapping, Sequence
from typing import Any
from dynamite._array_types import Float

def cdf_regrid_matrix(src_edges, dst_edges, kind='spline'):
    """Matrix that moves histogram bin masses from one velocity grid to another

    Returns ``R`` of shape (n_dst, n_src) such that
    ``dst_masses = R @ src_masses``, for bin masses (not densities) on the
    source edges ``src_edges`` and the destination edges ``dst_edges``. It is
    used when an orbit library is rescaled by ml, which stretches the library
    velocity bins so that they no longer line up with the data bins.

    The regrid interpolates the cumulative distribution at the source edges
    and differences it at the destination edges, so total mass inside the
    common window is conserved exactly. Mass outside the source window is
    unknown and is not invented; destination bins outside it get none.

    kind='spline' (default) interpolates the cumulative distribution with a
    not-a-knot cubic spline. This reproduces the second moment of smooth
    distributions to ~1e-4, so rescaling by s changes the variance by s**2
    as it should.

    kind='linear' interpolates it linearly, i.e. assumes a uniform density
    inside each source bin. That is dynamite's former behaviour. It smears
    every histogram by about dv**2/6 per axis (+3% variance at dv = 0.5 sigma
    for a stretch of 1.04), which lowers the chi2 of ml-rescaled models
    artificially. Kept for comparison only.

    Both are linear in the source masses, so the same matrix can be applied
    to every orbit and aperture, and to weighted sums of orbits alike.

    Parameters
    ----------
    src_edges : array of shape (n_src+1,)
        increasing bin edges of the histogram to be regridded
    dst_edges : array of shape (n_dst+1,)
        increasing bin edges of the target grid
    kind : {'spline', 'linear'}

    Returns
    -------
    array of shape (n_dst, n_src)

    """
    src = np.asarray(src_edges, dtype=float)
    dst = np.asarray(dst_edges, dtype=float)
    n = len(src) - 1
    # cumulative distribution at the source edges, F[0] = 0
    cum = np.tril(np.ones((n + 1, n)), -1)
    at_dst = np.clip(dst, src[0], src[-1])  # F is 0 / total outside the window
    if kind == 'spline':
        from scipy.interpolate import CubicSpline
        interp = CubicSpline(src, np.eye(n + 1), bc_type='not-a-knot')(at_dst)
    elif kind == 'linear':
        interp = np.stack([np.interp(at_dst, src, e) for e in np.eye(n + 1)],
                          axis=1)
    else:
        raise ValueError(f"cdf_regrid_matrix: unknown kind {kind!r}")
    return np.diff(interp @ cum, axis=0)


def pm_shift_matrix(edg: Float[np.ndarray, " e"], m: float) -> Float[np.ndarray, "n n"]:
    """``S`` (n, n) with ``S @ masses`` = the bin masses on ``edg`` of the
    distribution shifted by -m along one axis (cdf regrid, each column
    renormalised to 1 so mass pushed out of the window stays in the edge
    bins). ``ProperMotions.shift_histograms`` applies it per axis."""
    r = cdf_regrid_matrix(edg - m, edg)
    col = r.sum(axis=0)
    return np.divide(r, col, out=r, where=col > 0)


def pm_shift_basis(
    hist: Float[np.ndarray, "a x y"], vx: Float[np.ndarray, " x"], vy: Float[np.ndarray, " y"]
) -> Float[np.ndarray, "a x y 2"]:
    """Smooth shift derivatives of 2D velocity histograms, per aperture

    Returns ``G`` with ``G[..., 0] = d hist / d vx`` and
    ``G[..., 1] = d hist / d vy`` for a bivariate Gaussian with the mean, 2x2
    covariance and total mass of each histogram (moments over the cell
    centres, negative cells clipped to zero), evaluated at the cell centres
    and rescaled so the Gaussian's cell masses sum to the histogram's mass.
    So a small shift ``m`` of the distribution changes the cell masses by
    ``-G @ m`` to first order.

    Used instead of central differences of the data itself: noise in a
    finite-difference G is correlated with the data noise (errors in
    variables), which biased the recovered mean in the mock.

    Parameters
    ----------
    hist : array (n_apertures, n_vx, n_vy)
        cell masses
    vx, vy : arrays (n_vx,), (n_vy,)
        cell centres

    Returns
    -------
    array (n_apertures, n_vx, n_vy, 2)
        zero for apertures with no positive mass

    """
    h = np.clip(np.asarray(hist, dtype=float), 0, None)
    v = np.stack(np.meshgrid(vx, vy, indexing="ij"), axis=-1)  # (x, y, 2)
    mass = h.sum(axis=(1, 2))
    norm = np.where(mass > 0, mass, 1.0)
    mu = np.einsum("axy,xyk->ak", h, v) / norm[:, None]
    dv = v[None] - mu[:, None, None, :]  # (a, x, y, 2)
    cov = np.einsum("axy,axyk,axyl->akl", h, dv, dv) / norm[:, None, None]
    icov = np.linalg.pinv(cov)  # pinv: one-cell / degenerate apertures
    idv = np.einsum("akl,axyl->axyk", icov, dv)
    gauss = np.exp(-0.5 * np.einsum("axyk,axyk->axy", dv, idv))
    gsum = gauss.sum(axis=(1, 2))
    scale = np.where((mass > 0) & (gsum > 0), mass / np.where(gsum > 0, gsum, 1.0), 0.0)
    return -(scale[:, None, None] * gauss)[..., None] * idv


class Kinematics(data.Data):
    """
    Abstract class for Kinematics

    Specific implementations (e.g. ``GaussHermite``) should be implemented as
    child classes
    """
    values = []
    def __init__(self,
                 type=None,
                 hist_width='default',
                 hist_center='default',
                 hist_bins='default',
                 with_pops=False,
                 **kwargs
                 ):
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        if hasattr(self, 'data'):
            self.type = type
            def _iter_or_float(x):
                try:
                    r=float(x) if isinstance(x, str) else [float(y) for y in x]
                    return r
                except TypeError:
                    # if x is not iterable but a single value, return float(x)
                    return float(x)
            def _iter_or_int(x):
                try:
                    r = int(x) if isinstance(x, str) else [int(y) for y in x]
                    return r
                except TypeError:
                    # if x is not iterable but a single value, return int(x)
                    return int(x)
            if hist_width=='default':
                self.set_default_hist_width()
            else:
                self.hist_width = _iter_or_float(hist_width)
            if hist_center=='default':
                self.set_default_hist_center()
            else:
                self.hist_center = _iter_or_float(hist_center)
            if hist_bins=='default':
                self.set_default_hist_bins()
            else:
                self.hist_bins = _iter_or_int(hist_bins)
            has_pops, pop_cols = self.has_pops()
            if has_pops and with_pops:
                self.with_pops = True
                self.pop_cols = pop_cols
                self.logger.debug(f'Kinem {self.name} has population data.')
            else:
                self.with_pops = False
                self.pop_cols = []
            self.__class__.values = list(self.__dict__.keys())
            if self.type is None or self.hist_width is None or \
                    self.hist_center is None or self.hist_bins is None:
                text = 'Kinematics need (type, hist_width, hist_center, '\
                   f'hist_bins), but has ({self.type}, ' \
                   f'{self.hist_width}, {self.hist_center}, {self.hist_bins})'
                self.logger.error(text)
                raise ValueError(text)

    def update_data(self, weight_solver_settings):
        """Update kinematics according to weight_solver_settings.

        This is a placeholder method that allows to manipulate read-in data
        according to weight_solver_settings entries. Examples include applying
        systematic errors or changig the number of GH coefficients to use by
        DYNAMITE.
        """
        pass

    def has_pops(self):
        """
        Identifies population data in the kinematics data file.

        If there is population data, it is removed from self.data. This
        method needs to be implemented for all Kinematics subclasses that
        also hold population data.

        Returns
        -------
        bool
            True if population data is found, False otherwise.
        list
            List of population data columns

        """
        return False, []

    def update(self, **kwargs):
        """
        Updates one or more attributes, including consistency check

        Parameters
        ----------
        **kwargs : attribute=value pairs

        Raises
        ------
        ValueError
            If class attribute does not exist

        Returns
        -------
        None.

        """

        for k, v in kwargs.items():
            if k not in self.__class__.values:
                text = 'Invalid kinematics key ' + k + '. Allowed keys: ' + \
                    str(tuple(self.__class__.values))
                self.logger.error(text)
                raise ValueError(text)
            setattr(self, k, v)

    def validate(self): # here we can put more validation...
        if sorted(self.__class__.values) != sorted(self.__dict__.keys()):
            text = 'Kinematics attributes can only be ' + \
                str(tuple(self.__class__.values)) + ', not ' + \
                str(tuple(self.__dict__.keys()))
            self.logger.error(text)
            raise ValueError(text)

    def __repr__(self):
        return f'{self.__class__.__name__}({self.__dict__})'

    def get_data(self, **kwargs):
        """Returns the kinematics data.

        This skeleton method returns a deep copy of the self.data attribute
        and allows for specific implementations by subclasses.

        Parameters
        ----------
        **kwargs : argument list (optional)

        Returns
        -------
        astropy table
            The kinematics data

        """
        return self.data.copy(copy_data=True)

    def transform_orblib_to_observables(self,
                                        losvd_histograms,
                                        weight_solver_settings):
        """trasform orbit library to observed kinematics

        This is a placeholder method. Specific implementations/subclasses of
        ``Kinematics`` should replace this with methods which transform an orbit
        library LOSVD to that particular type of kinematics.

        Parameters
        ----------
        losvd_histograms : ``dyn.kinematics.Histogram``
            the LOSVD of an orbit library
        weight_solver_settings : dict
            weight solver settings

        Returns
        -------
        object
            the orbit library LOSVD transofrmed to observed kinematics

        """
        observables = 0
        return observables

    def get_observed_values_and_uncertainties(self, weight_solver_settings):
        """Extract mean and uncertainties from the kinematic set

        This is a placeholder method. Specific implementations/subclasses of
        ``Kinematics`` should replace this with methods which extract the mean
        and uncertainties of that particular kinematic type.

        Parameters
        ----------
        weight_solver_settings : type
            Description of parameter `weight_solver_settings`.

        Returns
        -------
        tuple
            (observed_values, uncertainties)
        """
        observed_values = 0
        uncertainties = 0
        return observed_values, uncertainties

class LaplaceStatistic:
    """Mixin: ``statistic: laplace`` for veldist histogram sets.

    The set is scored with the per-star likelihood of its veldist fit,
    expanded about ``h0`` (:mod:`dynamite.fitstat_pm`;
    ``NNLS._laplace_pm_block`` / ``NNLS._solve_laplace``) instead of the
    diagonal chi2. Per-star keys, ``<prefix>_`` + ``star_indptr``,
    ``star_cell``, ``star_mass`` (each star's cell masses on the data grid,
    CSR), ``star_aperture`` (0-based), ``lap_h0`` (n_apertures, *cells, each
    aperture summing to 1) and optionally ``star_sharpened``: ``PM_`` in a
    ProperMotions npz, ``LOS_`` in a BayesLOSVD sidecar.
    """

    LAP_KEYS = ("star_indptr", "star_cell", "star_mass", "star_aperture", "lap_h0")
    LAP_H0_MIN_CORR = 0.9  # median data-h0 correlation below which the export frame is suspect
    LAP_H0_FLIP_GAIN = 1e-3  # a flipped/transposed h0 fitting this much better means a frame flip
    PM_HIST_NDIM = 3  # (aperture, vx, vy)

    # provided by the Kinematics class this is mixed into
    name: str
    logger: logging.Logger
    n_spatial_bins: int

    def _set_statistic(self, statistic: str) -> None:
        if statistic not in ("diag", "laplace"):
            txt = f"statistic must be 'diag' or 'laplace', not {statistic!r}."
            logging.getLogger(__name__).error(txt)
            raise ValueError(txt)
        self.statistic = statistic

    def _laplace_setup(self, store: Mapping[str, Any], prefix: str, hist: np.ndarray) -> None:
        """Check ``store``'s per-star keys against the data ``hist``
        (n_apertures, *cells); index each aperture's star rows."""
        missing = [f"{prefix}_{k}" for k in self.LAP_KEYS if f"{prefix}_{k}" not in store]
        if missing:
            txt = f"{self.name}: statistic 'laplace' needs keys {missing}."
            self.logger.error(txt)
            raise ValueError(txt)
        lap = {k: np.asarray(store[f"{prefix}_{k}"]) for k in self.LAP_KEYS}
        h0, hist = lap["lap_h0"], np.asarray(hist, dtype=float)
        ap = lap["star_aperture"]
        n_cells = int(np.prod(hist.shape[1:]))
        if (
            h0.shape != hist.shape
            or not np.allclose(h0.sum(axis=tuple(range(1, h0.ndim))), 1.0)
            or ap.size != lap["star_indptr"].size - 1
            or ap.min(initial=0) < 0
            or ap.max(initial=0) >= self.n_spatial_bins
            or lap["star_cell"].max(initial=0) >= n_cells
        ):
            txt = f"{self.name}: inconsistent per-star / {prefix}_lap_h0 arrays."
            self.logger.error(txt)
            raise ValueError(txt)

        # h0 and the data histogram come from the same veldist fit: a frame
        # flip or transpose between them (or between them and the star rows,
        # which share h0's export) must not pass silently.
        def corr(x: np.ndarray) -> np.ndarray:
            return np.array([np.corrcoef(u.ravel(), v.ravel())[0, 1] for u, v in zip(x, hist, strict=False)])

        c0 = corr(h0)
        alt = [corr(np.flip(h0, axis=ax)) for ax in range(1, h0.ndim)]
        if h0.ndim == self.PM_HIST_NDIM and h0.shape[1] == h0.shape[2]:
            alt.append(corr(np.swapaxes(h0, 1, 2)))
        gain = np.median(np.max(alt, axis=0) - c0)
        if np.median(c0) < self.LAP_H0_MIN_CORR or gain > self.LAP_H0_FLIP_GAIN:
            txt = (
                f"{self.name}: {prefix}_lap_h0 does not match the data "
                f"histograms (median correlation {np.median(c0):.3f}; a "
                f"flipped/transposed h0 does {gain:+.3f} better). Check the "
                "export frame."
            )
            self.logger.error(txt)
            raise ValueError(txt)
        order = np.argsort(ap, kind="stable")
        cuts = np.searchsorted(ap[order], np.arange(self.n_spatial_bins + 1))
        self._lap = lap
        self._lap_cells = n_cells
        self._lap_rows = [order[cuts[a] : cuts[a + 1]] for a in range(self.n_spatial_bins)]
        if not bool(store.get(f"{prefix}_star_sharpened", False)):
            self.logger.warning(
                f"{self.name}: star rows are not sharpened (veldist sharpen="
                "True); the fitted dispersion runs ~h^2/(12 sigma) low."
            )

    def laplace_design(self, a: int) -> Float[np.ndarray, "s k"]:
        """Aperture ``a``'s star rows as a dense (n_stars, n_cells) matrix."""
        ptr, cell, mass = (self._lap[k] for k in ("star_indptr", "star_cell", "star_mass"))
        rows = self._lap_rows[a]
        M = np.zeros((len(rows), self._lap_cells))
        for j, r in enumerate(rows):
            M[j, cell[ptr[r] : ptr[r + 1]]] = mass[ptr[r] : ptr[r + 1]]
        return M

    def laplace_terms(
        self, a: int, mass: float, h0: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(Lt, g, h0)`` of aperture ``a`` (:mod:`dynamite.fitstat_pm`).

        ``mass``: the aperture's MGE projected mass (the data's scale in the
        solver). ``h0``: the expansion point in those units; default
        ``lap_h0[a] * mass``. An ``h0`` given (re-expansion about a model)
        is used as is and returned unchanged.
        """
        from dynamite import fitstat_pm  # noqa: PLC0415  # kept lazy, as written

        if h0 is None:
            h0 = self._lap["lap_h0"][a].ravel() * mass
        M = self.laplace_design(a)
        F, g = fitstat_pm.laplace_terms(M, h0, len(M), mass)
        Lt = fitstat_pm.laplace_lt(F, fitstat_pm.default_delta(len(M), mass))
        return Lt, g, h0

    def laplace_rowspace_basis(self, a: int) -> Float[np.ndarray, "k r"]:
        """Orthonormal basis V (K2, r) of aperture ``a``'s star row space
        (singular values > 1e-8 of the largest); range(F) for every h0. Cached."""
        cache = self.__dict__.setdefault("_lap_V", {})
        if a not in cache:
            _, sv, Vt = np.linalg.svd(self.laplace_design(a), full_matrices=False)
            cache[a] = np.ascontiguousarray(Vt[sv > 1e-8 * sv[0]].T)
        return cache[a]

    def laplace_rowspace_terms(
        self, a: int, mass: float, kappa: float, h0: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Row-space Laplace rows of aperture ``a``: ``(R, g, h0, Vd, mu_d, delta)``.

        ``R' R = V U_k mu_k U_k' V'`` keeps the eigenpairs of
        ``S = V'F V + delta I`` with ``mu >= kappa * delta``; the full
        ``F + delta I`` differs by ``delta (I - V V') + Vd diag(mu_d) Vd'``
        (``Vd = V U_dropped``). ``g`` and ``h0`` as :meth:`laplace_terms`.
        """
        from dynamite import fitstat_pm  # noqa: PLC0415  # kept lazy, as written

        if h0 is None:
            h0 = self._lap["lap_h0"][a].ravel() * mass
        M = self.laplace_design(a)
        F, g = fitstat_pm.laplace_terms(M, h0, len(M), mass)
        delta = fitstat_pm.default_delta(len(M), mass)
        V = self.laplace_rowspace_basis(a)
        mu, U = np.linalg.eigh(V.T @ F @ V + delta * np.eye(V.shape[1]))
        k = mu >= kappa * delta
        R = (np.sqrt(mu[k])[:, None] * U[:, k].T) @ V.T
        return R, g, h0, V @ U[:, ~k], mu[~k], delta


class GaussHermite(Kinematics, data.Integrated):
    """LOSVDs described by a Gauss Hermite expansion

    Using the Capellari et al 2016 convention
    """
    def __init__(self, **kwargs):
        # super goes left to right, i.e. first calls "Kinematics" __init__, then
        # calls data.Integrated's __init__
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        if hasattr(self, 'data'):
            self.max_gh_order = self.get_highest_order_gh_coefficient()
            self.n_apertures = self.n_spatial_bins
            self._data_raw = None
            self._data_with_sys_err = None

    def update_data(self, weight_solver_settings):
        """Update kinematics according to number_GH and GH_sys_err settings.

        The configuration file may include systematic errors of the GH
        kinematics coefficients which are to be considered in addition to the
        errors given in the data table. This method adds the systematic errors
        in quadrature.

        Also, adapt the number of GH coefficients to the number_GH setting
        in the configuration file.
        If number_GH (configuration file) is greater than max_GH_order (number
        of GH coefficients in the kinematics data file), columns with zeros
        `h<max_GH_order+1> dh<max_GH_order+1>` ... `h<number_GH> dh<number_GH>`
        will be added to the gh kinematics data. If number_GH is less than
        `max_GH_order`, the corresponding columns will be removed from the
        kinematics data.

        Parameters
        ----------
        weight_solver_settings : dict
            `Configuration.settings.weight_solver_settings` object.
            Must include the key `number_GH` and - if apply_systematic_error
            is set to `True` - the key `GH_sys_err`.
        """
        number_gh = weight_solver_settings['number_GH']
        if 'GH_sys_err' in weight_solver_settings.keys():
            systematics = weight_solver_settings['GH_sys_err']
            if type(systematics) is not str:
                txt = 'weight_solver_settings: GH_sys_err must be a string.'
                self.logger.error(txt)
                raise ValueError(txt)
            self.logger.info('Note: systematic GH errors exist (GH_sys_err) '
                             'and will be added in quadrature to the ' \
                             'observation errors in the data table.')
        if number_gh > self.max_gh_order:
            if 'GH_sys_err' in weight_solver_settings.keys():
                systematics = [float(x) for x in systematics.split(' ')]
                systematics = np.array(systematics)
                if any(systematics[self.max_gh_order:number_gh] <= 0):
                    txt = 'weight_solver_settings: GH_sys_err must be > 0 ' \
                          ' for extra GH coefficients.'
                    self.logger.error(txt)
                    raise ValueError(txt)
            cols_to_add = [f'{d}h{i+1}'
                           for i in range(self.max_gh_order, number_gh)
                           for d in ('', 'd')]
            self.data.add_columns(
                [np.zeros(self.n_apertures) for i in cols_to_add],
                names=cols_to_add)
            self.logger.info(f'Kinematics {self.name}: '
                             f'added all-zero gh columns {cols_to_add}.')
        elif number_gh < self.max_gh_order:
            cols_to_remove = [f'{d}h{i+1}'
                              for i in range(number_gh, self.max_gh_order)
                              for d in ('', 'd')]
            self.data.remove_columns(cols_to_remove)
            self.logger.info(f'Kinematics {self.name}: '
                             f'removed gh columns {cols_to_remove}.')
        if 'GH_sys_err' in weight_solver_settings.keys():
            # add the systematic uncertainties
            systematics = weight_solver_settings['GH_sys_err']
            if type(systematics) is str:
                systematics = systematics.split(' ')
                systematics = [float(x) for x in systematics]
            systematics = np.array(systematics)[0:number_gh]
            self.data['dv'] = np.sqrt(self.data['dv']**2 + systematics[0]**2)
            self.data['dsigma'] = \
                np.sqrt(self.data['dsigma']**2 + systematics[1]**2)
            for i in range(3, number_gh + 1):
                self.data[f'dh{i}'] = \
                    np.sqrt(self.data[f'dh{i}']**2 + systematics[i - 1]**2)
            self.logger.debug(f'Kinematics {self.name}: '
                              'applied systematic errors.')
        bad_err = [(int(bin) + 1, 'dv')
                   for bin in np.flatnonzero(self.data['dv'] <= 0)]
        bad_err += [(int(bin) + 1, 'dsigma')
                    for bin in np.flatnonzero(self.data['dsigma'] <= 0)]
        for i in range(3, number_gh + 1):
            bad_err += [(int(bin) + 1, f'dh{i}')
                        for bin in np.flatnonzero(self.data[f'dh{i}'] <= 0)]
        if len(bad_err) > 0:
            txt = 'Kinematics uncertainties cannot be zero or negative. ' \
                  'Consider editing the kinematics datafile(s) and/or ' \
                  f'GH_sys_err. Violating vbin_id / data_id: {bad_err}.'
            self.logger.error(txt)
            raise ValueError(txt)
        if 'GH_sys_err' in weight_solver_settings['GH_sys_err']:
            self.set_default_hist_width()
            self.set_default_hist_bins()

    def has_pops(self):
        """
        Identifies population data in the kinematics data file.

        If there is population data, it is removed from self.data.

        Returns
        -------
        bool
            True if population data is found, False otherwise.
        list
            List of population data columns

        """
        max_gh = self.get_highest_order_gh_coefficient()
        gh_cols = ['v', 'dv', 'sigma', 'dsigma']
        gh_cols += [f'{d}h{i}' for i in range(3, max_gh + 1) for d in ('','d')]
        pop_cols = [c for c in self.data.colnames[1:] if c not in gh_cols]
        self.data.remove_columns(pop_cols)
        has_pops = len(pop_cols) > 0
        pop_cols = self.data.colnames[:1] + pop_cols
        return has_pops, pop_cols

    def get_highest_order_gh_coefficient(self):
        """Get max order GH coeeff from data table

        Checks the data table for columns titled ['h{i}'] and ['dh{i}'], and
        return the largest i such that both exist

        Returns
        -------
        int
            the highest order GH present in the data table

        """
        colnames = self.data.colnames
        max_gh_check = (len(colnames) - 1) // 2  # First column is the vbin_id
        gh_order_in_table = [i for i in range(max_gh_check + 1)
                             if f'h{i}' in colnames and f'dh{i}' in colnames]
        try:
            max_gh_order = max(gh_order_in_table)
        except ValueError:
            max_gh_order = None
        return max_gh_order

    def read_file_old_format(self, filename):
        """Read the old format of GH kinematics

        Old format is that used in triaxialschwarzschild AKA schwpy codes

        Parameters
        ----------
        filename : string
            filename of old format of GH kinematics file

        Returns
        -------
        Astropy table
            the GH kinematics data

        """
        f = open(filename)
        header = f.readline()
        f.close()
        header = header.split()
        n_vbins, n_gh = header
        n_vbins, n_gh = int(n_vbins), int(n_gh)
        self.n_vbins = n_vbins
        self.n_gh = n_gh
        names = ['vbin_id', 'v', 'dv', 'sigma', 'dsigma', 'n_gh']
        for i_gh in range(3, self.n_gh+1):
            names += [f'h{i_gh}', f'dh{i_gh}']
        ncols = len(names)
        dtype = [float for i in range(ncols)]
        dtype[0] = int
        dtype[5] = int
        data = np.genfromtxt(filename,
                             skip_header=1,
                             names=names,
                             dtype=dtype)
        self.logger.debug(f'File {filename} read (old format)')
        if np.isnan(data).any():
            txt = f'Input file {filename} has nans'
            self.logger.error(f'{txt} at: {np.argwhere(np.isnan(data))}.')
            raise ValueError(txt)
        return data

    def convert_file_from_old_format(self,
                                     filename_old_format,
                                     filename_new_format):
        """Convert old format of GH kinematics to new format

        Old format is that used in triaxialschwarzschild AKA schwpy codes

        Parameters
        ----------
        filename_old_format : string
            filename of old/shwpy format of GH kinematics file
        filename_new_format : string
            desired filename of new Astropy ECSV format

        Returns
        -------
        None
            creates a an astropy ECSV file at filename_new_format

        """
        data = self.read_file_old_format(filename_old_format)
        data = table.Table(data)
        data.remove_column('n_gh')
        data.write(filename_new_format, format='ascii.ecsv')
        self.logger.debug(f'File {filename_new_format} written (new format)')
        return

    def convert_to_old_format(self,
                              filename_old_format,
                              weight_solver_settings):
        data = self.get_data()
        nbins = len(data)
        n_gh = weight_solver_settings['number_GH']
        # write comment string
        comment = '{0} {1}'.format(nbins, n_gh)
        idx = np.arange(nbins)+1
        velSym = data['v'].data
        dvelSym = data['dv'].data
        sigSym = data['sigma'].data
        dsigSym = data['dsigma'].data
        n_gh_col = np.full_like(velSym, n_gh)
        array_to_print = [idx, velSym, dvelSym, sigSym, dsigSym, n_gh_col]
        fmt = '%5i %13.13f %13.13f %13.13f %13.13f %5i '
        for i in range(3, n_gh+1):
            hi_Sym = data[f'h{i}'].data
            dhi_Sym = data[f'dh{i}'].data
            array_to_print += [hi_Sym, dhi_Sym]
            fmt += '%13.13f %13.13f '
        array_to_print = np.transpose(array_to_print)
        np.savetxt(filename_old_format,
                   array_to_print,
                   fmt = fmt,
                   header=comment,
                   comments='')
        self.logger.debug(f'File {filename_old_format} written (old format)')
        return 0

    def get_hermite_polynomial_coeffients(self, max_order):
        """Get Hermite poly coeffients

        Normalised as in eqn 14 of Capellari 16

        Parameters
        ----------
        max_order : int
            maximum order hermite polynomial desired e.g. max_order = 3 means
            use h0, h1, h2, h3

        Returns
        -------
        array (max_order+1, max_order+1)
            coeffients[i,j] = coef of x^j in polynomial of order i

        """
        coeffients = []
        for i in range(0, max_order+1):
            # physicists hermite polynomials
            coef_i = special.hermite(i)
            coef_i = coef_i.coefficients
            # reverse poly1d array so that j'th entry is coeefficient of x^j
            coef_i = coef_i[::-1]
            # scale according to eqn 14 of Capellari 16
            coef_i *= (special.factorial(i) * 2**i)**-0.5
            # fill poly(i) with zeros for 0*x^j for j>i
            coef_i = np.concatenate((coef_i, np.zeros(max_order-i)))
            coeffients += [coef_i]
        coeffients = np.vstack(coeffients)
        return coeffients

    def standardise_velocities(self, v, v_mu, v_sig):
        """ Take away v_mu, divide by v_sig

        Parameters
        ----------
        v : array
            input velocity array
        v_mu : array (n_regions,)
            gauss hermite v parameters
        v_sig : array (n_regions,)
            gauss hermite sigma parameters

        Returns
        -------
        array (n_regions,) + v.shape
            velocities whitened by array v_mu, v_sigma

        """
        v = np.atleast_2d(v)
        v_mu = np.atleast_1d(v_mu)
        v_sig = np.atleast_1d(v_sig)
        assert v_mu.shape==v_mu.shape
        w = (v.T - v_mu)/v_sig
        w = w.T
        return w

    def evaluate_hermite_polynomials(self,
                                     coeffients,
                                     w,
                                     standardised=True,
                                     v_mu=None,
                                     v_sig=None):
        """Evaluate Hermite polynomials

        Parameters
        ----------
        coeffients : array (n_herm, n_herm)
            coefficients of hermite polynomials as given by method
            ``get_hermite_polynomial_coeffients``
        w : array
            if standardised==True then w is array of shape (n_regions, n_vbins)
            of standardised (AKA whitened) velocities
            else, w is array of shape (n_vbins,) of physical velocities
            and arrays v_mu and v_sig with shape (n_regions,) must be set
        standardised : Boolean
            whether or not velocities w have been standardised by aperture v/sig
        v_mu : None or array shape (n_regions,)
            aperture v_mu's
        v_sig : None or array shape (n_regions,)
            aperture v_sigma's

        Returns
        -------
        array shape (n_herm, n_regions, n_vbins)
            array[i,j,:] is the i'th Hermite polynomial evaluated at
            standardised velocities w in the j'th region

        """
        if not standardised:
            w = self.standardise_velocities(w, v_mu, v_sig)
        n_herm = coeffients.shape[0]
        w_pow_i = np.stack([w**i for i in range(n_herm)])
        # coeffients has shape (n_herm, n_herm)
        # w_pow_i has shape (n_herm, n_regions, n_vbins)
        result = np.einsum('ij,jkl->ikl', coeffients, w_pow_i, optimize=False)
        return result

    def evaluate_losvd(self, v, v_mu, v_sig, h):
        r""" evaluate LOSVDs

        Evaluate the quantity

        .. math::

            \mathrm{LOSVD}(v) = \frac{1}{v_\sigma} \mathcal{N}(w; 0, 1^2)
                \Sigma_{m=0}^{M} h_m H_m(w)

        where normalised velocity :math:`w = (v-v_\mu)/v_\sigma`

        Parameters
        ----------
        v : array
            input velocity array
        v_mu : array (n_regions,)
            gauss hermite v parameters
        v_sig : array (n_regions,)
            gauss hermite sigma parameters
        h : array (n_hists, n_regions, n_herm)
            gauss hermite expansion coefficients

        Returns
        -------
        array shape same as v
            values of gauss hermite expansion evaluated at v

        """
        w = self.standardise_velocities(v, v_mu, v_sig)
        n_herm = h.shape[2]
        max_order = n_herm - 1
        coef = self.get_hermite_polynomial_coeffients(max_order=max_order)
        nrm = stats.norm()
        hpolys = self.evaluate_hermite_polynomials(coef, w)
        losvd = np.einsum('i,ij,kil,lij->kij',
                          1./v_sig,
                          nrm.pdf(w),
                          h,
                          hpolys,
                          optimize=False)
        return losvd

    def evaluate_losvd_normalisation(self, h):
        r"""Evaluate LOSVD normalisation

        Evaluate the normalising integral

        .. math::

            \int_{-\infty}^{\infty} \mathrm{LOSVD}(v) dv

        which for a GH expansion is given by

        .. math::

            \Sigma_{m=0}^{M} b_m a_m

        where
            - :math:`a_m` are the coefficients of w in the polynomial :math:`\Sigma_{m=0}^{M} h_m H_m(w)`
            - :math:`b_m` =
                    - 1 if m=0
                    - 0 if m is odd
                    - (m-1)!!    if m is non-zero and even

        and !! is a 'double factorial' - which does **not** mean two factorials
        but the product integers < n with same even/odd parity as n

        Parameters
        ----------
        v_sig : array (n_regions,)
            gauss hermite sigma parameters
        h : array (n_hists, n_regions, n_herm)
            gauss hermite expansion coefficients for some number of histograms
            and regions

        Returns
        -------
        array (n_hists, n_regions)
        """
        n_herm = h.shape[2]
        max_order = n_herm - 1
        # coeffients[i,j] = coef of x^j in polynomial of order i
        coef = self.get_hermite_polynomial_coeffients(max_order=max_order)
        a_m = np.einsum('ijk,kl', h, coef)
        b_m = np.arange(0, max_order+1, 1)
        b_m = special.factorial2(b_m - 1)
        b_m[0] = 1.
        b_m[1::2] = 0.
        normalisation = np.sum(b_m * a_m, 2)
        return normalisation

    def get_gh_expansion_coefficients(self,
                                      v_mu=None,
                                      v_sig=None,
                                      vel_hist=None,
                                      max_order=4):
        """Calcuate GH expansion coeffients given an LOSVD

        Expand LOSVD around a given v_mu and v_sig using eqn 7 of
        vd Marel & Franx 93, ApJ 407,525

        Parameters
        ----------
        v_mu : array (n_regions,)
            gauss hermite v parameters
        v_sig : array (n_regions,)
            gauss hermite sigma parameters
        vel_hist : Histogram object
            velocity histograms where vel_hist.y has shape
            (n_orbits, n_vbins, n_regions)
        max_order : int
            maximum order hermite polynomial desired in the expansion
            e.g. max_order = 1 --> use h0, h1
            i.e. number of hermite polys = max_order + 1

        Returns
        -------
        h : array (n_hists, n_regions, max_order+1)
            where h[i,j,k] is order k GH coeffient of histogram i in region j

        """
        assert max_order>=0
        w = self.standardise_velocities(vel_hist.x, v_mu, v_sig)
        coef = self.get_hermite_polynomial_coeffients(max_order=max_order)
        nrm = stats.norm()
        hpolys = self.evaluate_hermite_polynomials(coef, w)
        # TODO: optimize the next line for (i) vel_hist.dx is constant, (ii)
        # arrays are too large for memory e.g. using dask
        h = np.einsum('ijk,kj,lkj,j->ikl', # integral in eqn 7
                      vel_hist.y,
                      nrm.pdf(w),
                      hpolys,
                      vel_hist.dx,
                      optimize=True)  # ~1.5x faster, intermediates stay small
        h *= 2 * np.pi**0.5 # pre-factor in eqn 7
        return h

    def transform_orblib_to_observables(self,
                                        losvd_histograms,
                                        weight_solver_settings):
        number_gh = weight_solver_settings['number_GH']
        v_mu = self.data['v']
        v_sig = self.data['sigma']
        orblib_gh_coefs = self.get_gh_expansion_coefficients(
            v_mu=v_mu,
            v_sig=v_sig,
            vel_hist=losvd_histograms,
            max_order=number_gh)
        # in triaxnnls, GH coefficients are divided by velocity spacing of the
        # histogram. This is equivalent to normalising LOSVDs as probability
        # densities before calculating the GH coefficients. For now, do as was
        # done previously:
        dv = losvd_histograms.dx
        assert np.allclose(dv, dv[0]), 'LOSVD velocity spacing must be uniform'
        orblib_gh_coefs /= dv[0]
        # remove h0 as this is not fit
        orblib_gh_coefs = orblib_gh_coefs[:,:,1:]
        return orblib_gh_coefs

    def get_observed_values_and_uncertainties(self, weight_solver_settings):
        """Extract mean/sigma from the GH kinematics

        Parameters
        ----------
        weight_solver_settings : dict
            `Configuration.settings.weight_solver_settings` object.
            Must include the key `number_GH`.

        Returns
        -------
        tuple
            (observed_values, uncertainties), where:
            - observed_values is array of GH expansion coefficients of shape
            (n_apertures, number_GH)
            - uncertainties is array of uncertainties on GH expansion
            coefficients of shape (n_apertures, number_GH)

        """
        number_gh = weight_solver_settings['number_GH']
        gh_data = self.get_data()
        # construct observed values
        observed_values = np.zeros((self.n_apertures, number_gh))
        # h1, h2 = 0, 0
        # h3, h4, etc... are taken from the data table
        for i in range(3, number_gh + 1):
            observed_values[:, i - 1] = gh_data[f'h{i}']
        # construct uncertainties
        uncertainties = np.zeros_like(observed_values)
        # uncertainties on h1,h2 from vdMarel + Franx 93, ApJ 407,525
        uncertainties[:, 0] = gh_data['dv'] / np.sqrt(2) / gh_data['sigma']
        uncertainties[:, 1] = gh_data['dsigma'] / np.sqrt(2) / gh_data['sigma']
        # uncertainties h3, h4, etc... are taken from data table
        for i in range(3, number_gh + 1):
            uncertainties[:, i - 1] = gh_data[f'dh{i}']
        return observed_values, uncertainties

    def set_default_hist_width(self, n_sig=3.):
        r"""Sets default histogram width

        Set it to

        :math:`2 * \max(|v| + n_\mathrm{sig}*\sigma)`

        i.e. double the largest velcoity present in the observed LOSVD

        Parameters
        ----------
        n_sig : float
            number of sigma above mean velocity to extend the velocity histogram

        """
        v, sig = self.data['v'], self.data['sigma']
        max_abs_v_plus_3sig = np.max(np.abs(v) + n_sig*sig)
        hist_width = 2.*max_abs_v_plus_3sig
        self.hist_width = float(hist_width)

    def set_default_hist_center(self):
        """Sets default histogram center to 0.

        """
        self.hist_center = 0.

    def set_default_hist_bins(self, f_sig=0.1):
        """Sets default nbins so they are roughly f_sig*min(sig)

        Parameters
        ----------
        f_sig : float
            fraction of minimum sigma to (approximately) set histogram bin width

        """
        sig = self.data['sigma']
        dv_approx = f_sig * np.min(sig)
        hist_bins = np.ceil(self.hist_width/dv_approx)
        hist_bins = int(hist_bins)
        # hist_bins must be odd
        if hist_bins%2==0:
            hist_bins += 1
        self.hist_bins = hist_bins

class Histogram(object):
    """LOSVD histograms

    Parameters
    ----------
    xedg : array (n_bins+1,)
        histogram bin edges
    y : (n_orbits, n_bins, n_apertures)
        histogram values

    Attributes
    ----------
    x : array (n_bins,)
        bin centers
    dx : array (n_bins,)
        bin widths

    """
    def __init__(self, xedg=None, y=None):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        self.xedg = xedg
        self.x = (xedg[:-1] + xedg[1:])/2.
        self.dx = xedg[1:] - xedg[:-1]
        self.y = y

    def get_normalisation(self):
        """Get the normalsition

        Calculates ``Sum_i losvd_i * dv_i``

        Returns
        -------
        float
            the normalisation

        """
        na = np.newaxis
        norm = np.sum(self.y*self.dx[na,:,na], axis=1)
        return norm

    def scale_x_values(self, scale_factor):
        """scale the velocity array

        scales vel array, and dv

        Parameters
        ----------
        scale_factor : float

        Returns
        -------
        None
            resets ``self.xedg``, ``self.x``, ``self.dx`` to rescaled versions

        """
        self.xedg *= scale_factor
        self.x *= scale_factor
        self.dx *= scale_factor

    def get_mean(self):
        """Get the mean velocity

        Returns
        -------
        array shape (n_orbits, n_apertures)
            mean velcoity of losvd

        """
        na = np.newaxis
        mean = np.sum(self.x[na,:,na] * self.y * self.dx[na,:,na], axis=1)
        norm = self.get_normalisation()
        # ignore invalid operations resulting in np.nan (such as 0/0 -> np.nan)
        with np.errstate(invalid='ignore'):
            mean /= norm
        return mean

    def get_sigma(self, get_mean=False):
        """Get the velocity dispersions

        Parameters
        ----------
        get_mean : bool, optional
            If True, return both the mean velocities and their dispersions.
            This option has been included to avoid calculating the mean twice
            when both means and dispersions are required. The default is False.

        Returns
        -------
        If get_mean=False:
        array of shape (n_orbits, n_apertures)
            velocity dispersion of losvd

        If get_mean=True:
        tuple (mean, sigma) where mean and sigma are arrays of shape
        (n_orbits, n_apertures)

        """
        na = np.newaxis
        mean = self.get_mean()
        v_minus_mu = self.x[na,:,na]-mean[:,na,:]
        var = np.sum(v_minus_mu**2. * self.y * self.dx[na,:,na],
                     axis=1)
        norm = self.get_normalisation()
        var /= norm
        sigma = var**0.5
        if get_mean:
            return mean, sigma
        else:
            return sigma

    def get_mean_sigma_gaussfit(self):
        """Get the mean velocity and velocity dispersion from fitted Gaussians

        Returns
        -------
        array shape (n_orbits, n_apertures)
            mean velocity of losvd
        array shape (n_orbits, n_apertures)
            velocity dispersion of losvd

        """
        v_mean, v_sigma = self.get_sigma(get_mean=True) # fit starting values
        def gauss(x, a, mean, sigma):
            return a*np.exp(-(x-mean)**2/(2.*sigma**2))
        for orbit in range(self.y.shape[0]):
            for aperture in range(self.y.shape[-1]):
                err_msg=f'{orbit=}, {aperture=}: ' \
                        f'{v_mean[orbit,aperture]=}, ' \
                        f'{v_sigma[orbit,aperture]=}.'
                if not (np.isnan(v_mean[orbit,aperture]) or
                        np.isnan(v_sigma[orbit,aperture])): # nan?
                    if v_sigma[orbit,aperture] > 0: # positive sigma?
                        p_initial = \
                            [1 / (v_sigma[orbit,aperture] * np.sqrt(2*np.pi)),
                             v_mean[orbit,aperture],
                             v_sigma[orbit,aperture]]
                        try:
                            p_opt, _ = curve_fit(gauss,
                                                 self.x,
                                                 self.y[orbit,:,aperture],
                                                 p0=p_initial,
                                                 method='trf')
                        except:
                            self.logger.warning(f'{err_msg} Gaussfit failed. '
                                                'Will use mean and sigma from '
                                                'histogram moments.')
                        else:
                            v_mean[orbit,aperture] = p_opt[1] # update v_mean
                            v_sigma[orbit,aperture] = p_opt[2] # update v_sigma
                    else:
                        self.logger.info(f'{err_msg} Will use mean and sigma '
                           'from histogram moments due to non-positive sigma.')
                else:
                    self.logger.debug(f'{err_msg}')
        return v_mean, v_sigma

class Histogram2D(object):
    """Proper motion histograms  !!!WORK IN PROGRESS!!!

    Parameters
    ----------
    xedg : tuple (array(n_bins[0]+1), array(n_bins[1]+1))
        2d histogram bin edges
    y : array (n_orbits, n_bins[0], n_bins[1], n_apertures)
        histogram values

    Attributes
    ----------
    x : tuple (array(n_bins[0], ), array(n_bins[1], ))
        bin centers
    dx : tuple (array(n_bins[0], ), array(n_bins[1], ))
        bin widths

    """
    def __init__(self, xedg=None, y=None):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        self.xedg = tuple(xedg)
        self.x = tuple( (x[:-1] + x[1:]) / 2 for x in xedg )
        self.dx = tuple( x[1:] - x[:-1] for x in xedg )
        self.y = y

    def get_normalisation(self):
        """Get the normalisation

        2D normalisation of the form

        Calculates ``Sum_ij y_ij * area_ij = Sum_ij y_ij * dx[0]_i * dx[1]_j``

        Returns
        -------
        array (n_orbits, n_apertures)
            the normalisation

        """
        na = np.newaxis
        norm = np.sum(self.y * self.dx[0][na,:,na,na] * self.dx[1][na,na,:,na],
                      axis=(1,2))
        return norm

    def scale_x_values(self, scale_factor):
        """scale the velocity array

        scales vel array, and dv

        Parameters
        ----------
        scale_factor : float

        Returns
        -------
        None
            resets ``self.xedg``, ``self.x``, ``self.dx`` to rescaled versions

        """
        self.xedg = tuple( x * scale_factor for x in self.xedg )
        self.x = tuple( x * scale_factor for x in self.x )
        self.dx = tuple( x * scale_factor for x in self.dx )

    def get_mean(self):
        """Get the mean velocities

        Returns
        -------
        tuple of arrays, shape ((n_orbits, n_apertures),(n_orbits, n_apertures))
            mean velocity components

        """
        na = np.newaxis
        # mean = np.sum(self.x[na,:,na] * self.y * self.dx[na,:,na], axis=1)
        mean = (np.sum(self.x[0][na,:,na] * np.sum(self.y*self.dx[1][na,na,:,na], axis=2) * self.dx[0][na,:,na], axis=1),
                np.sum(self.x[1][na,:,na] * np.sum(self.y*self.dx[0][na,:,na,na], axis=1) * self.dx[1][na,:,na], axis=1))
        norm = self.get_normalisation()
        # ignore invalid operations resulting in np.nan (such as 0/0 -> np.nan)
        with np.errstate(invalid='ignore'):
            # mean /= norm
            mean = tuple(m / norm for m in mean)
        return mean

    def get_sigma(self, get_mean=False):
        """Get the velocity dispersions

        Parameters
        ----------
        get_mean : bool, optional
            If True, return both the mean velocities and their dispersions.
            This option has been included to avoid calculating the mean twice
            when both means and dispersions are required. The default is False.

        Returns
        -------
        If get_mean=False:
        tuple of arrays, shape ((n_orbits, n_apertures),(n_orbits, n_apertures))
            velocity dispersion components

        If get_mean=True:
        tuple of tuples ((mean_x, mean_y), (sigma_x, sigma_y)) where the mean
        and sigma components are each arrays of shape (n_orbits, n_apertures)

        """
        na = np.newaxis
        mean = self.get_mean()
        v_minus_mu = tuple(self.x[dim][na,:,na]-mean[dim][:,na,:] for dim in range(2))
        var = (np.sum(v_minus_mu[0]**2. * np.sum(self.y*self.dx[1][na,na,:,na], axis=2) * self.dx[0][na,:,na], axis=1),
               np.sum(v_minus_mu[1]**2. * np.sum(self.y*self.dx[0][na,:,na,na], axis=1) * self.dx[1][na,:,na], axis=1))
        norm = self.get_normalisation()
        var = tuple(v / norm for v in var)
        sigma = tuple(v**0.5 for v in var)
        if get_mean:
            return mean, sigma
        else:
            return sigma

    def get_cov(self, i_orbit, i_ap):
        """Get an orbits's and aperture's velocity distribution's covariance
        matrix

        Parameters
        ----------
        i_orbit : integer
            The orbit index
        i_ap : integer
            The index of the aperture (spatial bin)

        Returns
        -------
        array shape (2, 2)
            The covariance matrix, holding the vx and vy variances in its
            [0, 0] and [1, 1] cells and the covariance in its off-diagonal
            elements.
        """
        vx_vy = [np.ravel(v) for v in np.meshgrid(*self.x, indexing='ij')]
        cov = np.cov(*vx_vy,
                     aweights=np.ravel(self.y[i_orbit, ..., i_ap]),
                     bias=True)
        return cov

    def get_mean_sigma_gaussfit(self):
        """Get the mean velocity and velocity dispersion from fitted Gaussians
        FIXME: NOT IMPLEMENTED YET!!!

        Returns
        -------
        array shape (n_orbits, n_apertures)
            mean velocity of losvd
        array shape (n_orbits, n_apertures)
            velocity dispersion of losvd

        """
        v_mean = self.get_mean() # starting values for fit
        v_sigma = self.get_sigma() # starting values for fit
        def gauss(x, a, mean, sigma):
            return a*np.exp(-(x-mean)**2/(2.*sigma**2))
        for orbit in range(self.y.shape[0]):
            for aperture in range(self.y.shape[-1]):
                err_msg=f'{orbit=}, {aperture=}: ' \
                        f'{v_mean[orbit,aperture]=}, ' \
                        f'{v_sigma[orbit,aperture]=}.'
                if not (np.isnan(v_mean[orbit,aperture]) or
                        np.isnan(v_sigma[orbit,aperture])): # nan?
                    if v_sigma[orbit,aperture] > 0: # positive sigma?
                        p_initial = \
                            [1 / (v_sigma[orbit,aperture] * np.sqrt(2*np.pi)),
                             v_mean[orbit,aperture],
                             v_sigma[orbit,aperture]]
                        try:
                            p_opt, _ = curve_fit(gauss,
                                                self.x,
                                                self.y[orbit,:,aperture],
                                                p0=p_initial,
                                                method='trf')
                        except:
                            self.logger.warning(f'{err_msg} Gaussfit failed. '
                                                'Will use mean and sigma from '
                                                'histogram moments.')
                            # v_mean[orbit,aperture] = np.nan # update v_mean
                            # v_sigma[orbit,aperture] = np.nan # update v_sigma
                        else:
                            v_mean[orbit,aperture] = p_opt[1] # update v_mean
                            v_sigma[orbit,aperture] = p_opt[2] # update v_sigma
                    else:
                        self.logger.info(f'{err_msg} Will use mean and sigma '
                           'from histogram moments due to non-positive sigma.')
                else:
                    self.logger.debug(f'{err_msg}')
        return v_mean, v_sigma

class BayesLOSVD(LaplaceStatistic, Kinematics, data.Integrated):
    """Bayes LOSVD kinematic data

    Optional config keys ``statistic`` (``'diag'`` default, or ``'laplace'``:
    the per-star likelihood of a veldist 1D fit, see
    :class:`LaplaceStatistic`) and ``star_file`` (the veldist sidecar with
    the ``LOS_*`` per-star keys; default ``<datafile stem>_stars.npz`` in
    the input directory).
    """
    def __init__(self, statistic='diag', star_file=None, **kwargs):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        self._set_statistic(statistic)
        # super goes left to right, i.e. first calls "Kinematics" __init__, then
        # calls data.Integrated's __init__
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        if hasattr(self, 'data'):
            self.convert_losvd_columns_to_one_multidimensional_column()
            self.set_mean_v_and_sig_v_per_aperture()
            if self.statistic == 'laplace':
                f = star_file or os.path.splitext(
                    os.path.basename(self.datafile))[0] + '_stars.npz'
                store = dict(np.load(self.input_directory + f, allow_pickle=False))
                self._laplace_setup(store, 'LOS', np.asarray(self.data['losvd']))

    def has_pops(self):
        """
        Identifies population data in the kinematics data file.

        If there is population data, it is removed from self.data.

        Returns
        -------
        bool
            True if population data is found, False otherwise.
        list
            List of population data columns

        """
        kin_cols = ['binID_BayesLOSVD', 'bin_flux', 'binID_dynamite',
                    'v', 'sigma', 'xbin', 'ybin']
        pop_cols = [c for c in self.data.colnames if c not in kin_cols
                    and not any(c.startswith(s) for s in ['losvd', 'dlosvd'])]
        self.data.remove_columns(pop_cols)
        has_pops = len(pop_cols) > 0
        pop_cols = ['binID_dynamite'] + pop_cols
        return has_pops, pop_cols

    def convert_losvd_columns_to_one_multidimensional_column(self):
        """Convert 1D to multi-dim columns

        ECSV files can save 1D columns, but useful to work with multi-dim
        columns for the LOSVSD. This method converts.

        Returns
        -------
        Re-sets ``self.data['losvd']`` and ``self.data['dlosvd']`` to multi-dim
        columns

        """
        nbins = self.data.meta['nbins']
        nv = self.data.meta['nvbins']
        losvd_mean = np.zeros((nbins,nv))
        losvd_sigma = np.zeros((nbins,nv))
        for j in range(nv):
            losvd_mean[:,j] = self.data[f'losvd_{j}']
            self.data.remove_column(f'losvd_{j}')
            losvd_sigma[:,j] = self.data[f'dlosvd_{j}']
            self.data.remove_column(f'dlosvd_{j}')
        bad_err = np.nonzero(losvd_sigma <= 0)
        if len(bad_err[0]) > 0:
            txt = 'Kinematics uncertainties cannot be zero or negative. '
            txt += f'Violating binID / vbin pair(s): {list(zip(*bad_err))}.'
            self.logger.error(txt)
            raise ValueError(txt)
        self.data['losvd'] = losvd_mean
        self.data['dlosvd'] = losvd_sigma

    def convert_multidimensional_losvd_columns_to_univariate(self):
        """Convert multi-dim columns to 1D

        ECSV files can save 1D columns, but useful to work with multi-dim
        columns for the LOSVSD. This method converts.

        Returns
        -------
        Re-sets ``self.data['losvd']`` and ``self.data['dlosvd']`` to 1D columns
        called ``self.data['losvd_{i}']`` and ``self.data['dlosvd_{i}']`` for
        i = 1, ..., N_LOSVD_bins

        """
        # UNUSED nbins = self.data.meta['nbins']
        nv = self.data.meta['nvbins']
        losvd_mean = self.data['losvd']
        losvd_sigma = self.data['dlosvd']
        for j in range(nv):
            self.data[f'losvd_{j}'] = losvd_mean[:,j]
            self.data[f'dlosvd_{j}'] = losvd_sigma[:,j]
        self.data.remove_column('losvd')
        self.data.remove_column('dlosvd')

    def save_data_table(self, outfile=None):
        """Special save method for BayesLOSVD data.

        Handles conversion from multi-dim --> 1D columns. Should supercede the
        generic method ``dyn.data.Data.save``

        Parameters
        ----------
        outfile : string, optional
            Name of output file. If None, overwrite the data file.
            The default is None.

        """
        if outfile is None:
            outfile = self.datafile
            if hasattr(self, 'input_directory'):
                outfile = self.input_directory + outfile
        self.convert_multidimensional_losvd_columns_to_univariate()
        self.data.write(outfile, format='ascii.ecsv', overwrite=True)
        self.convert_losvd_columns_to_one_multidimensional_column()

    def load_hdf5(self, filename):
        """
        Load a hdf5 file of BAYES-LOSVD output

        Borrowed from bayes_losvd_load_hdf5.py

        Parameters
        ----------
        filename : string
            the hdf5 file of BayesLOSVD output

        Returns
        -------
        dict
            data read from BayesLOSVD output file

        """
        self.logger.info("Loading "+filename+" data")
        # Checking file exists
        if not os.path.exists(filename):
            self.logger.error("Cannot find file "+filename)
        # Open file
        self.logger.debug("# Opening file")
        f = h5py.File(filename,'r')
        # Defining output dictionary
        struct = {}
        # Filling up dictionary
        self.logger.debug("# Loading input data:")
        input_data = f['in']
        for key,values in input_data.items():
            self.logger.debug(' - '+key)
            struct[key] = np.array(values)
            if np.isnan(struct[key]).any():
                txt = f'Input file {filename} has nans'
                self.logger.error(f'{txt} at: '
                                  f'{np.argwhere(np.isnan(struct[key]))}.')
                raise ValueError(txt)
        if f.get("out") is not None:
            self.logger.debug("# Loading Stan results:")
            output_data = f['out']
            bins_list   = list(output_data.keys())
            for idx in bins_list:
                tmp = f['out/'+idx]
                struct[int(idx)] = {}
                for key,values in tmp.items():
                    self.logger.debug(' - ['+idx+'] '+key)
                    v_array = np.array(values)
                    struct[int(idx)][key] = v_array
                    if np.isnan(v_array).any():
                        txt = f'Input file {filename} has nans'
                        self.logger.error(f'{txt} at: '
                                          f'{np.argwhere(np.isnan(v_array))}.')
                        raise ValueError(txt)
        self.logger.info("load_hdf5 is DONE")
        return struct

    def write_losvds_to_ecsv_format(self,
                                    filename=None,
                                    outfile='bayes_losvd_kins.ecsv'):
        """Convert BayesLOSVD output to ECSV

        Reads in the hdf5 BayesLOSVD output file for all spatial bins.
        Saves the median and 68% Bayesian Credible Interval of the LOSVD in each
        LOSVD bin, into an astropy ECSV file.

        Parameters
        ----------
        filename : string
            BayesLOSVD hdf5 output file for all spatial bins.
        outfile : string
            desired name of output ECSV file

        Returns
        -------
        None

        """
        result = self.load_hdf5(filename)
        dv = float(result['velscale'])
        vcent = result['xvel']
        nv = len(vcent)
        completed_bins = [i for i in result.keys() if type(i) is int]
        completed_bins = np.sort(completed_bins)
        nbins = len(completed_bins)
        losvd_mean = np.zeros((nbins,nv))
        losvd_sigma = np.zeros((nbins,nv))
        # put the data in a table
        data = table.Table()
        data['binID_BayesLOSVD'] = completed_bins
        data['bin_flux'] = np.zeros(nbins)
        # completed_bins may have gaps i.e. some bins may not be completed, so
        # to fill arrays use a counter `i` - do not use completed_bins as index
        for i,i_bin in enumerate(completed_bins):
            # get median LOSVD
            losvd_mean[i] = result[i_bin]['losvd'][2]
            # get 68% BCI
            bci_68 = result[i_bin]['losvd'][3] - result[i_bin]['losvd'][1]
            losvd_sigma[i] = 0.5*bci_68
            # add bin fluxes to the table
            data['bin_flux'][i] = result['bin_flux'][i_bin]
        # BAYES-LOSVD returns the velocity array (and losvds) in descening order
        # let's flip them to make it easier to work with later
        vcent = vcent[::-1]
        losvd_mean = losvd_mean[:,::-1]
        losvd_sigma = losvd_sigma[:,::-1]
        # BayesLOSVD bin indexing starts at 0 and some bins may be missing, but:
        # 1) orblib_f.f90 assumes bins start at 1
        # 2) LegacyOrbitLibrary.read_orbit_base assumes that no bins are missing
        # so let's introduce a binID_dynamite which satisfies these requirements
        data['binID_dynamite'] = np.arange(nbins)+1
        for j in range(nv):
            data[f'losvd_{j}'] = losvd_mean[:,j]
            data[f'dlosvd_{j}'] = losvd_sigma[:,j]
        # add meta-data
        meta = {'dv':dv, 'vcent':list(vcent), 'nbins':nbins, 'nvbins':nv}
        data.meta = meta
        data.write(outfile, format='ascii.ecsv', overwrite=True)
        self.logger.info(f'BayesLOSVD output written to {outfile}.')
        return

    def write_aperture_and_bin_files(self,
                                     filename=None,
                                     angle_deg=0.,
                                     center='max_flux',
                                     aperture_filename='aperture.dat',
                                     bin_filename='bins.dat'):
        """
        Write ``aperture.dat`` and ``bins.dat`` files

        Parameters
        ----------
        filename : string
            filename XXX_results.hdf5 of BAYES-LOSVD output (all bins combined)
        angle_deg : float
            Angle in degrees measured counter clockwise from the galaxy major
            axis to the X-axis of the input data
        center : tuple or string
            either pair of floats (x0,y0) defining center in pixel co-ordinates
            or string 'max_flux'
        aperture_filename : string
            name of aperture file
        bin_filename : string
            name of bins file

        """
        def get_pixel_info(x):
            """Get pixel information for aperture.dat given 1D image co-ords

            Given image co-ordinates x, gives (i) the likely pixel spacing dx
            assuming x are from a regular grid, and dx is the minimum spacing
            between sorted x, (ii) the minimum x in the range, (iii) the number
            of pixels, (iii) the pixel edges

            ** this will fail if there are no adjacent values in x **

            """
            ux = np.unique(x) # this is sorted
            dx = ux[1:] - ux[:-1]
            dx = np.min(dx)
            min_x, max_x = ux[0], ux[-1]
            nx = np.round((max_x - min_x)/dx) + 1
            x_cnt = min_x + np.arange(nx) * dx
            x_edg = np.concatenate((x_cnt-dx/2., [x_cnt[-1]+dx/2.]))
            x_rng = x_edg[-1] - x_edg[0]
            min_x_rng = x_edg[0]
            return min_x_rng, x_rng, x_edg, x_cnt, dx, int(nx)
        result = self.load_hdf5(filename)
        # find bins which appear in the data table
        idx = np.isin(result['binID'], self.data['binID_BayesLOSVD'])
        x = result['x'][idx]
        y = result['y'][idx]
        # center the object
        if center == 'max_flux':
            pixel_flux = result['flux'][idx]
            idx_max_flux = np.argmax(pixel_flux)
            x_center = x[idx_max_flux]
            y_center = y[idx_max_flux]
        else:
            x_center, y_center = center
        x -= x_center
        y -= y_center
        # get bin IDs
        binID_bl = result['binID'][idx]
        binID_dyn = self.map_binID_blosvd_to_binID_dynamite(binID_bl)
        # get bin centers and add to the data table
        xbin = result['xbin'] - x_center
        ybin = result['ybin'] - y_center
        self.data['xbin'] = xbin[self.data['binID_BayesLOSVD']]
        self.data['ybin'] = ybin[self.data['binID_BayesLOSVD']]
        self.save_data_table()
        # get pixel sizes
        min_x, x_rng, x_edg, x_cnt, dx, nx = get_pixel_info(x)
        min_y, y_rng, y_edg, y_cnt, dy, ny = get_pixel_info(y)
        # Create aperture.dat
        aperture_file = open(aperture_filename, 'w')
        aperture_file.write('#counter_rotation_boxed_aperturefile_version_2 \n')
        string = '\t{0:<.6f}\t{1:<.6f} \n'.format(min_x, min_y)
        aperture_file.write(string)
        string = '\t{0:<.6f}\t{1:<.6f} \n'.format(x_rng, y_rng)
        aperture_file.write(string)
        string = '\t{0:<.6f} \n'.format(angle_deg)
        aperture_file.write(string)
        string = '\t{0}\t{1} \n'.format(nx, ny)
        aperture_file.write(string)
        aperture_file.close()
        # Write bins.dat file
        ix = np.digitize(x, x_edg)
        ix -= 1
        iy = np.digitize(y, y_edg)
        iy -= 1
        grid = np.zeros((nx, ny), dtype=int)
        grid[ix, iy] = binID_dyn
        comment_line = '#Counterrotation_binning_version_1\n'
        grid_size = nx*ny
        first_line = '{0}\n'.format(grid_size)
        flattened_grid = grid.T.flatten()
        bins_file = open(bin_filename, 'w')
        bins_file.write(comment_line)
        bins_file.write(first_line)
        for i in range(grid_size):
            string = f'\t{flattened_grid[i]}'
            bins_file.write(string)
            # line-break every tenth line
            if i%10==9:
                bins_file.write('\n')
        bins_file.write('\n')
        bins_file.close()

    def map_binID_blosvd_to_binID_dynamite(self, binID_blosvd):
        """Map BayesLOSVD binIDs to DYNMAITE binIDs.

        Assumes that the table `self.data` has colums `binID_BayesLOSVD` and
        `binID_dynamite` which define the mapping. Any binID_blosvd with no
        corresponding binID_dynamite are given binID_dynamite=0.

        Parameters
        ----------
        binID_blosvd : array
            array of BayesLOSVD binIDs

        Returns
        -------
        type
            corresponding array of DYNMAITE binIDs

        """
        # first find binID_blosvd's which have no corresponding binID_dynamite
        idx_missing = np.isin(binID_blosvd, self.data['binID_BayesLOSVD'])
        idx_missing = np.where(idx_missing==False)
        # do the mapping - the method to do this is taken from
        # https://stackoverflow.com/q/13572448/11231128
        idx_srt_binid_blosvd = np.argsort(self.data['binID_BayesLOSVD'])
        srt_binid_blosvd = self.data['binID_BayesLOSVD'][idx_srt_binid_blosvd]
        srt_binid_dynamite = self.data['binID_dynamite'][idx_srt_binid_blosvd]
        index = np.digitize(binID_blosvd, srt_binid_blosvd, right=True)
        binID_dynamite = srt_binid_dynamite[index]
        # for missing entries, replace with 0
        binID_dynamite[idx_missing] = 0
        return binID_dynamite

    def set_default_hist_width(self, scale=1):
        """Set orbit histogram width

        Set it to a multiple of data histogram width. Default 2 i.e. double to
        width of observed data. Sets result to attribute ``self.hist_width``

        Parameters
        ----------
        scale : float
            scale factor

        """
        vmin = self.data.meta['vcent'][0] - self.data.meta['dv']/2
        vmax = self.data.meta['vcent'][-1] + self.data.meta['dv']/2
        max_vabs = np.max(np.abs([vmin, vmax]))
        self.hist_width = 2 * scale * max_vabs

    def set_default_hist_center(self):
        """Sets orbit histogram center to 0
        """
        self.hist_center = 0.

    def set_default_hist_bins(self, oversampling_factor=1):
        """Set default LOSVD nbins for orblibs

        Uses velocity spacing of the data divided by oversampling_factor.
        Also forces nbins to be odd, so that central bin in 0-centered.

        Parameters
        ----------
        oversampling_factor : float
            scale factor to divide the data velocity spacing

        Returns
        -------
        Sets the result to attribute `self.hist_bins`

        """
        # UNUSED data_dv = self.data.meta['dv']
        orblib_dv = self.data.meta['dv']/oversampling_factor
        orblib_nbins = self.hist_width/orblib_dv
        orblib_nbins = int(np.ceil(orblib_nbins))
        # make nbins odd so histogrammed centered on 0 (allows orbit flipping)
        if orblib_nbins % 2 == 0:
            orblib_nbins += 1
        self.hist_bins = orblib_nbins

    def center_v_systemic(self, v_systemic='flux_weighted'):
        """Center the LOSVD histograms on systemtic velocity

        Uses velocity spacing of the data divided by oversampling_factor.
        Also forces nbins to be odd, so that central bin in 0-centered.

        Parameters
        ----------
        v_systemic : string or float. If 'flux_weighted', then use the flux
            weighted mean-velocity of the kinematics. Otherwise, provide a float
            directly.

        Returns
        -------
        Sets the result to attribute `self.hist_bins`

        """
        if v_systemic=='flux_weighted':
            v_systemic = np.sum(self.data['bin_flux']*self.data['v'])
            v_systemic /= np.sum(self.data['bin_flux'])
        vcent_new = np.array(self.data.meta['vcent'])-v_systemic
        self.data.meta['vcent'] = list(vcent_new)
        self.set_mean_v_and_sig_v_per_aperture()
        return

    def set_mean_v_and_sig_v_per_aperture(self):
        """get mean and dispersion

        Returns
        -------
        creates columns ``self.data['v']`` and ``self.data['sigma']``

        """
        # the marginalised LOSVDs saved by BAYES-losvd do not sum to 1 -
        # we must account for this when calculating moments
        losvd = (self.data['losvd'].T/np.sum(self.data['losvd'], 1)).T
        v_array = self.data.meta['vcent']
        mu_v = np.sum(v_array * losvd, 1)
        var_v = np.sum((v_array - mu_v[:,np.newaxis])**2 * losvd, 1).T
        sig_v = var_v**0.5
        self.data['v'] = mu_v
        self.data['sigma'] = sig_v

    def rebin_orblib_to_observations(self, losvd_histograms):
        """Rebin orblib to velocity spacing of observations

        Creates a matrix ``f`` with ``cdf_regrid_matrix``, taking orblib vbin
        masses to data vbin masses. Multiplies orblib losvd_histograms by f to
        rebin.

        Parameters
        ----------
        losvd_histograms : ``dyn.kinematics.Histogram``
            a histogram object of the orblib LOSVD

        Returns
        -------
        array of shape (n_orbits, n_vbins, n_apertures)
            the orblib LOSVD re-binned to the data velocity spacing

        """
        v_cent, dv = np.array(self.data.meta['vcent']), self.data.meta['dv']
        v_edg = np.concatenate(((v_cent-dv/2.), [v_cent[-1]+dv/2.]))
        dx = losvd_histograms.dx[0]
        assert np.allclose(losvd_histograms.dx, dx), 'vbins must be uniform'
        # matrix to re-bin orbits to the data velocity spacing (see
        # cdf_regrid_matrix for why this is not the area-overlap fraction)
        f = cdf_regrid_matrix(losvd_histograms.xedg, v_edg)
        # This contraction is a gemm over the velocity axis, so how it is
        # spelled matters a lot. Measured on a 549 MiB stand-in for y:
        #
        #   np.einsum(..., optimize=False)  2401 ms, peak alloc 220 MiB
        #   np.einsum(..., optimize=True)    363 ms, peak alloc 769 MiB
        #   chunked gemm (below)             371 ms, peak alloc 290 MiB
        #
        # optimize=False makes einsum run its own naive loop instead of BLAS.
        # optimize=True does reach BLAS, but only by transposing a full copy of
        # losvd_histograms.y - the largest array in the whole run - because its
        # cost model counts flops, not bytes. Chunking over orbits gets the BLAS
        # speed with a bounded temporary, which is the only version that is
        # safe at omega Cen scale.
        y = losvd_histograms.y
        n_orb, n_vbin, n_ap = y.shape
        rebinned_orbit_vel_hist = np.empty((n_orb, f.shape[0], n_ap),
                                           dtype=y.dtype)
        chunk = max(1, (64 << 20) // max(1, n_vbin * n_ap * y.itemsize))
        for start in range(0, n_orb, chunk):
            end = min(start + chunk, n_orb)
            blk = y[start:end].transpose(1, 0, 2).reshape(n_vbin, -1)
            rebinned_orbit_vel_hist[start:end] = \
                (f @ blk).reshape(f.shape[0], end - start, n_ap) \
                         .transpose(1, 0, 2)
        return rebinned_orbit_vel_hist

    def transform_orblib_to_observables(self,
                                        losvd_histograms,
                                        weight_solver_settings):
        """Transform orbit library to observed kinematics

        Parameters
        ----------
        losvd_histograms : ``dyn.kinematics.Histogram``
            the LOSVD of an orbit library
        weight_solver_settings : dict
            weight solver settings

        Returns
        -------
        array of shape (n_orbits, n_apertures, n_vbins)
            the losvd_histograms data transformed for use by the weight solvers

        """
        losvd_histograms = self.rebin_orblib_to_observations(losvd_histograms)
        # losvd_histograms has shape (n_orbits, n_vbins, n_apertures)
        # weight solver expects (n_orbits, n_apertures, n_vbins)
        losvd_histograms = np.swapaxes(losvd_histograms, 1, 2)
        return losvd_histograms

    def get_observed_values_and_uncertainties(self, weight_solver_settings):
        """Get LOSVD mean/uncertainties

        Parameters
        ----------
        weight_solver_settings : dict

        Returns
        -------
        tuple
            (observed_values, uncertainties), where:
            - observed_values array of shape (n_aperture, n_vbins)
            - uncertainties array of shape (n_aperture, n_vbins)

        """
        # weight solver expects arrays of shape (n_aperture, n_vbins)
        observed_values = self.data['losvd'] # shape = (n_aperture, n_vbins)
        uncertainties = self.data['dlosvd'] # shape = (n_aperture, n_vbins)
        return observed_values, uncertainties


class ProperMotions(LaplaceStatistic, Kinematics, data.Integrated):
    """Proper motions 2D kinematic data

    Proper motion kinematics. While it expects the aperturefile and binfile in
    the same way as the other kinematics classes, the data is expected as an
    .npz archive that contains the following files which in turn hold one
    array each:

    'PM_2dhist' : 2D histogram of proper motions,
                  shape=(n_apertures, n_bins[0], n_bins[1])
    'PM_2dhist_sigma' : 2D histogram of proper motion uncertainties,
                        shape=(n_apertures, n_bins[0], n_bins[1])
    'binID_dynamite' : spatial bin IDs starting with 1, shape=(n_apertures,)
    'nstarbin' : number of stars in each spatial bin, shape=(n_apertures,)
    'vxrange' : half the velocity range in x (-vxrange <= vx <= vxrange),
                shape=()
    'vyrange' : half the velocity range in y (-vyrange <= vy <= vyrange),
                shape=()
    'xbin' : x coordinates of the spatial bin centers, shape=(n_apertures,)
    'ybin' : y coordinates of the spatial bin centers, shape=(n_apertures,)

    It is expected that the 2D histograms have an odd number of velocity bins
    in each vx and vy. Also, any outliers should have been removed so that
    vxrange and vyrange result in meaningful histogram widths.

    Upon reading the data, the ``self.data`` attribute will hold the data in
    a dictionary with the keys as above. Additionally, the ``self.data``
    key 'hist_scale' will be added.

    In each spatial bin, ``PM_2dhist`` and ``PM_2dhist_sigma`` are normalised
    to 1.0 when summed over all velocity bins. ``self.data['hist_scale']`` is
    set to the scaling factor used for this normalisation and has
    shape=(n_apertures,).

    The optional config key ``relative`` (default False) flags a set whose
    histograms carry relative proper motions, i.e. each aperture's mean is
    unknown. The weight solver then projects a free per-aperture shift out of
    the set's rows (``NNLS._prepare_kinematic_block``), and ``shift_data``
    moves the data to a reference mean.

    A relative set may carry ``rotation_rows`` (a dict with ``datafile`` and
    ``weightfile``), linear constraints on its model mean field; see
    :class:`RotationRows`.

    A relative set may carry ``start_mean``, an ecsv file with columns
    ``pm1`` and ``pm2`` (one row per aperture, in aperture order, in the
    set's histogram frame and units): the centre the weight solver first
    shifts the data to, e.g. a Gaia-tied mean field. Without it the solver
    starts from its pass-0 model mean (``NNLS._solve_relative``).

    The optional config key ``statistic`` (default ``'diag'``) selects how
    the set is scored. ``'laplace'`` uses the per-star likelihood of a veldist
    fit, expanded about ``h0`` (:mod:`dynamite.fitstat_pm`), instead of the
    diagonal chi2 on ``PM_2dhist`` / ``PM_2dhist_sigma``. It needs the npz
    keys veldist's ``write_dynamite_kinematics_2d(star_data=...)`` writes:
    ``PM_star_indptr``, ``PM_star_cell``, ``PM_star_mass`` (each star's cell
    masses on the data grid as CSR rows), ``PM_star_aperture`` (0-based) and
    ``PM_lap_h0`` (n_apertures, n_bins[0], n_bins[1]), each aperture summing
    to 1. Needs ``gram_blockwise``. With ``relative`` it needs ``pm_recentre_mode: vp``
    (the model is shifted, see ``NNLS._relative_pm_block``).

    """
    LAPLACE_KEYS = ('PM_star_indptr', 'PM_star_cell', 'PM_star_mass',
                    'PM_star_aperture', 'PM_lap_h0')

    def __init__(self, relative=False, rotation_rows=None, start_mean=None,
                 statistic='diag', **kwargs):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        self.relative = bool(relative)
        self._set_statistic(statistic)
        self.data_unshifted = None  # set by the first shift_data call
        if rotation_rows is not None and not self.relative:
            txt = 'rotation_rows need a relative ProperMotions set ' \
                  '(relative: True).'
            self.logger.error(txt)
            raise ValueError(txt)
        self.rotation_rows = None if rotation_rows is None else RotationRows(
            input_directory=kwargs.get('input_directory') or '',
            **rotation_rows)
        if start_mean is not None and not self.relative:
            txt = 'start_mean needs a relative ProperMotions set ' \
                  '(relative: True).'
            self.logger.error(txt)
            raise ValueError(txt)
        self.start_mean = None
        if start_mean is not None:
            t = table.Table.read((kwargs.get('input_directory') or '')
                                 + start_mean, format='ascii.ecsv')
            self.start_mean = np.stack([np.asarray(t['pm1'], dtype=float),
                                        np.asarray(t['pm2'], dtype=float)],
                                       axis=1)
        # 2d histogram metadata is always determined by the data
        for attr in ['hist_width', 'hist_center', 'hist_bins']:
            if attr in kwargs:
                txt = f'Cannot use {__class__.__name__} attribute {attr}, '\
                      '2d histogram metadata is always determined by the data!'
                self.logger.error(txt)
                raise ValueError(txt)
        if 'with_pops' in kwargs:
            txt = f'Cannot use attribute with_pops for {__class__.__name__}!'
            self.logger.error(txt)
            raise ValueError(txt)
        # super goes left to right, i.e. first calls "Kinematics" __init__,
        # then calls data.Integrated's __init__
        super().__init__(proper_motions=True, **kwargs)
        if hasattr(self, 'data'):
            self.sanity_check()
            self.normalise()
            if self.start_mean is not None and (
                    self.start_mean.shape != (self.n_spatial_bins, 2)
                    or not np.all(np.isfinite(self.start_mean))):
                txt = f'{self.name}: start_mean must be finite with ' \
                      f'{self.n_spatial_bins} rows, not ' \
                      f'{self.start_mean.shape[0]}.'
                self.logger.error(txt)
                raise ValueError(txt)
            if self.statistic == 'laplace':
                self._init_laplace()

    def _init_laplace(self) -> None:
        self._laplace_setup(self.data, "PM", self.data["PM_2dhist"])

    def update_data(self, weight_solver_settings):
        """Update proper motions errors according to `PM_sys_err_factor`.

        The configuration file may include a systematic error factor
        `PM_sys_err_factor` which is to increase the errors
        `self.data['PM_2dhist_sigma']` given in the data table. Effectively,
        the errors are increased by a factor of `sqrt(PM_sys_err_factor)`.

        Parameters
        ----------
        weight_solver_settings : dict
            `Configuration.settings.weight_solver_settings` object
        """
        if 'PM_sys_err_factor' in weight_solver_settings.keys():
            systematics = weight_solver_settings['PM_sys_err_factor']
            if not (float(systematics) > 0):  # also catch NaNs
                txt = 'weight_solver_settings: PM_sys_err_factor must be > 0.'
                self.logger.error(txt)
                raise ValueError(txt)
            systematics = float(systematics)
            txt = f'Kinematics {self.name}: systematic PM errors exist ' \
                  f'(PM_sys_err_factor = {systematics}) and will increase ' \
                  'the observation errors by a factor of ' \
                  f'sqrt(PM_sys_err_factor) = {math.sqrt(systematics)}.'
            self.logger.info(txt)
            self.data['PM_2dhist_sigma'] *= math.sqrt(systematics)

    def normalise(self):
        """Normalise the 2d histograms

        Normalises the PM_2dhist and PM_2dhist_sigma such that in each spatial
        bin, PM_2dhist summed over all velocity bins is equal to 1.0. Updates
        the attribute ``self.data['hist_scale']`` to the scaling factor used
        for this normalisation.

        Returns
        -------
        None

        """
        hist_scale = np.sum(self.data['PM_2dhist'], axis=(1, 2), keepdims=True)
        if np.allclose(hist_scale, 1.0):
            self.logger.info(f'{self.name}: PM_2dhist already normalised.')
        else:
            self.logger.info(f'{self.name}: Scaling PM_2dhist and ' \
                'PM_2dhist_sigma to normalise PM_2dhist in each spatial bin.')
            self.data['PM_2dhist'] /= hist_scale
            self.data['PM_2dhist_sigma'] /= hist_scale
        self.data['hist_scale'] = np.squeeze(hist_scale)

    def get_data(self):
        """Returns the proper motions data.

        Returns a deep copy of the self.data attribute.

        Returns
        -------
        dict : the proper motions data

        """
        return copy.deepcopy(self.data)

    def sanity_check(self, max_dv_factor=0.25, min_width_factor=5):
        """Check the data for sanity

        Parameters
        ----------
        max_dv_factor : float, optional
            Maximum recommended value of dv/sigma_global. Default is 0.25.
        min_width_factor : float, optional
            Minimum recommended value of width/sigma_global. Default is 5.

        """
        bad_err = np.nonzero(self.data['PM_2dhist_sigma'] <= 0)
        if len(bad_err[0]) > 0:
            txt = 'Proper motion uncertainties cannot be zero or negative. '
            txt += 'Violating binID / vxbin / vybin tuples: '
            txt += f'{list(zip(*bad_err))}. Please provide nonzero errors.'
            self.logger.error(txt)
            raise ValueError(txt)
        h2d = self.as_histogram2d()
        h2d_global = Histogram2D(xedg=h2d.xedg,
                                 y=np.sum(h2d.y, axis=3)[:,:,:,np.newaxis])
        # mean = h2d_global.get_mean()
        sigma = h2d_global.get_sigma()
        dv = (h2d_global.dx[0][0], h2d_global.dx[1][0])
        for xy, idx in zip(['vx', 'vy'], [0, 1]):
            dv_factor = dv[idx] / sigma[idx][0,0]
            width_factor = self.hist_width[idx] / sigma[idx][0,0]
            self.logger.info(f'{self.name}: {xy}_sigma={sigma[idx][0,0]}, '
                f'd{xy}={dv[idx]}={dv_factor}*{xy}_sigma, '
                f'{xy}_width={self.hist_width[idx]}={width_factor}*{xy}_sigma')
            if dv_factor > max_dv_factor:
                self.logger.warning(f'{self.name}: d{xy} larger than '
                    'maximum recommended value of '
                    f'{max_dv_factor}*{xy}_sigma '
                    f'by {100 * (dv_factor / max_dv_factor - 1)}%!')
            if width_factor < min_width_factor:
                self.logger.warning(f'{self.name}: {xy}_width smaller than'
                    ' minimum recommended value of '
                    f'{min_width_factor}*{xy}_sigma '
                    f'by {100 * (1 - width_factor / min_width_factor)}%!')

    def as_histogram2d(self):
        """Return the data as Histogram2D object.

        Returns
        -------
        ``dyn.kinematics.Histogram``
            a two-dimensional histogram object for each spatial bin in the data

        """
        # move spatial bin axis to the end
        y = np.moveaxis(self.data['PM_2dhist'], 0, -1).copy()
        # get the bin edges
        vxedg = np.linspace(-self.data['vxrange'],
                            self.data['vxrange'],
                            num=y.shape[0]+1,
                            endpoint=True)
        vyedg = np.linspace(-self.data['vyrange'],
                            self.data['vyrange'],
                            num=y.shape[1]+1,
                            endpoint=True)
        # create and return the histogram object
        return Histogram2D(xedg=(vxedg, vyedg), y=y[np.newaxis,:,:,:])

    def set_default_hist_width(self):
        """Set 2d histogram widths

        Set it to the data histogram widths in vx and vy.

        Returns
        -------
        Sets the attribute `self.hist_width`

        """
        self.hist_width = 2 * np.array((self.data['vxrange'],
                                        self.data['vyrange']))

    def set_default_hist_center(self):
        """Sets 2d histogram center to (0, 0)

        Returns
        -------
        Sets the result to attribute `self.hist_center`

        """
        self.hist_center = np.array([0., 0.])

    def set_default_hist_bins(self):
        """Set default number of bins in vx and vy

        Uses the number of velocity bins in the data.

        Raises
        ------
        ValueError
            If the number of velocity bins in vx or vy is not odd.

        Returns
        -------
        Sets the attribute `self.hist_bins`

        """
        # self.data['PM_2dhist'].shape = (n_apertures, n_bins[0], n_bins[1])
        self.hist_bins = np.array(self.data['PM_2dhist'].shape[1:])
        for n_bins in [b for b in self.hist_bins if b % 2 == 0]:
            txt = f'Number of bins {n_bins} must be odd!'
            self.logger.error(txt)
            raise ValueError(txt)

    def get_observed_values_and_uncertainties(self, weight_solver_settings):
        """Get observed velocity distribution values and uncertainties

        Parameters
        ----------
        weight_solver_settings : dict

        Returns
        -------
        tuple
            (observed_values, uncertainties), where:
            - observed_values array of shape (n_aperture, n_vbins)
            - uncertainties array of shape (n_aperture, n_vbins)

        """
        # weight solver expects arrays of shape (n_aperture, n_vbins)
        # with n_vbins = n_bins[0] * n_bins[1]
        observed_values = np.reshape(self.data['PM_2dhist'],
                                     (self.n_spatial_bins, -1))
        uncertainties = np.reshape(self.data['PM_2dhist_sigma'],
                                   (self.n_spatial_bins, -1))
        return observed_values, uncertainties

    @staticmethod
    def shift_histograms(
        hist: Float[np.ndarray, "a x y"], xedg: Sequence[np.ndarray], m: Float[np.ndarray, "a 2"]
    ) -> Float[np.ndarray, "a x y"]:
        """Shift 2D histograms by -m per aperture, by exact cdf regrid

        Each aperture's distribution of v becomes that of v - m: the bin
        masses on the edges ``xedg - m`` are regridded onto ``xedg`` with
        ``cdf_regrid_matrix``, separably per axis. Each regrid-matrix column
        is renormalised to 1, so the mass of a source bin that is partly
        pushed out of the window lands in the edge bins instead of being lost.

        Parameters
        ----------
        hist : array (n_apertures, n_vx, n_vy)
        xedg : tuple of two arrays, the vx and vy bin edges
        m : array (n_apertures, 2)
            shift per aperture, in the units of ``xedg``

        Returns
        -------
        array (n_apertures, n_vx, n_vy)

        """
        out = np.empty(hist.shape, dtype=float)
        for a, (mx, my) in enumerate(m):
            out[a] = pm_shift_matrix(xedg[0], mx) @ hist[a] @ pm_shift_matrix(xedg[1], my).T
        return out

    def shift_data(self, m_ref: np.ndarray) -> None:
        """Shift the data histograms and their errors by -m_ref per aperture

        Always shifts from the data as first shifted (kept in
        ``self.data_unshifted``), so repeated calls do not compound. The
        histogram mass of each aperture is conserved exactly. Errors are moved
        the same way and floored at the aperture's smallest original error,
        so bins the shift uncovers get a finite error.

        Parameters
        ----------
        m_ref : array (n_apertures, 2)
            reference shift (vx, vy) per aperture, in the data's units

        """
        m_ref = np.asarray(m_ref, dtype=float)
        if m_ref.shape != (self.n_spatial_bins, 2):
            txt = f"{self.name}: m_ref must have shape ({self.n_spatial_bins}, 2), not {m_ref.shape}."
            self.logger.error(txt)
            raise ValueError(txt)
        if self.data_unshifted is None:
            self.data_unshifted = {k: self.data[k].copy() for k in ("PM_2dhist", "PM_2dhist_sigma")}
        hist = self.data_unshifted["PM_2dhist"]
        sigma = self.data_unshifted["PM_2dhist_sigma"]
        new_hist, new_sigma = self.shifted_data(hist, sigma, self.as_histogram2d().xedg, m_ref)
        self.data["PM_2dhist"] = new_hist.astype(hist.dtype, copy=False)
        self.data["PM_2dhist_sigma"] = new_sigma.astype(sigma.dtype, copy=False)

    @classmethod
    def shifted_data(
        cls,
        hist: Float[np.ndarray, "a x y"],
        sigma: Float[np.ndarray, "a x y"],
        xedg: Sequence[np.ndarray],
        m_ref: Float[np.ndarray, "a 2"],
    ) -> tuple[Float[np.ndarray, "a x y"], Float[np.ndarray, "a x y"]]:
        """(hist, sigma) shifted by -m_ref as :meth:`shift_data` does it:
        histogram mass conserved per aperture, errors floored at the
        aperture's smallest error. Linear in hist, so it commutes with the
        projected-mass scaling of the weight solver's rows."""
        new_hist = cls.shift_histograms(hist, xedg, m_ref)
        # a column wholly outside the window still loses its mass; put it back
        old_mass, new_mass = hist.sum(axis=(1, 2)), new_hist.sum(axis=(1, 2))
        new_hist *= np.divide(old_mass, new_mass, out=np.ones_like(old_mass), where=new_mass > 0)[:, None, None]
        new_sigma = np.maximum(cls.shift_histograms(sigma, xedg, m_ref), sigma.min(axis=(1, 2), keepdims=True))
        return new_hist, new_sigma

    def rebin_orblib_to_observations(self, vel_hist):
        """Rebin orblib to velocity spacing of observations

        Due to ml scaling, the velocity ranges of model proper motion velocity
        distributions may be different from those in the input data. This
        method regrids the model velocity distributions so their velocity bins
        match the input data, using ``cdf_regrid_matrix`` along each axis.

        Parameters
        ----------
        vel_hist : ``dyn.kinematics.Histogram2D``
            the orblib proper motion velocity distribution

        Returns
        -------
        array of shape (n_orbits, n_bins[0], n_bins[1], n_apertures)
            the orblib proper motion velocity distribution re-binned
            to the data velocity spacing

        """
        h2d = self.as_histogram2d()
        # separable: one regrid matrix per velocity axis (cdf_regrid_matrix)
        y = vel_hist.y
        n_orb, _, _, n_ap = y.shape
        rx, ry = (cdf_regrid_matrix(src, dst).astype(y.dtype, copy=False)
                  for src, dst in zip(vel_hist.xedg, h2d.xedg))
        # stored aperture-major, (a, o, x', y'), returned as an (o, x', y', a) view: the
        # solver reads one aperture's (o, x', y') slab at a time (_laplace_pm_block), and
        # from orbit-major memory that read is a stride-n_ap gather (s1b profile: 22% of
        # a working-set build). Contracting in this order the store moves (x', y') runs.
        rebinned_y = np.empty((n_ap, n_orb, rx.shape[0], ry.shape[0]),
                              dtype=y.dtype)
        # chunk over orbits: y is the largest array in the run, so keep the
        # temporaries of the two tensordots bounded
        chunk = max(1, (64 << 20) // max(1, y[0].size * y.itemsize))
        for start in range(0, n_orb, chunk):
            end = min(start + chunk, n_orb)
            t = np.tensordot(y[start:end], rx, axes=(1, 1))  # (o, y, a, x')
            t = np.tensordot(t, ry, axes=(1, 1))             # (o, a, x', y')
            rebinned_y[:, start:end] = t.transpose(1, 0, 2, 3)  # 2 KB runs: no worse than before
        return np.moveaxis(rebinned_y, 0, 3)

    def transform_orblib_to_observables(self,
                                        vel_histograms,
                                        weight_solver_settings=None):
        """Transform orbit library to observed kinematics parameterisation

        Parameters
        ----------
        vel_histograms : ``dyn.kinematics.Histogram2D``
            the 2d velocity distribution of an orbit library
        weight_solver_settings : dict, optional
            weight solver settings, default is None, unused

        Returns
        -------
        array of shape (n_orbits, n_apertures, n_vxbins, n_vybins)
            the vel_histograms data transformed for use by the weight solvers

        """
        if np.allclose(self.as_histogram2d().x[0], vel_histograms.x[0]) and \
           np.allclose(self.as_histogram2d().x[1], vel_histograms.x[1]):
            self.logger.debug('No rebinning necessary.')
            rebinned_vd = vel_histograms.y
        else:
            self.logger.debug('Rebinning orbit library 2d histograms.')
            rebinned_vd = self.rebin_orblib_to_observations(vel_histograms)
        # vel_histograms.y.shape is (n_orbits, n_vxbins, n_vybins, n_apertures)
        # weight solver expects (n_orbits, n_apertures, n_vxbins, n_vybins)
        return np.moveaxis(rebinned_vd, 3, 1)


class RotationRows:
    """Linear rows on the model mean proper motion of a relative PM set

    Each row ties a weighted union ("super-bin") k of the set's apertures to
    a measured mean along one histogram axis j (``pm1`` = histogram x,
    ``pm2`` = histogram y, i.e. the set's own frame and units):

        sum_o w_o sum_a c_ka mu_oa[j] / M_a = mu_k +- dmu_k

    or, when the weight file carries the optional columns ``c_pm1`` and
    ``c_pm2``, along a per-aperture direction mixing both axes (e.g. a 1D
    ring of tangential means, c_pm1 = c (t.a), c_pm2 = c (t.b)):

        sum_o w_o sum_a (c_pm1 mu_oa[pm1] + c_pm2 mu_oa[pm2]) / M_a
            = mu_k +- dmu_k

    with mu_oa the first moment of orbit o's rebinned, unshifted histogram in
    aperture a (``NNLS.pm_moments``) and M_a a fixed aperture mass, so each
    row is linear in the weights and is exact if the model's aperture mass
    equals M_a. ``normalisation`` chooses M_a:

    - ``pass0`` (default): the pass-0 model mass M_a = sum_o w0_o n_oa,
      frozen for pass 1 and any extra pass (``NNLS._solve_relative``). This
      is the denominator of m_ref, so rows and recentring agree. Pass 0
      itself has no model yet and uses the MGE mass; see
      ``NNLS._solve_relative`` for why it is not iterated.
    - ``mge``: the MGE projected mass of a in every pass, the quantity
      DYNAMITE fits as a mass constraint. On a small library the fitted
      aperture masses can miss it by tens of per cent, and the rows then
      disagree with the model mean even at the true weights.

    Configured inside the relative ``ProperMotions`` entry::

        rotation_rows:
            datafile: rot_rows.ecsv      # superbin, component, mu, dmu
            weightfile: rot_weights.ecsv # superbin, aperture, c
            normalisation: pass0         # or mge
            weight: 1.0                  # optional chi2 multiplier

    ``component`` is 'pm1' or 'pm2'; ``aperture`` is the 0-based index into
    the set's apertures (the first axis of ``PM_2dhist``); ``c`` is the
    member weight c_ka (e.g. star-count fractions, summing to 1 over k).
    With ``c_pm1``/``c_pm2`` present, ``component`` is ignored (by
    convention 'pmT'); 'pmT' without those columns is an error.
    ``weight`` (default 1) multiplies the rows' chi2 (rows scaled by
    sqrt(weight)), e.g. to test how hard the other data resist them; the
    solver's reported ``rot_<set>`` chi2 includes it.

    """

    def __init__(
        self,
        datafile: str,
        weightfile: str,
        input_directory: str = "",
        normalisation: str = "pass0",
        weight: float = 1.0,
    ) -> None:
        self.logger = logging.getLogger(f"{__name__}.{__class__.__name__}")
        self.normalisation = normalisation
        self.weight = float(weight)
        rows = table.Table.read(input_directory + datafile, format="ascii.ecsv")
        memb = table.Table.read(input_directory + weightfile, format="ascii.ecsv")
        comp = np.asarray(rows["component"]).astype(str)
        self.superbin = np.asarray(rows["superbin"], dtype=int)
        self.mu = np.asarray(rows["mu"], dtype=float)
        self.dmu = np.asarray(rows["dmu"], dtype=float)
        self.comp = (comp == "pm2").astype(int)
        self.memb_superbin = np.asarray(memb["superbin"], dtype=int)
        self.memb_aperture = np.asarray(memb["aperture"], dtype=int)
        self.memb_c = np.asarray(memb["c"], dtype=float)
        # (n_memb, 2) per-axis weights, or None: c on the row's own component
        self.memb_c12 = None
        if "c_pm1" in memb.colnames and "c_pm2" in memb.colnames:
            self.memb_c12 = np.stack(
                [np.asarray(memb["c_pm1"], dtype=float), np.asarray(memb["c_pm2"], dtype=float)], axis=1
            )
        bad = []
        if normalisation not in ("pass0", "mge"):
            bad.append("normalisation must be 'pass0' or 'mge'")
        if self.memb_c12 is None and not np.isin(comp, ("pm1", "pm2")).all():
            bad.append("component must be 'pm1' or 'pm2' (or the weight file needs c_pm1 and c_pm2 columns)")
        if self.memb_c12 is not None and not np.all(np.isfinite(self.memb_c12)):
            bad.append("c_pm1, c_pm2 must be finite")
        if not self.weight > 0:
            bad.append("weight must be > 0")
        if not (np.all(np.isfinite(self.mu)) and np.all(self.dmu > 0)):
            bad.append("mu must be finite and dmu > 0")
        if not np.isin(self.superbin, self.memb_superbin).all():
            bad.append(f"{weightfile} lacks members for some super-bins")
        if np.any(self.memb_aperture < 0):
            bad.append("aperture indices must be >= 0")
        if bad:
            txt = f"RotationRows {datafile}: " + "; ".join(bad)
            self.logger.error(txt)
            raise ValueError(txt)

    def __len__(self) -> int:
        return len(self.mu)

    def coefficients(self, n_ap: int) -> Float[np.ndarray, "r a 2"]:
        """``C`` (n_rows, n_ap, 2): C[r, a, j] multiplies mu_oa[j] in row r"""
        if self.memb_aperture.max(initial=-1) >= n_ap:
            txt = f"RotationRows: aperture index >= {n_ap} apertures"
            self.logger.error(txt)
            raise ValueError(txt)
        C = np.zeros((len(self.mu), n_ap, 2))
        for r, k in enumerate(self.superbin):
            sel = self.memb_superbin == k
            if self.memb_c12 is None:
                np.add.at(C[r, :, self.comp[r]], self.memb_aperture[sel], self.memb_c[sel])
            else:
                np.add.at(C[r], self.memb_aperture[sel], self.memb_c12[sel])
        return C

    def rows(
        self, mu: Float[np.ndarray, "o a 2"], prj_mass: Float[np.ndarray, " a"]
    ) -> tuple[Float[np.ndarray, "r o"], Float[np.ndarray, " r"]]:
        """Whitened rows ``(A, b)``: A (n_rows, n_orbs), b (n_rows,)

        mu : (n_orbs, n_ap, 2) orbit first moments; prj_mass : (n_ap,)
        """
        C = self.coefficients(mu.shape[1])
        if np.any(prj_mass[np.any(C != 0, axis=(0, 2))] <= 0):
            txt = "RotationRows: zero aperture mass in a row member"
            self.logger.error(txt)
            raise ValueError(txt)
        C = np.divide(C, prj_mass[:, None], out=np.zeros_like(C), where=C != 0)
        A = C[:, :, 0] @ mu[:, :, 0].T + C[:, :, 1] @ mu[:, :, 1].T
        dmu = self.dmu / np.sqrt(self.weight)
        return A / dmu[:, None], self.mu / dmu
