"""BayesOptGenerator with a known feasibility constraint (escape_feasibility).

Toy problem: chi2 minimum at ml = 5.0, but only ml >~ 5.2 is feasible,
P(x) = Phi((ml - 5.2) / 0.05). The gate is p_propose = Phi(-2), i.e.
ml >= 5.1; the incumbent threshold p_incumbent = Phi(-1), ml >= 5.15.

Run with: pytest dev_tests/test_bayesopt_feasibility.py
"""
import math

import numpy as np
from scipy.special import log_ndtr

from test_bayesopt_generator import (  # noqa: E402
    ps,
    make_parspace,
    MockAllModels,
    _mk_param,
    _bo_settings,
    _fill_table,
)

ML0, WIDTH = 5.2, 0.05


class ToyFeasibility:
    """Same interface as dynamite_analysis.escape_feasibility.EscapeFeasibility."""

    def __init__(self, p_incumbent=0.15865525393145707, p_propose=0.022750131948179195):
        self.log_p_incumbent = math.log(p_incumbent)
        self.log_p_propose = math.log(p_propose)

    def setup(self, config):
        return self

    def log_p_rows(self, config, table):
        return log_ndtr((np.asarray(table["ml"], float) - ML0) / WIDTH)

    def log_p_torch(self, phys):
        import torch
        return torch.special.log_ndtr((phys["ml"] - ML0) / WIDTH)


def _gen(acq="qLogNEI", feasible=True):
    ml = _mk_param("ml", 4.0, 6.0, 5.0)
    f = _mk_param("f", -1.0, 3.0, 1.0, logarithmic=True)
    ps_ = make_parspace([ml, f])
    s = _bo_settings()
    g = s["generator_settings"]
    g.update(n_initial_random=4, batch_size=4, n_ml_per_config=1, acquisition_type=acq)
    if feasible:
        g["escape_feasibility"] = {"module": __name__, "class": "ToyFeasibility"}
    gen = ps.BayesOptGenerator(par_space=ps_, parspace_settings=s)
    am = MockAllModels(ps_.par_names)
    am.config = None
    gen.current_models = am

    def landscape(raw):
        return float(100 * (raw[0] - 5.0) ** 2 + (raw[1] - 1.0) ** 2)

    _fill_table(gen, am, landscape, n=10, seed=2)
    return gen, am


def _ml(models):
    return np.array([next(p.raw_value for p in m if p.name == "ml") for m in models])


def test_proposals_pass_the_gate():
    for acq in ("qLogNEI", "qLogEI"):
        gen, _ = _gen(acq)
        gen.specific_generate_method()
        ml = _ml(gen.model_list)
        assert len(ml) == gen.batch_size
        assert np.all(ml >= ML0 - 2 * WIDTH - 1e-6), (acq, ml)


def test_unconstrained_generator_goes_to_the_infeasible_minimum():
    """Sanity: without the constraint the same table drives proposals below
    the gate, so the gate test above is not passing vacuously."""
    gen, _ = _gen(feasible=False)
    gen.specific_generate_method()
    assert np.any(_ml(gen.model_list) < ML0 - 2 * WIDTH), _ml(gen.model_list)


def test_incumbent_is_best_feasible():
    gen, am = _gen()
    ok = gen._feasible_rows(am.table)
    best_unit = gen._best_known_unit(am.table)
    lo, hi = gen._norm_bounds_arrays()
    best_ml = best_unit[0] * (hi[0] - lo[0]) + lo[0]
    feas_ml = np.asarray(am.table["ml"])[ok]
    chi2 = np.asarray(am.table["kinchi2"])[ok]
    assert np.isclose(best_ml, feas_ml[np.argmin(chi2)])
    assert best_ml >= ML0 - WIDTH


def test_sobol_draws_pass_the_gate():
    gen, _ = _gen()
    X = gen._sobol_in_box(64)
    assert np.all(gen._propose_ok(X))
    lo, hi = gen._norm_bounds_arrays()
    assert np.all(X[:, 0] * (hi[0] - lo[0]) + lo[0] >= ML0 - 2 * WIDTH - 1e-9)


def test_acquisition_is_weighted_by_p():
    """Same GP, same point: the weighted log-acquisition is lower by log P."""
    import torch
    from botorch.acquisition import qLogExpectedImprovement

    gen, am = _gen(acq="qLogEI")
    gen.specific_generate_method()          # fits the GP
    model = gen._gp_model
    x = torch.tensor([[[0.45, 0.5]]], dtype=torch.double)   # ml = 4.9, infeasible
    from botorch.sampling import SobolQMCNormalSampler
    smp = lambda: SobolQMCNormalSampler(sample_shape=torch.Size([256]), seed=0)
    plain = qLogExpectedImprovement(model=model, best_f=torch.tensor(0.0), sampler=smp())

    class W(qLogExpectedImprovement):
        def _non_reduced_forward(self, X):
            return super()._non_reduced_forward(X) + gen._log_p_unit(X)

    w = W(model=model, best_f=torch.tensor(0.0), sampler=smp())
    with torch.no_grad():
        diff = float(w(x) - plain(x))
        lp = float(gen._log_p_unit(x)[0, 0])
    assert lp < -5 and abs(diff - lp) < 1e-6 * max(1, abs(lp)), (diff, lp)
