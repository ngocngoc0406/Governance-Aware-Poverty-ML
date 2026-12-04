"""Mathematical checks for the claims in Section IV of the manuscript.

1. Gradients and Hessians of the class-weighted focal loss match symbolic
   differentiation (sympy) and central finite differences.
2. For a positive example, g/h does not depend on alpha (before flooring).
3. gamma = 0 reduces to weighted BCE; alpha = 1, gamma = 0 to BCE.
4. The negative-Hessian share for gamma = 2 on logits in [-10, 10] is ~36%
   for both classes.
5. Population minimizer: argmin_q E[loss] is strictly increasing in eta for
   every (alpha, gamma) used in the paper, equals eta' = a*eta/(a*eta+1-eta)
   when gamma = 0, and equals eta only for BCE.
6. Bayes-optimal threshold: with calibrated probabilities, predicting positive
   iff p >= 1/(1+r) minimises the expected cost r*FN + FP pointwise.
"""
import numpy as np
import pytest
import sympy as sp
from scipy.optimize import minimize_scalar

from reproduce_benchmark import objective_derivatives, objective_loss

SETTINGS = [(1.0, 0.0), (4.0, 0.0), (1.0, 2.0), (4.0, 2.0), (2.0, 1.0), (8.0, 0.5)]


def _symbolic():
    f, a, g = sp.symbols("f alpha gamma", real=True)
    p = 1 / (1 + sp.exp(-f))
    lp = -a * (1 - p) ** g * sp.log(p)
    ln = -(p ** g) * sp.log(1 - p)
    out = {}
    for name, loss in (("pos", lp), ("neg", ln)):
        g1 = sp.diff(loss, f)
        out[name] = (sp.lambdify((f, a, g), g1, "numpy"), sp.lambdify((f, a, g), sp.diff(g1, f), "numpy"))
    return out


SYM = _symbolic()


@pytest.mark.parametrize("alpha,gamma", SETTINGS)
def test_derivatives_match_sympy(alpha, gamma):
    f = np.linspace(-12, 12, 97)
    for y, key in ((1, "pos"), (0, "neg")):
        g, h = objective_derivatives(f, np.full(f.shape, y), alpha, gamma)
        gs, hs = SYM[key]
        assert np.allclose(g, gs(f, alpha, gamma), atol=1e-9)
        assert np.allclose(h, hs(f, alpha, gamma), atol=1e-9)


@pytest.mark.parametrize("alpha,gamma", SETTINGS)
def test_gradient_matches_finite_difference_of_loss(alpha, gamma):
    f = np.linspace(-10, 10, 401); e = 1e-5
    for y in (0, 1):
        lab = np.full(f.shape, y)
        g, _ = objective_derivatives(f, lab, alpha, gamma)
        fd = (objective_loss(f + e, lab, alpha, gamma) - objective_loss(f - e, lab, alpha, gamma)) / (2 * e)
        assert np.max(np.abs(fd - g)) < 1e-5


def test_alpha_cancels_in_newton_ratio_for_positives():
    f = np.linspace(-10, 10, 201); y = np.ones_like(f)
    g1, h1 = objective_derivatives(f, y, 1.0, 2.0)
    g4, h4 = objective_derivatives(f, y, 4.0, 2.0)
    assert np.allclose(g4, 4 * g1) and np.allclose(h4, 4 * h1)
    assert np.allclose(g1 / h1, g4 / h4)


def test_special_cases_reduce_to_bce_and_weighted_bce():
    f = np.linspace(-8, 8, 81); p = 1 / (1 + np.exp(-f))
    g, h = objective_derivatives(f, np.ones_like(f), 4.0, 0.0)
    assert np.allclose(g, 4 * (p - 1)) and np.allclose(h, 4 * p * (1 - p))
    g, h = objective_derivatives(f, np.zeros_like(f), 1.0, 0.0)
    assert np.allclose(g, p) and np.allclose(h, p * (1 - p))


def test_negative_hessian_share_gamma2():
    f = np.linspace(-10, 10, 2001)
    for y in (0, 1):
        _, h = objective_derivatives(f, np.full(f.shape, y), 4.0, 2.0)
        assert abs(np.mean(h < 0) - 0.36) < 0.01


def _risk(q, eta, alpha, gamma):
    return -(alpha * eta * (1 - q) ** gamma * np.log(q) + (1 - eta) * q ** gamma * np.log(1 - q))


def _minimizer(eta, alpha, gamma):
    # grid search, then bounded refinement; the risk can be non-convex in q
    grid = np.linspace(1e-6, 1 - 1e-6, 20001)
    q0 = grid[np.argmin(_risk(grid, eta, alpha, gamma))]
    lo, hi = max(q0 - 1e-3, 1e-9), min(q0 + 1e-3, 1 - 1e-9)
    return minimize_scalar(_risk, bounds=(lo, hi), args=(eta, alpha, gamma), method="bounded",
                           options={"xatol": 1e-12}).x


@pytest.mark.parametrize("alpha,gamma", [(1.0, 0.0), (4.0, 0.0), (1.0, 2.0), (4.0, 2.0)])
def test_population_minimizer_is_strictly_increasing(alpha, gamma):
    etas = np.linspace(0.02, 0.98, 49)
    q = np.array([_minimizer(e, alpha, gamma) for e in etas])
    assert np.all(np.diff(q) > 0)
    eta_prime = alpha * etas / (alpha * etas + 1 - etas)
    if gamma == 0:
        assert np.allclose(q, eta_prime, atol=1e-5)
    if (alpha, gamma) == (1.0, 0.0):
        assert np.allclose(q, etas, atol=1e-5)
    else:
        assert np.max(np.abs(q - etas)) > 0.05  # not the posterior itself


@pytest.mark.parametrize("r", [1, 2, 4, 8, 10])
def test_bayes_threshold_minimises_expected_cost(r):
    p = np.linspace(0.001, 0.999, 999)
    cost_if_positive = (1 - p) * 1.0      # false positive costs 1
    cost_if_negative = p * float(r)       # false negative costs r
    choose_pos = cost_if_positive <= cost_if_negative
    assert np.array_equal(choose_pos, p >= 1 / (1 + r) - 1e-12)
