"""Evaluation building blocks: optimizers satisfy their constraints and optimality, tests pick the
right model."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.evaluation import portfolios as pf
from src.evaluation import stats as st


def test_beta_one_weights():
    rng = np.random.default_rng(0)
    w0 = rng.dirichlet(np.ones(50))
    b = rng.uniform(0.3, 1.8, 50)
    w = pf.beta_one_weights(w0, b)
    assert (w >= 0).all() and abs(w @ b - 1) < 1e-10
    # no feasible point is closer to w0 (KKT check against a numerical solver)
    r = minimize(lambda x: ((x - w0) ** 2).sum(), w0, method="SLSQP", bounds=[(0, None)] * 50,
                 constraints=[{"type": "eq", "fun": lambda x: x @ b - 1}])
    assert ((w - w0) ** 2).sum() <= r.fun + 1e-9


def test_mvp_weights_match_numerical_qp():
    rng = np.random.default_rng(1)
    n = 40
    b = rng.uniform(0.2, 1.8, n)
    d2 = rng.uniform(1e-4, 9e-4, n)
    s2m = 1e-4
    w = pf.mvp_weights(b, s2m, d2, cap=0.05)
    assert abs(w.sum() - 1) < 1e-10 and w.min() >= 0 and w.max() <= 0.05 + 1e-12
    Om = s2m * np.outer(b, b) + np.diag(d2)
    r = minimize(lambda x: x @ Om @ x, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 0.05)] * n,
                 constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], options={"ftol": 1e-14})
    assert w @ Om @ w <= r.fun * (1 + 1e-6)


def test_dm_and_mcs_find_the_better_model():
    rng = np.random.default_rng(2)
    n, months = 400, 6
    rows = []
    for t in range(months):
        y = rng.normal(1, 0.4, n)
        rows.append(pd.DataFrame({"month_end": pd.Timestamp("2015-01-31") + pd.offsets.MonthEnd(t),
                                  "y": y, "wn": 1 / n, "good": y + rng.normal(0, 0.1, n),
                                  "bad": y + rng.normal(0, 0.5, n)}))
    df = pd.concat(rows, ignore_index=True)
    mcs, better = st.monthly_tests(df, ["good", "bad"])
    assert mcs["good"] == 100 and mcs["bad"] == 0
    assert better.loc["bad", "good"] == 100 and better.loc["good", "bad"] == 0


def test_newey_west_matches_iid_without_lags():
    x = np.random.default_rng(3).normal(size=500)
    assert abs(st.newey_west_se(x, 0) - x.std() / np.sqrt(len(x))) < 1e-12


def test_performance_drawdown_and_turnover():
    r = pd.Series([0.1, -0.5, 0.2], index=pd.date_range("2015-01-31", periods=3, freq="ME"))
    p = pf.performance(r, pd.Series(0.5, index=r.index), cost_bps=10)
    assert abs(p["maxdd_%"] - 50) < 1e-9
    assert abs(p["net_mean_%"] - (1200 * r.mean() - 12 * 2 * 10 / 1e4 * 0.5 * 100)) < 1e-9
    prev = pd.Series([0.5, 0.5], index=["a", "b"])
    assert pf.turnover(prev, pd.Series([0.0, 0.0], index=["a", "b"]), pd.Series([1.0], index=["c"])) == 1.0
