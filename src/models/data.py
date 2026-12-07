"""Model inputs: design matrices, weights and the rolling train / validation / test split."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


def load_panel(market: str) -> pd.DataFrame:
    p = pd.read_parquet(config.FEATURES / market / "panel.parquet")
    p["industry"] = p["industry"].astype(str)
    return p


def design(panel: pd.DataFrame, industries: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Paper: 33 ranked firm predictors + DFY + industry dummies (one category dropped) = 81 in the US."""
    cats = industries or sorted(panel["industry"].unique())
    dummies = (panel["industry"].to_numpy()[:, None] == np.array(cats[1:])[None, :]).astype(np.float32)
    Z = panel[config.RANKED].to_numpy(np.float32, copy=True)
    if config.BETA_INPUT == "level":
        Z[:, :len(config.HIST_BETAS)] = beta_levels(panel)
    X = np.column_stack([Z, panel["dfy"].fillna(0).to_numpy(np.float32), dummies])
    return X, config.RANKED + ["dfy"] + [f"ind_{c}" for c in cats[1:]]


def beta_levels(panel: pd.DataFrame) -> np.ndarray:
    """Historical betas as levels, winsorized within each month at config.WINSOR (no ranking)."""
    raw = panel[[f"raw_{b}" for b in config.HIST_BETAS]]
    m = panel["month_end"].to_numpy()
    g = raw.groupby(m)
    lo = g.quantile(config.WINSOR[0]).reindex(m).to_numpy()
    hi = g.quantile(config.WINSOR[1]).reindex(m).to_numpy()
    return np.clip(raw.to_numpy(float), lo, hi).astype(np.float32)


def lm_design(X: np.ndarray) -> np.ndarray:
    """Paper (supplement, eq. B1): constant, DFY, firm predictors and their interactions with DFY
    (industry dummies are not interacted)."""
    k = len(config.RANKED)
    z, x, d = X[:, :k], X[:, k:k + 1], X[:, k + 1:]
    return np.column_stack([np.ones(len(X), np.float32), x, z, d, z * x])


def weights(panel: pd.DataFrame) -> np.ndarray:
    """Market-cap weights; CHOICE: normalised to sum to 1 within each month."""
    w = panel["w"].to_numpy(float)
    if config.WEIGHT_NORMALISE_BY_MONTH:
        w = w / panel.groupby("month_end")["w"].transform("sum").to_numpy(float)
    return w


@dataclass
class Split:
    test_year: int
    fit_date: pd.Timestamp          # information date: end of December of test_year - 1
    train: np.ndarray               # boolean masks over panel rows
    valid: np.ndarray
    test: np.ndarray


def splits(panel: pd.DataFrame, market: str) -> list[Split]:
    first, last = config.TEST_YEARS[market]
    me, has_y = panel["month_end"], panel["has_target"].to_numpy()
    out = []
    for Y in range(first, last + 1):
        fit = pd.Timestamp(f"{Y - 1}-12-31")
        vy = Y - 2
        ty = (Y - 1 - config.VALID_YEARS - config.TRAIN_YEARS, vy - 1)       # Y-11 .. Y-3
        valid = (me.dt.year == vy).to_numpy() & has_y
        train = me.dt.year.between(*ty).to_numpy() & has_y
        test = (me.dt.year == Y).to_numpy()
        s = Split(Y, fit, train, valid, test)
        check_embargo(panel, s)
        out.append(s)
    return out


def check_inputs(X: np.ndarray, y: np.ndarray, w: np.ndarray, s: Split) -> None:
    """Fail loudly (not inside a solver) if anything used for fitting is missing or not positive."""
    used = s.train | s.valid
    for name, a in (("predictors", X[used]), ("target", y[used]), ("weights", w[used])):
        if not np.isfinite(a).all():
            raise ValueError(f"test year {s.test_year}: missing or infinite {name} in the fitting rows")
    if (w[used] <= 0).any():
        raise ValueError(f"test year {s.test_year}: non-positive weights in the fitting rows")
    if not np.isfinite(X[s.test]).all():
        raise ValueError(f"test year {s.test_year}: missing predictors in the test rows")


def check_embargo(panel: pd.DataFrame, s: Split) -> None:
    """No row used for fitting may have a target that ends after the information date."""
    used = s.train | s.valid
    late = panel.loc[used, "target_end"].max()
    if late > s.fit_date:
        raise AssertionError(f"embargo broken for test year {s.test_year}: target_end {late.date()} > {s.fit_date.date()}")
    if panel.loc[s.test, "month_end"].min() <= s.fit_date:
        raise AssertionError(f"test rows on or before the information date for {s.test_year}")
