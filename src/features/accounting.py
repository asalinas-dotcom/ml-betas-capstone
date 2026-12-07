"""Accounting-based characteristics (Paper, Table 1), computed per fiscal year from Compustat-named
items. Market-value ratios (BM, FINLEV, OPLEV, SALESTOPRICE, E/P) are finished monthly in build.py."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _log(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((b != 0) & np.isfinite(b), a / np.where(b != 0, b, 1.0), np.nan)


def _col(f: pd.DataFrame, c: str) -> pd.Series:
    return f[c] if c in f.columns else pd.Series(np.nan, index=f.index)


def fiscal_characteristics(f: pd.DataFrame) -> pd.DataFrame:
    """f: canonical fundamentals (sec_id, period_end, available_date, items). Returns per fiscal year:
    be (book equity), the helper columns needed monthly, and the market-free characteristics."""
    f = f.sort_values(["sec_id", "period_end"]).reset_index(drop=True)
    z = lambda c: _col(f, c).fillna(0.0)                       # noqa: E731  (missing -> 0)

    # Book equity, Fama and French (1992): stockholders' equity + deferred taxes - preferred stock
    ps = _col(f, "pstkrv").fillna(_col(f, "pstkl")).fillna(_col(f, "pstk")).fillna(0.0)
    se = _col(f, "seq").fillna(_col(f, "ceq") + _col(f, "pstk").fillna(0.0)).fillna(f["at"] - f["lt"])
    be = se + z("txditc") - ps
    ceq = _col(f, "ceq").fillna(se - ps)

    gp = f["gp"].fillna(f["sale"] - f["cogs"])
    cogs = f["cogs"].fillna(f["sale"] - gp)                  # CHOICE: missing COGS = sales - gross profit
    xsga = f["xsga"].fillna(gp - f["oiadp"] - z("dp"))       # CHOICE: missing SG&A = GP - operating income - D&A
    op_assets = f["at"] - z("che")                           # Hirshleifer et al. (2004)
    op_liab = f["at"] - z("dlc") - z("dltt") - z("mib") - ps - ceq
    noa_lvl = op_assets - op_liab
    nwc = (f["act"] - z("che")) - (f["lct"] - z("dlc") - z("txp"))   # CHOICE: missing taxes payable = 0

    # previous fiscal year of the same firm (9 to 15 months earlier), else missing
    prev = f.groupby("sec_id")["period_end"].shift(1)
    gap = (f["period_end"].dt.year - prev.dt.year) * 12 + (f["period_end"].dt.month - prev.dt.month)
    ok = gap.between(9, 15)
    lag = lambda s: s.groupby(f["sec_id"]).shift(1).where(ok)   # noqa: E731
    at_l, ppe_l, noa_l, nwc_l = lag(f["at"]), lag(f["ppent"]), lag(noa_lvl), lag(nwc)

    out = pd.DataFrame({
        "sec_id": f["sec_id"], "period_end": f["period_end"], "available_date": f["available_date"],
        "be": be, "sale": f["sale"], "at_raw": f["at"], "ib": f["ib"], "opcost": cogs + xsga,
        "at": _log(f["at"]),
        "capturn": _log(_div(f["sale"], at_l)),
        "divpay": _div(f["dvc"], f["ni"]),
        "fxdcos": _log(_div(xsga + z("xrd") + z("xad"), f["sale"])),   # CHOICE: missing R&D / advertising = 0
        "invest": _div(f["at"], at_l) - 1.0,
        "noa": _div(noa_lvl, f["at"]),
        "opaccr": _div(nwc - nwc_l - z("dp"), f["at"]),
        "ppe": _div(f["ppent"] - ppe_l, at_l),
        "prof": _div(gp, be),
        "roa": _div(f["ib"], f["at"]),
        "roe": _div(f["ib"], be),
        "ron": _div(f["oiadp"], noa_l),
        "salestoassets": _log(_div(f["sale"], f["at"])),
        "sgatosales": _log(_div(xsga, f["sale"])),
    })
    return out
