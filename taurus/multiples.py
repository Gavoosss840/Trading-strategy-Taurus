"""
EV/EBIT explained by a company's characteristics, fitted within its sector.

A second valuation route, and a narrow one. Goldman weights a multiple and
a discounted cash flow equally on internet names; the dashboard session
proposed the same thing, arguing that a multiple is anchored on what the
market actually pays and that its band is an observed residual rather than
a postulated sensitivity.

Both are right about the principle and wrong about the scope, which the
measurement settles. Across the whole S&P 500 the characteristics explain
almost nothing — R-squared 0.042 before sector dummies, and a residual band
of plus or minus 66%. Within a sector it depends entirely on the sector,
and leave-one-out cross-validation separates the real fits from the
overfitted ones:

    sector                adj R2   out-of-sample band   sector median alone
    Utilities              0.72           12%                   22%
    Real Estate            0.62           34%                   47%
    Technology             0.39           66%                   83%
    Healthcare             0.30           52%                   61%
    Consumer Defensive     0.23           44%                   44%
    Consumer Cyclical      0.16           66%                   64%
    Industrials            0.09           42%                   39%
    Financial Services    -0.04          296%                   62%

Two sectors earn their place. Utilities at 12% is competitive with the
DCF. Real Estate at 34% matters more than its number suggests, because
that is precisely where the DCF fails: a free-cash-flow model on a
heavily geared, asset-backed business returns a negative equity value and
is suppressed. Twenty S&P 500 REITs currently get no price at all.

Everywhere else it is worse than the DCF, or no better than taking the
sector's median multiple. Financial Services is the warning: a flattering
in-sample 63% becomes 296% out of sample on a negative adjusted
R-squared. Banks stay unvaluable by either route, and now there is a
number for it.

So nothing here is hard-coded to a sector list. The model cross-validates
itself at call time and declines when it cannot beat the sector median —
which is the honest floor, since anyone can take a median.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["multiple_value", "fit_sector_multiple"]

VARIABLES = ("roic", "growth", "leverage", "size")
MIN_PAIRS = 20          # below this, a four-regressor fit is noise
MULT_BAND = (2.0, 80.0)  # an EV/EBIT outside this is a broken denominator


def _panel(fundamentals: pd.DataFrame, growths: Dict[str, float]) -> pd.DataFrame:
    from .valuation import roic as _roic

    ev = (fundamentals["market_cap"] + fundamentals["total_debt"]
          - fundamentals["cash"])
    d = pd.DataFrame({
        "mult": ev / fundamentals["ebit"],
        "roic": fundamentals.apply(_roic, axis=1),
        "growth": pd.Series(growths).reindex(fundamentals.index),
        "leverage": fundamentals["total_debt"] / ev,
        "size": np.log(fundamentals["market_cap"].clip(lower=1.0)),
        "sector": fundamentals["sector"],
    }).replace([np.inf, -np.inf], np.nan)
    return d[(d["mult"] > MULT_BAND[0]) & (d["mult"] < MULT_BAND[1])].dropna(
        subset=["mult", *VARIABLES])


def fit_sector_multiple(fundamentals: pd.DataFrame, growths: Dict[str, float],
                        sector: str) -> Optional[Dict]:
    """
    Fit log(EV/EBIT) on the characteristics, within one sector.

    Returns None when the sector is too small, or when leave-one-out
    prediction does not beat simply taking the sector's median multiple.
    That comparison is the point: a model that cannot outperform a median
    has earned nothing, and Financial Services fails it by a factor of
    five.

    The returned band is the OUT-OF-SAMPLE residual standard error, not the
    in-sample one. On Real Estate the two are 27% and 34%; reporting the
    first would overstate the precision by a quarter.
    """
    d = _panel(fundamentals, growths)
    g = d[d["sector"].astype(str) == str(sector)]
    n = len(g)
    if n < MIN_PAIRS:
        return None

    y = np.log(g["mult"].values)
    X = np.column_stack([np.ones(n)] + [g[c].values for c in VARIABLES])
    k = X.shape[1]
    if n <= k + 2:
        return None

    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    r2 = 1.0 - (res ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    r2a = 1.0 - (1.0 - r2) * (n - 1) / max(n - k, 1)

    erreurs = []
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        try:
            b2, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        except Exception:
            return None
        erreurs.append(y[i] - X[i] @ b2)
    se_out = float(np.sqrt(np.mean(np.array(erreurs) ** 2)))
    mediane = float(np.median(g["mult"].values))
    se_med = float(np.log(g["mult"] / mediane).std())

    # A real margin, not a tie. Consumer Defensive cleared a bare
    # comparison at 44% against the median's 44% and had earned nothing:
    # anyone can take a median. The model must predict at least a tenth
    # better out of sample to be worth running.
    MARGE = 0.90
    if not np.isfinite(se_out) or se_out >= se_med * MARGE:
        logger.info("Multiples, %s: out-of-sample band %.0f%% does not beat "
                    "the sector median's %.0f%% — declined.",
                    sector, (np.exp(se_out) - 1) * 100,
                    (np.exp(se_med) - 1) * 100)
        return None

    return {"sector": sector, "n": n, "coef": coef, "adj_r2": float(r2a),
            "band": se_out, "band_pct": float((np.exp(se_out) - 1) * 100),
            "median_mult": mediane,
            "median_band_pct": float((np.exp(se_med) - 1) * 100)}


def multiple_value(row, fundamentals: pd.DataFrame, growths: Dict[str, float],
                   growth: float, market_cap: Optional[float] = None) -> Dict:
    """
    Equity value from the fitted multiple, with the band it measured.

    Returns {"ok", "reason", ...}. On success: equity_value, low, high,
    implied_multiple, band_pct, adj_r2, n_peers, sector.

    The band is multiplicative, because the fit is in logs: a 34% band
    means the value divided and multiplied by 1.34, not plus and minus 34%
    of it. That asymmetry is real and is reported as two bounds rather than
    one number.
    """
    out: Dict = {"ok": False, "reason": ""}
    sector = str(row.get("sector", "") or "")
    if not sector:
        out["reason"] = "no sector"
        return out

    fit = fit_sector_multiple(fundamentals, growths, sector)
    if fit is None:
        out["reason"] = (f"no usable multiple for {sector}: too few peers, or "
                         f"the fit does not beat the sector median")
        return out

    from .valuation import roic as _roic

    ebit = float(row.get("ebit", np.nan) or np.nan)
    if not (ebit == ebit) or ebit <= 0:
        out["reason"] = "no positive EBIT"
        return out
    # The caller's market cap wins: a single-ticker fetch reads it from the
    # provider's quote endpoint, the first thing throttled, and an empty one
    # silently zeroes the leverage and size regressors. American Tower
    # priced at 99bn from the panel row and refused outright from a fresh
    # one, for no reason but that.
    mc = float(market_cap) if market_cap else float(
        row.get("market_cap", np.nan) or np.nan)
    dette = float(row.get("total_debt", 0.0) or 0.0)
    cash = float(row.get("cash", 0.0) or 0.0)
    ev_marche = (mc + dette - cash) if mc == mc else np.nan

    r0 = _roic(row)
    x = np.array([1.0, float(r0) if r0 == r0 else 0.0,
                  float(growth) if growth == growth else 0.0,
                  float(dette / ev_marche) if (ev_marche == ev_marche
                                               and ev_marche > 0) else 0.0,
                  float(np.log(max(mc, 1.0))) if mc == mc else 0.0])
    if len(x) != len(fit["coef"]):
        out["reason"] = "regressor mismatch"
        return out

    mult = float(np.exp(float(x @ fit["coef"])))
    if not np.isfinite(mult) or mult <= 0:
        out["reason"] = "multiple not computable"
        return out

    ev = mult * ebit
    capitaux = ev - (dette - cash)
    if capitaux <= 0:
        out["reason"] = "net debt exceeds the implied enterprise value"
        return out

    facteur = float(np.exp(fit["band"]))
    out.update({
        "ok": True, "sector": sector, "n_peers": fit["n"],
        "adj_r2": fit["adj_r2"], "implied_multiple": mult,
        "band_pct": fit["band_pct"], "median_band_pct": fit["median_band_pct"],
        "equity_value": float(capitaux),
        "low": float(max(ev / facteur - (dette - cash), 0.0)),
        "high": float(ev * facteur - (dette - cash)),
    })
    return out
