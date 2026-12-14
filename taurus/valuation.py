"""
Taurus — valuation leg, rebuilt.

The MM module could never value a business: VU is backed out of the market
price, so its divergence collapses to -(distress + agency)/market_cap and is
always <= 0.  This module estimates operating value WITHOUT taking the price as
an input, so the result can disagree with the market in either direction — and
that is what gives a take-profit an actual target price.

Model: residual income in autoregressive form (Ohlson / Penman).  A company is
worth its capital base plus the present value of the returns it earns ABOVE its
cost of capital, with that excess decaying towards zero at a measured rate:

    V = B + B x (R0 - r) x q / (1 - q),      q = phi / (1 + r)

B is the capital base, R0 the current return on it, r the cost of that capital
and phi the measured persistence of the excess return.  Because phi < 1 < 1 + r,
q < 1 and the infinite sum converges in closed form — so there is NO horizon
parameter to choose.  That matters: every free parameter is a surface for
overfitting, and this model has exactly one that is not measured.

Which capital base, per sector
------------------------------
Assigned from data, not from a textbook, on four criteria measured per sector
per metric: coverage, persistence phi, contamination by leverage, and
implausible values.  Persistence decides, because the model projects the metric
forward — a metric that does not predict itself cannot support a projection.

  ROIC  = EBIT x (1 - effective tax) / invested capital, discounted at the
          UNLEVERED cost of capital.  Immune to buybacks: a buyback funded from
          cash moves equity -X and cash -X, so invested capital (D + E - C) is
          unchanged; funded by debt, +X and -X, also unchanged.  Measured:
          Home Depot's return drops from 122% on equity to 20.8% on invested
          capital, Boeing's from 164% to 11.8%, and McDonald's, Lowe's and
          Starbucks — which have NEGATIVE book equity and no ROE at all —
          come back with 19-25%.  Cross-sectional dispersion falls from 57.8
          points to 19.7: two thirds of the ROE's spread was capital-structure
          noise.

  ROE   = net income to common shareholders / average common equity, discounted
          at the levered cost of equity.  Kept where the data says so, which
          includes lenders: invested capital is not defined for a bank (its
          interest expense is revenue, not a financing cost), and the ROIC
          coverage measured there is 32.8% against 82.4% for ROE.

Utilities get NEITHER: ROE comes out at phi = -0.21 with R2 = 0.065 and ROIC at
R2 = 0.147, i.e. no persistence on either side.  Economically coherent — a
regulated return is set by the regulator, so cross-sectional deviations do not
persist in a way any projection can use.  Those names are still tradable on the
other two signal legs; they simply get no target price.

Calibration
-----------
The PROCEDURE is frozen; the NUMBERS are re-estimated quarterly and archived
with the date they were produced.  Updating estimates under an unchanged rule
is maintenance; changing the rule because the estimates displease is
overfitting, and they must not be confused.

Dating the archive also fixes the look-ahead going forward: load_calibration
returns the most recent calibration NOT LATER than as_of, so from the first
stored calibration onward the parameters a rebalance sees are the ones that
existed then.  The historical backtest stays contaminated — phi is estimated on
2022-2026 statements, the only ones yfinance exposes — and that cannot be
undone, only disclosed.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import TaurusConfig, DEFAULT_CONFIG

logger = logging.getLogger(__name__)

CALIBRATION_DIR = Path(__file__).parent / "calibration"

# ── The frozen procedure ─────────────────────────────────────────────────── #
# These are the estimation RULES.  They do not change between calibrations.
WINSOR = (-0.50, 1.00)      # a return on capital outside this is a collapsed denominator
COUV_MIN = 0.70             # a metric must be computable for 70% of the sector
R2_MIN = 0.25               # below this, phi is noise whatever its value
PHI_BOUNDS = (0.0, 1.0)     # outside ]0,1[ the process explodes or oscillates
R2_TIE = 0.05               # within this, pick the metric less contaminated by leverage
MIN_FIRMS = 4               # fewer firms than this and the sector is not estimated
MIN_TRANS = 15              # fewer transitions than this and phi is not estimated
JUMP_ALERT = 0.25           # a phi moving more than this between calibrations is flagged

# The one parameter that is NOT measured.  The realised Mkt-RF over the
# available window is 13.83% annualised for the US, 8.31% for Europe and 7.75%
# for Japan — realised returns over a long bull market, not expected premia.
# Discounting at 15% would send every valuation to zero.  Forward estimates in
# the literature cluster at 4-6%; the sensitivity to this choice is reported
# rather than hidden.
EQUITY_RISK_PREMIUM = 0.050

# Sectors where invested capital is not a meaningful denominator, whatever the
# measured persistence says: interest expense is revenue for a lender.
LENDERS = frozenset({"Financial Services", "Financials", "Banks", "Insurance"})

# ── Documented overrides of the rule ─────────────────────────────────────── #
# Applied ON TOP of the estimation, never by bending the procedure, so the
# rule's own answer stays visible in the archive next to the override and its
# reason. Each entry is a judgement call that has to justify itself.
#
# Technology: the rule picks ROE on an R2 of 0.723 against 0.667, a gap of
# 0.056 that sits just above the 0.05 tie-break and is well inside the noise of
# a 144-transition estimate. Meanwhile its ROE correlates 0.31 with leverage
# against -0.02 for ROIC, and technology is the sector where buybacks are
# heaviest — exactly the distortion the capital base was chosen to avoid. The
# cost is a slightly less well estimated persistence; the gain is a denominator
# that cannot be hollowed out by capital returns.
METRIC_OVERRIDES: Dict[str, Tuple[str, str]] = {
    "Technology": ("roic",
                   "rule picked ROE on a 0.056 R2 gap (inside the noise) while "
                   "its ROE is 10x more leverage-contaminated (0.31 vs -0.02) "
                   "in the sector with the heaviest buybacks"),
}


# --------------------------------------------------------------------------- #
#  Per-company metrics                                                        #
# --------------------------------------------------------------------------- #

def invested_capital(row) -> float:
    """Debt + equity - cash.  Unchanged by a buyback, however it is funded."""
    d = float(row.get("total_debt", 0.0) or 0.0)
    e = float(row.get("total_equity", np.nan))
    c = float(row.get("cash", 0.0) or 0.0)
    if not (e == e):
        return np.nan
    return d + e - c


def roic(row) -> float:
    """After-tax operating return on invested capital."""
    ic = invested_capital(row)
    ebit = float(row.get("ebit", np.nan))
    tax = float(row.get("effective_tax_rate", row.get("tax_rate", np.nan)))
    if not (ic == ic and ic > 0 and ebit == ebit and tax == tax):
        return np.nan
    return ebit * (1.0 - tax) / ic


def roe(row) -> float:
    """Return on average COMMON equity, as computed in the fundamentals."""
    v = row.get("roe_normalized", np.nan)
    if v == v:
        return float(v)
    v = row.get("roe", np.nan)
    return float(v) if v == v else np.nan


# --------------------------------------------------------------------------- #
#  Panel + calibration                                                       #
# --------------------------------------------------------------------------- #

def build_panel(tickers: List[str], max_workers: int = 6) -> pd.DataFrame:
    """
    Annual ROE and ROIC per company, from the statements, for calibration.

    yfinance exposes four annual periods, so three transitions per company —
    thin individually, ample pooled across a sector.
    """
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _row(frame, names):
        if frame is None or getattr(frame, "empty", True):
            return None
        idx = {str(r).strip().lower(): r for r in frame.index}
        for n in names:
            r = idx.get(n.strip().lower())
            if r is not None and frame.loc[r].notna().any():
                return frame.loc[r].astype(float)
        return None

    def _one(t: str):
        try:
            tk = yf.Ticker(t)
            inc, bs = tk.income_stmt, tk.balance_sheet
            sector = (tk.info or {}).get("sector", "Unknown") or "Unknown"
        except Exception:
            return []
        ebit = _row(inc, ["EBIT", "Operating Income"])
        ni   = _row(inc, ["Net Income Common Stockholders", "Net Income"])
        taxp = _row(inc, ["Tax Provision"])
        ptx  = _row(inc, ["Pretax Income"])
        dette = _row(bs, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
        fpc  = _row(bs, ["Common Stock Equity", "Stockholders Equity"])
        fpt  = _row(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        tres = _row(bs, ["Cash And Cash Equivalents",
                         "Cash Cash Equivalents And Short Term Investments"])
        ref = fpc if fpc is not None else fpt
        if ref is None:
            return []

        periodes = sorted(set(ref.index))
        out = []
        for k, per in enumerate(periodes):
            def g(s, d=np.nan):
                if s is None:
                    return d
                v = s.get(per, np.nan)
                return float(v) if v == v else d
            e, n = g(ebit), g(ni)
            fc, ft = g(fpc), g(fpt)
            d, c = g(dette, 0.0), g(tres, 0.0)
            tp, px = g(taxp), g(ptx)
            tx = (float(np.clip(tp / px, 0.05, 0.45))
                  if (tp == tp and px == px and px > 0) else 0.25)
            fc_prev = np.nan
            if k > 0 and fpc is not None:
                v = fpc.get(periodes[k - 1], np.nan)
                fc_prev = float(v) if v == v else np.nan
            fc_moy = (fc + fc_prev) / 2.0 if (fc == fc and fc_prev == fc_prev) else fc
            ci = (0.0 if d != d else d) + (ft if ft == ft else np.nan) - (0.0 if c != c else c)
            out.append({
                "ticker": t, "secteur": sector, "periode": pd.Timestamp(per),
                "roe": (n / fc_moy) if (n == n and fc_moy == fc_moy and fc_moy > 0) else np.nan,
                "roic": (e * (1 - tx) / ci) if (e == e and ci == ci and ci > 0) else np.nan,
                "levier": (d / fc) if (fc == fc and fc > 0) else np.nan,
            })
        return out

    lignes: List[dict] = []
    logger.info("Building the calibration panel over %d tickers…", len(tickers))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, t): t for t in tickers}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                lignes.extend(fut.result(timeout=120) or [])
            except Exception as e:
                logger.debug("Panel row failed for %s: %s", futs[fut], e)
            if i % 100 == 0:
                logger.info("  %d/%d tickers", i, len(tickers))
    df = pd.DataFrame(lignes)
    logger.info("Panel: %d companies, %d annual observations",
                df["ticker"].nunique() if len(df) else 0, len(df))
    return df


def _phi(sub: pd.DataFrame, ancre: float) -> Tuple[float, float, int]:
    x = (sub["t"] - ancre).values
    y = (sub["t1"] - ancre).values
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < MIN_TRANS or np.var(x, ddof=1) <= 0:
        return np.nan, np.nan, len(x)
    phi = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return phi, r2, len(x)


def estimate_calibration(panel: pd.DataFrame) -> dict:
    """
    Run the frozen procedure over a panel and return the per-sector parameters.

    Nothing here looks at returns, prices or Sharpe ratios: the assignment is
    made on the statistical properties of the accounting metrics alone, so it
    cannot be tuned towards a backtest result.
    """
    if panel.empty:
        return {"sectors": {}, "n_firms": 0, "n_obs": 0}

    p = panel.copy()
    hors = {m: int(((p[m] < WINSOR[0]) | (p[m] > WINSOR[1])).sum())
            for m in ("roe", "roic")}
    for m in ("roe", "roic"):
        p[m + "_w"] = p[m].clip(*WINSOR)
    logger.info("Winsorised to [%.0f%%, %.0f%%]: %d ROE, %d ROIC values",
                WINSOR[0] * 100, WINSOR[1] * 100, hors["roe"], hors["roic"])

    trans = []
    for t, g in p.sort_values("periode").groupby("ticker"):
        for m in ("roe", "roic"):
            v = g[m + "_w"].values
            for k in range(len(v) - 1):
                trans.append({"secteur": g["secteur"].iloc[0], "metrique": m,
                              "t": v[k], "t1": v[k + 1]})
    tr = pd.DataFrame(trans)

    sectors: Dict[str, dict] = {}
    for sect, g in p.groupby("secteur"):
        if g["ticker"].nunique() < MIN_FIRMS:
            continue
        cands = {}
        for m in ("roe", "roic"):
            fini = g[m + "_w"].dropna()
            couv = float(g[m].notna().mean())
            ancre = float(fini.median()) if len(fini) else np.nan
            sub = tr[(tr["secteur"] == sect) & (tr["metrique"] == m)]
            phi, r2, n = _phi(sub, ancre) if len(sub) else (np.nan, np.nan, 0)
            corr = np.nan
            both = g[[m + "_w", "levier"]].dropna()
            if len(both) >= 10 and both["levier"].std() > 0 and both[m + "_w"].std() > 0:
                corr = float(np.corrcoef(both[m + "_w"], both["levier"])[0, 1])
            # Invested capital is not a denominator for a lender, whatever the
            # measured persistence: its interest expense is revenue.
            interdit = (m == "roic" and sect in LENDERS)
            valide = (couv >= COUV_MIN and phi == phi
                      and PHI_BOUNDS[0] < phi < PHI_BOUNDS[1]
                      and r2 == r2 and r2 >= R2_MIN and not interdit)
            cands[m] = {"couverture": round(couv, 4), "ancre": round(ancre, 6),
                        "phi": None if phi != phi else round(phi, 6),
                        "r2": None if r2 != r2 else round(r2, 6),
                        "n_trans": int(n),
                        "corr_levier": None if corr != corr else round(corr, 4),
                        "valide": bool(valide), "exclu_preteur": bool(interdit)}

        valides = [(m, c) for m, c in cands.items() if c["valide"]]
        if not valides:
            choix, motif = None, "no metric passed coverage, phi and R2"
        elif len(valides) == 1:
            choix, motif = valides[0][0], "only metric that passed"
        else:
            valides.sort(key=lambda x: -x[1]["r2"])
            if abs(valides[0][1]["r2"] - valides[1][1]["r2"]) < R2_TIE:
                cl = {m: abs(c["corr_levier"]) if c["corr_levier"] is not None else 9.0
                      for m, c in valides}
                choix = min(cl, key=cl.get)
                motif = f"R2 within {R2_TIE}, less contaminated by leverage"
            else:
                choix = valides[0][0]
                motif = f"higher R2 ({valides[0][1]['r2']:.3f})"

        # Documented override, applied after the rule has spoken so both
        # answers stay in the archive.  It can only move to a metric the rule
        # itself found VALID — an override is a choice between defensible
        # options, never a way to resurrect one the data rejected.
        rule_choice, rule_reason = choix, motif
        override = METRIC_OVERRIDES.get(sect)
        if override is not None:
            want, why = override
            if want == choix:
                pass                                  # already there
            elif cands.get(want, {}).get("valide"):
                choix = want
                motif = f"OVERRIDE of the rule ({rule_reason}): {why}"
                logger.info("Sector %s: override %s -> %s. %s",
                            sect, (rule_choice or "none").upper(), want.upper(), why)
            else:
                logger.warning(
                    "Sector %s: override to %s ignored — the rule found it "
                    "INVALID (coverage %.0f%%, phi %s, R2 %s). An override "
                    "chooses between defensible metrics, it cannot revive a "
                    "rejected one.", sect, want.upper(),
                    cands.get(want, {}).get("couverture", 0) * 100,
                    cands.get(want, {}).get("phi"), cands.get(want, {}).get("r2"),
                )

        sectors[sect] = {"metric": choix, "reason": motif,
                         "rule_metric": rule_choice,
                         "rule_reason": rule_reason,
                         "overridden": bool(choix != rule_choice),
                         "n_firms": int(g["ticker"].nunique()),
                         "candidates": cands,
                         "phi": cands[choix]["phi"] if choix else None,
                         "anchor": cands[choix]["ancre"] if choix else None}

    return {"sectors": sectors,
            "n_firms": int(p["ticker"].nunique()),
            "n_obs": int(len(p)),
            "procedure": {"winsor": list(WINSOR), "couv_min": COUV_MIN,
                          "r2_min": R2_MIN, "phi_bounds": list(PHI_BOUNDS),
                          "r2_tie": R2_TIE, "min_firms": MIN_FIRMS,
                          "min_trans": MIN_TRANS,
                          "equity_risk_premium": EQUITY_RISK_PREMIUM}}


def _quarter(d: date) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def save_calibration(calib: dict, as_of: Optional[date] = None,
                     directory: Optional[Path] = None,
                     force: bool = False) -> Optional[Path]:
    """
    Archive a calibration under its quarter, after comparing it to the previous
    one.

    A phi that moves more than JUMP_ALERT between two quarters is not the
    economy changing in three months — it is a data outage, a sector relabelling
    upstream, or an outlier that escaped winsorisation. Every bug this codebase
    has produced was silent, so a jump is reported loudly and, unless forced,
    refuses to be written.
    """
    as_of = as_of or date.today()
    directory = directory or CALIBRATION_DIR
    directory.mkdir(parents=True, exist_ok=True)

    prev_path, prev = _latest(directory, as_of, exclusive=True)
    alertes: List[str] = []
    if prev:
        for sect, cur in calib.get("sectors", {}).items():
            old = prev.get("sectors", {}).get(sect)
            if not old:
                continue
            if old.get("metric") != cur.get("metric"):
                alertes.append(f"{sect}: metric {old.get('metric')} -> {cur.get('metric')}")
            a, b = old.get("phi"), cur.get("phi")
            if a is not None and b is not None and abs(b - a) > JUMP_ALERT:
                alertes.append(f"{sect}: phi {a:.3f} -> {b:.3f}")

    calib = dict(calib)
    calib["as_of"] = as_of.isoformat()
    calib["quarter"] = _quarter(as_of)
    calib["previous"] = prev_path.name if prev_path else None
    calib["alerts"] = alertes

    if alertes and not force:
        logger.error(
            "Calibration NOT written — %d parameter(s) moved more than expected "
            "between quarters, which is a data problem far more often than an "
            "economic one. Review, then re-run with force=True to accept:\n  %s",
            len(alertes), "\n  ".join(alertes),
        )
        return None

    for a in alertes:
        logger.warning("Calibration change accepted under force: %s", a)

    path = directory / f"valuation_{_quarter(as_of)}.json"
    path.write_text(json.dumps(calib, indent=2, ensure_ascii=False))
    n_assigned = sum(1 for s in calib["sectors"].values() if s.get("metric"))
    logger.info("Calibration written to %s — %d/%d sectors assigned a metric.",
                path.name, n_assigned, len(calib["sectors"]))
    return path


def _latest(directory: Path, as_of: date, exclusive: bool = False):
    """Most recent archived calibration not later than as_of."""
    if not directory.exists():
        return None, None
    best, best_d = None, None
    for p in sorted(directory.glob("valuation_*.json")):
        try:
            d = date.fromisoformat(json.loads(p.read_text())["as_of"])
        except Exception:
            continue
        if d > as_of or (exclusive and d == as_of):
            continue
        if best_d is None or d > best_d:
            best, best_d = p, d
    if best is None:
        return None, None
    return best, json.loads(best.read_text())


def load_calibration(as_of=None, directory: Optional[Path] = None,
                     allow_future: bool = False) -> Optional[dict]:
    """
    The calibration a rebalance on `as_of` is entitled to see: the most recent
    one NOT LATER than that date.  Point-in-time by construction, so once a
    history of quarterly calibrations exists the parameters can no longer leak
    backwards.
    """
    # Normalised through pd.Timestamp for every input type.  Testing
    # `isinstance(x, date)` to decide whether to convert does NOT work:
    # pd.Timestamp subclasses datetime.datetime which subclasses datetime.date,
    # so a Timestamp passes that test, skips the conversion, and then raises on
    # the comparison in _latest. strategy.run passes a Timestamp, so that path
    # failed on every call.
    if as_of is None:
        as_of = date.today()
    else:
        try:
            as_of = pd.Timestamp(as_of).date()
        except Exception:
            logger.error("Cannot read %r as a date — no calibration loaded.", as_of)
            return None
    directory = directory or CALIBRATION_DIR
    path, calib = _latest(directory, as_of)

    if calib is None and allow_future:
        # BACKTEST ONLY, and a deliberate look-ahead.
        #
        # Point-in-time loading is correct for live use, but it makes the
        # valuation leg untestable on history until several years of quarterly
        # calibrations exist: with one calibration dated today, every past
        # rebalance correctly finds none, the leg stays inactive, and a
        # with/without comparison returns a delta of exactly zero — which looks
        # like "the signal adds nothing" and actually means "the signal never
        # ran". That happened, and it is the only reason this escape hatch
        # exists.
        #
        # Any result obtained this way uses parameters estimated AFTER the
        # period they are applied to. It is an upper bound on what the leg can
        # contribute, never an estimate of live performance.
        futures = sorted(directory.glob("valuation_*.json"))
        if futures:
            import json as _json
            path = futures[-1]
            calib = _json.loads(path.read_text())
            logger.warning(
                "LOOK-AHEAD: no calibration existed on or before %s, so %s "
                "(produced %s) is being used anyway. Parameters estimated after "
                "the period they are applied to — a backtest upper bound, not a "
                "performance estimate.", as_of, path.name, calib.get("as_of"))

    if calib is None:
        logger.warning("No calibration dated on or before %s — the valuation leg "
                       "is unavailable for this run.", as_of)
        return None
    logger.info("Calibration %s (produced %s), %d sectors.",
                path.name, calib.get("as_of"), len(calib.get("sectors", {})))
    return calib


# --------------------------------------------------------------------------- #
#  Cost of capital                                                            #
# --------------------------------------------------------------------------- #

def sector_asset_betas(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    fundamentals: pd.DataFrame,
    cfg: TaurusConfig = DEFAULT_CONFIG,
) -> Dict[str, float]:
    """
    Unlevered (asset) beta per sector, by Hamada.

    A beta fitted on one stock's own returns is noisy and carries that stock's
    leverage history. Estimating at SECTOR level pools the observations, and
    de-levering with the sector's median debt-to-equity strips the financial
    risk out, leaving business risk:

        beta_asset = beta_equity / [1 + (1 - tau) x D/E]

    It is re-levered per company later, so a company's own leverage enters its
    cost of equity through its own D/E rather than through a noisy regression.
    """
    from .portfolio import estimate_betas

    betas = estimate_betas(returns, market_returns, cfg)
    if betas is None or len(betas) == 0 or "sector" not in fundamentals.columns:
        return {}

    out: Dict[str, float] = {}
    sect = fundamentals["sector"].reindex(betas.index)
    lev = (fundamentals.get("total_debt") / fundamentals.get("total_equity")
           ).reindex(betas.index) if "total_debt" in fundamentals.columns else None
    tax = (fundamentals.get("effective_tax_rate").reindex(betas.index)
           if "effective_tax_rate" in fundamentals.columns else None)

    for s, idx in sect.groupby(sect).groups.items():
        b = betas.reindex(idx).dropna()
        if len(b) < 3:
            continue
        be = float(b.median())
        de = 0.0
        if lev is not None:
            d = lev.reindex(idx).replace([np.inf, -np.inf], np.nan).dropna()
            d = d[(d >= 0) & (d < 10)]
            if len(d):
                de = float(d.median())
        tau = 0.25
        if tax is not None:
            tv = tax.reindex(idx).dropna()
            if len(tv):
                tau = float(tv.median())
        ba = be / (1.0 + (1.0 - tau) * de) if (1.0 + (1.0 - tau) * de) > 0 else be
        # A negative or absurd asset beta is an estimation failure, not a
        # finding: clip to a range a real business can occupy.
        out[str(s)] = float(np.clip(ba, 0.20, 2.00))
    return out


# Roughly DISJOINT regions, which is what the shrinkage across them needs.
# "North America" and "Developed" are deliberately absent: the first
# contains the US and the second contains all the others, so pooling them
# would count the same data twice and understate the dispersion the
# shrinkage weight is built from.
FF5_DATASETS = {"US":       "F-F_Research_Data_5_Factors_2x3",
                "Europe":   "Europe_5_Factors",
                "Japan":    "Japan_5_Factors",
                "AsiaPac":  "Asia_Pacific_ex_Japan_5_Factors",
                "Emerging": "Emerging_5_Factors"}
FF5_PRICED = ("SMB", "HML", "RMW", "CMA")      # market handled separately
_PREMIA_MEMO: Dict[str, pd.DataFrame] = {}


def long_run_premia(cfg: TaurusConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """
    Annualised long-run premium per factor and region, shrunk across regions.

    Returns a frame indexed by region with one column per factor, plus
    <factor>_t columns carrying the t-statistic of the raw regional mean.

    Why the full history and not the 42-month window the strategy regresses
    on: a factor premium estimated over three and a half years is noise. HML
    was largely negative across 2016-2026, so a window mean would LOWER the
    cost of capital for value names — an artefact of the sample presented as
    a risk premium.

    Why shrunk: over its own 36 years Japan's market premium is +2.25% with a
    standard error of 3.13%, t = 0.72. Used raw it would discount Japanese
    equity at barely above the risk-free rate, inflate every Japanese
    intrinsic value, and make the whole market look cheap. Only HML survives
    t = 2 in Japan. So each regional estimate is pulled toward the pooled
    mean in proportion to its own estimation variance,

        w = tau^2 / (tau^2 + se^2),   premium = w * regional + (1 - w) * pooled

    which is the same device as the Blume shrinkage already applied to betas.
    tau^2, the dispersion between regions, is itself estimated from three
    observations, so this is a reasonable correction and not an exact one.
    """
    key = "ff5_long_run_premia_v2"
    if key in _PREMIA_MEMO:
        return _PREMIA_MEMO[key]

    from .data import _cache_load, _cache_save
    cached = _cache_load(key, cfg)
    if cached is not None:
        _PREMIA_MEMO[key] = cached
        return cached

    from .universe import _download_ff5_region

    brut, erreurs = {}, {}
    for region, dataset in FF5_DATASETS.items():
        try:
            f = _download_ff5_region(dataset, "1900-01-01", "2100-01-01")
        except Exception as e:
            logger.warning("Long-run premia: %s unavailable (%s).", region, e)
            continue
        if f is None or len(f) == 0:
            continue
        brut[region], erreurs[region] = {}, {}
        for c in ("Mkt-RF",) + FF5_PRICED:
            if c not in f.columns:
                continue
            s = f[c].dropna()
            if len(s) < 120:                     # ten years is the floor
                continue
            annees = len(s) / 12.0
            brut[region][c] = float(s.mean() * 12.0)
            erreurs[region][c] = float(s.std() * np.sqrt(12.0) / np.sqrt(annees))

    if not brut:
        logger.warning("Long-run premia: no region downloaded — "
                       "the flat equity risk premium stays in use.")
        return pd.DataFrame()

    lignes = {}
    for region in brut:
        ligne = {}
        for c in ("Mkt-RF",) + FF5_PRICED:
            if c not in brut[region]:
                continue
            vals = [brut[r][c] for r in brut if c in brut[r]]
            pooled = float(np.mean(vals))
            tau2 = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
            se2 = erreurs[region][c] ** 2
            w = tau2 / (tau2 + se2) if (tau2 + se2) > 0 else 0.0
            ligne[c] = w * brut[region][c] + (1.0 - w) * pooled
            ligne[f"{c}_t"] = (brut[region][c] / erreurs[region][c]
                               if erreurs[region][c] > 0 else np.nan)
        lignes[region] = ligne
    out = pd.DataFrame(lignes).T

    _cache_save(key, out, cfg)
    _PREMIA_MEMO[key] = out
    logger.info("Long-run factor premia (shrunk, annualised): %s",
                "  ".join(f"{r} mkt={out.loc[r, 'Mkt-RF']:.2%}"
                          for r in out.index if "Mkt-RF" in out.columns))
    return out


def sector_factor_loadings(
    returns: pd.DataFrame,
    factors: pd.DataFrame,
    fundamentals: pd.DataFrame,
    cfg: TaurusConfig = DEFAULT_CONFIG,
) -> Dict[str, Dict[str, float]]:
    """
    Median SMB/HML/RMW/CMA loading per sector.

    Pooled at sector level for the same reason the market beta already is: a
    42-month regression gives one stock five loadings, each too noisy to
    price risk with. The market loading is NOT returned — it keeps its
    existing path, unlevered to the sector then re-levered on the company's
    own debt, so company leverage still enters through its own balance sheet.
    """
    from .factors import compute_ff5_alpha

    if returns is None or factors is None or "sector" not in fundamentals.columns:
        return {}
    ff = compute_ff5_alpha(returns, factors, cfg)
    if ff is None or ff.empty:
        return {}

    paires = [(f"beta_{c.lower()}", c) for c in FF5_PRICED]
    paires = [(col, c) for col, c in paires if col in ff.columns]
    if not paires:
        return {}

    sect = fundamentals["sector"].reindex(ff.index)
    out: Dict[str, Dict[str, float]] = {}
    for s, idx in sect.groupby(sect).groups.items():
        bloc = ff.reindex(idx)
        charges = {}
        for col, c in paires:
            v = bloc[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(v) < 3:
                continue
            # A loading beyond +-3 on a priced factor is an estimation
            # failure, not an exposure a real business carries.
            charges[c] = float(np.clip(v.median(), -3.0, 3.0))
        if charges:
            out[str(s)] = charges
    return out


def _risk_free(factors: Optional[pd.DataFrame], cfg: TaurusConfig) -> float:
    """
    Annual risk-free rate, measured rather than assumed.

    The Fama-French files carry a monthly RF column; its LAST observation is
    the current rate. The mean over the window would be wrong — it spans the
    zero-rate decade (1.38% annualised against 3.72% today).
    """
    if factors is not None and "RF" in getattr(factors, "columns", []):
        rf = factors["RF"].dropna()
        if len(rf):
            return float(rf.iloc[-1]) * 12.0
    return float(getattr(cfg, "risk_free_rate", 0.045))


# --------------------------------------------------------------------------- #
#  Intrinsic value                                                            #
# --------------------------------------------------------------------------- #

def intrinsic_equity_value(row, sector_cfg: dict, rf: float, beta_asset: float,
                           erp: float = EQUITY_RISK_PREMIUM,
                           extra_premium: float = 0.0) -> Tuple[float, str]:
    """
    Intrinsic EQUITY value for one company, or (nan, reason it is ineligible).

    Closed form, no horizon to choose:

        V = B + B x (R0 - r) x q / (1 - q),     q = phi / (1 + r)

    ROIC sectors value the FIRM off invested capital at the unlevered cost of
    capital, then subtract net debt. ROE sectors value equity directly off
    common equity at the levered cost of equity.

    extra_premium is the sum of the sector's SMB/HML/RMW/CMA loadings times
    their long-run premia. Without it the discount rate is a single-factor
    CAPM: if returns are generated by five factors and risk is priced off one
    of them, the omitted premia bias the cost of capital and that bias passes
    into every intrinsic value, and so into every target price. It is an
    omitted-variable bias in the literal sense, and this is where it lived.

    A known simplification: the capital base is held CONSTANT, where in reality
    it grows with retained earnings. That understates growing companies. It is
    the standard form for a relative-value signal, which is what this is, but
    it biases the absolute level — and therefore the target price.
    """
    metric = sector_cfg.get("metric")
    if not metric:
        return np.nan, "sector has no usable metric"
    phi = sector_cfg.get("phi")
    if phi is None or not (0.0 < float(phi) < 1.0):
        return np.nan, "no valid persistence for the sector"
    phi = float(phi)

    tax = float(row.get("effective_tax_rate", row.get("tax_rate", 0.25)) or 0.25)
    debt = float(row.get("total_debt", 0.0) or 0.0)
    cash = float(row.get("cash", 0.0) or 0.0)
    net_debt = debt - cash

    if metric == "roic":
        base = invested_capital(row)
        r0 = roic(row)
        if not (base == base and base > 0):
            return np.nan, "invested capital not positive"
        r = rf + beta_asset * erp + extra_premium     # unlevered cost of capital
    else:
        base = float(row.get("equity_common", row.get("total_equity", np.nan)))
        r0 = roe(row)
        if not (base == base and base > 0):
            return np.nan, "common equity not positive"
        de = debt / base if base > 0 else 0.0
        de = float(np.clip(de, 0.0, 10.0))
        beta_eq = beta_asset * (1.0 + (1.0 - tax) * de)   # Hamada, re-levered
        r = rf + float(np.clip(beta_eq, 0.20, 3.00)) * erp + extra_premium

    if not (r0 == r0):
        return np.nan, f"{metric.upper()} not computable"
    if not (WINSOR[0] <= r0 <= WINSOR[1]):
        # Outside this band the denominator has collapsed; the number is an
        # artefact and projecting it would produce an arbitrary target price.
        return np.nan, f"{metric.upper()} of {r0:.0%} outside the plausible band"
    # A discount rate outside this band produces a target price that is an
    # artefact of the rate rather than a statement about the company: at 1%
    # every business is worth a multiple of its capital, at 40% none is worth
    # its book. Clipped rather than rejected so the name keeps a price, and
    # the rate itself is reported so a clipped one is visible.
    if r <= 0:
        return np.nan, "non-positive cost of capital"
    r = float(np.clip(r, 0.03, 0.30))

    q = phi / (1.0 + r)
    if not (0.0 < q < 1.0):
        return np.nan, "divergent series"
    value = base + base * (r0 - r) * q / (1.0 - q)

    if metric == "roic":
        value -= net_debt                             # firm value -> equity value
    if not (value == value):
        return np.nan, "value not computable"
    return float(value), ""


def sector_reinvestment(fundamentals: pd.DataFrame) -> Dict[str, float]:
    """
    Median reinvestment rate per sector: 1 - FCF / NOPAT.

    This is what lets a DCF reach the names that have EBIT but not the
    separate depreciation, capital expenditure and working-capital lines a
    textbook free-cash-flow build needs — which is most of the book outside
    the United States. Where both EBIT and free cash flow exist the
    conversion is measured; where only EBIT exists the sector's conversion is
    applied. It is the same move the calibration already makes for
    persistence: measure per sector, apply per company.

    A company-specific number would be better. This is the honest second
    best, and it is a sector average applied to a company, which is worth
    remembering when reading a single name's price.
    """
    if fundamentals is None or fundamentals.empty:
        return {}
    cols = {"ebit", "fcf", "sector"}
    if not cols.issubset(fundamentals.columns):
        return {}

    tax = fundamentals.get("effective_tax_rate")
    if tax is None:
        tax = fundamentals.get("tax_rate")
    tax = (pd.Series(0.25, index=fundamentals.index) if tax is None
           else tax.fillna(0.25).clip(0.0, 0.60))
    nopat = fundamentals["ebit"] * (1.0 - tax)

    ok = (fundamentals["ebit"] > 0) & nopat.gt(0) & fundamentals["fcf"].notna()
    if ok.sum() < 5:
        return {}
    taux = 1.0 - (fundamentals.loc[ok, "fcf"] / nopat[ok])
    taux = taux.replace([np.inf, -np.inf], np.nan).dropna().clip(0.0, 0.90)

    out: Dict[str, float] = {}
    sect = fundamentals.loc[taux.index, "sector"].fillna("Unknown")
    for s, idx in sect.groupby(sect).groups.items():
        v = taux.reindex(idx).dropna()
        if len(v) >= 3:
            out[str(s)] = float(v.median())
    if out:
        out["__global__"] = float(taux.median())
    return out


def dcf_equity_value(row, wacc: float, growth: float, rf: float,
                     horizon: int = 10,
                     cap_growth: bool = True) -> Tuple[float, float, str]:
    """
    Equity value from a discounted free cash flow to the firm.

    Returns (equity value, terminal share of firm value, reason if nan).

        NOPAT_t = NOPAT x prod(1 + g_s)
        reinv_t = g_t / ROIC          -- growth has to be paid for
        FCFF_t  = NOPAT_t x (1 - reinv_t)
        g fades linearly from `growth` to perpetual growth across the horizon
        terminal: Gordon, reinvestment g_inf / min(ROIC, WACC), so no excess
                  return survives into perpetuity and no shortfall is
                  forgiven either

    Growth is MEASURED and reinvestment is DERIVED from it, not the other way
    round. Taking reinvestment from the cash flow statement and deriving
    growth from it returned 0.5% for the S&P 500 and 0.0% for Technology,
    Healthcare and Real Estate — panel FCF has depreciation already added
    back, and R&D-heavy sectors expense their investment instead of
    capitalising it, so both understate reinvestment and an understated
    reinvestment understates growth. Reversing the identity also keeps it
    honest the other way: a company cannot grow without paying for it, and
    g / ROIC is what the growth costs.

    g fades rather than holding flat for ten years and then dropping to the
    risk-free rate in one step, which puts an implausible discontinuity right
    where most of the value sits.

    Two guards bias the answer upward and the reader should know which way:
    growth is floored at zero, so a declining business is valued as a flat
    one rather than projected to nothing; and perpetual growth is capped at
    the risk-free rate, which stands in for nominal growth of the economy.
    """
    ebit = float(row.get("ebit", np.nan))
    if not (ebit == ebit):
        return np.nan, np.nan, "no EBIT"
    if ebit <= 0:
        return np.nan, np.nan, "EBIT not positive"
    if not (growth == growth):
        return np.nan, np.nan, "no growth estimate"

    tax = float(row.get("effective_tax_rate", row.get("tax_rate", 0.25)) or 0.25)
    tax = float(np.clip(tax, 0.0, 0.60))
    nopat = ebit * (1.0 - tax)
    if nopat <= 0:
        return np.nan, np.nan, "NOPAT not positive"

    # The return on NEW capital, which sets both what growth costs and what
    # growth is possible.
    r0 = roic(row)
    if not (r0 == r0) or r0 <= 0:
        r0 = wacc
    r0 = float(np.clip(r0, 0.02, 0.60))

    # Growth cannot exceed the return earned on the capital that funds it:
    # reinvestment is g / ROIC, so g > ROIC asks for more than the whole
    # profit. Capping reinvestment at 0.90 instead let an infeasible pair
    # through and manufactured free growth — at ROIC equal to the cost of
    # capital, where growth must be exactly value-neutral, 10% growth raised
    # the value by 9.6%. That identity is the cleanest internal check a DCF
    # has, and it was failing.
    # The caps keep a VALUATION sane. They are wrong for an INVERSION, which
    # asks what growth would justify the observed price: capping at 15% makes
    # any answer above 15% unreachable and the search saturates at its bound,
    # which is what a first attempt did on most of the S&P 500. cap_growth is
    # the switch; nothing but the inversion sets it False.
    g0 = (float(np.clip(growth, 0.0, min(0.15, r0))) if cap_growth
          else float(max(growth, 0.0)))
    g_inf = float(np.clip(min(g0, rf), 0.0, max(rf, 0.0)))
    if wacc <= g_inf + 0.005:
        return np.nan, np.nan, "cost of capital not above perpetual growth"

    def _g(t: int) -> float:
        """Growth realised in year t, fading from g0 to perpetual growth."""
        if t > horizon:
            return g_inf
        part = (t - 1) / max(horizon - 1, 1)
        return g0 + (g_inf - g0) * part

    # The capital invested in year t is what buys year t+1's growth, so the
    # reinvestment charged against NOPAT_t is g_{t+1} / ROIC and not
    # g_t / ROIC. Charging the same year's growth to the same year's cash
    # flow double-counts: the firm enjoyed the growth and paid for it at
    # once, and at ROIC equal to the cost of capital — where growth must be
    # exactly value-neutral — that added 5.2% of value out of nothing.
    vp, courant = 0.0, nopat
    for t in range(1, horizon + 1):
        courant *= (1.0 + _g(t))
        reinv = float(np.clip(_g(t + 1) / r0, 0.0, 1.0 if cap_growth else 3.0))
        vp += courant * (1.0 - reinv) / ((1.0 + wacc) ** t)

    # Terminal return on new capital: the cost of capital for a company that
    # earns at least that much, which is the usual "no excess return
    # survives" convention — and the company's OWN return when it earns
    # less. Using the cost of capital for everyone assumes a value destroyer
    # eventually stops destroying, which is generous enough to flip the sign:
    # with a cost of capital of 30% against a return of 20%, growing from 0%
    # to 10% RAISED the value, when paying 1 to earn 0.20 against a 30%
    # hurdle is worth 0.67.
    roic_term = min(r0, wacc)
    nopat_h1 = courant * (1.0 + g_inf)
    fcff_h1 = nopat_h1 * (1.0 - g_inf / roic_term)
    vp_terminale = (fcff_h1 / (wacc - g_inf)) / ((1.0 + wacc) ** horizon)
    if vp_terminale < 0:
        return np.nan, np.nan, "negative terminal value"

    vf = vp + vp_terminale
    if not (vf == vf) or vf <= 0:
        return np.nan, np.nan, "firm value not positive"

    dette = float(row.get("total_debt", 0.0) or 0.0)
    cash = float(row.get("cash", 0.0) or 0.0)
    capitaux = vf - (dette - cash)
    if not (capitaux == capitaux):
        return np.nan, np.nan, "equity value not computable"
    if capitaux <= 0:
        # Net debt exceeds the whole discounted firm value. Arithmetically
        # fine, meaningless as a price: it would print a negative target.
        # It is a signature, not noise — on the S&P 500 it falls almost
        # entirely on Real Estate, whose median came out at -0.11x, because
        # a free-cash-flow DCF is the wrong instrument for a heavily
        # geared, asset-backed business. Those are valued on net asset
        # value or funds from operations, not on FCFF. Suppressed with the
        # reason stated rather than handed over as a price.
        return np.nan, np.nan, "net debt exceeds discounted firm value"
    return float(capitaux), float(vp_terminale / vf), ""


def dcf_range(row, wacc: float, growth: float, rf: float,
              d_wacc: float = 0.01, d_growth: float = 0.02):
    """
    The span of target values across the plausible box of the two inputs.

    Returns (low, high) equity values, or (nan, nan).

    A single number invites being read as a measurement. It is not one: one
    point of discount rate moves the value 15-20%, and one point is the
    ORDINARY estimation error, not a stress — the US equity risk premium
    carries a standard error of 1.94 points over 63 years of data. So the
    corners of a +-1 point / +-2 point box are evaluated and the span
    reported. "Between 142 and 198" is honest; "170" is not.
    """
    vals = []
    for dw in (-d_wacc, 0.0, d_wacc):
        for dg in (-d_growth, 0.0, d_growth):
            w = wacc + dw
            if w <= 0:
                continue
            v, _, _ = dcf_equity_value(row, w, max(growth + dg, 0.0), rf)
            if v == v:
                vals.append(v)
    if not vals:
        return np.nan, np.nan
    return float(min(vals)), float(max(vals))


def implied_growth(row, wacc: float, rf: float, market_cap: float,
                   borne: float = 1.0, iters: int = 18) -> float:
    """
    The growth the CURRENT PRICE implies, by bisection on the DCF.

    Inverting the question changes what the uncertainty attaches to: instead
    of "what is it worth", which has no stable answer, "what is the market
    paying for" — comparable against what the company has actually
    delivered, in the same units.

    It does NOT buy precision, and that should be stated wherever the number
    is shown: one point of discount rate moves this by about 6 points,
    against a typical gap of 17. That is the mirror of the model's own
    stability — 2 points of growth move the value only 6%, so recovering
    growth from a value amplifies any error by the same inverse factor.

    The internal growth caps are lifted here (cap_growth=False): capping at
    15% makes any answer above it unreachable and the search saturates at
    its bound, which is what a first attempt did on most of the S&P 500.
    """
    if not (market_cap == market_cap and market_cap > 0 and wacc > 0):
        return np.nan
    # Already worth more than the market pays at zero growth: the price
    # implies no growth or decline, which this model floors at zero and so
    # cannot express. Returning 0.0 would read as a measurement; it is a
    # floor.
    v0, _, _ = dcf_equity_value(row, wacc, 0.0, rf, cap_growth=False)
    if v0 != v0:
        return np.nan
    if v0 >= market_cap:
        return np.nan

    lo, hi = 0.0, float(borne)
    atteint = False
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        v, _, _ = dcf_equity_value(row, wacc, mid, rf, cap_growth=False)
        if v != v:
            return np.nan
        atteint = atteint or v >= market_cap
        if v < market_cap:
            lo = mid
        else:
            hi = mid
    g = (lo + hi) / 2.0
    # Saturated at the bound: the price implies more growth than the search
    # allowed, so the number is a floor and not an estimate.
    return np.nan if not atteint else float(g)


def company_growth(row, min_years: int = 3) -> float:
    """
    One growth estimate per company: the median of the trend measures that
    rest on enough years.

    The median of the three rather than a choice between them, because they
    fail in different directions and not together: revenue is the cleanest
    but says nothing about margin, EBIT carries the margin and is the
    noisiest, equity compounds what is retained but is cut into by buybacks.
    A company whose EBIT trend is an artefact usually still has two sane
    series, and the median ignores the odd one.

    min_years is why _trend reports its year count: a rate fitted to two
    points is a line through two points.

    Returns (growth, source). The source is carried because the two are not
    worth the same: "trend" rests on three or more annual observations,
    "1y" on a single year-on-year change, which is what the panel holds
    until a fetch populates the trend columns. A single year off a cyclical
    base is weak — Real Estate read +48.5% on earnings against -4.1% on
    equity over the same year — and the sector pooling, the shrinkage and
    the 15% cap downstream exist largely to absorb that. It is reported next
    to the price rather than hidden behind it.
    """
    vals = []
    for nom in ("g_revenue", "g_ebit", "g_equity"):
        v = row.get(nom, np.nan)
        n = row.get(f"{nom}_n", 0)
        try:
            v, n = float(v), float(n if n == n else 0)
        except (TypeError, ValueError):
            continue
        if v == v and n >= min_years:
            vals.append(v)
    if vals:
        return float(np.median(vals)), "trend"

    # Fallback: the year-on-year change the panel has carried all along.
    # Without it the DCF prices nothing until a fetch succeeds, and a column
    # that is blank everywhere is not a valuation.
    repli = []
    for maintenant, avant_ in (("net_income_common", "net_income_prev"),
                               ("equity_common", "equity_common_prev")):
        try:
            a, b = float(row.get(maintenant, np.nan)), float(row.get(avant_, np.nan))
        except (TypeError, ValueError):
            continue
        if a == a and b == b and b > 0 and a > 0:
            repli.append(a / b - 1.0)
    if repli:
        return float(np.median(repli)), "1y"
    return np.nan, ""


def sector_growth(fundamentals: pd.DataFrame) -> Dict[str, float]:
    """
    Growth per sector, shrunk toward the global median by its own dispersion.

    Per-company trend growth is used where it exists, but the sector figure
    is what the valuation leans on, for the reason the betas and the factor
    premia are also pooled: three or four annual observations on one company
    do not pin a decade of growth. Real Estate read +48.5% on earnings and
    -4.1% on equity over the same year, which is what an unpooled, unshrunk
    estimate looks like.

    Shrinkage is the same variance-weighted rule as the factor premia:
    w = tau^2 / (tau^2 + se^2), with tau^2 the dispersion between sectors and
    se the standard error of the sector's own mean.
    """
    if fundamentals is None or fundamentals.empty:
        return {}
    if "sector" not in fundamentals.columns:
        return {}

    paires = fundamentals.apply(company_growth, axis=1)
    par_titre = pd.Series([p[0] for p in paires], index=fundamentals.index)
    par_titre = par_titre.replace([np.inf, -np.inf], np.nan).dropna()
    if len(par_titre) < 10:
        return {}
    par_titre = par_titre.clip(-0.50, 0.50)
    global_med = float(par_titre.median())

    sect = fundamentals.loc[par_titre.index, "sector"].fillna("Unknown")
    brut, erreurs = {}, {}
    for s, idx in sect.groupby(sect).groups.items():
        v = par_titre.reindex(idx).dropna()
        if len(v) < 3:
            continue
        brut[str(s)] = float(v.median())
        erreurs[str(s)] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.inf

    if not brut:
        return {"__global__": global_med}
    tau2 = float(np.var(list(brut.values()), ddof=1)) if len(brut) > 1 else 0.0
    out = {}
    for s, g in brut.items():
        se2 = erreurs[s] ** 2
        w = tau2 / (tau2 + se2) if np.isfinite(se2) and (tau2 + se2) > 0 else 0.0
        out[s] = float(np.clip(w * g + (1.0 - w) * global_med, 0.0, 0.15))
    out["__global__"] = float(np.clip(global_med, 0.0, 0.15))
    return out



def wacc_from_cost_of_equity(row, cost_of_equity: float, rf: float) -> float:
    """
    WACC from a cost of equity, the company's own debt and its own cost of debt.

    Cost of debt is interest expense over total debt where both are present,
    floored at the risk-free rate — a company does not borrow below the
    sovereign — and capped, because an implied 40% coupon is a broken
    denominator rather than a finding. Weights use market capitalisation,
    not book equity, which is the whole point of a market-based discount rate.
    """
    dette = float(row.get("total_debt", 0.0) or 0.0)
    mc = float(row.get("market_cap", np.nan))
    if not (mc == mc and mc > 0):
        return float(cost_of_equity)
    if dette <= 0:
        return float(cost_of_equity)

    interets = float(row.get("interest_expense", np.nan) or np.nan)
    rd = abs(interets) / dette if (interets == interets and dette > 0) else rf + 0.01
    rd = float(np.clip(rd, rf, rf + 0.10))

    tax = float(row.get("effective_tax_rate", row.get("tax_rate", 0.25)) or 0.25)
    tax = float(np.clip(tax, 0.0, 0.60))
    v = mc + dette
    return float(cost_of_equity * mc / v + rd * (1.0 - tax) * dette / v)


def valuation_screen(
    fundamentals: pd.DataFrame,
    calibration: dict,
    returns: Optional[pd.DataFrame] = None,
    market_returns: Optional[pd.Series] = None,
    factors: Optional[pd.DataFrame] = None,
    cfg: TaurusConfig = DEFAULT_CONFIG,
    erp: float = EQUITY_RISK_PREMIUM,
    region: Optional[str] = None,
) -> pd.DataFrame:
    """
    Intrinsic value, target price and divergence per company.

    region ("US", "Europe", "Japan") switches the discount rate from a flat
    equity risk premium and a single factor to the region's own long-run
    market premium plus its sectors' SMB/HML/RMW/CMA exposures. Left None the
    behaviour is unchanged, so nothing moves until a caller asks for it.

    divergence = (intrinsic equity value - market cap) / market cap, so it is
    signed: positive means the market is below our estimate (a long's target is
    above the price), negative means the opposite (a short's target is below).
    That signedness is the whole point — the retired MM divergence could only
    ever be <= 0.

    A company the model cannot value gets NaN and a stated reason, never a
    filled-in plausible number.
    """
    cols = ["metric", "intrinsic_equity", "divergence_pct", "target_factor",
            "cost_of_capital", "metric_value", "phi", "eligible", "reason",
            # Second, independent valuation. Added ALONGSIDE: no figure above
            # changes, because the residual-income leg is what the selection
            # and the existing sheet were measured on. Where the two disagree
            # sharply the target price is not reliable for that name, and the
            # spread says so rather than one of them being quietly preferred.
            "dcf_equity", "dcf_target_factor", "dcf_divergence_pct",
            "dcf_terminal_share", "dcf_wacc", "dcf_growth", "dcf_growth_src",
            "dcf_reason", "model_spread_pct",
            # The span across the plausible box of the two inputs, and the
            # growth the current price implies. A point estimate invites
            # being read as a measurement; neither of these does.
            "dcf_low_factor", "dcf_high_factor",
            "dcf_implied_growth", "dcf_growth_gap_pts"]
    if fundamentals is None or fundamentals.empty or not calibration:
        return pd.DataFrame(columns=cols)

    rf = _risk_free(factors, cfg)

    # The flat 5% premium is replaced by the region's own, and the four
    # omitted premia are added through the sector's loadings.
    charges_sect: Dict[str, Dict[str, float]] = {}
    primes: Dict[str, float] = {}
    if region:
        tableau = long_run_premia(cfg)
        if not tableau.empty and region in tableau.index:
            if "Mkt-RF" in tableau.columns:
                erp = float(tableau.loc[region, "Mkt-RF"])
            primes = {c: float(tableau.loc[region, c])
                      for c in FF5_PRICED if c in tableau.columns}
            charges_sect = sector_factor_loadings(returns, factors,
                                                  fundamentals, cfg)
            logger.info("Cost of capital: %s long-run market premium %.2f%%, "
                        "FF5 loadings for %d sector(s).",
                        region, erp * 100, len(charges_sect))
        else:
            logger.warning("No long-run premia for region %r — flat premium "
                           "and a single factor stay in use.", region)

    # The DCF runs on the FF5 cost of equity whatever the residual-income
    # leg uses: correcting the discount rate was the point of building it,
    # and here it changes only the new columns. Falling back to the flat
    # premium when the long-run table is unavailable.
    _prem_dcf = long_run_premia(cfg) if region else pd.DataFrame()
    erp_dcf = erp
    if region and not _prem_dcf.empty and region in _prem_dcf.index \
            and "Mkt-RF" in _prem_dcf.columns:
        erp_dcf = float(_prem_dcf.loc[region, "Mkt-RF"])
    croissances = sector_growth(fundamentals)

    def _extra(secteur: str) -> float:
        ch = charges_sect.get(secteur)
        if not ch or not primes:
            return 0.0
        return float(sum(ch.get(c, 0.0) * primes.get(c, 0.0) for c in FF5_PRICED))

    betas = ({} if (returns is None or market_returns is None)
             else sector_asset_betas(returns, market_returns, fundamentals, cfg))
    if betas:
        logger.info("Asset betas by sector (Hamada de-levered): %s",
                    "  ".join(f"{k}={v:.2f}" for k, v in sorted(betas.items())))
    beta_defaut = float(np.median(list(betas.values()))) if betas else 1.0
    secteurs = calibration.get("sectors", {})

    lignes = []
    for t, row in fundamentals.iterrows():
        sect = str(row.get("sector", "Unknown") or "Unknown")
        scfg = secteurs.get(sect, {})
        ba = betas.get(sect, beta_defaut)
        sup = _extra(sect)
        val, raison = intrinsic_equity_value(row, scfg, rf, ba, erp,
                                             extra_premium=sup)
        mc = float(row.get("market_cap", np.nan))
        metric = scfg.get("metric")
        mv = (roic(row) if metric == "roic" else roe(row)) if metric else np.nan
        if metric == "roic":
            r = rf + ba * erp + sup
        elif metric == "roe":
            base = float(row.get("equity_common", row.get("total_equity", np.nan)))
            tax = float(row.get("effective_tax_rate", 0.25) or 0.25)
            de = float(np.clip((row.get("total_debt", 0.0) or 0.0) / base, 0, 10)) \
                if (base == base and base > 0) else 0.0
            r = rf + float(np.clip(ba * (1 + (1 - tax) * de), 0.20, 3.00)) * erp + sup
        else:
            r = np.nan
        if r == r:
            r = float(np.clip(r, 0.03, 0.30))       # same band as the value

        # ── DCF, en parallele ────────────────────────────────────────────
        g_titre, g_src = company_growth(row)
        g_sect = croissances.get(sect, croissances.get("__global__", np.nan))
        # The sector figure leads: three or four annual points on one company
        # do not pin a decade. The company's own is used only to say which
        # side of its sector it sits, bounded to half a turn either way.
        if g_sect == g_sect and g_titre == g_titre:
            g_dcf = float(np.clip(g_titre, g_sect * 0.5, g_sect * 1.5))
        elif g_sect == g_sect:
            g_dcf, g_src = g_sect, (g_src or "sector")
        else:
            g_dcf = np.nan
        ke = rf + float(np.clip(ba, 0.20, 3.00)) * erp_dcf + sup
        # Floored at the risk-free rate plus two points, not at the 3% the
        # residual-income leg tolerates. No equity is less risky than
        # government debt, and a DCF is far more sensitive to the rate than a
        # closed form is: a sector beta clipped to its 0.20 floor produced a
        # 4.4% cost of capital, a target of 2.41x price and a terminal share
        # of 82% — a number about the discount rate, not the company.
        ke = float(np.clip(ke, rf + 0.02, 0.30))
        w_dcf = wacc_from_cost_of_equity(row, ke, rf)
        v_dcf, part_t, raison_dcf = (
            dcf_equity_value(row, w_dcf, g_dcf, rf)
            if g_dcf == g_dcf else (np.nan, np.nan, "no growth estimate"))
        f_dcf = (v_dcf / mc) if (v_dcf == v_dcf and mc == mc and mc > 0) else np.nan
        d_dcf = (f_dcf - 1.0) * 100.0 if f_dcf == f_dcf else np.nan
        ecart = ((v_dcf - val) / abs(val) * 100.0
                 if (v_dcf == v_dcf and val == val and val != 0) else np.nan)
        lo_v, hi_v = ((np.nan, np.nan) if g_dcf != g_dcf
                      else dcf_range(row, w_dcf, g_dcf, rf))
        f_lo = (lo_v / mc) if (lo_v == lo_v and mc == mc and mc > 0) else np.nan
        f_hi = (hi_v / mc) if (hi_v == hi_v and mc == mc and mc > 0) else np.nan
        g_impl = implied_growth(row, w_dcf, rf, mc)
        gap = ((g_impl - g_dcf) * 100.0
               if (g_impl == g_impl and g_dcf == g_dcf) else np.nan)

        bloc_dcf = {"dcf_low_factor": f_lo, "dcf_high_factor": f_hi,
                    "dcf_implied_growth": g_impl, "dcf_growth_gap_pts": gap,
                    "dcf_equity": v_dcf, "dcf_target_factor": f_dcf,
                    "dcf_divergence_pct": d_dcf, "dcf_terminal_share": part_t,
                    "dcf_wacc": w_dcf, "dcf_growth": g_dcf,
                    "dcf_growth_src": g_src, "dcf_reason": raison_dcf,
                    "model_spread_pct": ecart}

        if val == val and mc == mc and mc > 0:
            div = (val - mc) / mc
            lignes.append({**bloc_dcf,
                           "metric": metric, "intrinsic_equity": val,
                           "divergence_pct": div * 100.0,
                           "target_factor": val / mc, "cost_of_capital": r,
                           "metric_value": mv, "phi": scfg.get("phi"),
                           "eligible": True, "reason": ""})
        else:
            if val == val and not (mc == mc and mc > 0):
                raison = raison or "no market cap to compare against"
            lignes.append({**bloc_dcf,
                           "metric": metric, "intrinsic_equity": np.nan,
                           "divergence_pct": np.nan, "target_factor": np.nan,
                           "cost_of_capital": r, "metric_value": mv,
                           "phi": scfg.get("phi"), "eligible": False,
                           "reason": raison or "not valued"})

    out = pd.DataFrame(lignes, index=fundamentals.index)[cols]
    n_dcf = int(out["dcf_target_factor"].notna().sum())
    if n_dcf:
        srcs = out.loc[out["dcf_target_factor"].notna(), "dcf_growth_src"]
        logger.info("DCF: %d/%d companies priced (growth from %s), median "
                    "target %.2fx price, median terminal share %.0f%%.",
                    n_dcf, len(out),
                    ", ".join(f"{k}={v}" for k, v in srcs.value_counts().items()),
                    float(out["dcf_target_factor"].median()),
                    float(out["dcf_terminal_share"].median() * 100))
    else:
        motifs = out["dcf_reason"].value_counts()
        logger.warning("DCF priced nothing. Reasons: %s",
                       "; ".join(f"{k}: {v}" for k, v in motifs.head(4).items()))
    n_ok = int(out["eligible"].sum())
    logger.info("Valuation: %d/%d companies valued (rf %.2f%%, ERP %.1f%%).",
                n_ok, len(out), rf * 100, erp * 100)
    if n_ok < len(out):
        motifs = out.loc[~out["eligible"], "reason"].value_counts()
        for m, n in motifs.head(6).items():
            logger.info("  not valued — %s: %d", m, n)
    return out
