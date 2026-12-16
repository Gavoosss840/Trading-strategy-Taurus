"""
Standalone fair-value estimate for one company, for callers outside Taurus.

Built for the dashboard, which asks a different question from the strategy.
The strategy needs a RANKING and is indifferent to the level; a person
deciding what to buy needs a price, and a price is only honest with the
width of its error attached.

Two modes, and the difference between them is the whole point.

    fair_value("AAPL")                      # mode "estimated"
    fair_value("AAPL", required_return=.09) # mode "required"

ESTIMATED discounts at a cost of equity built from the company's beta and
the region's long-run factor premia. It answers "what is this worth", and
that question has no tight answer: one point of discount rate moves the
value 15-20%, and one point IS the ordinary estimation error — the US
equity risk premium carries a standard error of 1.94 points over 63 years
of data, so no amount of care shrinks it. Expect a band near +-25%.

REQUIRED discounts at a rate the CALLER states. The rate stops being an
estimate and becomes a decision — "I want 9% on this" — so its error
leaves the calculation entirely. What remains is the uncertainty in
growth, measured at about +-6% of value for +-2 points of growth. That is
the mode a discretionary dashboard wants, and it is the only one that gets
near a +-5% band honestly.

Both modes return the band, its width, and the inputs that produced it.
Nothing here returns a bare number.

The valuation itself is taurus.valuation.dcf_equity_value: EBIT to NOPAT,
reinvestment derived from growth through g = ROIC x reinvestment, ten
explicit years fading to perpetual growth capped at the risk-free rate,
Gordon terminal with no excess return surviving, less net debt. Its
limits are documented there and they apply here unchanged — in
particular the terminal value is typically 55-70% of the answer, and the
figure is reported so the reader can see how much of the price is an
assumption about perpetuity.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, TaurusConfig

logger = logging.getLogger(__name__)

__all__ = ["fair_value", "fair_value_batch", "suggested_required_return"]

# Band of input uncertainty explored by default.
#  - growth: +-2 points, roughly the spread between the trend measures of
#    one company (revenue, EBIT and equity rarely agree inside that).
#  - rate: +-1 point, the ordinary estimation error of a cost of equity.
#    Ignored in "required" mode, where the caller has fixed the rate.
DEFAUT_D_GROWTH = 0.02
DEFAUT_D_WACC = 0.01


# Currency, minor units per major, and Fama-French region, by Yahoo suffix.
#
# DELIBERATELY SEPARATE from universe.SUFFIX_MARKET, which also carries the
# IBKR exchange code and drives ORDER ROUTING. Valuation needs none of that,
# and inventing exchange codes I am not certain of would send real orders to
# the wrong venue. This table cannot affect trading.
#
# Minor units matter more than they look: London quotes in pence, Tel Aviv in
# agorot and Johannesburg in cents, so a price of 964.40 is 9.64 pounds. Get
# that wrong and every British valuation is off by a factor of a hundred.
MARCHE_MONDE: Dict[str, tuple] = {
    "":     ("USD",   1.0, "US"),        # United States
    ".TO":  ("CAD",   1.0, "US"),        # Toronto — North America
    ".V":   ("CAD",   1.0, "US"),        # TSX Venture
    ".L":   ("GBP", 100.0, "Europe"),    # London, in pence
    ".PA":  ("EUR",   1.0, "Europe"),
    ".AS":  ("EUR",   1.0, "Europe"),
    ".BR":  ("EUR",   1.0, "Europe"),
    ".LS":  ("EUR",   1.0, "Europe"),
    ".IR":  ("EUR",   1.0, "Europe"),
    ".DE":  ("EUR",   1.0, "Europe"),
    ".F":   ("EUR",   1.0, "Europe"),
    ".MI":  ("EUR",   1.0, "Europe"),
    ".MC":  ("EUR",   1.0, "Europe"),
    ".HE":  ("EUR",   1.0, "Europe"),
    ".VI":  ("EUR",   1.0, "Europe"),
    ".AT":  ("EUR",   1.0, "Europe"),
    ".SW":  ("CHF",   1.0, "Europe"),    # SIX Zurich
    ".ST":  ("SEK",   1.0, "Europe"),    # Stockholm
    ".OL":  ("NOK",   1.0, "Europe"),    # Oslo
    ".CO":  ("DKK",   1.0, "Europe"),    # Copenhagen
    ".TA":  ("ILS", 100.0, "Europe"),    # Tel Aviv, in agorot
    ".T":   ("JPY",   1.0, "Japan"),     # Tokyo
    ".HK":  ("HKD",   1.0, "AsiaPac"),
    ".AX":  ("AUD",   1.0, "AsiaPac"),
    ".NZ":  ("NZD",   1.0, "AsiaPac"),
    ".SI":  ("SGD",   1.0, "AsiaPac"),
    ".KS":  ("KRW",   1.0, "Emerging"),  # Korea
    ".KQ":  ("KRW",   1.0, "Emerging"),
    ".TW":  ("TWD",   1.0, "Emerging"),
    ".TWO": ("TWD",   1.0, "Emerging"),
    ".NS":  ("INR",   1.0, "Emerging"),  # India
    ".BO":  ("INR",   1.0, "Emerging"),
    ".SA":  ("BRL",   1.0, "Emerging"),  # Brazil
    ".MX":  ("MXN",   1.0, "Emerging"),
    ".JO":  ("ZAR", 100.0, "Emerging"),  # Johannesburg, in cents
    ".WA":  ("PLN",   1.0, "Emerging"),
    ".IS":  ("TRY",   1.0, "Emerging"),
    ".SS":  ("CNY",   1.0, "Emerging"),  # Shanghai
    ".SZ":  ("CNY",   1.0, "Emerging"),  # Shenzhen
}


def market_of(ticker: str, universe_cfg=None) -> tuple:
    """(currency, minor units, region) from the ticker's own suffix.

    Independent of any universe: a dashboard asking about 7203.T or
    RELIANCE.NS should not have to name one. Falls back to the universe's
    currency, and to the US region, when the suffix is unknown — and the
    caller is told, because a wrong currency is a wrong price.
    """
    suf = ("." + ticker.partition(".")[2]) if "." in ticker else ""
    spec = MARCHE_MONDE.get(suf)
    if spec is not None:
        return spec
    ccy = getattr(universe_cfg, "currency", "USD") if universe_cfg else "USD"
    minor = float(getattr(universe_cfg, "nav_scale", 1.0) or 1.0) \
        if universe_cfg else 1.0
    return (ccy, minor, None)


_PRIME_IMPLICITE: Dict[str, float] = {}


def implied_equity_premium(universe: str = "sp500",
                           cfg: TaurusConfig = DEFAULT_CONFIG,
                           risk_free: Optional[float] = None) -> Optional[float]:
    """
    The equity premium the market is actually applying, solved not measured.

    Bisection on the premium that makes this model's aggregate value equal
    the universe's aggregate market capitalisation. Damodaran publishes the
    same object monthly for the S&P 500.

    This is the answer to the level problem, and it turned out to be the
    whole of it. Measured on the S&P 500: at the historical shrunk premium
    of 6.77% the model prices the index at 0.64 times its market value, at
    5% 0.80, at 4% 0.92, and the solution is 3.42%. Not intangibles, not
    the terminal value, not the model's structure — the discount rate. A
    premium averaged over 63 years of realised returns is roughly twice
    what the market is pricing with today.

    What it costs, and the dashboard must say so: calibrating this way
    REMOVES the model's ability to call the whole market expensive, by
    construction. The median lands at 1.0x because it was made to. What
    survives is the cross-section — which companies are cheap or dear
    against the market's own pricing — and that is what a stock picker
    needs. A view on the index level is a different question, and this
    number no longer answers it.

    Returns None when it cannot be solved, rather than a default.
    """
    cle = f"{universe}:{risk_free}"
    if cle in _PRIME_IMPLICITE:
        return _PRIME_IMPLICITE[cle]

    import numpy as _np
    from .universe import REGISTRY
    from .valuation import (company_growth, dcf_equity_value,
                            wacc_from_cost_of_equity)

    try:
        udef = REGISTRY.get(universe)
        fund = udef.get_fundamentals(udef.get_tickers(cfg), cfg)
    except Exception as e:
        logger.warning("Implied premium: panel unavailable (%s).", e)
        return None

    rf = risk_free
    if rf is None:
        try:
            from .universe import _download_ff5_region
            from .valuation import FF5_DATASETS
            region = getattr(udef.config, "region", "US")
            fac = _download_ff5_region(
                FF5_DATASETS.get(region, FF5_DATASETS["US"]),
                (pd.Timestamp.today() - pd.DateOffset(months=24)).strftime("%Y-%m-%d"),
                pd.Timestamp.today().strftime("%Y-%m-%d"))
            rf = float(fac["RF"].dropna().iloc[-1]) * 12.0
        except Exception:
            rf = float(getattr(cfg, "risk_free_rate", 0.045))

    pool = _pool_sectoriel(universe, cfg)
    betas, b_def = pool.get("betas", {}), (pool.get("defaut") or 1.0)

    lignes = []
    for t, r in fund.iterrows():
        mc = float(r.get("market_cap", np.nan) or np.nan)
        eb = float(r.get("ebit", np.nan) or np.nan)
        if not (mc == mc and mc > 0 and eb == eb and eb > 0):
            continue
        g, _src = company_growth(r)
        if g != g:
            continue
        ba = betas.get(str(r.get("sector", "") or ""), b_def)
        eq = float(r.get("equity_common", r.get("total_equity", np.nan)) or np.nan)
        de = (float(np.clip(float(r.get("total_debt", 0) or 0) / eq, 0, 10))
              if (eq == eq and eq > 0) else 0.0)
        tax = float(np.clip(float(r.get("effective_tax_rate", 0.25) or 0.25), 0, .6))
        beta = float(np.clip(0.67 * (ba * (1 + (1 - tax) * de)) + 0.33, 0.2, 3.0))
        lignes.append((r, mc, beta, g))
    if len(lignes) < 50:
        logger.warning("Implied premium: only %d usable names.", len(lignes))
        return None

    cible = sum(l[1] for l in lignes)

    def _total(erp: float) -> float:
        tot = 0.0
        for r, _mc, beta, g in lignes:
            ke = float(np.clip(rf + beta * erp, rf + 0.02, 0.30))
            v, _p, _x = dcf_equity_value(
                r, wacc_from_cost_of_equity(r, ke, rf), g, rf)
            if v == v:
                tot += v
        return tot

    lo, hi = 0.001, 0.20
    if _total(hi) > cible or _total(lo) < cible:
        logger.warning("Implied premium: no solution in [0.1%%, 20%%] — the "
                       "level gap is not the discount rate.")
        return None
    for _ in range(30):
        mid = (lo + hi) / 2.0
        if _total(mid) > cible:
            lo = mid
        else:
            hi = mid
    erp = (lo + hi) / 2.0
    _PRIME_IMPLICITE[cle] = erp
    logger.info("Implied equity premium for %s: %.2f%% on %d names.",
                universe, erp * 100, len(lignes))
    return float(erp)


def suggested_required_return(universe: str = "sp500",
                              cfg: TaurusConfig = DEFAULT_CONFIG,
                              premium: str = "implied") -> Dict:
    """
    A defensible rate to demand, for a dashboard that has to pick one.

    risk-free + the region's long-run market premium: what an investor has
    historically been paid for carrying average equity risk. For the US as
    measured here, 4.32% + 6.47% = 10.79%.

    It is NOT the same object as the per-stock WACC. That one is estimated
    and carries its own error, which is why its band runs 15-30%. This one
    is a CHOICE — the same for every company — so its error leaves the
    calculation and the band narrows to about 7%. The price of that is
    that it ignores how risky the particular company is: a utility and a
    semiconductor get the same hurdle. For comparing names that is a
    feature, since the shared assumption cancels; for an absolute verdict
    on one name it is a simplification worth knowing about.

    Returns {"required_return", "risk_free", "premium", "region", "note"}.
    """
    from .universe import REGISTRY
    from .valuation import long_run_premia

    out = {"region": None, "risk_free": None, "premium": None,
           "required_return": None, "note": ""}
    try:
        ucfg = REGISTRY.get(universe).config
        region = getattr(ucfg, "region", None)
        out["region"] = region
        fin = pd.Timestamp.today().normalize()
        deb = fin - pd.DateOffset(months=24)
        fac = REGISTRY.get(universe).get_ff5_factors(
            deb.strftime("%Y-%m-%d"), fin.strftime("%Y-%m-%d"), cfg=cfg)
        rf = float(fac["RF"].dropna().iloc[-1]) * 12.0
        tbl = long_run_premia(cfg)
        erp = (float(tbl.loc[region, "Mkt-RF"])
               if (not tbl.empty and region in tbl.index) else 0.05)
        out["premium_source"] = "historical"
        if premium == "implied":
            impl = implied_equity_premium(universe, cfg, risk_free=rf)
            if impl is not None:
                erp = impl
                out["premium_source"] = "implied"
            else:
                out["note"] = ("implied premium unsolvable; the historical "
                               "one is used and will understate every value")
        out["risk_free"], out["premium"] = rf, erp
        out["required_return"] = rf + erp
        if region == "Japan":
            out["note"] = ("Japan's own market premium is +2.25% with a "
                           "standard error of 3.13% over 36 years, t = 0.72 — "
                           "indistinguishable from zero. The figure here is "
                           "shrunk toward the pooled mean; treat it as a "
                           "convention, not a measurement.")
    except Exception as e:
        out["note"] = f"could not be computed ({type(e).__name__}); pick one"
    return out


def _fx(de: str, vers: str) -> float:
    if not de or not vers or de == vers:
        return 1.0
    try:
        from .order_sheet import _fx as _fx_sheet
        r = _fx_sheet(de, vers)
        return float(r) if r else 1.0
    except Exception:
        return 1.0


_POOL: Dict[str, Dict] = {}


def _pool_sectoriel(universe: str, cfg: TaurusConfig) -> Dict:
    """Sector asset betas for a universe, built once and kept.

    A single stock's beta over 40 months is mostly noise. Measured on the
    S&P 500: KO 0.12 with a t of 0.60 and an R-squared of 0.01, JNJ the
    same, XOM NEGATIVE at -0.48 — four of eight names with no statistical
    beta at all, and three of them hitting the clip. A cost of capital
    built on that is wrong exactly on the defensive names a dashboard is
    most often asked about.

    So the strategy's own method is used instead: pool the betas over a
    sector, de-lever with the sector's median debt-to-equity, and re-lever
    on the COMPANY's own debt. Each company still gets its own beta — it
    comes from its own balance sheet rather than from a noisy regression.

    Costly the first time (the universe's prices and fundamentals), free
    afterwards, which is what a dashboard calling many tickers wants.
    """
    if universe in _POOL:
        return _POOL[universe]
    out: Dict = {"betas": {}, "defaut": None, "tax": 0.25}
    try:
        from .universe import REGISTRY
        from .valuation import sector_asset_betas
        udef = REGISTRY.get(universe)
        fin = pd.Timestamp.today().normalize()
        deb = fin - pd.DateOffset(months=cfg.lookback_months + 8)
        tk = udef.get_tickers(cfg)
        fund = udef.get_fundamentals(tk, cfg)
        px = udef.get_prices(deb.strftime("%Y-%m-%d"), fin.strftime("%Y-%m-%d"),
                             cfg=cfg)
        fac = udef.get_ff5_factors(deb.strftime("%Y-%m-%d"),
                                   fin.strftime("%Y-%m-%d"), cfg=cfg)
        comm = px.columns.intersection(fund.index)
        r = px[comm].pct_change().dropna(how="all").tail(cfg.lookback_months)
        mkt = (fac["Mkt-RF"] + fac["RF"]).dropna()
        b = sector_asset_betas(r, mkt, fund.loc[comm], cfg)
        if b:
            out["betas"] = b
            out["defaut"] = float(np.median(list(b.values())))
        out["fundamentals"] = fund
    except Exception as e:
        logger.debug("sector pool failed for %s: %s", universe, e)
    _POOL[universe] = out
    return out


def _beta_du_titre(ticker: str, universe: str, cfg: TaurusConfig) -> Optional[float]:
    """Own beta over the regression window, against the universe's market."""
    try:
        from .universe import REGISTRY
        udef = REGISTRY.get(universe)
        fin = pd.Timestamp.today().normalize()
        deb = fin - pd.DateOffset(months=cfg.lookback_months + 8)
        px = udef.get_prices(deb.strftime("%Y-%m-%d"), fin.strftime("%Y-%m-%d"),
                             tickers=[ticker], cfg=cfg)
        fac = udef.get_ff5_factors(deb.strftime("%Y-%m-%d"),
                                   fin.strftime("%Y-%m-%d"), cfg=cfg)
        if px is None or px.empty or ticker not in px.columns:
            return None
        r = px[ticker].pct_change().dropna().tail(cfg.lookback_months)
        m = (fac["Mkt-RF"] + fac["RF"]).dropna()
        c = r.index.intersection(m.index)
        if len(c) < 24:
            return None
        y, x = r.loc[c].values, m.loc[c].values
        X = np.column_stack([np.ones(len(x)), x])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.clip(b[1], 0.20, 3.00))
    except Exception as e:
        logger.debug("own beta failed for %s: %s", ticker, e)
        return None


def fair_value(
    ticker: str,
    *,
    universe: Optional[str] = None,
    required_return: Optional[float] = None,
    growth: Optional[float] = None,
    beta: Optional[float] = None,
    use_sector_beta: bool = True,
    multiple_fallback: bool = False,
    blume: bool = True,
    risk_free: Optional[float] = None,
    price: Optional[float] = None,
    market_cap: Optional[float] = None,
    horizon: int = 10,
    d_growth: float = DEFAUT_D_GROWTH,
    d_wacc: float = DEFAUT_D_WACC,
    row: Optional[pd.Series] = None,
    cfg: TaurusConfig = DEFAULT_CONFIG,
) -> Dict:
    """
    Fair value per share for one company, with the band around it.

    required_return
        None  -> the rate is ESTIMATED from beta and the region's long-run
                 factor premia. The band then includes the rate's own error
                 and runs near +-25%. Use it to see what the market's own
                 assumptions have to be.
        0.09  -> the rate is GIVEN. Its error leaves the calculation, the
                 band comes from growth alone and runs near +-6%. Use it to
                 answer "what is this worth to me at 9%".

    price, market_cap
        Supply them rather than have them fetched. The provider's `info`
        endpoint is throttled long before its statements are, and when it
        fails the market cap comes back empty — which silently costs the
        current price, the upside and the implied growth. A dashboard
        already holds prices; passing one makes the answer complete and
        independent of that quota.

    growth, beta, risk_free
        Override what would otherwise be measured. growth is the annual
        rate of the explicit phase; passing it makes the result fully
        reproducible, which a dashboard may prefer to a figure that moves
        when the data provider updates.

    Returns a dict. Always present: ticker, ok, reason. When ok:
    fair_value, low, high, band_pct, currency, price, upside_pct,
    mode, wacc, cost_of_equity, growth, growth_source, terminal_share,
    implied_growth, growth_gap_pts, equity_value, market_cap.

    band_pct is the half-width as a percentage of the central value, so
    "fair value 142, band_pct 24" reads as 142 give or take 24%.
    """
    from .data import _fetch_single_fundamental
    from .universe import REGISTRY
    from .valuation import (FF5_PRICED, company_growth, dcf_equity_value,
                            implied_growth, long_run_premia,
                            wacc_from_cost_of_equity)

    out: Dict = {"ticker": ticker, "ok": False, "reason": "",
                 "mode": "required" if required_return is not None else "estimated",
                 "band_note": ""}

    # The universe is now a HINT, not a requirement. A dashboard asking
    # about 7203.T or RELIANCE.NS should not have to name one, and naming
    # the wrong one used to decide the currency — which decides the price.
    ucfg = None
    if universe:
        try:
            ucfg = REGISTRY.get(universe).config
        except Exception as e:
            out.setdefault("notes", []).append(
                f"unknown universe {universe!r} ({e}); resolved from the "
                f"ticker instead")
    ccy, minor, region = market_of(ticker, ucfg)
    out["currency"], out["region"] = ccy, region
    if region is None:
        region = "US"
        out["region"] = region
        out.setdefault("notes", []).append(
            f"unrecognised suffix in {ticker!r}: {ccy} and the US region "
            f"assumed. A wrong currency is a wrong price — pass a ticker "
            f"with a known suffix, or check MARCHE_MONDE.")

    if row is None:
        try:
            rec = _fetch_single_fundamental(ticker)
        except Exception as e:
            out["reason"] = f"fundamentals unavailable ({type(e).__name__})"
            return out
        if not rec:
            out["reason"] = "fundamentals unavailable"
            return out
        row = pd.Series(rec)

    # A dashboard already has prices, and the provider's `info` endpoint is
    # the first thing to be throttled — market cap comes back null exactly
    # when the quota is spent, which takes the current price, the upside and
    # the implied growth with it. So the caller can supply either.
    shares = float(row.get("shares_outstanding", np.nan) or np.nan)
    mc = float(market_cap) if market_cap else float(
        row.get("market_cap", np.nan) or np.nan)
    if not (mc == mc) and price and shares == shares and shares > 0:
        # price is in the quote unit; market cap must be in the major one,
        # the unit the discounted equity value is expressed in.
        mc = float(price) / max(minor, 1.0) * shares

    # ── Risk-free ────────────────────────────────────────────────────────
    rf = risk_free
    if rf is None:
        try:
            fin = pd.Timestamp.today().normalize()
            deb = fin - pd.DateOffset(months=24)
            from .universe import _download_ff5_region
            from .valuation import FF5_DATASETS
            f = _download_ff5_region(
                FF5_DATASETS.get(region, FF5_DATASETS["US"]),
                (pd.Timestamp.today() - pd.DateOffset(months=24)
                 ).strftime("%Y-%m-%d"),
                pd.Timestamp.today().strftime("%Y-%m-%d"))
            rf = float(f["RF"].dropna().iloc[-1]) * 12.0
        except Exception:
            rf = float(getattr(cfg, "risk_free_rate", 0.045))
        # Kenneth French's international files all carry the US one-month
        # Treasury bill as their risk-free rate, so this is the US rate
        # whatever the region. It caps perpetual growth and floors the cost
        # of debt, and for a Japanese or Swiss company both should really
        # use the local rate. Pass risk_free= to correct it.
        if region not in (None, "US"):
            out.setdefault("notes", []).append(
                f"risk-free is the US T-bill ({rf:.2%}): the Fama-French "
                f"{region} file carries no local rate. Pass risk_free= for "
                f"a local one.")
    out["risk_free"] = float(rf)

    # ── Cost of equity ───────────────────────────────────────────────────
    if required_return is not None:
        ke = float(required_return)
        if ke <= rf:
            out["reason"] = (f"required_return {ke:.2%} is at or below the "
                             f"risk-free rate {rf:.2%}")
            return out
        # No beta is estimated in this mode; say so rather than leave the
        # field absent, which read as a missing value.
        out["beta"] = None
        out["beta_source"] = "not used: the rate was given"
    else:
        b, src_b = beta, "given"
        if b is None:
            # Sector pool first: de-levered to business risk, re-levered on
            # this company's own debt. It is the company's beta, from its
            # balance sheet rather than from 40 noisy monthly observations.
            pool = (_pool_sectoriel(universe, cfg)
                    if (use_sector_beta and universe) else {})
            # The sector comes from the POOL, not from the freshly fetched
            # row. A single-ticker fetch reads it from the provider's quote
            # endpoint, which is the first thing throttled — AAPL came back
            # with no sector and silently fell through to the global median.
            # The pool already holds a sector for every name.
            sect = str(row.get("sector", "") or "")
            fp = pool.get("fundamentals")
            if (not sect) and fp is not None and ticker in getattr(fp, "index", []):
                sect = str(fp.loc[ticker].get("sector", "") or "")
            ba = pool.get("betas", {}).get(sect, pool.get("defaut"))
            if ba is not None:
                eq = float(row.get("equity_common",
                                   row.get("total_equity", np.nan)) or np.nan)
                dette = float(row.get("total_debt", 0.0) or 0.0)
                tax = float(row.get("effective_tax_rate",
                                    row.get("tax_rate", 0.25)) or 0.25)
                de = float(np.clip(dette / eq, 0.0, 10.0)) \
                    if (eq == eq and eq > 0) else 0.0
                b = float(ba) * (1.0 + (1.0 - float(np.clip(tax, 0, .6))) * de)
                src_b = f"sector {sect or 'global median'} re-levered on D/E {de:.2f}"
        if b is None:
            b = _beta_du_titre(ticker, universe, cfg) if universe else None
            src_b = "own 40-month regression"
            if b is not None:
                out.setdefault("notes", []).append(
                    "own-stock beta: noisy, and meaningless on defensives "
                    "(KO and JNJ measure 0.12 with t below 1)")
        if b is None:
            b = 1.0
            src_b = "assumed"
            out.setdefault("notes", []).append("beta not measurable; 1.0 assumed")
        # Blume shrinkage, as used elsewhere in this project and for the
        # same reason: a measured beta is noisy and reverts toward one.
        # Pooling by sector removed the noise but not the window — over
        # 2023-2026 the market factor explains little even at sector level,
        # leaving XOM at 0.22 and PG at 0.31, neither credible for an oil
        # major or a consumer giant. Shrinking lifts them to 0.48 and 0.54.
        # Skipped when the caller supplied the beta: that is their number.
        if blume and src_b != "given":
            brut = float(b)
            b = 0.67 * brut + 0.33
            src_b = f"{src_b}, Blume {brut:.2f}->{b:.2f}"
        out["beta_source"] = src_b
        # The wide band is the price of estimating the rate, and a caller
        # who wanted the narrow one will otherwise just see a number that
        # looks wrong. Say which mode produced it and how to change it.
        out["band_note"] = (
            "estimated-rate mode: the band is wide BY CONSTRUCTION, 15-30%, "
            "because the discount rate is estimated and carries its own "
            "error. Pass required_return=... (see suggested_required_return) "
            "to make the rate your decision instead; the band then falls to "
            "about 5%.")
        logger.info(
            "%s: estimated-rate mode — band will be 15-30%%. Pass "
            "required_return= for ~5%%.", ticker)
        prem = {}
        try:
            tbl = long_run_premia(cfg)
            if not tbl.empty and region in tbl.index:
                erp = float(tbl.loc[region, "Mkt-RF"])
                prem = {c: float(tbl.loc[region, c]) for c in FF5_PRICED
                        if c in tbl.columns}
            else:
                erp = 0.05
        except Exception:
            erp = 0.05
        # Only the market term is company-specific here: the four other
        # loadings would each need their own regression on one stock, and a
        # 42-month estimate of four betas is noise. The sector pooling that
        # the strategy uses is not available for a lone ticker, so they are
        # left out rather than guessed, and the omission is reported.
        ke = rf + float(np.clip(b, 0.20, 3.00)) * erp
        out["beta"] = float(b)
        out["equity_risk_premium"] = float(erp)
        if prem:
            out.setdefault("notes", []).append(
                "SMB/HML/RMW/CMA omitted: no sector pool for a single ticker")
    ke = float(np.clip(ke, rf + 0.02, 0.30))
    out["cost_of_equity"] = ke

    wacc = wacc_from_cost_of_equity(row, ke, rf)
    out["wacc"] = float(wacc)

    # ── Growth ───────────────────────────────────────────────────────────
    # EBIT first: without it nothing can be valued, and reporting "no
    # growth estimate" for a bank hides the real reason. dcf_equity_value
    # checks it too, but only after this function has already returned.
    _ebit = row.get("ebit", np.nan)
    try:
        _ebit = float(_ebit)
    except (TypeError, ValueError):
        _ebit = float("nan")
    if _ebit != _ebit:
        out["reason"] = "no EBIT"
        return out
    if _ebit <= 0:
        out["reason"] = "EBIT not positive"
        return out

    if growth is None:
        g, src = company_growth(row)
        if g != g:
            out["reason"] = ("no growth estimate: the panel carries neither a "
                             "multi-year trend nor a usable year-on-year change")
            return out
    else:
        g, src = float(growth), "given"
    out["growth"] = float(g)
    out["growth_source"] = src

    # ── Central value and band ───────────────────────────────────────────
    v, part, raison = dcf_equity_value(row, wacc, g, rf, horizon=horizon)
    dcf_ko = (v != v)
    if dcf_ko:
        # Not a return: the sector multiple is the fallback for exactly
        # this case, and returning here meant it never ran on the names it
        # exists for. BXP and NEE, both refused by the DCF, came back with
        # nothing at all.
        out["reason"] = raison or "not valued"
        v = lo = hi = part = float("nan")

    # The band is built around the EFFECTIVE growth, after the model's own
    # caps. dcf_equity_value holds growth at min(15%, ROIC) because growth
    # beyond the return on capital cannot be funded — so perturbing a 21.9%
    # trend by +-2 points leaves all three inputs clipped to the same value
    # and the band collapses to zero. Microsoft reported +-0.0% that way,
    # which is false precision of exactly the kind this module exists to
    # avoid. The cap is applied here first, then perturbed.
    from .valuation import roic as _roic
    r0 = _roic(row)
    if not (r0 == r0) or r0 <= 0:
        r0 = wacc
    r0 = float(np.clip(r0, 0.02, 0.60))
    g_eff = float(np.clip(g, 0.0, min(0.15, r0)))
    out["growth_effective"] = g_eff
    if abs(g_eff - g) > 1e-9:
        out.setdefault("notes", []).append(
            f"growth capped from {g:.1%} to {g_eff:.1%} "
            f"(cannot exceed ROIC {r0:.1%}, nor 15%)")

    dw = 0.0 if (required_return is not None or dcf_ko) else float(d_wacc)
    vals = []
    for ddw in (() if dcf_ko else ({0.0} if dw == 0 else {-dw, 0.0, dw})):
        for ddg in (-float(d_growth), 0.0, float(d_growth)):
            w2 = wacc + ddw
            if w2 <= 0:
                continue
            g2 = float(np.clip(g_eff + ddg, 0.0, min(0.15, r0)))
            vv, _p, _r = dcf_equity_value(row, w2, g2, rf, horizon=horizon)
            if vv == vv:
                vals.append(vv)
    lo, hi = (min(vals), max(vals)) if vals else (np.nan, np.nan)
    if vals and abs(hi - lo) < 1e-9 and len(vals) > 1:
        out.setdefault("notes", []).append(
            "band is degenerate: every perturbation hit the same cap")

    # ── Per share, in the QUOTE unit ─────────────────────────────────────
    # Everything above works in the MAJOR unit: the provider reports
    # financials in pounds, and v / shares is therefore a price in pounds.
    # London quotes in pence. Returning the major unit while the doc told
    # callers to pass the quote unit made every British, Israeli and South
    # African answer wrong by a factor of 100 — measured on SHEL.L as an
    # upside of -98.4% where the right answer is +60.9%. `minor` was
    # unpacked and never used, which was the whole bug.
    #
    # The contract is the QUOTE unit, the one the caller sees on screen, so
    # the conversion happens here and `price=` needs no adjustment.
    px = float(price) if price else float(row.get("price", np.nan) or np.nan)
    if not (px == px) and mc == mc and shares == shares and shares > 0:
        px = mc / shares * minor
    par_action = None
    if shares == shares and shares > 0:
        par_action = (v / shares * minor, lo / shares * minor,
                      hi / shares * minor)
    elif mc == mc and mc > 0 and px == px:
        # Dimensionless ratio: already in the quote unit, as px is.
        par_action = (px * v / mc, px * lo / mc, px * hi / mc)

    # Above three quarters, the price is an assumption about perpetuity
    # with some arithmetic attached. Toyota priced at 87% terminal, which a
    # dashboard would otherwise show as a +40% opportunity with a 1.9% band.
    if part == part and part > 0.75:
        out.setdefault("notes", []).append(
            f"terminal value is {part:.0%} of the answer: this price is "
            f"mostly an assumption about perpetual growth, not about the "
            f"company's next ten years")

    out["equity_value"] = float(v)
    out["market_cap"] = float(mc) if mc == mc else None
    out["terminal_share"] = float(part)
    if par_action:
        out["fair_value"], out["low"], out["high"] = [float(x) for x in par_action]
        if out["fair_value"] > 0:
            out["band_pct"] = float(
                (out["high"] - out["low"]) / 2.0 / out["fair_value"] * 100.0)
    if px == px:
        out["price"] = float(px)
        if out.get("fair_value"):
            out["upside_pct"] = float((out["fair_value"] / px - 1.0) * 100.0)

    # ── What the current price is paying for ─────────────────────────────
    gi = implied_growth(row, wacc, rf, mc) if (mc == mc and mc > 0) else np.nan
    out["implied_growth"] = float(gi) if gi == gi else None
    out["growth_gap_pts"] = float((gi - g) * 100.0) if gi == gi else None

    # ── Second opinion: the sector multiple ──────────────────────────────
    # Not a blend. Goldman weights a multiple and a DCF equally on internet
    # names and the dashboard session proposed the same, but measured
    # across the S&P 500 the characteristics explain almost nothing —
    # R-squared 0.04, a band of plus or minus 66%. Within a sector it
    # depends on the sector, and taurus.multiples cross-validates itself,
    # declining where it cannot beat the sector's median by a tenth.
    #
    # Four sectors pass: Utilities at 12%, Real Estate at 34%, Technology
    # at 66%, Healthcare at 52%. Real Estate is the one that matters, being
    # exactly where the DCF fails — and where it is worst when it does
    # answer: American Tower prices at 10.4bn against an 89bn market cap.
    #
    # Off by default: it needs the peer panel, which the required-rate mode
    # otherwise never downloads.
    if multiple_fallback and universe:
        try:
            from .multiples import multiple_value
            pool = _pool_sectoriel(universe, cfg)
            fp = pool.get("fundamentals")
            if fp is not None and len(fp):
                gs = {t: company_growth(r)[0] for t, r in fp.iterrows()}
                srow = row
                if (not str(row.get("sector", "") or "")) and ticker in fp.index:
                    srow = row.copy()
                    srow["sector"] = fp.loc[ticker].get("sector", "")
                m = multiple_value(srow, fp, gs, g, market_cap=mc)
                out["multiple_ok"] = bool(m.get("ok"))
                out["multiple_reason"] = m.get("reason", "")
                if m.get("ok"):
                    conv = ((minor / shares) if (shares == shares and shares > 0)
                            else ((px / mc) if (mc == mc and mc > 0
                                                and px == px) else None))
                    if conv:
                        out["multiple_fair_value"] = m["equity_value"] * conv
                        out["multiple_low"] = m["low"] * conv
                        out["multiple_high"] = m["high"] * conv
                    out["multiple_band_pct"] = m["band_pct"]
                    out["multiple_adj_r2"] = m["adj_r2"]
                    out["multiple_n_peers"] = m["n_peers"]
                    out["multiple_implied_mult"] = m["implied_multiple"]
            else:
                out["multiple_reason"] = "peer panel unavailable"
        except Exception as e:
            out["multiple_reason"] = f"{type(e).__name__}: {e}"

    out["ok"] = not dcf_ko
    return out


def fair_value_batch(tickers: List[str], **kw) -> pd.DataFrame:
    """fair_value over several tickers, as a frame. Failures keep their row."""
    lignes = [fair_value(t, **kw) for t in tickers]
    df = pd.DataFrame(lignes).set_index("ticker")
    cols = [c for c in ("ok", "fair_value", "low", "high", "band_pct", "price",
                        "upside_pct", "currency", "mode", "wacc", "growth",
                        "growth_source", "terminal_share", "implied_growth",
                        "growth_gap_pts", "reason") if c in df.columns]
    return df[cols + [c for c in df.columns if c not in cols]]
