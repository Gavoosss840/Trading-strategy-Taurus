"""
Taurus Strategy – Central configuration.

All tuneable hyper-parameters live here so that every module imports from
a single source of truth rather than scattering magic numbers.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class UniverseConfig:
    """Per-universe metadata for data sourcing and IBKR execution."""
    name:                 str              # "sp500" | "nasdaq100" | "cac40" | ...
    display_name:         str              # "S&P 500"
    region:               str              # "US" | "Europe" | "Japan" | "Asia" | "MiddleEast"
    currency:             str              # "USD" | "EUR" | "GBP" | "JPY" | "HKD" | "SAR"
    ff5_dataset:          str              # Ken French dataset name
    futures_symbol:       str              # "ES" | "NQ" | "CAC" | "Z" | "NK225" | ...
    futures_exchange:     str              # "CME" | "EUREX" | "MONEP" | "LIFFE" | "OSE" | "HKEX"
    futures_currency:     str             # "USD" | "EUR" | "GBP" | "JPY" | "HKD"
    futures_multiplier:   float            # contract multiplier
    ibkr_exchange:        str              # "SMART" | "SBF" | "IBIS" | "LSE" | "TSEJ" | "SEHK"
    wikipedia_url:        str              # URL for constituent scraping
    wikipedia_table_id:   str              # HTML table id on Wikipedia page
    ticker_suffix:        str   = ""       # appended after scrape: ".T" Japan, ".HK" HK, ".SR" Saudi
    ticker_col_index:     int   = 0        # column index of ticker in Wikipedia table
    min_market_cap_usd:   float = 2e9
    min_lot_size:         int   = 1        # minimum order size (TSE=100, most others=1)
    # IBKR minimum commission per order, in the venue's currency, under the
    # TIERED plan — the cheaper of the two and open to every account. Taken
    # from IBKR's own schedule: 0.35 USD for US stocks (capped at 1% of the
    # trade), 1.25 EUR across the euro zone, 1.00 GBP on the LSE, 80 JPY on
    # the TSE. Under the FIXED plan these become 1.00 / 3.00 / 3.00 / 80,
    # which roughly triples the capital a European line needs.
    #
    # This is what decides the smallest line a venue can carry: below
    # min_commission / target_bps the commission alone exceeds the frictions
    # the backtest assumes, so the measured performance no longer applies.
    ibkr_min_commission:  float = 0.35     # in `currency`, tiered plan
    nav_scale:            float = 1.0     # multiply NAV to match price units (LSE=100: GBP→GBp pence)
    multi_currency:       bool  = False   # True: lines quote in several currencies, so `currency` is
                                          # the BASE currency for the NAV and each price is converted
                                          # per line instead (nav_scale must stay 1.0)
    fractional_shares:    bool  = False   # True for US markets (IBKR supports MKT fractions)
    supports_trail_stop:  bool  = True     # False for Euronext/LSE: MKT transmits alone, STP sent separately
    use_wikipedia_scrape: bool  = False   # True for non-US universes whose Wikipedia tables have numeric codes
    n_longs:              int   = 25
    n_shorts:             int   = 25


@dataclass
class TaurusConfig:
    # ------------------------------------------------------------------ #
    #  Universe                                                            #
    # ------------------------------------------------------------------ #
    index: str = "sp500"                 # "sp500" | "nasdaq100"
    min_market_cap_usd: float = 2e9      # Drop micro-caps (<$2 B)

    # ------------------------------------------------------------------ #
    #  Factor model  (FF5/FF6 + SML alpha)                                #
    # ------------------------------------------------------------------ #
    # Rolling OLS window.  48 → 42 months, measured, not guessed.
    #
    # The ±20% sweep found this to be the one parameter that genuinely moves
    # the result: of seven displaced in both directions, five shifted the
    # combined Sharpe by 0.01 to 0.12 while this one moved it by 0.68.
    #
    # 42 was REFUSED at the 48-month step, on the grounds that it sat six
    # months from a point losing 0.91 of Sharpe. That objection has since been
    # retired, because the cliff was an artefact of the measurement: min_obs
    # was pinned at 36, so a 36-month window demanded a complete history and
    # discarded much of the universe. Re-measured with min_obs at 75% of the
    # window, so every length faces the same RELATIVE history requirement:
    #
    #     30 months  Sharpe 0.69      48 months  Sharpe 2.34  (previous)
    #     36 months  Sharpe 1.89      54 months  Sharpe 2.08
    #     42 months  Sharpe 2.59      60 months  Sharpe 1.90
    #
    # 36 rises from 1.77 to 1.89 once the filter is fair, so part of the cliff
    # was indeed artificial — but 30 collapses to 0.69, and THAT is a real
    # statistical limit: six regressors on thirty observations is noise. The
    # maximum is interior and genuine, and 42 stands twelve months clear of
    # the collapse rather than six.
    #
    # 42 beats or matches 48 in all four sub-periods (3.35/2.21, 3.74/3.43,
    # 2.45/2.46, 1.82/1.79) and never loses one. The edge is still
    # concentrated in 2016-2018 (+1.14 of the Sharpe gap) with the three later
    # periods flat inside the 0.06 of measurement noise this project exhibits
    # between data refreshes, so the expected gain is smaller than the +0.25
    # the full sample shows.
    #
    # Checked against the stated objective rather than the Sharpe alone: the
    # shorter window does NOT cost beta neutrality. Realised beta of the
    # combined book improves (+0.0273 → +0.0204 against the US market, t 0.83
    # → 0.64), and against all three regional markets the worst t-statistic
    # moves only from 1.57 to 1.65 — both far from significance. The ex-ante
    # dispersion of the net beta is marginally higher (0.0324 → 0.0355), which
    # is the one count on which 48 is better.
    #
    # Cost: the maximum drawdown deepens from -5.93% to -6.16%.
    lookback_months: int = 42            # Rolling OLS window
    # Three quarters of the window, not a fixed 36.  Pinned at 36 it made the
    # filter's severity depend on the window length, which is what produced a
    # phantom cliff and nearly cost this measurement.
    min_obs: int = 31                    # Minimum observations for fit
    alpha_tstat_threshold: float = 2.0   # |t| > threshold (Student-t when return_df set)
    use_umd_factor: bool = False         # FF6: include UMD momentum factor in regression
                                         # When True, removes momentum from alpha (weaker signal)

    # ------------------------------------------------------------------ #
    #  Return distribution  (Student-t fat tails)                         #
    # ------------------------------------------------------------------ #
    # ν = 5: common conservative choice for monthly equity returns.
    # Effects:
    #   • factors.py          — t_crit = t.ppf(0.975, ν) instead of 1.96
    #   • capital_structure   — Merton P(default) uses t.cdf(-d2, ν)
    #   • portfolio.py        — covariance inflated by ν/(ν-2)
    return_df: float = 5.0              # Student-t degrees of freedom (None → Normal)

    # ------------------------------------------------------------------ #
    #  Capital structure  (MM screen)                                     #
    # ------------------------------------------------------------------ #
    leverage_gap_threshold: float = 0.25     # 25 % divergence to flag
    # ── Leg size: one rule, derived from universe breadth ───────────────── #
    # n per leg = min(n_target, universe_size x max_universe_fraction / 2)
    #
    # Replaces five hand-set per-universe values with two global parameters,
    # because the edge per name is thin and it is DIVERSIFICATION that makes it
    # usable. Measured across three independent universes, the correlation
    # between the fraction of the universe held and the Sharpe is +0.78 to
    # +0.91 — more positions is better, monotonically, up to a point.
    #
    # And there IS a point. On stoxx_eur the Sharpe runs 1.74 (n=15), 2.10 (25),
    # 2.20 (35), 2.03 (50), then COLLAPSES to -0.02 at n=70 with a -17.24%
    # drawdown — 48% of the universe is no longer selection, it is a long/short
    # replica of the index. max_universe_fraction is the cap that prevents it.
    #
    # On the combined book this rule is worth +0.153 of Sharpe and 0.54pp of
    # drawdown against the previous settings, at a flat return — the gain is
    # risk reduction, not extra return. Transaction costs barely move (0.60% to
    # 0.68% a year across the whole grid), so "more positions costs more fees"
    # does not hold at these levels.
    #
    # Deliberately NOT the per-universe grid maxima: those fit five parameters
    # on ten years of one sample and score +0.154, i.e. 0.001 better. Taking a
    # grid maximum in-sample is how this project produced a -97% backtest, and
    # 0.001 of Sharpe is not evidence of anything.
    # Below this many names per leg a universe is dropped rather than run
    # small: the sweep shows the RETURN collapsing there, not just the
    # Sharpe — 2.30 at 15 names against 1.96 at 10 and 1.05 at 3 — so a
    # starved universe damages the book instead of diluting it.
    n_floor_per_leg: int = 15
    n_target:               int   = 35
    max_universe_fraction:  float = 0.50

    # ── Valuation leg in the selection ──────────────────────────────────── #
    # The residual income divergence enters the stock choice as a third filter,
    # CROSS-SECTIONALLY by rank within the universe and never on an absolute
    # threshold: a book-anchored model values nearly everything below market,
    # so an absolute cut would reject the whole universe. Its RANKING is what
    # survived the sensitivity test, including across the full equity-risk-
    # premium range, so a rank is what it is allowed to express.
    use_valuation_in_signal: bool  = False
    # BACKTEST ONLY. Lets a past rebalance use a calibration produced after it,
    # because with a single calibration the leg never runs on history and a
    # with/without comparison returns exactly zero — indistinguishable from "no
    # effect". Results obtained with it are an upper bound, not an estimate.
    # Must stay False for anything that trades.
    valuation_allow_future_calibration: bool = False
    # Which valuation drives the filter. "divergence_pct" is the residual
    # income leg, measured at -0.586 of Sharpe as a third filter and left
    # off. "dcf_divergence_pct" is the discounted cash flow, which is not
    # anchored on book equity and ranks names quite differently — Spearman
    # +0.47 against the other, 35% of names moving more than a quartile.
    # Whether that different ranking is a BETTER one is what a measurement
    # has to say, and this switch is what lets one be run.
    valuation_signal_column: str = "divergence_pct"
    valuation_long_quantile: float = 0.50   # longs: divergence above this rank
    valuation_short_quantile: float = 0.50  # shorts: divergence below this rank

    # ── Credit veto (what the MM module is actually for) ────────────────── #
    # MM cannot value a business — it takes the price as an input — but it can
    # read a balance sheet. These three thresholds drive credit_risk, a veto on
    # the long leg, not a score.
    min_interest_coverage:  float = 1.5      # EBIT / interest below → fragile
    max_prob_default:       float = 0.20     # Merton 1-year PD above → fragile
    veto_credit_risk_longs: bool  = True     # exclude flagged names from longs
    industry_distress_costs: bool = False    # Sector-specific distress rates (vs flat 20%)
    variable_credit_spread:  bool = False    # Leverage-based spread (vs flat +2%)

    # ------------------------------------------------------------------ #
    #  Momentum filter                                                    #
    # ------------------------------------------------------------------ #
    momentum_months: int = 12            # Lookback (includes skip)
    momentum_skip:   int = 1             # Skip most-recent N months
    vol_adjust_momentum:   bool = True   # Sharpe momentum: raw / trailing_vol
                                         # Reduces momentum crashes (Barroso & Santa-Clara 2015)
    momentum_crash_dampen: bool = True   # Halve momentum weight when mkt vol > 2× avg

    # ------------------------------------------------------------------ #
    #  Signal combination                                                 #
    # ------------------------------------------------------------------ #
    # "binary": AND-filter cascade (alpha AND MM AND momentum — original proven strategy).
    # "composite": continuous z-score blend (experimental, kept for comparison).
    signal_method: str  = "binary"
    w_alpha:       float = 0.40          # Weight for FF alpha t-stat z-score
    w_mm:          float = 0.30          # Weight for MM divergence z-score
    w_momentum:    float = 0.30          # Weight for momentum z-score

    # ------------------------------------------------------------------ #
    #  Multi-universe NAV allocation (Sharpe-weighted)                    #
    # ------------------------------------------------------------------ #
    # Weights are proportional to max(Sharpe, 0) computed on each universe's
    # stored monthly_returns.csv.
    #
    # sharpe_window_months = 0  → SINCE INCEPTION (expanding window): every
    #   month of history counts, and each new live rebalance permanently
    #   enriches the estimate.  A short rolling window (e.g. 12) makes the
    #   Sharpe estimate too noisy (SE ≈ ±1.2 at 12 obs) and lets one lucky
    #   streak capture nearly the whole book.
    sharpe_window_months: int   = 0      # 0 = since inception; >0 = rolling
    sharpe_min_months:    int   = 6      # below this → equal-weight
    max_universe_weight:  float = 0.35   # safety cap per universe (0 = off)

    # ------------------------------------------------------------------ #
    #  Portfolio construction                                             #
    # ------------------------------------------------------------------ #
    n_longs:  int   = 25
    n_shorts: int   = 25
    max_position_weight: float = 0.08    # 8 % cap per leg
    min_position_weight: float = 0.005   # 0.5 % floor
    # Cap the NUMBER of names per sector at n × max_sector_weight when picking
    # the leg, instead of taking the top N by score regardless of sector.  The
    # weight cap below can only shrink a leg it was handed with three sectors
    # in it; breadth has to come from the selection step.  Off until measured.
    sector_diversified_selection: bool = False

    max_sector_weight:   float = 0.80    # sector cap per leg — see note below
    #
    # Raised from 0.30 once the cap was actually honoured.  It used to be
    # silently relaxed to 1/n_sectors, so 0.30 was never what ran.  Honoured,
    # 0.30 starves the book: the legs hold only 2-5 distinct sectors, so the
    # cap stops being a diversification tool and becomes a deployment throttle,
    # with gross exposure tracking it almost linearly.  Measured on the S&P 500
    # over 2016-2026 (gross | annual | Sharpe | maxDD):
    #
    #   0.30  0.83 | +11.01% | 0.98 | -6.55%      0.60  1.36 | +18.85% | 1.50 | -9.09%
    #   0.40  1.01 | +13.62% | 1.20 | -7.48%      0.80  1.64 | +23.73% | 1.80 | -9.24%
    #   0.50  1.19 | +16.25% | 1.37 | -8.28%      1.00  1.71 | +24.59% | 1.84 | -11.53%
    #
    # 0.80 takes 98% of the attainable Sharpe with 20% less drawdown than no
    # cap at all.  The throttling is specific to the S&P 500, whose legs pile
    # into 2-3 sectors (semiconductors and tech): elsewhere the legs are spread
    # widely enough that the cap never binds and gross exposure does not move
    # with it at all.  Against the behaviour before the fix, at 0.80:
    #
    #   universe     Sharpe        maxDD              gross across 0.30-1.00
    #   S&P 500      1.45 -> 1.80  -11.67% -> -9.24%  0.83 .. 1.71  (throttled)
    #   stoxx_eur    1.93 -> 1.98   -8.09% -> -6.97%  1.60 flat
    #   Nikkei 225   1.01 -> 0.97   -5.89% -> -5.80%  1.79 flat
    #
    # Two of the three improve on BOTH Sharpe and drawdown; the Nikkei gives
    # up 0.04 of Sharpe and gains a little drawdown.  Its Sharpe peaks at
    # 0.30-0.40 and stoxx_eur's at 0.40, so a per-universe cap would be worth
    # roughly +0.04 and +0.00 respectively — small, but see the note below.
    #
    # The real fix is structural, not a number: a cap applied at SIZING cannot
    # diversify a leg that only had 3 sectors to choose from, it can only
    # refuse to invest. Sector breadth belongs in the SELECTION step, and the
    # cap should probably be per-universe rather than global.

    # ------------------------------------------------------------------ #
    #  Capital deployment                                                 #
    # ------------------------------------------------------------------ #
    # Deploy only the capital the signal actually justifies; hold cash for
    # the rest rather than invent concentration.
    #
    # deploy_only_what_fits: cap each position at max_position_weight and do
    #   NOT renormalise the leg back to 1.0.  A leg with 2 candidates deploys
    #   2 × 8% = 16% and leaves 84% in cash.  With it False, the leg is
    #   renormalised to a full unit — which is how two NASDAQ shorts became
    #   50% each in the 2026-08-31 book.
    # neutralise_by_shrinking: achieve net beta ≈ 0 by scaling DOWN the leg
    #   carrying more beta, never scaling the other UP (the old k up to 1.4
    #   turned those 50% shorts into 70%).  Gross falls instead.
    #
    # Both reduce gross exposure below 100% by design. That is intended:
    # a well-diversified 60% book beats a 100% book carried by two names.
    deploy_only_what_fits:   bool = True
    neutralise_by_shrinking: bool = True

    # Optimizer:
    #   "max_sharpe"   — classical tangency portfolio (original Taurus optimizer).
    #   "min_variance" — minimises portfolio variance with alpha tilt (AQR-style).
    optimizer_method:  str   = "max_sharpe"
    alpha_tilt_strength: float = 0.30   # Fraction of weight driven by composite score
    turnover_penalty:  float = 0.002    # λ penalising |w_new - w_old|₁ in optimizer

    # ------------------------------------------------------------------ #
    #  Risk / optimisation                                                #
    # ------------------------------------------------------------------ #
    risk_free_rate_annual: float = 0.045
    target_net_beta: float = 0.0         # Beta-neutral by default
    beta_tolerance:  float = 0.05        # Acceptable residual beta
    blume_shrinkage: bool  = False       # Shrink OLS betas: 0.67×β_raw + 0.33×1.0

    # Residual factor exposure caps (APT completion).  The FF5 regression
    # estimates a loading on every factor but only the market beta is hedged,
    # so realised P&L carries unintended SMB/HML/RMW/CMA bets.  After beta
    # neutralisation the book is reweighted to pull each net exposure back
    # under its cap.  beta_mkt is included with a tight cap so the reweighting
    # cannot undo beta-neutrality.  Set factor_limits=False to disable.
    # DISABLED 2026-10-23 — rolled back to the 01/09/2026 behaviour after the
    # October rebalance gave up ~4% and the book fell to 77 positions / 81.8%
    # gross.  The reweighting deliberately moves weights away from the
    # max-Sharpe optimum, and it is NOT bounded by max_position_weight or the
    # sector caps, so a position can balloon past its limit.  Re-enable only
    # after back-testing the alpha cost and adding those bounds.
    factor_limits:        bool  = False
    factor_exposure_caps: dict  = field(default_factory=lambda: {
        "beta_mkt": 0.03,    # keep net beta ≈ 0 through the reweighting
        "beta_smb": 0.15,    # size
        "beta_hml": 0.15,    # value
        "beta_rmw": 0.15,    # profitability
        "beta_cma": 0.15,    # investment
    })
    factor_limit_turnover: float = 0.40  # max Σ|Δw| spent correcting exposures

    cov_shrinkage:   bool  = True        # Ledoit-Wolf shrinkage (when EWMA off)
    cov_halflife:    int   = 0           # EWMA half-life months (0 → Ledoit-Wolf)
    cov_min_eigenvalue: float = 1e-6     # Floor eigenvalue (PSD fix)
    optimizer_max_iter: int = 1_000

    # ------------------------------------------------------------------ #
    #  Leverage                                                           #
    # ------------------------------------------------------------------ #
    # Gross exposure as a multiple of NAV: each leg is sized at
    # gross_leverage/2 × NAV (execution.py) — this IS the leverage; nothing is
    # configured on the IBKR side, the margin account simply funds the larger
    # orders.
    #
    # Back at 1.00 as of 2026-11-05.  1.25 had been chosen on a 10y backtest:
    #   1.00 → 14.89% ann, Sharpe 1.25, maxDD  -8.30%, Calmar 1.79
    #   1.25 → 16.59% ann, Sharpe 1.22, maxDD  -8.72%, Calmar 1.90
    #   1.50 → 18.64% ann, Sharpe 1.19, maxDD -10.76%, Calmar 1.73
    #   2.00 → 22.75% ann, Sharpe 1.14, maxDD -14.85%, Calmar 1.53
    # but it went live in the same run as the signal/optimiser switch and the
    # allocation change, so none of the three could be attributed.  Leverage
    # only scales the book — it never improves Sharpe here, because the margin
    # cost (5.8%) exceeds the risk-free rate (4.5%).  Removing it drops expected
    # return ~1.7pt and gives back ~0.03 of Sharpe and ~0.4pt of drawdown.
    # Revisit only with 12 months of live track record showing realised vol
    # matching the backtest.
    gross_leverage:       float = 1.00
    margin_cost_annual:   float = 0.058  # 5.8%/an (fed funds + spread)
    borrow_cost_annual:   float = 0.010  # 1.0%/an avg stock borrow fee

    # ------------------------------------------------------------------ #
    #  Stock borrow control (short leg)                                   #
    # ------------------------------------------------------------------ #
    # IBKR rejects or queues a short with no locate, so an unborrowable name
    # silently fails to fill and leaves the book long-biased.  Before sizing,
    # availability is queried per name (generic tick 236) and blocked names
    # have their weight redistributed over the shorts that can be borrowed.
    # A name with no quote at all is KEPT: a missing market-data subscription
    # must not wipe the whole short leg.
    # DISABLED 2026-10-23 — rolled back to the 01/09/2026 behaviour.  The screen
    # only checks availability > 0, not availability >= shares needed, and the
    # redistribution concentrates the remaining shorts, which makes that gap
    # worse.  Suspected contributor to the drop from 107 to 77 positions.
    check_borrow_availability: bool  = False
    min_shortable_shares:      float = 0.0   # availability ≤ this → excluded

    # ------------------------------------------------------------------ #
    #  Futures beta hedge (Phase 2)                                       #
    # ------------------------------------------------------------------ #
    use_futures_hedge:            bool  = False
    futures_roll_cost_quarterly:  float = 0.0015   # 0.15%/quarter = 0.6%/an

    # ------------------------------------------------------------------ #
    #  Execution / back-test                                              #
    # ------------------------------------------------------------------ #
    rebalance_freq:        str   = "ME"    # pandas offset alias
    # Attach STP (stop) and LMT (take profit) to every automated entry.
    #
    # False = the algorithm places the MARKET order only, and the protective
    # levels are left to be placed by hand from the order sheet, which carries
    # them per line ("Stop ordre", "Prix cible").  Stale protective orders are
    # still cancelled before each rebalance either way: a stop sized for last
    # month's position is wrong once the position has been adjusted, and a
    # wrong stop is more dangerous than none.
    #
    # Note what this changes about the measurement: the backtest holds each
    # position from one rebalance to the next with no exit of any kind, so
    # False is the configuration the +18.71% / Sharpe 2.40 figures actually
    # describe. Measured on daily paths, adding -10%/+20% exits moved the
    # combined book from +16.55%/Sharpe 1.88 to +14.75%/Sharpe 1.92 with the
    # maximum drawdown improving from -5.00% to -3.77%.
    # Kept so that an older saved config still loads. Nothing reads it any
    # more: no code path places a stop or a take-profit.
    place_protective_orders: bool = False

    transaction_cost_bps:  float = 10.0   # One-way cost in basis points
    slippage_bps:          float = 5.0

    # ------------------------------------------------------------------ #
    #  IBKR live trading                                                  #
    # ------------------------------------------------------------------ #
    ibkr_host:      str   = "127.0.0.1"
    ibkr_port:      int   = 7497          # 7497=paper, 7496=live
    ibkr_client_id: int   = 10
    ibkr_account:   str   = ""            # "" = default account
    live_trading:   bool  = False         # False=paper, True=live
    dry_run:        bool  = True          # True=log only, no real orders
    nav_usd:        float = 100_000.0     # total NAV for position sizing

    # ------------------------------------------------------------------ #
    #  Cache                                                              #
    # ------------------------------------------------------------------ #
    cache_dir:       str   = ".cache"
    cache_ttl_hours: float = 12.0        # Re-fetch after N hours

    # ------------------------------------------------------------------ #
    #  Convenience properties                                             #
    # ------------------------------------------------------------------ #
    @property
    def rf_monthly(self) -> float:
        return (1 + self.risk_free_rate_annual) ** (1 / 12) - 1

    @property
    def total_cost_bps(self) -> float:
        return self.transaction_cost_bps + self.slippage_bps


# Module-level default instance – import and override as needed.
DEFAULT_CONFIG = TaurusConfig()
