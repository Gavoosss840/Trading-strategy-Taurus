"""
Taurus – 24/7 Continuous rebalancing scheduler.

Runs an infinite loop that:
  1. Checks if it's time to rebalance (last business day of the month)
  2. Runs TaurusStrategy.run() for each universe
  3. Executes orders via IBKRExecutor
  4. Persists state to survive restarts
  5. Reconnects to TWS after daily restart (23:45 ET) or network drops

Usage (from main.py --mode live):
    scheduler = RebalanceScheduler(cfg, universes=["sp500", "nasdaq100"])
    scheduler.run_forever()
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from .config import TaurusConfig, DEFAULT_CONFIG
from .execution import IBKRConnection, IBKRExecutor, ExecutionReport
from .universe import REGISTRY
from .risk import RiskManager, RiskConfig

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
CET = ZoneInfo("Europe/Paris")


# --------------------------------------------------------------------------- #
#  Market calendar helpers                                                     #
# --------------------------------------------------------------------------- #

def _last_business_day_of_month(dt: date) -> date:
    """Return the last business day (Mon-Fri) of dt's month."""
    # Go to last calendar day, walk back to Friday if weekend
    import calendar
    last = date(dt.year, dt.month, calendar.monthrange(dt.year, dt.month)[1])
    while last.weekday() >= 5:   # 5=Sat, 6=Sun
        last -= timedelta(days=1)
    return last


def _should_rebalance(last_rebalance: Optional[date], check_date: date) -> bool:
    """
    True on the last business day of the month IF we haven't rebalanced
    this month yet.
    """
    month_end = _last_business_day_of_month(check_date)
    if check_date < month_end:
        return False
    if last_rebalance is not None and last_rebalance.month == check_date.month \
            and last_rebalance.year == check_date.year:
        return False
    return True


def _apply_weight_cap(weights: Dict[str, float], cap: float) -> Dict[str, float]:
    """
    Cap each weight at `cap`, redistributing the excess pro-rata to the
    universes still below the cap, iterating until every weight respects it.
    If the cap is infeasible (cap × n ≤ 1) it degrades to equal-weight.
    """
    if not weights or cap <= 0 or cap >= 1.0:
        return weights

    names = list(weights)
    if cap * len(names) <= 1.0 + 1e-12:
        return {k: 1.0 / len(names) for k in names}

    out = dict(weights)
    for _ in range(100):
        over = {k: v - cap for k, v in out.items() if v > cap + 1e-12}
        if not over:
            break
        spill = sum(over.values())
        for k in over:
            out[k] = cap
        room = {k: v for k, v in out.items() if v < cap - 1e-12}
        if not room:
            break
        room_total = sum(room.values())
        if room_total > 1e-12:
            for k in room:
                out[k] += spill * room[k] / room_total
        else:
            for k in room:
                out[k] += spill / len(room)

    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total > 0 else out


# ── Backtest history, as the seed of the live record ───────────────────────
#
# taurus/history/<universe>.csv holds 129 monthly returns per universe
# (2016-02 to 2026-10) on the committed configuration: 48-month regression
# window, resolved sectors, gross leverage 1.0, deploy_only_what_fits, beta
# neutralised by shrinking.  These are the series behind the combined book's
# +18.71% and Sharpe 2.40.
#
# The allocation rule is expanding (window=0, since inception), so in the
# backtest the weights were recomputed every month over ALL history to that
# date.  Live, the code read only the months accumulated since March, which is
# the same rule in form but not in substance: at the switch to production the
# allocator forgot ten years of measurement and started counting again.  That
# is what sent a freshly added universe to a 0% weight, and what would let one
# bad month out of eight zero an established one.
#
# Seeding the live record with these series makes the live allocation the
# CONTINUATION of the backtest rather than a restart: at the first live month
# the weights equal the backtest's closing weights, and each month appended
# moves them exactly as it did in the backtest.
#
# Re-run the measurement and replace these files when the strategy changes
# materially — they are a record of a measurement, not a tuning knob.
_HISTORY_DIR = Path(__file__).resolve().parent / "history"


def load_universe_history(
    universe: str,
    output_dir: Optional[str] = None,
) -> pd.Series:
    """
    Full monthly return history for one universe: backtest seed, then every
    live month appended.

    Live months override the seed where the two overlap, so a re-measured
    backtest can never silently overwrite what actually happened.
    """
    morceaux = []

    seed = _HISTORY_DIR / f"{universe}.csv"
    if seed.exists():
        try:
            s = pd.read_csv(seed, index_col=0, parse_dates=True).squeeze("columns")
            morceaux.append(pd.Series(s).dropna())
        except Exception as e:
            logger.warning("[%s] Unreadable backtest history (%s).", universe, e)

    # ONLY the live record is appended.
    #
    # output/<universe>/monthly_returns.csv is NOT a live file: `--mode
    # backtest` writes the whole simulated series there.  Reading it here let
    # a stale backtest dump — run at some earlier date, under some earlier
    # configuration — override the committed seed completely, since live wins
    # on overlap.  Observed: the allocator derived Sharpe 1.03 for the S&P 500
    # where the committed measurement is 2.35, which would have meant a 48%
    # loss over eight months on an account that is down about one percent.
    # The live record lives under output/live/, written by live_reporting.
    if output_dir:
        p = Path(output_dir) / "live" / universe / "monthly_returns.csv"
        if p.exists():
            try:
                s = pd.read_csv(p, index_col=0, parse_dates=True).squeeze("columns")
                morceaux.append(pd.Series(s).dropna())
            except Exception as e:
                logger.debug("Could not read %s: %s", p, e)

    if not morceaux:
        return pd.Series(dtype=float)
    plein = pd.concat(morceaux)
    plein.index = pd.to_datetime(plein.index).to_period("M").to_timestamp("M")
    # keep="last": the live month wins over the seeded one.
    return plein[~plein.index.duplicated(keep="last")].sort_index()


def capital_adapted_plan(
    weights: Dict[str, float],
    nav_base: float,
    line_min: Dict[str, float],
    n_floor: int = 15,
    n_cap: int = 35,
    history=None,
) -> Tuple[Dict[str, float], Dict[str, int], List[str]]:
    """
    Fit the book to the capital: how many names each universe can carry.

    Returns (weights, n_per_leg, dropped).

    The need is arithmetic. A universe's share of the NAV has to pay for its
    lines, and a line has a floor set by whichever bites harder — the lot
    (Tokyo trades in hundreds, so one median lot is about 1,950 EUR) or the
    broker's minimum commission (0.35 USD in the US, 1.25 EUR in the euro
    zone, so about 215 EUR and 833 EUR of notional before the commission
    alone exceeds the 15 bps the backtest assumes). Below that floor the
    measured performance simply does not describe what would be traded.

    Two rules, and both matter:

    A universe that cannot fund n_floor names per leg is DROPPED, not run
    small. The sweep behind n_floor shows the return itself collapsing below
    it — 2.30 of Sharpe at 15 names against 1.96 at 10 and 1.05 at 3 — so a
    starved universe does not dilute the book, it damages it.

    Dropping one frees its weight for the others, which can let a universe
    that just missed the floor clear it, so the pass repeats until the set
    is stable. The weights of the survivors are renormalised; nothing is
    left idle, which is the whole point — a universe held at zero lines
    while keeping its allocation would park that share of the NAV in cash.
    """
    depart = {u: w for u, w in weights.items() if w > 0}
    abandonnes: List[str] = []
    if nav_base <= 0 or not depart:
        return dict(weights), {}, abandonnes

    def _finance(sous) -> bool:
        """Chaque univers du sous-ensemble paie-t-il son plancher de lignes ?"""
        tot = sum(depart[u] for u in sous)
        if tot <= 0:
            return False
        for u in sous:
            m = float(line_min.get(u, 0.0) or 0.0)
            if m <= 0:
                continue
            if int(nav_base * (depart[u] / tot) / m) < 2 * n_floor:
                return False
        return True

    def _sharpe(sous) -> float:
        """Sharpe historique du sous-ensemble, poids renormalises.

        Le critere, et non la correlation. Deux univers peu correles mais
        mediocres valent moins que deux correles et bons : a 55k, minimiser
        la correlation choisissait uk+nasdaq (0,35) contre sp500+Europe
        (0,56), alors que le second score 3,35 de Sharpe et le premier bien
        moins. C'est la combinaison, pas sa matrice de correlation, qu'il
        faut noter.
        """
        if history is None or not sous:
            return float(len(sous))      # a defaut, le plus d'univers possible
        try:
            tot = sum(depart[u] for u in sous)
            cols = [u for u in sous if u in getattr(history, "columns", [])]
            if not cols or tot <= 0:
                return float(len(sous))
            r = sum(history[u] * (depart[u] / tot) for u in cols).dropna()
            if len(r) < 12:
                return float(len(sous))
            import numpy as _np
            vol = float(r.std()) * _np.sqrt(12)
            if vol <= 0:
                return 0.0
            ann = float((1 + r).prod()) ** (12 / len(r)) - 1
            return ann / vol
        except Exception:
            return float(len(sous))

    # Enumeration plutot que retrait glouton. Le glouton retirait un univers
    # a la fois et manquait des sous-ensembles meilleurs ET finançables : a
    # 55k il gardait sp500+nasdaq100, correles a 0,78, alors que sp500+Europe
    # tenait dans le meme capital pour 3,35 de Sharpe contre 2,56. Et a 10k
    # il finissait par tout retirer, y compris le seul univers que le compte
    # pouvait financer. Avec cinq univers il y a 31 combinaisons.
    import itertools as _it

    noms = sorted(depart)
    candidats = []
    if len(noms) <= 12:
        for k in range(len(noms), 0, -1):
            for sous in _it.combinations(noms, k):
                if _finance(list(sous)):
                    candidats.append(list(sous))
    if candidats:
        # Le meilleur Sharpe mesure parmi les combinaisons finançables. A
        # egalite, le plus d'univers. C'est ce critere qui ecarte de lui-meme
        # le nasdaq100 quand le capital le permettrait : correle a 0,78 au
        # sp500, il abaisse le Sharpe du book au lieu de le diversifier.
        meilleur = max(candidats, key=lambda c: (round(_sharpe(c), 4), len(c)))
    else:
        # Rien ne finance le plancher : on garde l'univers le moins exigeant,
        # dont l'appelant verra qu'il tombe sous le plancher.
        meilleur = [min(noms, key=lambda u: float(line_min.get(u, 0.0) or 0.0))]

    abandonnes = [u for u in noms if u not in meilleur]
    tot = sum(depart[u] for u in meilleur)
    restants = {u: depart[u] / tot for u in meilleur} if tot > 0 else {}

    n_par_jambe: Dict[str, int] = {}
    for u, w in restants.items():
        m = float(line_min.get(u, 0.0) or 0.0)
        lignes = int(nav_base * w / m) if m > 0 else 2 * n_cap
        n_par_jambe[u] = int(max(n_floor, min(n_cap, lignes // 2)))
    return restants, n_par_jambe, abandonnes


def universe_line_minimum(ucfg, median_price_major: float,
                          fx_to_base: float, target_bps: float = 15.0) -> float:
    """
    Smallest notional a line of this universe can carry, in the base currency.

    max(commission floor, one lot). The commission floor is the notional at
    which the broker's minimum commission equals target_bps — 15 by default,
    the one-way friction the backtest assumes. The lot floor is what Tokyo
    imposes and nobody else: 100 shares.
    """
    mini = float(getattr(ucfg, "ibkr_min_commission", 0.35) or 0.35)
    lot = max(int(getattr(ucfg, "min_lot_size", 1) or 1), 1)
    plancher_comm = mini / (target_bps / 10_000.0) * fx_to_base
    plancher_lot = lot * float(median_price_major) * fx_to_base
    return float(max(plancher_comm, plancher_lot))


def sharpe_allocation_weights(
    returns: Dict[str, pd.Series],
    universes: List[str],
    rf_annual: float = 0.045,
    window: int = 0,
    min_months: int = 6,
    max_weight: float = 0.35,
) -> Dict[str, float]:
    """
    Sharpe-weighted NAV allocation across universes — the single source of
    truth shared by the back-test (main.py) and live trading (scheduler),
    so the two can never drift apart.

    Parameters
    ----------
    returns    : {universe: monthly return Series}
    window     : 0 → SINCE INCEPTION (expanding: use every stored month).
                 >0 → rolling window of that many months.
    min_months : a universe with less history than this scores Sharpe 0.
    max_weight : per-universe cap (0 disables).

    Weights ∝ max(Sharpe, 0), normalised, then capped.  Falls back to
    equal-weight when fewer than two universes have usable history or when
    every Sharpe is ≤ 0.
    """
    import numpy as np

    n = len(universes)
    if n == 0:
        return {}
    equal = {u: 1.0 / n for u in universes}

    sharpes: Dict[str, float] = {}
    sans_historique: List[str] = []
    for u in universes:
        s = returns.get(u)
        r = pd.Series(s).dropna() if s is not None else pd.Series(dtype=float)
        if window and window > 0:
            r = r.tail(window)
        if len(r) < min_months:
            # NOT a Sharpe of zero.  A universe with too little live history
            # has an unmeasured-here Sharpe, and scoring it zero sends its
            # weight to zero once the others are normalised — silently,
            # because the equal-weight fallback only fires when fewer than two
            # universes are scorable.  A freshly added universe was therefore
            # allocated nothing while its positions were still computed and
            # its existing holdings still ordered sold, which is how a sheet
            # came to liquidate a whole region.
            sans_historique.append(u)
            continue
        ann = float((1 + r).prod() ** (12 / len(r)) - 1)   # geometric
        vol = float(r.std() * np.sqrt(12))
        sharpes[u] = (ann - rf_annual) / vol if vol > 0 else 0.0

    # A universe with no history at all — no backtest seed and no live months
    # — takes the mean of the scored ones: neither favoured nor erased.  With
    # the seed in place this should not happen; it is the floor under a
    # universe added without a measurement.
    if sans_historique and sharpes:
        moyen = sum(sharpes.values()) / len(sharpes)
        for u in sans_historique:
            sharpes[u] = moyen
            logger.warning(
                "%s: under %d months of history, seed included — given the "
                "mean Sharpe of the others (%.2f) rather than zero. Measure it "
                "and add taurus/history/%s.csv.",
                u, min_months, moyen, u,
            )

    if len(sharpes) < 2:
        return equal

    raw   = {u: max(v, 0.0) for u, v in sharpes.items()}
    total = sum(raw.values())
    if total < 1e-9:
        return equal

    return _apply_weight_cap({u: v / total for u, v in raw.items()}, max_weight)


def period_end_label(dt: pd.Timestamp) -> pd.Timestamp:
    """
    Map a run date to the calendar month-end label of the period that just
    ENDED — the same convention the backtest uses for monthly_returns.csv
    (prices stamped to_period("M").to_timestamp("M")).

    A run on the 1st-5th of month M closes the position period of month M-1,
    so those dates are attributed to the previous month-end.  Labelling by
    period START (the old behaviour) collided with the backtest's month-end
    labels: the first live month after seeding was silently discarded by the
    duplicate guard and every later month sat one month early in the CSV.
    """
    dt = pd.Timestamp(dt)
    if dt.day <= 5:
        return (dt - pd.DateOffset(months=1)).to_period("M").to_timestamp("M")
    return dt.to_period("M").to_timestamp("M")


# --------------------------------------------------------------------------- #
#  Scheduler                                                                   #
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
#  Live MTD (month-to-date) return computation                                 #
# --------------------------------------------------------------------------- #

def compute_live_mtd_returns(
    output_dir: str,
    universes: List[str],
    gross_leverage: float = 1.0,
) -> dict:
    """
    For each universe with a last_snapshot.csv, compute the portfolio return
    from the snapshot date to today using current market prices.

    Returns {universe_name: (last_price_date, portfolio_return, n_matched, n_total)}

    The result is ephemeral (not saved to CSV) — it represents the current
    incomplete period.  Once the next rebalance runs, that period's return
    is locked into monthly_returns.csv and the snapshot is replaced.
    """
    import yfinance as _yf

    results = {}
    for name in universes:
        snap_path = Path(output_dir) / name / "last_snapshot.csv"
        if not snap_path.exists():
            continue

        try:
            prev = pd.read_csv(snap_path)
            if prev.empty or "ticker" not in prev.columns:
                continue

            start_date = pd.Timestamp(prev["as_of"].iloc[0])
            weights = prev.set_index("ticker")["weight"].astype(float)
            tickers = weights.index.tolist()

            if not tickers:
                continue

            today = pd.Timestamp.today()
            if (today - start_date).days < 1:
                continue

            raw = _yf.download(
                tickers,
                start=start_date.strftime("%Y-%m-%d"),
                end=(today + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )

            if raw is None or raw.empty:
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"]
            else:
                close = raw[["Close"]]
                if len(tickers) == 1:
                    close.columns = tickers

            first_prices = close.bfill().iloc[0]
            last_prices = close.ffill().iloc[-1]
            rets = (last_prices - first_prices) / first_prices.replace(0, float("nan"))
            # Unit-flip guard (see _compute_and_append_monthly_return)
            rets = rets.clip(lower=-0.95, upper=1.5)

            common = weights.index.intersection(rets.dropna().index)
            if common.empty:
                continue

            port_return = float((weights[common] * rets[common]).sum())
            coverage = float(weights[common].abs().sum() / weights.abs().sum())
            if 0.5 <= coverage < 1.0:
                port_return /= coverage
            # Same NAV basis as the backtest series ((lev/2) per leg)
            port_return *= gross_leverage / 2.0
            last_price_date = close.index[-1]

            results[name] = (last_price_date, port_return, len(common), len(tickers))

            logger.info(
                "[%s] Live MTD: %s → %s = %+.2f%% (%d/%d tickers)",
                name, start_date.date(), last_price_date.date(),
                port_return * 100, len(common), len(tickers),
            )

        except Exception as e:
            logger.warning("[%s] Could not compute MTD return: %s", name, e)

    return results


class RebalanceScheduler:
    """
    24/7 infinite loop that triggers monthly rebalances across all universes.

    State is persisted in .cache/scheduler_state.json so that restarts
    (e.g. after TWS daily restart at 23:45 ET) don't cause double-rebalances.
    """

    POLL_INTERVAL   = 60     # seconds between each "should I rebalance?" check
    STATE_FILE      = ".cache/scheduler_state.json"

    def __init__(
        self,
        cfg:            TaurusConfig = DEFAULT_CONFIG,
        universes:      List[str]    = None,
        output_dir:     str          = "output",
        risk_config:    RiskConfig   = None,
    ):
        self.cfg         = cfg
        self.universes   = universes or ["sp500"]
        self.output_dir  = output_dir
        self.conn        = IBKRConnection(cfg)
        self.risk_mgr    = RiskManager(risk_config or RiskConfig())

        Path(".cache").mkdir(exist_ok=True)
        Path(output_dir).mkdir(exist_ok=True)

    # ── Main loop ────────────────────────────────────────────────────────── #

    def run_forever(self) -> None:
        """Entry point. Blocks forever. Call from main.py --mode live."""
        logger.info(
            "Taurus Scheduler starting | universes=%s | dry_run=%s | %s",
            self.universes, self.cfg.dry_run,
            "LIVE" if self.cfg.live_trading else "PAPER",
        )

        # ── Seed NAV history on first startup ─────────────────────────────── #
        # If no NAV history exists yet, record current NAV as the baseline so
        # that the first rebalancing can compute a monthly return.
        self._seed_initial_nav_if_needed()

        while True:
            try:
                if not self.conn.ensure_connected():
                    logger.error("Cannot connect to TWS. Retrying in 5 min.")
                    time.sleep(300)
                    continue

                now_et = datetime.now(ET)
                today  = now_et.date()

                state         = self._load_state()
                last_reb_str  = state.get("last_rebalance_date")
                last_reb      = date.fromisoformat(last_reb_str) if last_reb_str else None

                if _should_rebalance(last_reb, today):
                    logger.info("=== REBALANCE DAY: %s ===", today)
                    # Save state FIRST — prevents double-run if _run_all_universes
                    # crashes after placing orders but before state was persisted.
                    self._save_state(today)
                    self._run_all_universes(pd.Timestamp(today))
                    logger.info("=== Rebalance complete ===")
                else:
                    next_reb = _last_business_day_of_month(today)
                    logger.info(
                        "Waiting for rebalance day. Next: %s | Last: %s",
                        next_reb, last_reb or "never",
                    )
                    # ── Daily risk check (entre les rebalancements) ───── #
                    self._daily_risk_check()

                time.sleep(self.POLL_INTERVAL)

            except KeyboardInterrupt:
                logger.info("Scheduler stopped by user.")
                self.conn.disconnect()
                break
            except Exception as e:
                logger.error("Scheduler loop error: %s", e, exc_info=True)
                time.sleep(300)   # 5 min cooldown before retry

    # ── Rebalance all universes ──────────────────────────────────────────── #

    def _sharpe_weights(self, window: Optional[int] = None) -> dict:
        """
        Sharpe-weighted NAV allocation from each universe's stored
        monthly_returns.csv (back-test history + every live month appended
        since).  Defaults to cfg.sharpe_window_months, which is 0 =
        SINCE INCEPTION: the estimate uses all history and gets sharper with
        every additional month of live track record.
        """
        if window is None:
            window = getattr(self.cfg, "sharpe_window_months", 0)

        returns = {}
        for name in self.universes:
            s = load_universe_history(name, self.output_dir)
            if len(s):
                returns[name] = s

        weights = sharpe_allocation_weights(
            returns, self.universes,
            rf_annual=self.cfg.risk_free_rate_annual,
            window=window,
            min_months=getattr(self.cfg, "sharpe_min_months", 6),
            max_weight=getattr(self.cfg, "max_universe_weight", 0.35),
        )

        n_hist = {k: int(pd.Series(v).dropna().shape[0]) for k, v in returns.items()}
        logger.info(
            "Sharpe-weighted NAV allocation (%s, cap=%.0f%%): %s",
            "since inception" if not window else f"rolling {window}M",
            getattr(self.cfg, "max_universe_weight", 0.35) * 100,
            "  ".join(
                f"{k.upper()}={v*100:.1f}%[{n_hist.get(k,0)}m]"
                for k, v in sorted(weights.items(), key=lambda x: -x[1])
            ),
        )
        return weights

    def _run_all_universes(self, as_of: pd.Timestamp) -> None:
        """
        For each universe:
        1. Build strategy snapshot
        2. Execute orders via IBKRExecutor with Sharpe-weighted NAV fraction
        European markets open ~09:00 CET, US markets open 09:30 ET.
        We run European universes first, then US.
        """
        # Lock in the just-ended month's realised return for EVERY universe
        # BEFORE computing Sharpe weights — otherwise the weights lag the
        # backtest convention by one month.  (The per-universe call inside
        # _run_single_universe becomes a no-op via the duplicate guard.)
        for universe_name in self.universes:
            try:
                self._compute_and_append_monthly_return(universe_name, as_of)
            except Exception as e:
                logger.warning("[%s] Pre-weight return append failed: %s", universe_name, e)

        nav_weights = self._sharpe_weights()

        # Order: Asia/Japan first (markets open earliest), then Europe, then US
        asian    = [u for u in self.universes if REGISTRY.get(u).config.region in ("Japan", "Asia")]
        european = [u for u in self.universes if REGISTRY.get(u).config.region == "Europe"]
        american = [u for u in self.universes if REGISTRY.get(u).config.region == "US"]
        others   = [u for u in self.universes if u not in asian + european + american]

        for universe_name in asian + european + american + others:
            try:
                logger.info("--- Running universe: %s ---", universe_name)
                self._run_single_universe(
                    universe_name, as_of,
                    nav_fraction=nav_weights.get(universe_name, 1.0 / len(self.universes)),
                )
            except Exception as e:
                logger.error("Universe %s failed: %s", universe_name, e, exc_info=True)

        # ── Record live performance snapshot after all universes ──────────── #
        self._record_live_snapshot(as_of)

    def _run_single_universe(self, universe_name: str, as_of: pd.Timestamp, nav_fraction: float = 1.0) -> ExecutionReport:
        from .strategy import TaurusStrategy

        udef = REGISTRY.get(universe_name)
        ucfg = udef.config

        # Override n_longs/n_shorts from universe config
        cfg = TaurusConfig(
            **{k: v for k, v in self.cfg.__dict__.items()
               if not k.startswith("_")},
        )
        cfg.n_longs  = ucfg.n_longs
        cfg.n_shorts = ucfg.n_shorts

        # Load data and run strategy
        strategy = TaurusStrategy(cfg)
        warm_months = cfg.lookback_months + cfg.momentum_months + 6
        start = (as_of - pd.DateOffset(months=warm_months)).strftime("%Y-%m-%d")

        tickers = udef.get_tickers(cfg)
        factors = udef.get_ff5_factors(start, as_of.strftime("%Y-%m-%d"), cfg)

        strategy.load_data(
            start=start,
            end=as_of.strftime("%Y-%m-%d"),
            tickers=tickers,
            factors_df=factors,
            fundamentals_fn=udef.get_fundamentals,  # non-US → yfinance; US → EDGAR+yfinance
            prices_fn=udef.get_prices,              # multi-currency → one numeraire
        )
        snapshot = strategy.run(as_of=as_of.strftime("%Y-%m-%d"))

        logger.info(
            "[%s] Snapshot: %d longs, %d shorts",
            universe_name, snapshot.n_longs, snapshot.n_shorts,
        )

        # Append last month's realised return BEFORE overwriting the snapshot file
        self._compute_and_append_monthly_return(universe_name, as_of)

        # Extract CURRENT yfinance prices for STP/LMT calculation.
        # CRITICAL: must use TODAY's price, NOT as_of (March 31) price.
        # If the stock dropped -20% between as_of and today, a stop based on
        # the March 31 price would be placed above the current market price,
        # triggering immediately or never protecting against further downside.
        yf_prices: dict = {}
        try:
            prices_df = strategy._prices
            if prices_df is not None and not prices_df.empty:
                stale_date = prices_df.index[-1].date()
                today_date = pd.Timestamp.today().date()
                days_stale = (today_date - stale_date).days

                if days_stale <= 1:
                    # Data is current (same day or 1 day old) — use directly
                    last_row   = prices_df.iloc[-1].dropna()
                    yf_prices  = last_row.to_dict()
                    logger.info(
                        "[%s] yfinance prices ready for %d tickers (date: %s)",
                        universe_name, len(yf_prices), stale_date,
                    )
                else:
                    # as_of is in the past — download TODAY's prices to avoid stale
                    # stop/limit levels that are already breached.
                    logger.info(
                        "[%s] as_of prices are %d days old (%s) — downloading fresh prices for correct STP/LMT levels",
                        universe_name, days_stale, stale_date,
                    )
                    import yfinance as _yf
                    all_t = list(snapshot.long_weights.index) + list(snapshot.short_weights.index)
                    if all_t:
                        raw = _yf.download(
                            all_t,
                            period="2d",
                            interval="1d",
                            auto_adjust=True,
                            progress=False,
                            threads=True,
                        )
                        if isinstance(raw.columns, pd.MultiIndex):
                            close = raw["Close"]
                        else:
                            close = raw[["Close"]]
                            close.columns = all_t
                        fresh_row = close.iloc[-1].dropna()
                        yf_prices = fresh_row.to_dict()
                        logger.info(
                            "[%s] Fresh prices downloaded for %d tickers (date: %s)",
                            universe_name, len(yf_prices), close.index[-1].date(),
                        )
                    # Fill any gaps with as_of prices (better than nothing)
                    stale_row = prices_df.iloc[-1].dropna().to_dict()
                    for t, p in stale_row.items():
                        if t not in yf_prices or yf_prices[t] <= 0:
                            yf_prices[t] = p
        except Exception as e:
            logger.warning("[%s] Could not extract yfinance prices: %s", universe_name, e)

        # Execute via IBKR
        executor = IBKRExecutor(
            conn=self.conn,
            cfg=cfg,
            universe_cfg=ucfg,
            output_dir=self.output_dir,
        )
        report = executor.execute_rebalance(snapshot, nav_fraction=nav_fraction, yf_prices=yf_prices)
        logger.info(
            "[%s] Execution: %d orders placed, %d errors",
            universe_name, len(report.orders), len(report.errors),
        )

        # Save current weights so next rebalance can compute this month's return
        self._save_universe_snapshot(universe_name, snapshot, as_of)

        return report

    # ── Live monthly return tracking ─────────────────────────────────────── #

    def _save_universe_snapshot(
        self, universe_name: str, snapshot, as_of: pd.Timestamp
    ) -> None:
        """
        Persist long/short portfolio weights to TWO files:

        1. output/{universe}/snapshots/snapshot_{date}.csv  — permanent archive,
           never overwritten.  Full history of every rebalance is preserved.
        2. output/{universe}/last_snapshot.csv  — copy of the latest, used by
           _compute_and_append_monthly_return() and the MTD report.

        Weights are stored signed: +w for longs, -w for shorts.
        """
        uni_dir  = Path(self.output_dir) / universe_name
        hist_dir = uni_dir / "snapshots"
        hist_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for ticker, w in snapshot.long_weights.items():
            rows.append({"ticker": ticker, "weight": float(w), "side": "LONG"})
        for ticker, w in snapshot.short_weights.items():
            rows.append({"ticker": ticker, "weight": -float(w), "side": "SHORT"})

        if not rows:
            return

        df = pd.DataFrame(rows)
        df["as_of"] = as_of.date().isoformat()

        # 1. Permanent dated archive (never overwritten)
        date_str  = as_of.date().isoformat()
        hist_path = hist_dir / f"snapshot_{date_str}.csv"
        df.to_csv(hist_path, index=False)

        # 2. Latest pointer (overwritten each rebalance)
        df.to_csv(uni_dir / "last_snapshot.csv", index=False)

        logger.info(
            "[%s] Snapshot archived: %s (%d positions).",
            universe_name, hist_path.name, len(rows),
        )

    def _compute_and_append_monthly_return(
        self, universe_name: str, as_of: pd.Timestamp
    ) -> None:
        """
        Compute the realised portfolio return for the previous period using the
        weights saved in last_snapshot.csv, then append it to
        output/{universe}/monthly_returns.csv.

        This keeps Sharpe weights current without requiring a full backtest after
        each live rebalance.  The return is computed as:

            r_portfolio = Σ  w_i × (P_i_end / P_i_start - 1)

        where w_i is signed (+long / -short), P_i_start is the closing price on
        the previous rebalance date, and P_i_end is the closing price on as_of.
        """
        snap_path = Path(self.output_dir) / universe_name / "last_snapshot.csv"
        ret_path  = Path(self.output_dir) / universe_name / "monthly_returns.csv"

        if not snap_path.exists():
            logger.info("[%s] No previous snapshot — skipping return computation.", universe_name)
            return

        try:
            prev = pd.read_csv(snap_path)
            if prev.empty or "ticker" not in prev.columns:
                return

            prev_date = pd.Timestamp(prev["as_of"].iloc[0])
            weights   = prev.set_index("ticker")["weight"].astype(float)  # signed
            tickers   = weights.index.tolist()

            if not tickers:
                return

            # Duplicate guard: don't append the same month twice.
            # Label by the month-end of the period that just ENDED (backtest
            # convention) — labelling by period start shifted every live month
            # one month early and dropped the first live month after seeding.
            month_label = period_end_label(as_of).strftime("%Y-%m-%d")
            if ret_path.exists():
                existing = pd.read_csv(ret_path, index_col=0, parse_dates=True)
                existing.columns = ["return"]
                if month_label in existing.index.strftime("%Y-%m-%d").tolist():
                    logger.info(
                        "[%s] Return for %s already recorded — skipping.",
                        universe_name, month_label,
                    )
                    return
            else:
                existing = pd.DataFrame(columns=["return"])

            # Download prices for [prev_date, as_of]
            import yfinance as _yf
            raw = _yf.download(
                tickers,
                start=prev_date.strftime("%Y-%m-%d"),
                end=(as_of + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw is None or raw.empty:
                logger.warning("[%s] No price data for return computation.", universe_name)
                return

            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"]
            else:
                close = raw[["Close"]]
                if len(tickers) == 1:
                    close.columns = tickers

            first_prices = close.bfill().iloc[0]
            last_prices  = close.ffill().iloc[-1]
            rets = (last_prices - first_prices) / first_prices.replace(0, float("nan"))

            # Sanity clamp: yfinance GBp/GBP unit flips (.L tickers) can inject
            # ~±99% or +9900% phantom moves.  Winsorise and log outliers.
            outliers = rets[(rets < -0.95) | (rets > 1.5)].dropna()
            if not outliers.empty:
                logger.warning(
                    "[%s] Winsorising %d outlier returns (unit-flip guard): %s",
                    universe_name, len(outliers),
                    ", ".join(f"{t}={r:+.0%}" for t, r in outliers.items()),
                )
                rets = rets.clip(lower=-0.95, upper=1.5)

            common = weights.index.intersection(rets.dropna().index)
            if common.empty:
                logger.warning("[%s] No ticker overlap for return computation.", universe_name)
                return

            port_return = float((weights[common] * rets[common]).sum())

            # Renormalise for unmatched tickers so partial price coverage
            # doesn't understate the period return (missing names assumed to
            # perform like the matched book on average).
            coverage = float(weights[common].abs().sum() / weights.abs().sum())
            if 0.5 <= coverage < 1.0:
                port_return /= coverage

            # Scale to the backtest's NAV basis: signed snapshot weights are in
            # leg-weight units (gross ≈ 2), the backtest series is (lev/2)·long
            # − (lev/2)·short.  Without this the live months sit at 2× the
            # backtest scale in the same CSV.
            port_return *= self.cfg.gross_leverage / 2.0

            new_row  = pd.DataFrame({"return": [port_return]}, index=[pd.Timestamp(month_label)])
            if existing.empty:
                combined = new_row
            else:
                combined = pd.concat([existing, new_row]).sort_index()

            combined.to_csv(ret_path, header=["return"])
            logger.info(
                "[%s] Monthly return appended: %s → %+.2f%% (%d/%d tickers matched).",
                universe_name, month_label, port_return * 100, len(common), len(tickers),
            )

        except Exception as e:
            logger.warning("[%s] Could not compute monthly return: %s", universe_name, e)

    # ── Daily risk check ────────────────────────────────────────────────── #

    def _sync_risk_state_from_ibkr(self) -> None:
        """
        Sync risk state with live IBKR positions so every held position is monitored,
        not just those recorded during the last rebalancing run.
        - Adds positions present in IBKR but missing from risk state (uses avg_cost as entry price)
        - Removes positions no longer held in IBKR
        """
        from .execution import PositionReconciler
        from .risk import PositionState

        rec = PositionReconciler()
        try:
            # Fetch all live positions (no currency filter — we want everything)
            live = rec.get_live_positions(self.conn)
            if live.empty:
                return
        except Exception as e:
            logger.warning("_sync_risk_state: could not fetch live positions: %s", e)
            return

        # Build a currency→universe_name map from the configured universes
        currency_to_universe: dict = {}
        for uname in self.universes:
            udef = REGISTRY.get(uname)
            if udef:
                currency_to_universe[udef.config.currency] = uname

        live_tickers = set(live.index)

        # Add positions not yet tracked
        added = 0
        for ticker, row in live.iterrows():
            if ticker in self.risk_mgr.state.positions:
                continue
            qty = float(row["quantity"])
            avg_cost = float(row["avg_cost"])
            if avg_cost <= 0 or qty == 0:
                continue
            # Infer universe from existing state or fall back to first configured universe
            universe = (
                next((u for u in self.universes if REGISTRY.get(u)), self.universes[0])
                if self.universes else "unknown"
            )
            self.risk_mgr.state.positions[ticker] = PositionState(
                ticker=ticker,
                side="LONG" if qty > 0 else "SHORT",
                entry_price=avg_cost,
                entry_date=date.today().isoformat(),
                peak_price=avg_cost,
                shares=abs(int(qty)),
                universe=universe,
                entry_vol=0.0,   # unknown at sync time; vol-adjusted stops use flat fallback
            )
            added += 1

        # Remove positions no longer held
        removed = [t for t in list(self.risk_mgr.state.positions) if t not in live_tickers]
        for t in removed:
            del self.risk_mgr.state.positions[t]

        if added or removed:
            logger.info("Risk state synced: +%d added, -%d removed", added, len(removed))
            self.risk_mgr.state.save()

    def _seed_initial_nav_if_needed(self) -> None:
        """
        If output/live/nav_history.csv does not exist yet, record current IBKR
        NAV as the baseline starting point so the first rebalancing can produce
        a monthly return.  Does nothing if history already exists.
        """
        from pathlib import Path as _P
        from .live_reporting import load_nav_history, record_nav_snapshot

        nav_path = _P(self.output_dir) / "live" / "nav_history.csv"
        if nav_path.exists():
            return   # already seeded

        logger.info("No NAV history found — recording current NAV as baseline.")
        try:
            from .execution import PositionReconciler
            rec = PositionReconciler()
            nav = rec.get_account_nav(self.conn)
            if nav and nav > 0:
                try:
                    summary = self.conn.ib.accountSummary(
                        account=self.conn.cfg.ibkr_account or ""
                    )
                    currency = next(
                        (v.currency for v in summary
                         if v.tag == "NetLiquidation" and v.currency not in ("BASE", "")),
                        "EUR",
                    )
                except Exception:
                    currency = "EUR"
                record_nav_snapshot(nav, currency, self.output_dir, note="initial baseline")
                logger.info("Baseline NAV recorded: %s %.2f", currency, nav)
            else:
                logger.warning("Could not seed initial NAV: NAV=%.2f", nav or 0)
        except Exception as e:
            logger.warning("_seed_initial_nav_if_needed failed: %s", e)

    def _record_live_snapshot(self, as_of: pd.Timestamp) -> None:
        """
        Called once after all universes finish rebalancing.
        Records total portfolio NAV and position snapshot for live reports.
        """
        from .execution import PositionReconciler
        from .live_reporting import record_nav_snapshot, record_positions_snapshot

        rec = PositionReconciler()
        try:
            # Get total NAV in account base currency (EUR for this portfolio)
            nav = rec.get_account_nav(self.conn)
            if nav and nav > 0:
                # Detect account currency from account summary
                try:
                    summary = self.conn.ib.accountSummary(
                        account=self.conn.cfg.ibkr_account or ""
                    )
                    currency = next(
                        (v.currency for v in summary
                         if v.tag == "NetLiquidation" and v.currency not in ("BASE", "")),
                        "EUR",
                    )
                except Exception:
                    currency = "EUR"
                record_nav_snapshot(nav, currency, self.output_dir,
                                    note=f"rebalance {as_of.date()}")
            else:
                logger.warning("Could not record NAV snapshot: NAV=%.2f", nav or 0)
        except Exception as e:
            logger.warning("_record_live_snapshot: NAV fetch failed: %s", e)

        try:
            live = rec.get_live_positions(self.conn)   # all positions, no filter
            if not live.empty:
                record_positions_snapshot(live, str(as_of.date()), self.output_dir)
        except Exception as e:
            logger.warning("_record_live_snapshot: positions fetch failed: %s", e)

    def _daily_risk_check(self) -> None:
        """
        Vérifie chaque position quotidiennement contre :
          - Stop-loss individuel (-10% depuis entrée)
          - Trailing stop (-10% depuis le pic)
          - Circuit breaker global (-15% portfolio)
        Coupe les positions qui franchissent les seuils.
        """
        # First sync risk state from actual IBKR positions so all positions are monitored
        self._sync_risk_state_from_ibkr()

        if not self.risk_mgr.state.positions:
            return   # aucune position à surveiller

        logger.info("Daily risk check: %d positions surveillées", len(self.risk_mgr.state.positions))

        # Récupérer les prix actuels pour toutes les positions
        from .execution import OrderManager
        mgr = OrderManager()

        # Grouper par univers pour récupérer les prix avec le bon exchange
        by_universe: dict = {}
        for ticker, pos in self.risk_mgr.state.positions.items():
            by_universe.setdefault(pos.universe, []).append(ticker)

        current_prices: dict = {}
        for universe_name, tickers in by_universe.items():
            try:
                udef = REGISTRY.get(universe_name)
                prices = mgr.get_live_prices(self.conn, tickers, udef.config)
                current_prices.update(prices)
            except Exception as e:
                logger.warning("Impossible de récupérer les prix pour %s: %s", universe_name, e)

        if not current_prices:
            logger.warning("Aucun prix disponible pour le risk check.")
            return

        # NAV actuelle
        from .execution import PositionReconciler
        rec = PositionReconciler()
        try:
            current_nav = rec.get_account_nav(self.conn)
        except Exception:
            current_nav = self.cfg.nav_usd

        # Évaluer les seuils
        events, circuit_open = self.risk_mgr.check_positions(current_prices, current_nav)

        if not events:
            logger.info("✅ Risk check OK — aucun seuil franchi.")
            return

        logger.warning("⚠️  %d position(s) à couper (circuit_breaker=%s)", len(events), circuit_open)

        # Exécuter les exits par univers
        for universe_name in by_universe:
            udef = REGISTRY.get(universe_name)
            universe_events = [e for e in events
                               if self.risk_mgr.state.positions.get(e.ticker, None) is None
                               or self.risk_mgr.state.positions.get(e.ticker).universe == universe_name]
            if universe_events:
                self.risk_mgr.execute_exits(
                    events=universe_events,
                    conn=self.conn,
                    universe_cfg=udef.config,
                    dry_run=self.cfg.dry_run,
                    output_dir=self.output_dir,
                )

    # ── State persistence ────────────────────────────────────────────────── #

    def _load_state(self) -> dict:
        try:
            with open(self.STATE_FILE, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_state(self, rebalance_date: date) -> None:
        """Atomic write: write to temp file then rename."""
        tmp = self.STATE_FILE + ".tmp"
        data = {
            "last_rebalance_date": rebalance_date.isoformat(),
            "saved_at": datetime.now().isoformat(),
        }
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        Path(tmp).replace(self.STATE_FILE)  # replace() works on Windows (rename() fails if dest exists)
        logger.info("State saved: last_rebalance=%s", rebalance_date)
