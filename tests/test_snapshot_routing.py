"""
Every mode must take the same fundamentals path.

`run_snapshot` was the last caller that let `load_data` fall through to its
default `data.get_fundamentals`, which routes US tickers through SEC EDGAR.
That record hard-codes tax_rate to 0.21 for all 495 S&P 500 names (against a
measured 17%-41% spread), caps the market_cap backfill at 50 tickers, carries
NONE of the fields the valuation leg needs, and reads flows with
`_latest_value` — the most recent XBRL fact whatever period it covers, so a
quarterly filing wins over the last annual one and Coca-Cola's revenue reads
12.5bn$ against 47.9bn$ for the financial year.

Checked by AST rather than by running a snapshot: the defect is a missing
argument at a call site, which is exactly what a parse can see, and running it
would need the network.
"""

import ast
from pathlib import Path

import pytest

MAIN = Path(__file__).resolve().parent.parent / "main.py"
TREE = ast.parse(MAIN.read_text(encoding="utf-8"))


def _function(name: str) -> ast.FunctionDef:
    for node in ast.walk(TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in main.py")


def _load_data_calls(func: ast.FunctionDef) -> list[ast.Call]:
    out = []
    for node in ast.walk(func):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load_data"):
            out.append(node)
    return out


# Every mode that loads data and then trades or reports on it.
MODES = ["run_snapshot", "run_orders"]


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_passes_the_universe_loader(mode):
    calls = _load_data_calls(_function(mode))
    assert calls, f"{mode} does not call load_data"
    for call in calls:
        names = {kw.arg for kw in call.keywords}
        assert "fundamentals_fn" in names, (
            f"{mode} lets load_data fall through to data.get_fundamentals, "
            "which routes US tickers through SEC EDGAR"
        )


@pytest.mark.parametrize("mode", MODES)
def test_the_loader_is_the_universe_s_own(mode):
    for call in _load_data_calls(_function(mode)):
        passed = next(kw.value for kw in call.keywords if kw.arg == "fundamentals_fn")
        assert isinstance(passed, ast.Attribute)
        assert passed.attr == "get_fundamentals"
        assert isinstance(passed.value, ast.Name) and passed.value.id == "udef"


def test_snapshot_also_passes_prices_and_factors():
    """Same reason: a different price path makes the two incomparable."""
    call = _load_data_calls(_function("run_snapshot"))[0]
    names = {kw.arg for kw in call.keywords}
    assert {"prices_fn", "factors_df"} <= names


def test_no_production_route_reaches_the_edgar_reader():
    """`data.get_fundamentals` must be referenced by nothing that runs.

    It stays in the tree, with the EDGAR module, but reachable from no mode.
    """
    offenders = []
    for node in ast.walk(TREE):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "get_fundamentals":
            offenders.append(getattr(node, "lineno", "?"))
    assert not offenders, f"main.py calls get_fundamentals at lines {offenders}"
