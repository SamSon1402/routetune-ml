"""The cost model must behave like a real impact/timing trade-off."""
from routetune.backtest.shortfall import (
    backtest,
    expected_shortfall_bps,
    optimal_participation,
)
from routetune.data.instrument_store import get_instrument
from routetune.models import DESK_DEFAULTS, ParamSet, Regime


def test_optimal_participation_in_bounds():
    inst = get_instrument("MC.PA")
    for regime in Regime:
        p = optimal_participation(inst, regime)
        assert 0.02 <= p <= 0.40


def test_volatile_trades_faster_than_calm():
    # Higher timing-risk weighting in volatile regimes -> higher optimal participation.
    inst = get_instrument("BNP.PA")
    assert optimal_participation(inst, Regime.VOLATILE) > optimal_participation(inst, Regime.CALM)


def test_optimum_beats_extremes():
    inst = get_instrument("STMPA")
    opt_part = optimal_participation(inst, Regime.CALM) * 100
    opt = DESK_DEFAULTS.model_copy(update={"max_participation": opt_part})
    too_slow = DESK_DEFAULTS.model_copy(update={"max_participation": 2})
    too_fast = DESK_DEFAULTS.model_copy(update={"max_participation": 40})
    s_opt = expected_shortfall_bps(opt, inst, Regime.CALM)
    assert s_opt < expected_shortfall_bps(too_slow, inst, Regime.CALM)
    assert s_opt < expected_shortfall_bps(too_fast, inst, Regime.CALM)


def test_backtest_returns_finite():
    inst = get_instrument("TTE.PA")
    tuned = ParamSet.from_vector([40, 38, 16, 50, 30, 36])
    shortfall, improvement = backtest(tuned, DESK_DEFAULTS, inst, Regime.CALM)
    assert shortfall > 0
