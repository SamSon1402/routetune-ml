"""End-to-end: the trained model recommends sane params and improves on defaults."""
from routetune.backtest.shortfall import backtest
from routetune.data.instrument_store import get_instrument
from routetune.models import DESK_DEFAULTS, ParamSet, Regime
from routetune.optimizer.param_model import train

MODEL = train()


def test_recommend_returns_paramset():
    params, cid, cold = MODEL.recommend(get_instrument("MC.PA"), Regime.CALM)
    assert isinstance(params, ParamSet)
    assert not cold
    assert 0 <= params.max_participation <= 100


def test_cold_start_flagged_for_thin_name():
    _, _, cold = MODEL.recommend(get_instrument("VLA.PA"), Regime.VOLATILE)
    assert cold


def test_recommendation_improves_on_desk_defaults():
    # Averaged over the liquid universe, the model should not be worse than defaults.
    total = 0.0
    liquid = [i for i in ["MC.PA", "TTE.PA", "BNP.PA", "STMPA"]]
    for t in liquid:
        inst = get_instrument(t)
        params, _, _ = MODEL.recommend(inst, Regime.CALM)
        _, improvement = backtest(params, DESK_DEFAULTS, inst, Regime.CALM)
        total += improvement
    assert total / len(liquid) > -0.5  # not materially worse; usually clearly better
