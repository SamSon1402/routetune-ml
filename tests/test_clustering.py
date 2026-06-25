"""Clustering should group liquid names and route cold names to a centroid."""
from routetune.clustering.instrument_cluster import InstrumentClusterer
from routetune.data.instrument_store import UNIVERSE, get_instrument


def test_fit_predict_stable():
    c = InstrumentClusterer(n_clusters=3).fit(UNIVERSE)
    a = c.predict(get_instrument("MC.PA"))
    b = c.predict(get_instrument("MC.PA"))
    assert a == b


def test_cold_instrument_gets_a_cluster():
    c = InstrumentClusterer(n_clusters=3).fit(UNIVERSE)
    vla = get_instrument("VLA.PA")
    assert vla.is_cold
    assert 0 <= c.predict(vla) < 3
