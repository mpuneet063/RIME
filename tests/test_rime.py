import numpy as np
import pandas as pd
import pytest

from rime import physics
from rime.dataset import EventSeries, RAW_LWC, RAW_MET, build_intervals
from rime.models import Physics


def test_no_growth_without_water_or_above_freezing():
    assert physics.increment_const(0.0, 10.0, -5.0) == 0.0
    assert physics.increment_const(0.3, 10.0, 2.0) == 0.0


def test_increment_linear_in_lwc_and_wind():
    a = physics.increment_const(0.1, 10.0, -5.0)
    assert physics.increment_const(0.2, 10.0, -5.0) == pytest.approx(2 * a)
    assert physics.increment_const(0.1, 20.0, -5.0) == pytest.approx(2 * a)


def test_macklin_density_bounds_and_trend():
    rho = physics.macklin_density(np.array([2.0, 10.0, 30.0]), np.array([-10.0, -10.0, -10.0]))
    assert np.all((rho >= 100) & (rho <= 917))
    assert rho[0] < rho[1] <= rho[2]  # denser rime at higher impact speed


def test_proxy_zero_below_threshold():
    assert physics.lwc_proxy(85.0, -5.0, rh0=90.0) == 0.0
    assert physics.lwc_proxy(100.0, -5.0, rh0=90.0) == pytest.approx(1.0)


def _toy_event(n=400, rate=0.05):
    t = pd.date_range("2019-01-01", periods=n, freq="1min")
    thk = np.arange(n) * rate
    thk[:50] = np.nan  # night
    return pd.DataFrame({"time": t, "v": 10.0, "p_kpa": 89.0, "rh": 99.0, "solar": 0.0,
                         "t": -8.0, "wdir_rel": 0.0, "thk": thk, "lwc": 0.2, "event": 1})


def test_features_only_use_the_interval():
    ev = _toy_event()
    s = EventSeries(ev)
    base = s.features(100, 60, s.thk[100])
    ev2 = ev.copy()
    ev2.loc[161:, "lwc"] = 5.0  # change the future, after t0 + h
    ev2.loc[:100, "lwc"] = 5.0  # and the past, at or before t0
    s2 = EventSeries(ev2)
    f2 = s2.features(100, 60, s2.thk[100])
    for k in ["lwc_mean", "phys_mack", "phys_const"]:
        assert f2[k] == pytest.approx(base[k])


def test_ml_inputs_exclude_target_and_state():
    assert "dthk" not in RAW_MET + RAW_LWC
    assert "thk0" not in RAW_MET + RAW_LWC


def test_physics_recovers_known_scale():
    ev = _toy_event(rate=0.0)
    s = EventSeries(ev)
    inc = s.features(100, 60, 0.0)["phys_mack"] / 60  # per minute, unit scale
    ev["thk"] = np.arange(len(ev)) * inc * 1.7
    ev.loc[:49, "thk"] = np.nan
    intervals, _ = build_intervals(ev)
    m = Physics("phys_mack").fit(intervals)
    assert m.k_ == pytest.approx(1.7, rel=1e-6)
