"""Turn the 1-minute event series into interval samples.

A sample is an origin t0 (where thickness is observed) and a horizon h. The target
is the thickness change thk(t0 + h) - thk(t0). Features summarise the met data over
(t0, t0 + h] only, i.e. a nowcast driven by observed (or perfectly forecast) weather.
The state at t0 (current thickness) is also allowed. Nothing after t0 + h is used.
"""
import numpy as np
import pandas as pd

from . import physics

RH0_GRID = (80.0, 85.0, 90.0, 95.0, 98.0)
# Current thickness (thk0) is deliberately NOT an ML input: for a cylinder the radial
# growth rate does not depend on thickness (see physics.py), and in leave-one-event-out
# tests thk0 let the models memorise each event's level (RMSE 9.4 vs 6.2 mm at 1 h).
RAW_MET = ["h", "v_mean", "t_mean", "t_min", "rh_mean", "p_mean", "solar_mean", "frz_frac"]
RAW_LWC = ["lwc_mean", "wet_frac"]


def _per_minute(ev: pd.DataFrame) -> pd.DataFrame:
    """Per-minute quantities whose interval sums define the features."""
    m = pd.DataFrame(index=ev.index)
    m["v"], m["t"], m["rh"] = ev["v"], ev["t"], ev["rh"]
    m["p"], m["solar"], m["lwc"] = ev["p_kpa"], ev["solar"], ev["lwc"]
    m["frz"] = physics.frozen(ev["t"])
    m["wet"] = (ev["lwc"] > 0).astype(float)
    m["phys_const"] = physics.increment_const(ev["lwc"], ev["v"], ev["t"])
    m["phys_mack"] = physics.increment_macklin(ev["lwc"], ev["v"], ev["t"])
    for rh0 in RH0_GRID:
        w = physics.lwc_proxy(ev["rh"], ev["t"], rh0)
        m[f"phys_proxy_{rh0:g}"] = physics.increment_macklin(w, ev["v"], ev["t"])
    return m.fillna(0.0)


class EventSeries:
    """Cumulative sums for one event so any interval summary is O(1)."""

    def __init__(self, ev: pd.DataFrame):
        ev = ev.reset_index(drop=True)
        self.event = int(ev["event"].iloc[0])
        self.time = ev["time"].to_numpy()
        self.thk = ev["thk"].to_numpy(dtype=float)
        pm = _per_minute(ev)
        self.cols = list(pm.columns)
        zero = np.zeros((1, pm.shape[1]))
        self.cs = np.vstack([zero, np.cumsum(pm.to_numpy(dtype=float), axis=0)])
        self.t_raw = ev["t"].to_numpy(dtype=float)
        self.n = len(ev)

    def _sum(self, name, i0, i1):
        j = self.cols.index(name)
        # rows i0+1 .. i1 inclusive  ->  cs[i1+1] - cs[i0+1]
        return self.cs[i1 + 1, j] - self.cs[i0 + 1, j]

    def features(self, i0: int, h: int, thk0: float) -> dict:
        i1 = i0 + h
        f = {"event": self.event, "i0": i0, "h": h, "thk0": thk0}
        for src, name in [("v", "v_mean"), ("t", "t_mean"), ("rh", "rh_mean"), ("p", "p_mean"),
                          ("solar", "solar_mean"), ("frz", "frz_frac"), ("lwc", "lwc_mean"),
                          ("wet", "wet_frac")]:
            f[name] = self._sum(src, i0, i1) / h
        f["t_min"] = float(np.nanmin(self.t_raw[i0 + 1:i1 + 1]))
        for c in self.cols:
            if c.startswith("phys_"):
                f[c] = self._sum(c, i0, i1)
        return f


def build_intervals(df: pd.DataFrame, horizons=(60, 120, 180), origin_step=10):
    """All (origin, horizon) pairs with observed thickness at both ends."""
    rows, series = [], {}
    for ev_id, ev in df.groupby("event", sort=True):
        s = EventSeries(ev)
        series[ev_id] = s
        valid = np.flatnonzero(~np.isnan(s.thk))
        for i0 in valid[::origin_step]:
            for h in horizons:
                i1 = i0 + h
                if i1 < s.n and not np.isnan(s.thk[i1]):
                    f = s.features(i0, h, s.thk[i0])
                    f["dthk"] = s.thk[i1] - s.thk[i0]
                    rows.append(f)
    return pd.DataFrame(rows), series
