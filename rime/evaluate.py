"""Leave-one-event-out evaluation and chained rollouts."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .models import make_models

TIERS = ("no_lwc", "lwc")


def rollout(model, s, step=60):
    """Chain `step`-minute predictions from the first observed thickness, feeding the
    predicted thickness back in as state. Returns (time, observed, predicted) rows."""
    valid = np.flatnonzero(~np.isnan(s.thk))
    a, last = valid[0], valid[-1]
    state, i, rows = s.thk[a], a, []
    while i + step <= last:
        f = pd.DataFrame([s.features(i, step, state)])
        state = state + float(model.predict(f)[0])
        i += step
        if not np.isnan(s.thk[i]):
            rows.append((s.time[i], s.thk[i], state))
    return pd.DataFrame(rows, columns=["time", "obs", "pred"])


def loeo(intervals: pd.DataFrame, series: dict):
    """Fit on 7 events, test on the 8th, for every tier and model."""
    scores, rolls, params = [], [], []
    events = sorted(intervals["event"].unique())
    for ev in events:
        train = intervals[intervals["event"] != ev]
        test = intervals[intervals["event"] == ev]
        assert ev not in set(train["event"])  # no leakage across events
        for tier in TIERS:
            for name, model in make_models(tier).items():
                model.fit(train)
                pred = model.predict(test)
                err = pred - test["dthk"].to_numpy()
                for h, e in pd.Series(err, index=test.index).groupby(test["h"]):
                    scores.append({"event": ev, "tier": tier, "model": name, "h": h,
                                   "rmse": float(np.sqrt(np.mean(e ** 2))),
                                   "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
                                   "n": len(e)})
                r = rollout(model, series[ev])
                r["event"], r["tier"], r["model"] = ev, tier, name
                rolls.append(r)
                if hasattr(model, "k_"):
                    params.append({"event_out": ev, "tier": tier, "model": name,
                                   "col": model.col_, "k": model.k_})
    return pd.DataFrame(scores), pd.concat(rolls, ignore_index=True), pd.DataFrame(params)


def summarise(scores: pd.DataFrame, rolls: pd.DataFrame):
    """Per-event RMSE averaged over events (each event weighted equally)."""
    s = (scores.groupby(["tier", "model", "h"])["rmse"]
         .agg(rmse_mean="mean", rmse_sd="std").reset_index())
    rr = (rolls.assign(se=(rolls["pred"] - rolls["obs"]) ** 2)
          .groupby(["tier", "model", "event"])["se"].mean().pow(0.5)
          .rename("rmse").reset_index())
    r = rr.groupby(["tier", "model"])["rmse"].agg(rmse_mean="mean", rmse_sd="std").reset_index()
    r["h"] = "rollout"
    return pd.concat([s, r], ignore_index=True), rr


def paired_tests(scores: pd.DataFrame, rollout_rmse: pd.DataFrame, ref="gbm"):
    """Wilcoxon signed-rank over the 8 held-out events, each model vs `ref`.
    With n = 8 the smallest attainable two-sided p is 0.0078."""
    out = []
    long = pd.concat([scores[["tier", "model", "h", "event", "rmse"]],
                      rollout_rmse.assign(h="rollout")], ignore_index=True)
    for (tier, h), g in long.groupby(["tier", "h"]):
        piv = g.pivot(index="event", columns="model", values="rmse")
        for m in piv.columns:
            if m == ref:
                continue
            d = piv[m] - piv[ref]
            p = wilcoxon(piv[m], piv[ref]).pvalue if (d != 0).any() else 1.0
            out.append({"tier": tier, "h": h, "model": m, "vs": ref,
                        "median_diff_mm": float(d.median()), "wins": int((d < 0).sum()),
                        "n_events": len(d), "p_wilcoxon": float(p)})
    return pd.DataFrame(out)
