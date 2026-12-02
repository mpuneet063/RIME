"""Run the full Canada (Université Laval, T54) experiment.

    python scripts/run_canada.py --data data/raw/UniLaval_Eastern_Canada --out results
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rime.dataset import build_intervals  # noqa: E402
from rime.evaluate import loeo, paired_tests, summarise  # noqa: E402
from rime.io_unilaval import load_events  # noqa: E402
from rime.plots import plot_horizons, plot_rollouts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_events(args.data)
    intervals, series = build_intervals(df)
    print(f"{df['event'].nunique()} events, {len(df)} minutes, "
          f"{df['thk'].notna().sum()} thickness observations, {len(intervals)} interval samples")

    scores, rolls, params = loeo(intervals, series)
    summary, roll_rmse = summarise(scores, rolls)
    tests = paired_tests(scores, roll_rmse)

    scores.to_csv(out / "per_event_scores.csv", index=False)
    rolls.to_csv(out / "rollouts.csv", index=False)
    params.to_csv(out / "physics_params_by_fold.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)

    pd.set_option("display.width", 160)
    piv = summary.assign(cell=summary.apply(
        lambda r: f"{r.rmse_mean:.2f} ± {r.rmse_sd:.2f}", axis=1))
    print(piv.pivot_table(index=["tier", "model"], columns="h", values="cell", aggfunc="first"))
    print(tests.round(4).to_string(index=False))
    print(params.groupby(["tier", "model", "col"])["k"].agg(["mean", "std", "count"]))

    plot_horizons(summary, out / "fig_rmse_by_horizon.png")
    plot_rollouts(rolls, out / "fig_rollouts_lwc.png", tier="lwc")
    plot_rollouts(rolls, out / "fig_rollouts_no_lwc.png", tier="no_lwc")


if __name__ == "__main__":
    main()
