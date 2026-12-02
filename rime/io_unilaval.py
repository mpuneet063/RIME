"""Loader for the Université Laval (Eastern Canada) events in the IEA Wind Task 54
public icing event database (Zenodo record 14447171, ODbL).

Each event CSV holds 1-minute met data plus Icetek MCMS measurements:
effective liquid water content and ice thickness (read by eye from webcam
images, so it is only available in daylight).
"""
from pathlib import Path

import pandas as pd

COLUMNS = {
    "Time": "time",
    "Wind_Speed_m_per_s": "v",
    "Pressure_kPa": "p_kpa",
    "Relative_Humidity_pct": "rh",
    "Solar_Radiation_W_per_msquared": "solar",
    "Temperature_degC": "t",
    "Wind_Orientation_Relative_deg": "wdir_rel",
    "Ice_Thickness_mm": "thk",
    "Effective_LWC_g_per_mcube": "lwc",
}


def load_events(root: str | Path) -> pd.DataFrame:
    """Return all events as one tidy frame on a regular 1-minute grid.

    `root` is any folder that contains the `Eastern_Canada_Event_*.csv` files
    (searched recursively). Adds an integer `event` column.
    """
    files = sorted(Path(root).rglob("Eastern_Canada_Event_*.csv"))
    if not files:
        raise FileNotFoundError(f"No Eastern_Canada_Event_*.csv under {root}")
    frames = []
    for f in files:
        ev = int(f.stem.rsplit("_", 1)[-1])
        d = pd.read_csv(f).rename(columns=COLUMNS)
        d["time"] = pd.to_datetime(d["time"], format="%d-%b-%Y %H:%M:%S")
        d = d.set_index("time").sort_index()
        # Regular 1-minute grid; met gaps (none in the release) are short-filled,
        # thickness is never filled.
        d = d.asfreq("1min")
        met = ["v", "p_kpa", "rh", "solar", "t", "wdir_rel", "lwc"]
        d[met] = d[met].interpolate(limit=5)
        d["event"] = ev
        frames.append(d.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["lwc"] = out["lwc"].clip(lower=0)
    return out
