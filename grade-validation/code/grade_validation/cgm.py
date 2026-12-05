"""Shared GRADE CGM helpers: Paper 1 modules at 15 min sampling (in memory only) and the clock-binned long frame.

Same rules as scripts/01 (clip 40 to 400 mg/dL, floor-15 clock bins, regular grid with NaN where empty,
timestamps UTC-labelled so Paper 1's time zone step is a no-op). Requires the paper1-cgm environment.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cgmprofiles import cgm_features as cf
from cgmprofiles import io
from cgmprofiles import windows as wn

from . import config as C


def configure_15min() -> float:
    """Point Paper 1's feature and window modules at 15 min sampling; returns the MAGE sine check."""
    features = copy.copy(cf.CFG)
    features.sampling_min = C.SAMPLING_MIN
    features.mage_short_ma = C.MAGE_SHORT_MA
    features.mage_long_ma = C.MAGE_LONG_MA
    features.min_readings_full = C.MIN_READINGS_FULL
    cf.CFG = features
    cf.READINGS_PER_HOUR = C.MINUTES_PER_HOUR // C.SAMPLING_MIN
    cf.EXPECTED_READINGS_48H = int(cf.CGM_CFG.windows[cf.WINDOW_48H]) * cf.READINGS_PER_HOUR
    cf.MAX_MISSING_ROWS_INTERPOLATED = features.max_interpolation_gap_min // C.SAMPLING_MIN - 1
    cf.MIN_RUN_READINGS = features.min_run_h * cf.READINGS_PER_HOUR
    wn.READINGS_PER_HOUR = cf.READINGS_PER_HOUR
    sine = cf.mage_sine_check()
    if abs(sine - C.MAGE_SINE_EXPECTED) >= C.MAGE_SINE_TOLERANCE:
        raise SystemExit(f"Stop: MAGE sine check at 15 min gave {sine}")
    return sine


def long_frame(ids: list[str]) -> pd.DataFrame:
    """CGM rows for the given participants on a regular 15 min clock grid, with Paper 1's column names."""
    cgm = pq.read_table(C.READINGS_PARQUET, columns=[C.PID, "ts", "glucose"]).to_pandas()
    cgm[C.PID] = cgm[C.PID].astype(str)
    cgm = cgm[cgm[C.PID].isin(set(ids))]
    bins = pd.DataFrame({C.PID: cgm[C.PID], "bin": cgm["ts"].dt.tz_localize(None).dt.floor(f"{C.BIN_MINUTES}min"),
                         "gl": cgm["glucose"].clip(C.GL_MIN, C.GL_MAX)})
    bins = bins.groupby([C.PID, "bin"], as_index=False)["gl"].mean().sort_values([C.PID, "bin"])
    frames = []
    for pid, group in bins.groupby(C.PID, sort=False):
        start = group["bin"].iloc[0]
        index = ((group["bin"] - start).dt.total_seconds() // C.SECONDS_PER_MINUTE // C.SAMPLING_MIN).astype(int).to_numpy()
        values = np.full(index.max() + 1, np.nan)
        values[index] = group["gl"].to_numpy()
        steps = np.arange(len(values))
        frames.append(pd.DataFrame({io.PID: pid,
                                    io.TIMESTAMP: (start + pd.to_timedelta(steps * C.SAMPLING_MIN, unit="min")).tz_localize(C.TIMEZONE_NO_CONVERSION),
                                    io.GLUCOSE: values, "elapsed_h": steps * C.SAMPLING_MIN / C.MINUTES_PER_HOUR}))
    out = pd.concat(frames, ignore_index=True)
    order = {pid: i for i, pid in enumerate(ids)}
    return out.sort_values([io.PID, "elapsed_h"], key=lambda s: s.map(order) if s.name == io.PID else s).reset_index(drop=True)
