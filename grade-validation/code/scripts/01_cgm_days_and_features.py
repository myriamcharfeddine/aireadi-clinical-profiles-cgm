"""Step 2.1 and 2.2: CGM rules, valid days and the Paper 1 handcrafted features at 15 min sampling.

Environment: paper1-cgm (imports cgmprofiles read-only). Run from the repository root:
    python scripts/01_cgm_days_and_features.py
Reads grade/ read-only (hashes checked against grade_work/MANIFEST.txt); writes only to grade_work/.
"""
from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade_validation import config as C  # noqa: E402
from cgmprofiles import cgm_features as cf  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def verify_manifest() -> None:
    lines = [l.split() for l in C.MANIFEST.read_text().splitlines() if len(l.split()) == 2 and len(l.split()[0]) == 64]
    for digest, name in lines:
        path = C.GRADE_DIR.parent / name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{name} differs from MANIFEST.txt")


def configure_features() -> None:
    """Point Paper 1's feature module at 15 min sampling without editing it (in-memory overrides only)."""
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
    sine = cf.mage_sine_check()
    check(abs(sine - C.MAGE_SINE_EXPECTED) < C.MAGE_SINE_TOLERANCE, f"MAGE sine check at 15 min gave {sine}")
    print(f"feature module at 15 min: readings/h {cf.READINGS_PER_HOUR}, max interpolated rows {cf.MAX_MISSING_ROWS_INTERPOLATED}, "
          f"min run {cf.MIN_RUN_READINGS} readings, MAGE windows {C.MAGE_SHORT_MA}/{C.MAGE_LONG_MA}, sine check {sine:.2f}")


def regular_grid(group: pd.DataFrame) -> pd.DataFrame:
    """One participant's 15 min clock bins on a regular grid from first to last bin, NaN where empty.

    Bins are the same floor-15 clock bins used for the days, so readings re-phased after a sensor gap stay aligned.
    Timestamps get the UTC label back so Paper 1's time zone step is a no-op (TIMEZONE_NO_CONVERSION).
    """
    start = group["bin"].iloc[0]
    index = ((group["bin"] - start).dt.total_seconds() // C.SECONDS_PER_MINUTE // C.SAMPLING_MIN).astype(int).to_numpy()
    values = np.full(index.max() + 1, np.nan)
    values[index] = group["gl"].to_numpy()
    stamps = (start + pd.to_timedelta(np.arange(len(values)) * C.SAMPLING_MIN, unit="min")).tz_localize(C.TIMEZONE_NO_CONVERSION)
    return pd.DataFrame({cf.TIMESTAMP: stamps, cf.GLUCOSE: values,
                         "elapsed_h": np.arange(len(values)) * C.SAMPLING_MIN / C.MINUTES_PER_HOUR})


def main() -> None:
    verify_manifest()
    configure_features()
    part = pd.read_csv(C.PARTICIPANT_CSV, dtype=C.READ_DTYPE)
    arm = part.set_index(C.PID)[C.ARM]
    cgm = pq.read_table(C.READINGS_PARQUET, columns=[C.PID, "ts", "glucose"]).to_pandas()
    cgm[C.PID] = cgm[C.PID].astype(str)
    cgm = cgm.sort_values([C.PID, "ts"]).reset_index(drop=True)
    cgm["glucose"] = cgm["glucose"].clip(C.GL_MIN, C.GL_MAX)

    # valid days on local wall-clock time (stored UTC-labelled: dropping the label keeps the local clock)
    local = cgm["ts"].dt.tz_localize(None)
    bins = pd.DataFrame({C.PID: cgm[C.PID], "bin": local.dt.floor(f"{C.BIN_MINUTES}min"), "gl": cgm["glucose"]})
    bins = bins.groupby([C.PID, "bin"], as_index=False)["gl"].mean()
    bins["date"] = bins["bin"].dt.normalize()
    bins["slot"] = ((bins["bin"] - bins["date"]).dt.total_seconds() // C.SECONDS_PER_MINUTE // C.BIN_MINUTES).astype(int)
    check(bins["slot"].between(0, C.SLOTS_PER_DAY - 1).all(), "slot out of range")
    per_day = bins.groupby([C.PID, "date"], as_index=False).agg(n_observed=("slot", "size"))
    valid = per_day[per_day["n_observed"] >= C.MIN_OBSERVED_SLOTS]
    n_valid = valid.groupby(C.PID).size()
    eligible = n_valid[n_valid >= C.MIN_VALID_DAYS].index

    cgm_ids = part.loc[part["has_cgm"], C.PID]
    stages = {"randomized": part[C.PID], "has_cgm": cgm_ids, "with_any_valid_day": pd.Index(n_valid.index),
              f"with_{C.MIN_VALID_DAYS}_or_more_valid_days": pd.Index(eligible)}
    counts = pd.DataFrame({stage: arm.loc[list(ids)].value_counts().reindex(C.ARMS, fill_value=0) for stage, ids in stages.items()}).T
    counts["primary_pooled"] = counts[list(C.PRIMARY_ARMS)].sum(axis=1)
    counts["all"] = counts[list(C.ARMS)].sum(axis=1)

    days = valid[valid[C.PID].isin(eligible)].sort_values([C.PID, "date"]).reset_index(drop=True)
    days["row"] = np.arange(len(days))
    x_mgdl = np.full((len(days), C.SLOTS_PER_DAY), np.nan, dtype=np.float32)
    kept = bins.merge(days[[C.PID, "date", "row"]], on=[C.PID, "date"])
    x_mgdl[kept["row"].to_numpy(), kept["slot"].to_numpy()] = kept["gl"].to_numpy()
    mask = (~np.isnan(x_mgdl)).astype(np.float32)
    check((mask.sum(axis=1) == days["n_observed"].to_numpy()).all(), "day mask does not match observed slots")
    np.savez(C.DAYS_NPZ, X_mgdl=x_mgdl, MASK=mask)
    out_days = days.assign(arm=days[C.PID].map(arm), date=days["date"].dt.strftime("%Y-%m-%d"))
    out_days[["row", C.PID, "arm", "date", "n_observed"]].to_csv(C.DAY_INDEX_CSV, index=False)

    # handcrafted features over the full clipped record of each eligible participant (Paper 1 window_full),
    # on the clock-aligned 15 min bins
    rows = []
    for pid, group in bins[bins[C.PID].isin(eligible)].groupby(C.PID, sort=True):
        rows.append({C.PID: pid, **cf.participant_features(regular_grid(group), C.TIMEZONE_NO_CONVERSION, C.FEATURE_WINDOW,
                                                           min_readings_full=C.MIN_READINGS_FULL)})
    features = pd.DataFrame(rows)
    features.insert(1, "arm", features[C.PID].map(arm))
    features.insert(2, "n_valid_days", features[C.PID].map(n_valid))
    features.to_csv(C.FEATURES_CSV, index=False)
    counts.loc["passes_feature_coverage_floor"] = features.groupby("arm")["passes_coverage"].sum().reindex(C.ARMS, fill_value=0).tolist() + \
        [int(features.loc[features.arm.isin(C.PRIMARY_ARMS), "passes_coverage"].sum()), int(features["passes_coverage"].sum())]
    counts.to_csv(C.FILTER_COUNTS_CSV)

    scalar = cf.extended_scalar_features(C.FEATURE_WINDOW)
    print(counts.to_string())
    print(f"valid days of eligible participants: {len(days)}; per participant median {n_valid.loc[eligible].median():.0f}")
    print("feature missingness:", features[scalar + cf.profile_columns()].isna().sum()[lambda s: s > 0].to_dict() or "none")
    print("feature medians:", features[scalar].median().round(3).to_dict())


if __name__ == "__main__":
    main()
