"""Part A: build midnight-to-midnight 15 min CGM days from the non-T1D GlucoBench sources.

Run from the project root: python -m autoencoder.prepare_glucobench
Reads the GlucoBench raw CSVs read-only and writes only to config.OUTPUT_DIR.
"""
import json
import sys

import numpy as np
import pandas as pd

from autoencoder import config as C


def load_source(source: str, file_name: str) -> tuple[pd.DataFrame, dict]:
    """Read id, time, gl; prefix ids; drop missing gl; average duplicates; clip; bin to 15 min."""
    raw = pd.read_csv(C.glucobench_raw_dir() / file_name, usecols=C.RAW_COLUMNS, dtype={"id": str})
    log = {"file": file_name, "raw_rows": len(raw), "raw_participants": int(raw["id"].nunique())}

    raw["id"] = source + C.ID_SEPARATOR + raw["id"].astype(str).str.strip()
    raw["time"] = pd.to_datetime(raw["time"], format=C.TIME_FORMAT)

    missing = raw["gl"].isna()
    log["rows_missing_gl_dropped"] = int(missing.sum())
    df = raw.loc[~missing]

    dedup = df.groupby(["id", "time"], as_index=False)["gl"].mean()
    log["duplicate_rows_averaged_away"] = len(df) - len(dedup)

    log["values_clipped_low"] = int((dedup["gl"] < C.GL_MIN).sum())
    log["values_clipped_high"] = int((dedup["gl"] > C.GL_MAX).sum())
    dedup["gl"] = dedup["gl"].clip(C.GL_MIN, C.GL_MAX)

    dedup["bin"] = dedup["time"].dt.floor(f"{C.BIN_MINUTES}min")
    binned = dedup.groupby(["id", "bin"], as_index=False)["gl"].mean()
    log["readings_after_dedup"] = len(dedup)
    log["bins_after_binning"] = len(binned)

    binned["date"] = binned["bin"].dt.normalize()
    minutes = (binned["bin"] - binned["date"]).dt.total_seconds() // 60
    binned["slot"] = (minutes // C.BIN_MINUTES).astype(int)
    binned["source"] = source
    assert binned["slot"].between(0, C.SLOTS_PER_DAY - 1).all()
    return binned[["id", "source", "date", "slot", "gl"]], log


def split_participants(day_index: pd.DataFrame) -> dict[str, str]:
    """Participant-level split, stratified by source, one generator seeded once."""
    rng = np.random.default_rng(C.SEED)
    assignment = {}
    for source in C.SOURCES:
        ids = np.array(sorted(day_index.loc[day_index["source"] == source, "participant_id"].unique()))
        n_val = int(round(C.VAL_FRACTION * len(ids)))
        assert n_val < len(ids), f"{source}: no participant left for train"
        order = rng.permutation(len(ids))
        for i, pid in enumerate(ids[order]):
            assignment[pid] = "val" if i < n_val else "train"
    return assignment


def within(observed: float, expected: float) -> bool:
    return abs(observed - expected) <= C.SANITY_TOLERANCE * expected


def main() -> int:
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, logs = [], {}
    for source, file_name in C.SOURCES.items():
        frame, log = load_source(source, file_name)
        frames.append(frame)
        logs[source] = log
    bins = pd.concat(frames, ignore_index=True)

    per_day = bins.groupby(["source", "id", "date"], as_index=False).agg(n_observed=("slot", "size"))
    keep = per_day["n_observed"] >= C.MIN_OBSERVED_SLOTS
    for source in C.SOURCES:
        in_src = per_day["source"] == source
        logs[source]["candidate_days"] = int(in_src.sum())
        logs[source]["days_dropped_low_coverage"] = int((in_src & ~keep).sum())
        logs[source]["participants_without_valid_day"] = int(
            logs[source]["raw_participants"] - per_day.loc[in_src & keep, "id"].nunique()
        )

    source_rank = {s: i for i, s in enumerate(C.SOURCES)}
    days = per_day.loc[keep].rename(columns={"id": "participant_id"})
    days = days.assign(rank=days["source"].map(source_rank)).sort_values(["rank", "participant_id", "date"])
    days = days.drop(columns="rank").reset_index(drop=True)
    days.insert(0, "row", np.arange(len(days)))

    assignment = split_participants(days)
    days["split"] = days["participant_id"].map(assignment)
    train_ids = set(days.loc[days["split"] == "train", "participant_id"])
    val_ids = set(days.loc[days["split"] == "val", "participant_id"])
    assert not train_ids & val_ids, "participant in both splits"
    for source in C.SOURCES:
        assert ((days["source"] == source) & (days["split"] == "train")).any(), f"{source} missing from train"

    x_mgdl = np.full((len(days), C.SLOTS_PER_DAY), np.nan, dtype=np.float32)
    kept_bins = bins.merge(
        days[["row", "participant_id", "date"]], left_on=["id", "date"], right_on=["participant_id", "date"]
    )
    x_mgdl[kept_bins["row"].to_numpy(), kept_bins["slot"].to_numpy()] = kept_bins["gl"].to_numpy()
    mask = (~np.isnan(x_mgdl)).astype(np.float32)
    assert (mask.sum(axis=1) == days["n_observed"].to_numpy()).all()

    train_rows = (days["split"] == "train").to_numpy()
    train_values = x_mgdl[train_rows][mask[train_rows] == 1]
    mean, sd = float(train_values.mean(dtype=np.float64)), float(train_values.std(ddof=C.SD_DDOF, dtype=np.float64))
    x_norm = np.where(mask == 1, (x_mgdl - mean) / sd, C.MISSING_FILL_VALUE).astype(np.float32)
    norm_stats = {"mean_mgdl": mean, "sd_mgdl": sd, "sd_ddof": C.SD_DDOF, "n_train_observed_values": int(train_values.size)}

    np.savez(C.DAYS_NPZ, X_norm=x_norm, MASK=mask, X_mgdl=x_mgdl)
    out_index = days[["row", "participant_id", "source", "date", "n_observed", "split"]].copy()
    out_index["date"] = out_index["date"].dt.strftime("%Y-%m-%d")
    out_index.to_csv(C.DAY_INDEX_CSV, index=False)
    C.NORM_STATS_JSON.write_text(json.dumps(norm_stats, indent=2))

    rows = []
    for source in C.SOURCES:
        d = days[days["source"] == source]
        per_pid = d.groupby("participant_id").size()
        rows.append({
            "source": source,
            "participants": int(d["participant_id"].nunique()),
            "valid_days": len(d),
            "median_days_per_participant": float(per_pid.median()),
            "train_participants": int(d.loc[d["split"] == "train", "participant_id"].nunique()),
            "val_participants": int(d.loc[d["split"] == "val", "participant_id"].nunique()),
            "train_days": int((d["split"] == "train").sum()),
            "val_days": int((d["split"] == "val").sum()),
        })
    table = pd.DataFrame(rows)
    total_participants, total_days = int(table["participants"].sum()), int(table["valid_days"].sum())

    checks = {
        "participants_within_tolerance": within(total_participants, C.EXPECTED_PARTICIPANTS),
        "days_within_tolerance": within(total_days, C.EXPECTED_DAYS),
        "no_participant_in_both_splits": True,
        "every_source_in_train": True,
    }
    source_days_within = {s: within(int(table.loc[table["source"] == s, "valid_days"].iloc[0]), e)
                          for s, e in C.EXPECTED_DAYS_BY_SOURCE.items()}
    summary = {
        "sources": C.SOURCES,
        "excluded_t1d_files": list(C.EXCLUDED_T1D_FILES),
        "settings": {"gl_min": C.GL_MIN, "gl_max": C.GL_MAX, "bin_minutes": C.BIN_MINUTES,
                     "slots_per_day": C.SLOTS_PER_DAY, "min_observed_slots": C.MIN_OBSERVED_SLOTS,
                     "seed": C.SEED, "val_fraction": C.VAL_FRACTION},
        "per_source_cleaning": logs,
        "table": rows,
        "totals": {"participants": total_participants, "valid_days": total_days,
                   "expected_participants": C.EXPECTED_PARTICIPANTS, "expected_days": C.EXPECTED_DAYS},
        "per_source_days_within_tolerance_informational": source_days_within,
        "norm_stats": norm_stats,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    C.PREP_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"\nTotal participants {total_participants} (expected about {C.EXPECTED_PARTICIPANTS}), "
          f"total valid days {total_days} (expected about {C.EXPECTED_DAYS})")
    print("Cleaning log:")
    print(pd.DataFrame(logs).T.to_string())
    print(f"Norm stats: {norm_stats}")
    print(f"Checks: {checks}; per source days within tolerance: {source_days_within}")
    if not summary["all_checks_passed"]:
        print("STOP: a Part A check failed. Do not run Part B.")
        return 1
    print("All Part A checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
