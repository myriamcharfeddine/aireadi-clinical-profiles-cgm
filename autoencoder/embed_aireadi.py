"""Embed AI-READI participants with the two frozen GlucoBench encoders. No downstream modeling.

Run from the project root: python -m autoencoder.embed_aireadi
Reads only participant ID, CGM timestamp and glucose, time zone and study group from the AI-READI
parquet, plus participant ID and split from the split file (both read-only). Never reads profile
labels, clinical targets or handcrafted features. Never trains or fine-tunes an encoder.
Writes only to config.AIREADI_OUTPUT_DIR (gitignored). Exit code 1 means DOMAIN SHIFT was flagged.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from autoencoder import config as C
from autoencoder.train_autoencoder import style_axis  # also sets the deterministic CUDA workspace

import matplotlib.pyplot as plt  # noqa: E402  (backend set by train_autoencoder)
import seaborn as sns  # noqa: E402
import torch  # noqa: E402

from autoencoder.model import ConvAutoencoder, encode  # noqa: E402

PID, STRATUM = C.AIREADI_COL_PID, "glycemic_stratum"
MEAN_COLS = [f"emb_mean_{k:02d}" for k in range(C.LATENT_DIM)]
SD_COLS = [f"emb_sd_{k:02d}" for k in range(C.LATENT_DIM)]
ARCH_KEYS = ("IN_CHANNELS", "CONV_CHANNELS", "KERNEL_SIZE", "STRIDE", "PADDING", "OUTPUT_PADDING", "LATENT_DIM",
             "OUT_CHANNELS", "GL_MIN", "GL_MAX", "BIN_MINUTES", "SLOTS_PER_DAY", "MIN_OBSERVED_SLOTS",
             "MISSING_FILL_VALUE")


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(C.HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def show(count: int) -> str:
    """Printed counts follow the paper1 small-cell policy; exact values stay in the local summary."""
    return f"<{C.SMALL_CELL_MAX + 1}" if 1 <= count <= C.SMALL_CELL_MAX else str(count)


def load_cohort(data_dir) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    parquet = data_dir / C.AIREADI_PARQUET
    parquet_sha = sha256(parquet)
    assert parquet_sha == C.AIREADI_PARQUET_SHA256, "AI-READI parquet hash differs from paper1 config"
    split = pd.read_csv(data_dir / C.AIREADI_SPLIT, usecols=[PID], dtype={PID: str})
    columns = [PID, C.AIREADI_COL_TIME, C.AIREADI_COL_GLUCOSE, C.AIREADI_COL_TIMEZONE, C.AIREADI_COL_STUDY_GROUP]
    table = pq.read_table(parquet, columns=columns).to_pandas()
    table[PID] = table[PID].astype(str)
    table = table[table[PID].isin(set(split[PID]))]

    static_cols = [C.AIREADI_COL_TIMEZONE, C.AIREADI_COL_STUDY_GROUP]
    assert (table.groupby(PID)[static_cols].nunique(dropna=False) <= 1).all().all(), "static column varies"
    static = table.groupby(PID)[static_cols].first()
    static[STRATUM] = static[C.AIREADI_COL_STUDY_GROUP].map(C.AIREADI_STUDY_GROUP_TO_STRATUM)
    assert static[STRATUM].notna().all(), "unmapped study group"
    cohort_n = static[STRATUM].value_counts().reindex(C.AIREADI_STRATA, fill_value=0).astype(int).to_dict()
    info = {"parquet_sha256": parquet_sha, "split_participants": len(split),
            "split_participants_without_cgm_rows": int(len(set(split[PID]) - set(static.index))),
            "cohort_n_by_stratum": cohort_n,
            "cohort_matches_paper1": cohort_n == C.AIREADI_EXPECTED_STRATUM_N}
    return table, static, info


def build_days(table: pd.DataFrame, static: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Clip, convert to each participant's local wall clock, bin to 15 min, cut calendar days."""
    rows_in = len(table)
    table = table.dropna(subset=[C.AIREADI_COL_GLUCOSE])
    gl = table[C.AIREADI_COL_GLUCOSE]
    log = {"cgm_rows": rows_in, "rows_missing_glucose_dropped": rows_in - len(table),
           "values_clipped_low": int((gl < C.GL_MIN).sum()), "values_clipped_high": int((gl > C.GL_MAX).sum())}
    tz = table[PID].map(static[C.AIREADI_COL_TIMEZONE])
    local = pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns]")
    for zone in tz.unique():
        rows = tz == zone
        local[rows] = table.loc[rows, C.AIREADI_COL_TIME].dt.tz_convert(zone).dt.tz_localize(None).astype("datetime64[ns]")
    log["readings_by_timezone"] = tz.value_counts().to_dict()
    log["readings_sharing_a_local_time_dst_fall_back"] = int(pd.DataFrame({"p": table[PID], "t": local}).duplicated().sum())

    frame = pd.DataFrame({PID: table[PID].to_numpy(), "gl": gl.clip(C.GL_MIN, C.GL_MAX).to_numpy(),
                          "bin": local.dt.floor(f"{C.BIN_MINUTES}min").to_numpy()})
    bins = frame.groupby([PID, "bin"], as_index=False)["gl"].mean()
    bins["date"] = bins["bin"].dt.normalize()
    bins["slot"] = ((bins["bin"] - bins["date"]).dt.total_seconds() // 60 // C.BIN_MINUTES).astype(int)
    assert bins["slot"].between(0, C.SLOTS_PER_DAY - 1).all()

    per_day = bins.groupby([PID, "date"], as_index=False).agg(n_observed=("slot", "size"))
    log["candidate_days"] = len(per_day)
    days = per_day[per_day["n_observed"] >= C.MIN_OBSERVED_SLOTS].sort_values([PID, "date"]).reset_index(drop=True)
    log["days_dropped_low_coverage"] = len(per_day) - len(days)
    days["row"] = np.arange(len(days))
    x_mgdl = np.full((len(days), C.SLOTS_PER_DAY), np.nan, dtype=np.float32)
    kept = bins.merge(days[[PID, "date", "row"]], on=[PID, "date"])
    x_mgdl[kept["row"].to_numpy(), kept["slot"].to_numpy()] = kept["gl"].to_numpy()
    days[STRATUM] = days[PID].map(static[STRATUM])
    return days, x_mgdl, log


def load_encoder(variant: str, device) -> tuple[ConvAutoencoder, dict, str]:
    path = C.variant_path(C.CHECKPOINT_PATH, variant)
    checkpoint = torch.load(path, map_location=device, weights_only=False)  # own checkpoint, written by Part B
    for key in ARCH_KEYS:
        stored = checkpoint["config"][key]
        stored = tuple(stored) if isinstance(stored, list) else stored
        assert stored == getattr(C, key), f"{variant} checkpoint {key} differs from config"
    model = ConvAutoencoder().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, sha256(path)


def recon_rows(group: pd.DataFrame, glucobench_mse: float, sd: float) -> dict:
    sse, n_obs = group["sse"].sum(), group["n_observed"].sum()
    pooled = sse / n_obs
    q_low, q_high = group["masked_mse"].quantile(list(C.IQR_QUANTILES))
    return {"days": len(group), "participants": int(group[PID].nunique()),
            "median_masked_mse": float(group["masked_mse"].median()), "iqr_low": float(q_low), "iqr_high": float(q_high),
            "pooled_masked_mse": float(pooled), "rmse_mgdl": float(np.sqrt(pooled) * sd),
            "ratio_to_glucobench_val_mse": float(pooled / glucobench_mse)}


def plot_rmse(day_table: pd.DataFrame, reference: dict) -> None:
    long = pd.concat([pd.DataFrame({"Encoder": C.ENCODER_DISPLAY[v], STRATUM: day_table[STRATUM], "rmse": day_table[f"rmse_mgdl_{v}"]})
                      for v in C.VARIANTS])
    long["Stratum"] = long[STRATUM].map(C.STRATUM_DISPLAY)
    order = [C.STRATUM_DISPLAY[s] for s in C.AIREADI_STRATA]
    fig, ax = plt.subplots(figsize=C.AIREADI_RMSE_FIGSIZE)
    sns.boxplot(data=long, x="Stratum", y="rmse", hue="Encoder", order=order, palette={C.ENCODER_DISPLAY[v]: c for v, c in C.COLOR_ENCODER.items()},
                showfliers=False, width=C.BOX_WIDTH, ax=ax)
    for variant, rmse in reference.items():
        ax.axhline(rmse, color=C.COLOR_ENCODER[variant], ls=C.REFERENCE_LINESTYLE, lw=C.FIG_FRAME_LINEWIDTH,
                   label=f"GlucoBench validation, {C.ENCODER_DISPLAY[variant].lower()}")
    ax.set_xlabel("Glycemic stratum")
    ax.set_ylabel("Per-day RMSE (mg/dL)")
    ax.set_title("Reconstruction error on AI-READI days by stratum", fontweight=C.FIG_TITLE_WEIGHT)
    ax.legend(frameon=True)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(C.AIREADI_RMSE_FIG, dpi=C.FIG_DPI, facecolor="white")
    plt.close(fig)


def plot_examples(day_table: pd.DataFrame, x_mgdl: np.ndarray, mask: np.ndarray, recon_mgdl: np.ndarray) -> None:
    rng = np.random.default_rng(C.SEED)
    hours = np.arange(C.SLOTS_PER_DAY) * C.BIN_MINUTES / C.MINUTES_PER_HOUR
    fig, axes = plt.subplots(*C.AIREADI_EXAMPLE_GRID, figsize=C.AIREADI_EXAMPLE_FIGSIZE, sharex=True, sharey=True)
    for ax, stratum in zip(axes.flat, C.AIREADI_STRATA):
        i = int(rng.choice(day_table.index[day_table[STRATUM] == stratum]))
        ax.plot(hours, x_mgdl[i], color=C.COLOR_OBSERVED, lw=C.LINE_WIDTH, label="Observed")
        ax.plot(hours, recon_mgdl[i], color=C.COLOR_RECON, lw=C.LINE_WIDTH, marker="o", ms=C.RECON_MARKER_SIZE,
                label="Reconstructed")
        ax.set_title(f"{C.STRATUM_DISPLAY[stratum]} day, RMSE {day_table.loc[i, 'rmse_mgdl_primary']:.1f} mg/dL",
                     fontweight=C.FIG_TITLE_WEIGHT)
        ax.set_xticks(np.arange(0, C.MINUTES_PER_DAY // C.MINUTES_PER_HOUR + 1, C.X_TICK_STEP_H))
        style_axis(ax)
    for ax in axes[-1]:
        ax.set_xlabel(C.AIREADI_X_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(C.RECON_Y_LABEL)
    axes.flat[0].legend(frameon=True)
    fig.suptitle("Observed and reconstructed AI-READI glucose, primary encoder", fontweight=C.FIG_TITLE_WEIGHT)
    fig.tight_layout()
    fig.savefig(C.AIREADI_EXAMPLES_FIG, dpi=C.FIG_DPI, facecolor="white")
    plt.close(fig)


def main() -> int:
    data_dir = C.Path(os.environ.get(C.AIREADI_DATA_ENV, C.AIREADI_DATA_DIR_DEFAULT))
    C.AIREADI_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    table, static, cohort_info = load_cohort(data_dir)
    days, x_mgdl, prep_log = build_days(table, static)
    del table
    n_days = days.groupby(PID).size()
    included = n_days[n_days >= C.MIN_VALID_DAYS].index
    counts = pd.DataFrame({
        "cohort": static[STRATUM].value_counts(),
        "with_any_valid_day": static.loc[n_days.index, STRATUM].value_counts(),
        "included": static.loc[included, STRATUM].value_counts(),
    }).reindex(list(C.AIREADI_STRATA)).fillna(0).astype(int)
    counts["excluded_fewer_than_min_days"] = counts["cohort"] - counts["included"]
    counts["excluded_no_valid_day"] = counts["cohort"] - counts["with_any_valid_day"]

    keep = days[PID].isin(included).to_numpy()
    days, x_mgdl = days.loc[keep].reset_index(drop=True), x_mgdl[keep]
    mask = (~np.isnan(x_mgdl)).astype(np.float32)
    obs = np.where(mask == 1, x_mgdl, 0.0)
    participant_mean = pd.Series(obs.sum(axis=1), index=days.index).groupby(days[PID]).sum() / \
        pd.Series(mask.sum(axis=1), index=days.index).groupby(days[PID]).sum()

    summaries, recon_tables, recon_primary = {}, [], None
    for variant in C.VARIANTS:
        model, checkpoint, ck_sha = load_encoder(variant, device)
        norm = checkpoint["norm_stats"]
        x_norm = np.where(mask == 1, (x_mgdl - norm["mean_mgdl"]) / norm["sd_mgdl"], C.MISSING_FILL_VALUE).astype(np.float32)
        xt, mt = torch.tensor(x_norm, device=device), torch.tensor(mask, device=device)
        latent = encode(model, xt, mt)
        with torch.no_grad():
            recon = model.decode(latent).cpu().numpy()
        latent = latent.cpu().numpy()
        sse = ((recon - x_norm) ** 2 * mask).sum(axis=1)
        days[f"sse_{variant}"] = sse
        days[f"masked_mse_{variant}"] = sse / mask.sum(axis=1)
        days[f"rmse_mgdl_{variant}"] = np.sqrt(days[f"masked_mse_{variant}"]) * norm["sd_mgdl"]
        if variant == C.PRIMARY_VARIANT:
            recon_primary = recon * norm["sd_mgdl"] + norm["mean_mgdl"]

        lat = pd.DataFrame(latent, columns=range(C.LATENT_DIM)).groupby(days[PID].to_numpy())
        emb = pd.concat([lat.mean().set_axis(MEAN_COLS, axis=1), lat.std(ddof=C.EMBED_SD_DDOF).set_axis(SD_COLS, axis=1)], axis=1)
        emb.insert(0, "n_valid_days", n_days.loc[emb.index])
        emb.insert(0, STRATUM, static.loc[emb.index, STRATUM])
        emb.index.name = PID
        emb = emb.loc[sorted(emb.index, key=lambda p: (C.AIREADI_STRATA.index(static.loc[p, STRATUM]), p))]
        assert emb[MEAN_COLS + SD_COLS].notna().all().all()
        emb.to_csv(C.embeddings_path(variant))

        gb_mse = float(checkpoint["val_masked_mse"])
        view = days.rename(columns={f"sse_{variant}": "sse", f"masked_mse_{variant}": "masked_mse"})
        rows = {s: recon_rows(view[view[STRATUM] == s], gb_mse, norm["sd_mgdl"]) for s in C.AIREADI_STRATA}
        rows["overall"] = recon_rows(view, gb_mse, norm["sd_mgdl"])
        recon_tables.append(pd.DataFrame(rows).T.assign(encoder=variant).rename_axis("stratum").reset_index())

        rho = emb[MEAN_COLS].corrwith(participant_mean.loc[emb.index], method="spearman")
        overall_ratio = rows["overall"]["ratio_to_glucobench_val_mse"]
        summaries[variant] = {
            "checkpoint": C.variant_path(C.CHECKPOINT_PATH, variant).name, "checkpoint_sha256": ck_sha,
            "glucobench_val_masked_mse": gb_mse, "glucobench_val_rmse_mgdl": float(np.sqrt(gb_mse) * norm["sd_mgdl"]),
            "norm_stats_used": norm,
            "overall_ratio_to_glucobench_val_mse": overall_ratio,
            "domain_shift": bool(overall_ratio > C.DOMAIN_SHIFT_RATIO),
            "spearman_emb_mean_vs_mean_glucose": {"max_abs_rho": float(rho.abs().max()),
                                                  "dim_of_max": rho.abs().idxmax(),
                                                  "n_dims_abs_rho_above_threshold": int((rho.abs() > C.HIGH_CORRELATION).sum()),
                                                  "threshold": C.HIGH_CORRELATION},
        }

    recon_table = pd.concat(recon_tables, ignore_index=True)
    recon_table.to_csv(C.AIREADI_RECON_TABLE_CSV, index=False)
    day_cols = [PID, STRATUM, "date", "n_observed"] + [f"{m}_{v}" for v in C.VARIANTS for m in ("masked_mse", "rmse_mgdl")]
    out_days = days[day_cols].copy()
    out_days["date"] = out_days["date"].dt.strftime("%Y-%m-%d")
    out_days.to_csv(C.AIREADI_DAYS_CSV, index=False)

    summary = {
        "data_dir": str(data_dir), "parquet": C.AIREADI_PARQUET, "split_file": C.AIREADI_SPLIT, **cohort_info,
        "columns_read": [PID, C.AIREADI_COL_TIME, C.AIREADI_COL_GLUCOSE, C.AIREADI_COL_TIMEZONE, C.AIREADI_COL_STUDY_GROUP],
        "timezone_handling": "timestamp_local is stored tz-aware (America/Los_Angeles); each participant's rows are "
                             "converted to that participant's own timezone column and made naive, so days are "
                             "midnight to midnight on the participant's local wall clock (same rule as paper1). "
                             "On DST fall-back days the repeated hour falls into the same 15 min bins and is averaged.",
        "preprocessing_log": prep_log,
        "counts_by_stratum": counts.to_dict(orient="index"),
        "min_valid_days": C.MIN_VALID_DAYS, "n_included_participants": int(len(included)), "n_included_days": len(days),
        "reconstruction_note": "Masked MSE in each encoder's normalized units; pooled over observed slots for the ratio, "
                               "days of included participants only.",
        "encoders": summaries,
        "domain_shift_flag_primary": summaries[C.PRIMARY_VARIANT]["domain_shift"],
    }
    C.AIREADI_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, default=str))

    sns.set_theme(style="whitegrid", rc={"font.family": C.FIG_FONT_FAMILY, "axes.facecolor": "white",
                                         "figure.facecolor": "white"})
    plot_rmse(days, {v: s["glucobench_val_rmse_mgdl"] for v, s in summaries.items()})
    plot_examples(days, x_mgdl, mask, recon_primary)

    printable = counts.apply(lambda col: col.map(show))
    print("Counts by stratum (1 to 4 shown as <5):\n" + printable.to_string())
    print(f"Included: {len(included)} participants, {len(days)} days")
    print("Preprocessing:", json.dumps(prep_log, default=str))
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print(recon_table.to_string(index=False))
    for variant, s in summaries.items():
        print(variant, json.dumps(s["spearman_emb_mean_vs_mean_glucose"]),
              f"overall ratio {s['overall_ratio_to_glucobench_val_mse']:.2f}")
    flagged = [v for v, s in summaries.items() if s["domain_shift"]]
    if flagged:
        print(f"DOMAIN SHIFT: overall AI-READI masked MSE is more than {C.DOMAIN_SHIFT_RATIO:g} times the "
              f"GlucoBench validation MSE for: {', '.join(flagged)}. Nothing was retuned.")
        return 1
    print("No domain shift flag: overall ratio at or below the threshold for both encoders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
