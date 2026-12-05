"""Step 2.3 and 2.6: GRADE embeddings with both frozen encoders, per-day reconstruction error, domain check.

Environment: ssmcgm (torch). Run from the repository root: python scripts/02_embed_and_reconstruct.py
Imports cgm-autoencoder read-only; checkpoint hashes are checked; nothing is trained or tuned.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade_validation import config as C  # noqa: E402

sys.path.insert(0, str(C.CGM_AUTOENCODER_DIR))
from autoencoder import config as AC  # noqa: E402
from autoencoder.model import ConvAutoencoder, encode  # noqa: E402

ARCH_KEYS = ("IN_CHANNELS", "CONV_CHANNELS", "KERNEL_SIZE", "STRIDE", "PADDING", "OUTPUT_PADDING", "LATENT_DIM",
             "OUT_CHANNELS", "GL_MIN", "GL_MAX", "BIN_MINUTES", "SLOTS_PER_DAY", "MIN_OBSERVED_SLOTS", "MISSING_FILL_VALUE")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(C.HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_encoder(variant: str, device):
    spec = C.ENCODERS[variant]
    check(sha256(spec["checkpoint"]) == spec["sha256"], f"{variant} checkpoint hash differs")
    checkpoint = torch.load(spec["checkpoint"], map_location=device, weights_only=False)  # own checkpoint (cgm-autoencoder Part B)
    for key in ARCH_KEYS:
        stored = checkpoint["config"][key]
        check((tuple(stored) if isinstance(stored, list) else stored) == getattr(AC, key), f"{variant} checkpoint {key} differs")
    check((C.GL_MIN, C.GL_MAX, C.BIN_MINUTES, C.SLOTS_PER_DAY, C.MIN_OBSERVED_SLOTS) ==
          (AC.GL_MIN, AC.GL_MAX, AC.BIN_MINUTES, AC.SLOTS_PER_DAY, AC.MIN_OBSERVED_SLOTS), "GRADE day rules differ from the encoder's")
    model = ConvAutoencoder().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def summarise(group: pd.DataFrame, glucobench_mse: float, sd: float) -> dict:
    pooled = group["sse"].sum() / group["n_observed"].sum()
    low, high = group["masked_mse"].quantile(list(C.IQR_QUANTILES))
    return {"days": len(group), "participants": int(group[C.PID].nunique()), "median_masked_mse": float(group["masked_mse"].median()),
            "iqr_low": float(low), "iqr_high": float(high), "pooled_masked_mse": float(pooled),
            "rmse_mgdl": float(np.sqrt(pooled) * sd), "ratio_to_glucobench_val_mse": float(pooled / glucobench_mse)}


def main() -> None:
    torch.manual_seed(C.CV_SEEDS[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = np.load(C.DAYS_NPZ)
    x_mgdl, mask = arrays["X_mgdl"], arrays["MASK"]
    days = pd.read_csv(C.DAY_INDEX_CSV, dtype=C.READ_DTYPE)
    check(len(days) == len(x_mgdl) and (days["row"].to_numpy() == np.arange(len(days))).all(), "day index and arrays differ")
    n_days = days.groupby(C.PID).size()
    check(int(n_days.min()) >= C.MIN_VALID_DAYS, "a participant has fewer than the minimum valid days")

    recon_out = days[["row", C.PID, "arm", "date", "n_observed"]].copy()
    tables, summary = [], {"device": str(device), "encoders": {}}
    for variant in C.ENCODERS:
        model, checkpoint = load_encoder(variant, device)
        norm = checkpoint["norm_stats"]
        x_norm = np.where(mask == 1, (x_mgdl - norm["mean_mgdl"]) / norm["sd_mgdl"], AC.MISSING_FILL_VALUE).astype(np.float32)
        xt, mt = torch.tensor(x_norm, device=device), torch.tensor(mask, device=device)
        latent = encode(model, xt, mt)
        with torch.no_grad():
            recon = model.decode(latent).cpu().numpy()
        latent = latent.cpu().numpy()
        sse = ((recon - x_norm) ** 2 * mask).sum(axis=1)
        recon_out[f"masked_mse_{variant}"] = sse / mask.sum(axis=1)
        recon_out[f"rmse_mgdl_{variant}"] = np.sqrt(recon_out[f"masked_mse_{variant}"]) * norm["sd_mgdl"]

        lat = pd.DataFrame(latent).groupby(days[C.PID].to_numpy())
        emb = pd.concat([lat.mean().set_axis([f"emb_mean_{k:02d}" for k in range(C.LATENT_DIM)], axis=1),
                         lat.std(ddof=C.EMBED_SD_DDOF).set_axis([f"emb_sd_{k:02d}" for k in range(C.LATENT_DIM)], axis=1)], axis=1)
        check(emb.notna().all().all(), f"{variant} embedding has missing values")
        emb.index.name = C.PID
        emb.insert(0, "n_valid_days", n_days.loc[emb.index])
        emb.insert(0, "arm", days.groupby(C.PID)["arm"].first().loc[emb.index])
        emb.to_csv(str(C.EMBEDDINGS_CSV).format(variant=variant))

        gb = float(checkpoint["val_masked_mse"])
        view = days[[C.PID, "arm", "n_observed"]].assign(sse=sse, masked_mse=sse / mask.sum(axis=1))
        groups = {arm: view[view.arm == arm] for arm in C.ARMS}
        groups["primary_pooled"] = view[view.arm.isin(C.PRIMARY_ARMS)]
        groups["overall"] = view
        rows = {name: summarise(g, gb, norm["sd_mgdl"]) for name, g in groups.items()}
        table = pd.DataFrame(rows).T.assign(encoder=variant).rename_axis("group").reset_index()
        table["domain_shift_flag"] = table["ratio_to_glucobench_val_mse"] > C.DOMAIN_SHIFT_RATIO
        tables.append(table)
        summary["encoders"][variant] = {"checkpoint_sha256": C.ENCODERS[variant]["sha256"], "glucobench_val_masked_mse": gb,
                                        "glucobench_val_rmse_mgdl": float(np.sqrt(gb) * norm["sd_mgdl"]), "norm_stats": norm,
                                        "flagged_groups": table.loc[table.domain_shift_flag, "group"].tolist()}

    recon_out.to_csv(C.DAY_RECON_CSV, index=False)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(C.RECON_TABLE_CSV, index=False)
    summary.update({"n_participants": int(len(n_days)), "n_days": int(len(days))})
    path = C.STEP2_SUMMARY_JSON
    existing = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**existing, "embedding": summary}, indent=2, default=str))
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    for variant, s in summary["encoders"].items():
        print(f"{variant}: GlucoBench validation RMSE {s['glucobench_val_rmse_mgdl']:.2f} mg/dL; flagged groups: {s['flagged_groups'] or 'none'}")


if __name__ == "__main__":
    main()
