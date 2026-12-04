"""Part B: train the pre-registered autoencoder on GlucoBench days and make its figures.

Run from the project root:
    python -m autoencoder.train_autoencoder --variant primary
    python -m autoencoder.train_autoencoder --variant hallbroll
Exit code 1 means a stop condition was hit; read the printed reason and train_summary*.json.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

from autoencoder import config as C

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", C.CUBLAS_WORKSPACE_CONFIG)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402

from autoencoder.model import ConvAutoencoder, count_parameters, masked_sq_error_sum, stack_inputs  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def load_variant_data(variant: str) -> dict:
    """Load Part A outputs and restrict to the variant's sources; recompute normalization if needed."""
    summary = json.loads(C.PREP_SUMMARY_JSON.read_text())
    if not summary["all_checks_passed"]:
        raise SystemExit("STOP: Part A checks did not pass; not training.")
    arrays = np.load(C.DAYS_NPZ)
    index = pd.read_csv(C.DAY_INDEX_CSV)
    keep = index["source"].isin(C.VARIANTS[variant]["sources"]).to_numpy()
    index = index.loc[keep].reset_index(drop=True)
    x_mgdl, mask = arrays["X_mgdl"][keep], arrays["MASK"][keep]
    train = (index["split"] == "train").to_numpy()

    if variant == C.PRIMARY_VARIANT:
        norm = json.loads(C.NORM_STATS_JSON.read_text())
        x_norm = arrays["X_norm"][keep]
    else:
        values = x_mgdl[train][mask[train] == 1]
        norm = {"mean_mgdl": float(values.mean(dtype=np.float64)),
                "sd_mgdl": float(values.std(ddof=C.SD_DDOF, dtype=np.float64)),
                "sd_ddof": C.SD_DDOF, "n_train_observed_values": int(values.size)}
        x_norm = np.where(mask == 1, (x_mgdl - norm["mean_mgdl"]) / norm["sd_mgdl"], C.MISSING_FILL_VALUE).astype(np.float32)

    train_ids = set(index.loc[train, "participant_id"])
    val_ids = set(index.loc[~train, "participant_id"])
    assert not train_ids & val_ids, "participant in both splits"
    return {"index": index, "x_norm": x_norm, "mask": mask, "x_mgdl": x_mgdl, "train": train, "norm": norm}


def epoch_pass(model, x, m, batches, optimizer=None) -> float:
    """One pass over the given batches; returns masked MSE pooled over all observed slots."""
    training = optimizer is not None
    model.train(training)
    sse_total, n_total = 0.0, 0.0
    with torch.set_grad_enabled(training):
        for idx in batches:
            xb, mb = x[idx], m[idx]
            sse, n = masked_sq_error_sum(model(stack_inputs(xb, mb)), xb, mb)
            if training:
                optimizer.zero_grad()
                (sse / n).backward()
                optimizer.step()
            sse_total += sse.item()
            n_total += n.item()
    return sse_total / n_total


def trivial_baseline_mse(x_norm: np.ndarray, mask: np.ndarray) -> float:
    """Each day reconstructed as its own observed mean, pooled masked MSE in normalized units."""
    day_mean = (x_norm * mask).sum(axis=1, keepdims=True) / mask.sum(axis=1, keepdims=True)
    return float(((x_norm - day_mean) ** 2 * mask).sum() / mask.sum())


def style_axis(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(C.COLOR_AXIS_FRAME)
        spine.set_linewidth(C.FIG_FRAME_LINEWIDTH)


def plot_loss_curve(log: pd.DataFrame, best_epoch: int, variant: str) -> None:
    fig, ax = plt.subplots(figsize=C.LOSS_FIGSIZE)
    ax.plot(log["epoch"], log["train_masked_mse"], color=C.COLOR_TRAIN_LOSS, lw=C.LINE_WIDTH, label="Train")
    ax.plot(log["epoch"], log["val_masked_mse"], color=C.COLOR_VAL_LOSS, lw=C.LINE_WIDTH, label="Validation")
    best_val = log.loc[log["epoch"] == best_epoch, "val_masked_mse"].iloc[0]
    ax.axvline(best_epoch, color=C.COLOR_VAL_LOSS, ls=C.BEST_EPOCH_LINESTYLE, lw=C.FIG_FRAME_LINEWIDTH,
               label=f"Best epoch ({best_epoch})")
    ax.plot([best_epoch], [best_val], "o", color=C.COLOR_VAL_LOSS)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked MSE (normalized units)")
    ax.set_title(f"Autoencoder training loss, {C.VARIANTS[variant]['label']}", fontweight=C.FIG_TITLE_WEIGHT)
    ax.legend(frameon=True)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(C.variant_path(C.LOSS_CURVE_PNG, variant), dpi=C.FIG_DPI, facecolor="white")
    plt.close(fig)


def pick_examples(index: pd.DataFrame, variant: str) -> list[int]:
    """Fixed-seed choice of validation days: one per source first, then random others."""
    rng = np.random.default_rng(C.SEED)
    val = index[index["split"] == "val"]
    chosen = [int(rng.choice(val.index[val["source"] == s])) for s in C.VARIANTS[variant]["sources"]]
    rest = np.setdiff1d(val.index.to_numpy(), chosen)
    chosen += [int(i) for i in rng.choice(rest, size=C.N_RECON_EXAMPLES - len(chosen), replace=False)]
    return sorted(chosen, key=lambda i: (C.VARIANTS[variant]["sources"].index(index.loc[i, "source"]), i))


def plot_reconstructions(data: dict, recon_mgdl: np.ndarray, variant: str) -> None:
    hours = np.arange(C.SLOTS_PER_DAY) * C.BIN_MINUTES / C.MINUTES_PER_HOUR
    rows = pick_examples(data["index"], variant)
    fig, axes = plt.subplots(*C.RECON_GRID, figsize=C.RECON_FIGSIZE, sharex=True, sharey=True)
    for ax, i in zip(axes.flat, rows):
        obs = data["x_mgdl"][i]
        observed = data["mask"][i] == 1
        rmse = float(np.sqrt(np.mean((recon_mgdl[i][observed] - obs[observed]) ** 2)))
        ax.plot(hours, obs, color=C.COLOR_OBSERVED, lw=C.LINE_WIDTH, label="Observed")
        ax.plot(hours, recon_mgdl[i], color=C.COLOR_RECON, lw=C.LINE_WIDTH, marker="o",
                ms=C.RECON_MARKER_SIZE, label="Reconstructed")
        source = C.SOURCE_DISPLAY[data["index"].loc[i, "source"]]
        ax.set_title(f"{source} validation day, RMSE {rmse:.1f} mg/dL", fontweight=C.FIG_TITLE_WEIGHT)
        ax.set_xticks(np.arange(0, C.MINUTES_PER_DAY // C.MINUTES_PER_HOUR + 1, C.X_TICK_STEP_H))
        style_axis(ax)
    for ax in axes[-1]:
        ax.set_xlabel(C.RECON_X_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(C.RECON_Y_LABEL)
    axes.flat[0].legend(frameon=True)
    fig.suptitle(f"Observed and reconstructed glucose, {C.VARIANTS[variant]['label']}",
                 fontweight=C.FIG_TITLE_WEIGHT)
    fig.tight_layout()
    fig.savefig(C.variant_path(C.RECONSTRUCTIONS_PNG, variant), dpi=C.FIG_DPI, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(C.VARIANTS), default=C.PRIMARY_VARIANT)
    variant = parser.parse_args().variant

    seed_everything(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_variant_data(variant)
    train, idx = data["train"], data["index"]
    x = torch.tensor(data["x_norm"], device=device)
    m = torch.tensor(data["mask"], device=device)
    train_rows = torch.tensor(np.flatnonzero(train), device=device)
    val_rows = torch.tensor(np.flatnonzero(~train), device=device)
    val_batches = list(torch.split(val_rows, C.BATCH_SIZE))
    shuffle_gen = torch.Generator().manual_seed(C.SEED)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    baseline = trivial_baseline_mse(data["x_norm"][~train], data["mask"][~train])

    log, best = [], {"val": float("inf"), "epoch": 0, "state": None}
    halt_reason, since_best = None, 0
    start = time.perf_counter()
    for epoch in range(1, C.MAX_EPOCHS + 1):
        order = train_rows[torch.randperm(len(train_rows), generator=shuffle_gen).to(device)]
        train_mse = epoch_pass(model, x, m, list(torch.split(order, C.BATCH_SIZE)), optimizer)
        val_mse = epoch_pass(model, x, m, val_batches)
        log.append({"epoch": epoch, "train_masked_mse": train_mse, "val_masked_mse": val_mse})
        if not (np.isfinite(train_mse) and np.isfinite(val_mse)):
            halt_reason = f"NaN or infinite loss at epoch {epoch}"
            break
        if train_mse > C.DIVERGENCE_FACTOR * log[0]["train_masked_mse"]:
            halt_reason = f"divergence at epoch {epoch}: train MSE {train_mse:.4f}"
            break
        if val_mse < best["val"]:
            best = {"val": val_mse, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            since_best = 0
        else:
            since_best += 1
            if since_best >= C.PATIENCE:
                break
    elapsed = time.perf_counter() - start

    pd.DataFrame(log).to_csv(C.variant_path(C.TRAIN_LOG_CSV, variant), index=False)
    if halt_reason:
        print(f"STOP: {halt_reason}. No checkpoint saved.")
        return 1

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        recon = model(stack_inputs(x, m)).cpu().numpy()
    recon_mgdl = recon * data["norm"]["sd_mgdl"] + data["norm"]["mean_mgdl"]

    beats_baseline = best["val"] < baseline
    run_config = {k: getattr(C, k) for k in (
        "SOURCES", "GL_MIN", "GL_MAX", "BIN_MINUTES", "SLOTS_PER_DAY", "MIN_OBSERVED_SLOTS", "SEED",
        "VAL_FRACTION", "IN_CHANNELS", "CONV_CHANNELS", "KERNEL_SIZE", "STRIDE", "PADDING", "OUTPUT_PADDING",
        "LATENT_DIM", "OUT_CHANNELS", "LR", "WEIGHT_DECAY", "BATCH_SIZE", "MAX_EPOCHS", "PATIENCE",
        "MISSING_FILL_VALUE")}
    run_config["variant"] = variant
    run_config["variant_sources"] = list(C.VARIANTS[variant]["sources"])
    torch.save({"model_state_dict": best["state"], "config": run_config, "norm_stats": data["norm"],
                "best_epoch": best["epoch"], "val_masked_mse": best["val"]},
               C.variant_path(C.CHECKPOINT_PATH, variant))

    sd = data["norm"]["sd_mgdl"]
    summary = {
        "variant": variant,
        "sources": list(C.VARIANTS[variant]["sources"]),
        "device": str(device),
        "n_train_days": int(train.sum()), "n_val_days": int((~train).sum()),
        "n_train_participants": int(idx.loc[train, "participant_id"].nunique()),
        "n_val_participants": int(idx.loc[~train, "participant_id"].nunique()),
        "norm_stats": data["norm"],
        "epochs_run": len(log),
        "best_epoch": best["epoch"],
        "best_val_masked_mse": best["val"],
        "trivial_baseline_val_masked_mse": baseline,
        "ratio_model_to_baseline": best["val"] / baseline,
        "val_rmse_mgdl": float(np.sqrt(best["val"]) * sd),
        "trivial_baseline_val_rmse_mgdl": float(np.sqrt(baseline) * sd),
        "n_parameters": count_parameters(model),
        "training_time_seconds": elapsed,
        "beats_trivial_baseline": bool(beats_baseline),
    }
    C.variant_path(C.TRAIN_SUMMARY_JSON, variant).write_text(json.dumps(summary, indent=2))

    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", rc={"font.family": C.FIG_FONT_FAMILY, "axes.facecolor": "white",
                                         "figure.facecolor": "white"})
    plot_loss_curve(pd.DataFrame(log), best["epoch"], variant)
    plot_reconstructions(data, recon_mgdl, variant)

    print(json.dumps(summary, indent=2))
    if not beats_baseline:
        print("STOP: best validation masked MSE does not beat the trivial baseline.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
