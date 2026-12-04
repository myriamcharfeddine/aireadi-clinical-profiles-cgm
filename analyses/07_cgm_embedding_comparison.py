"""07 Pre-registered comparison of CGM feature sets: autoencoder embeddings vs handcrafted features.

Question: do embeddings from the GlucoBench autoencoder predict C1 to C3 (non-insulin T2D) and clinical
          variables better than the handcrafted CGM features?
Design:   cgm-autoencoder/PREREGISTRATION.md (sections 2 to 6 and its deviations log), constants in
          config/embedding_comparison.yaml. 5 participant-level folds (seed 2026) stratified by stratum and,
          in non-insulin T2D, by the paper's C1 to C3; C1 to C3 refit on each training fold and held-out
          participants assigned to the nearest training centroid; every transform fit on training folds;
          L2 multinomial logistic (balanced) and ridge with inner 3-fold CV; pooled out-of-fold metrics;
          2,000 participant bootstraps with shared indices for paired contrasts.
Inputs:   restricted/autoencoder_embeddings/ (copied from cgm-autoencoder, SHA-256 checked);
          restricted/pooled_features_window_full (04); restricted/profile_labels (01); parquet (targets, factors).
Outputs:  restricted/embedding_comparison/ (folds, fold labels, out-of-fold predictions, figures);
          results/aggregate/embedding_comparison_*.csv; results/numbers/07_embedding_comparison.json.
"""
from __future__ import annotations

import hashlib
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from cgmprofiles import io, profiles  # noqa: E402
from cgmprofiles.cgm_groups import fit_preprocessing  # noqa: E402
from cgmprofiles.config import REPO_ROOT, get_config, restricted_dir  # noqa: E402
from cgmprofiles.prediction import ridge_fit_predict  # noqa: E402
from cgmprofiles.report import Timer, read_restricted, write_aggregate, write_numbers  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
CFG = get_config()
EC = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison.yaml").read_text())
D, FIG = EC["design"], EC["figures"]
PID, PRIMARY = io.PID, io.PRIMARY
SETS = list(EC["feature_sets"])
EMB_COLS = [f"emb_{s}_{k:02d}" for s in ("mean", "sd") for k in range(32)]
CLASSES = np.arange(1, D["profile_n_classes"] + 1)
OUT_DIR = restricted_dir(EC["outputs"]["restricted_subdir"])
FIG_DIR = restricted_dir(EC["outputs"]["restricted_subdir"], EC["outputs"]["figures_subdir"])
PREFIX = EC["outputs"]["aggregate_prefix"]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def mask_count(value: int):
    return f"<{EC['small_cell_max'] + 1}" if 1 <= int(value) <= EC["small_cell_max"] else int(value)


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------- data ----------

def load_inputs() -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    emb = {}
    for name, spec in EC["inputs"]["embeddings"].items():
        path = restricted_dir(EC["inputs"]["embeddings_dir"]) / spec["file"]
        check(sha256(path) == spec["sha256"], f"embedding file {spec['file']} hash differs")
        emb[name] = pd.read_csv(path, dtype={PID: str}).set_index(PID)
    ids = emb["primary"].index
    check(len(ids) == EC["inputs"]["expected_participants"] and ids.is_unique, "embedding participant count")
    check(all(e.index.equals(ids) for e in emb.values()), "embedding files list different participants")

    clinical = io.load_clinical_frame()
    clinical[PID] = clinical[PID].astype(str)
    clinical = clinical.set_index(PID)
    split = io.load_split().set_index(PID)
    paper = read_restricted(EC["inputs"]["paper_labels"]).assign(**{PID: lambda f: f[PID].astype(str)}).set_index(PID)
    handcrafted = read_restricted(EC["inputs"]["handcrafted"]).assign(**{PID: lambda f: f[PID].astype(str)}).set_index(PID)
    check(ids.isin(handcrafted.index).all() and ids.isin(clinical.index).all(), "participants missing from F1 or clinical frame")

    cohort = pd.DataFrame({"stratum": clinical.loc[ids, "canonical_stratum"].to_numpy(),
                           "split_file_row": split.loc[ids, "split_file_row"].to_numpy()}, index=ids)
    check((cohort["stratum"] == emb["primary"][EC["inputs"]["stratum_column"]]).all(), "stratum differs from embedding file")
    cohort["rank"] = cohort["stratum"].map({s: i for i, s in enumerate(io.STRATA)})
    cohort = cohort.sort_values(["rank", "split_file_row"]).drop(columns="rank")
    is_t2d = cohort["stratum"] == PRIMARY
    cohort["paper_label"] = np.nan
    cohort.loc[is_t2d, "paper_label"] = paper.loc[cohort.index[is_t2d], "label"].to_numpy()
    check(int(is_t2d.sum()) == EC["inputs"]["expected_primary_n"] and cohort.loc[is_t2d, "paper_label"].notna().all(),
          "primary group size or paper labels")
    return cohort, {k: v.loc[cohort.index] for k, v in emb.items()}, handcrafted.loc[cohort.index], clinical.loc[cohort.index]


def make_folds(cohort: pd.DataFrame) -> np.ndarray:
    key = np.where(cohort["stratum"] == PRIMARY, "t2d_C" + cohort["paper_label"].fillna(0).astype(int).astype(str), cohort["stratum"])
    fold = np.full(len(cohort), -1)
    for k, (_, test) in enumerate(StratifiedKFold(D["n_folds"], shuffle=True, random_state=D["seed"]).split(np.zeros(len(key)), key)):
        check((fold[test] == -1).all(), "a participant appears in more than one fold")
        fold[test] = k
    check((fold >= 0).all() and cohort.index.is_unique, "fold assignment incomplete")
    return fold


def targets(clinical: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for name, spec in EC["targets"].items():
        y = clinical[spec["column"]].to_numpy(float)
        out[name] = np.log(y) if spec["transform"] == "log" else y
    return out


def fold_matrices(rows: np.ndarray, is_train: np.ndarray, emb: dict, handcrafted: pd.DataFrame) -> tuple[dict, int]:
    """Every feature set for one population and one fold, all transforms fit on the training rows."""
    frame = handcrafted.iloc[rows].reset_index()
    scale = lambda x: StandardScaler().fit(x[is_train]).transform(x)  # noqa: E731
    pipeline = fit_preprocessing(frame, is_train, "extended", CFG.cgm.full_window)
    m = {"F0": scale(frame[[EC["f0_column"]]].to_numpy(float)), "F1": pipeline["matrix"],
         "F2": scale(emb["primary"].iloc[rows][EMB_COLS].to_numpy(float)),
         "F2_hallbroll": scale(emb["hallbroll"].iloc[rows][EMB_COLS].to_numpy(float))}
    m["F3"] = np.hstack([m["F1"], m["F2"]])
    m["F3_hallbroll"] = np.hstack([m["F1"], m["F2_hallbroll"]])
    return m, pipeline["profile_pcs"]


# ---------- models ----------

def logistic(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight=D["class_weight"], max_iter=D["logistic_max_iter"])


def fit_logistic(x_train, y_train, x_test) -> tuple[np.ndarray, float]:
    scores = np.zeros(len(D["logistic_c_grid"]))
    inner = StratifiedKFold(D["inner_folds"], shuffle=True, random_state=D["seed"])
    for tr, te in inner.split(x_train, y_train):
        for i, c in enumerate(D["logistic_c_grid"]):
            scores[i] += balanced_accuracy_score(y_train[te], logistic(c).fit(x_train[tr], y_train[tr]).predict(x_train[te]))
    c = D["logistic_c_grid"][int(np.argmax(scores))]
    model = logistic(c).fit(x_train, y_train)
    check(list(model.classes_) == list(CLASSES), "a profile class is missing from a training fold")
    return model.predict_proba(x_test), c


def fit_ridge(x_train, y_train, x_test) -> tuple[np.ndarray, float]:
    errors = np.zeros(len(D["ridge_alpha_grid"]))
    for tr, te in KFold(D["inner_folds"], shuffle=True, random_state=D["seed"]).split(x_train):
        for i, alpha in enumerate(D["ridge_alpha_grid"]):
            errors[i] += np.sum((ridge_fit_predict(x_train[tr], y_train[tr], x_train[te], alpha) - y_train[te]) ** 2)
    alpha = D["ridge_alpha_grid"][int(np.argmin(errors))]
    return ridge_fit_predict(x_train, y_train, x_test, alpha), alpha


# ---------- metrics ----------

def r2(y, p) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def mae(y, p) -> float:
    return float(np.mean(np.abs(y - p)))


def class_metrics(y, proba) -> dict:
    return {"balanced_accuracy": balanced_accuracy_score(y, CLASSES[proba.argmax(axis=1)]),
            "macro_auroc": roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=CLASSES)}


def bootstrap(n: int, statistic, valid=lambda idx: True) -> tuple[np.ndarray, int]:
    """Shared participant resamples: statistic(idx) returns {set: {metric: value}}; failed resamples skipped."""
    rng = np.random.default_rng(D["seed"])
    draws, skipped = [], 0
    for _ in range(D["n_bootstrap"]):
        idx = rng.integers(0, n, size=n)
        if not valid(idx):
            skipped += 1
            continue
        draws.append(statistic(idx))
    return draws, skipped


def summarise(task: str, population: str, target: str, point: dict, draws: list, n: int, skipped: int):
    """Metric rows (value and percentile CI) and contrast rows (paired differences) for one task."""
    tails = D["ci_tails"]
    metric_rows, contrast_rows = [], []
    for fs in SETS:
        for metric, value in point[fs].items():
            values = np.array([d[fs][metric] for d in draws])
            low, high = np.percentile(values, tails)
            metric_rows.append({"task": task, "population": population, "target": target, "feature_set": fs, "metric": metric,
                                "value": value, "ci_low": low, "ci_high": high, "n": n, "n_resamples_used": len(draws),
                                "n_resamples_skipped": skipped})
    criteria = EC["criteria"]
    for role, pairs in EC["contrasts"].items():
        for better, reference in pairs:
            for metric in point[better]:
                diffs = np.array([d[better][metric] - d[reference][metric] for d in draws])
                low, high = np.percentile(diffs, tails)
                diff = point[better][metric] - point[reference][metric]
                threshold = criteria["balanced_accuracy_gain"] if metric == "balanced_accuracy" else (
                    criteria["r2_gain"] if metric == "r2" else np.nan)
                gain = bool(diff >= threshold and low > criteria["ci_lower_above"]) if np.isfinite(threshold) else None
                contrast_rows.append({"task": task, "population": population, "target": target, "role": role,
                                      "contrast": f"{better} minus {reference}", "metric": metric, "difference": diff,
                                      "ci_low": low, "ci_high": high, "threshold": threshold,
                                      "ci_lower_above_zero": bool(low > criteria["ci_lower_above"]), "meaningful_gain": gain, "n": n})
    return metric_rows, contrast_rows


# ---------- figures ----------

def style(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(FIG["frame_color"])
        spine.set_linewidth(FIG["frame_linewidth"])


def point_ci(ax, rows: pd.DataFrame, x_labels: list[str], offsets: dict) -> None:
    for fs, offset in offsets.items():
        sub = rows[rows.feature_set == fs].set_index("target")
        xs, ys, lo, hi = [], [], [], []
        for i, key in enumerate(x_labels):
            if key in sub.index:
                r = sub.loc[key]
                xs.append(i + offset)
                ys.append(r.value)
                lo.append(r.value - r.ci_low)
                hi.append(r.ci_high - r.value)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=FIG["colors"][fs], ms=FIG["marker_size"], capsize=FIG["capsize"], label=fs)


def make_figures(metrics: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", rc={"font.family": FIG["font_family"], "axes.facecolor": "white", "figure.facecolor": "white"})
    primary = metrics[metrics.task == "profiles"]
    fig, axes = plt.subplots(1, 2, figsize=FIG["metric_figsize"])
    for ax, metric, chance, title in ((axes[0], "balanced_accuracy", 1 / len(CLASSES), "Balanced accuracy"),
                                      (axes[1], "macro_auroc", 0.5, "Macro AUROC")):
        rows = primary[primary.metric == metric].set_index("feature_set").loc[SETS].reset_index()
        for i, r in rows.iterrows():
            ax.errorbar([i], [r.value], yerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt="o",
                        color=FIG["colors"][r.feature_set], ms=FIG["marker_size"], capsize=FIG["capsize"])
        ax.axhline(chance, color=FIG["colors"]["threshold"], ls=FIG["reference_linestyle"], lw=FIG["frame_linewidth"], label="Chance")
        ax.set_xticks(range(len(SETS)), SETS, rotation=30, ha="right")
        ax.set_xlabel("Feature set")
        ax.set_ylabel(f"{title} (95% CI)")
        ax.set_title(f"{title}, C1 to C3", fontweight=FIG["title_weight"])
        ax.legend(frameon=True)
        style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "profiles_metrics.png", dpi=FIG["dpi"], facecolor="white")
    plt.close(fig)

    target_names = list(EC["targets"])
    offsets = {fs: (i - (len(SETS) - 1) / 2) * 0.12 for i, fs in enumerate(SETS)}
    fig, axes = plt.subplots(2, 1, figsize=FIG["r2_figsize"], sharex=True)
    for ax, population, title in ((axes[0], "all strata", "R² by target, all strata pooled (pre-registered)"),
                                  (axes[1], PRIMARY, "R² by target, non-insulin T2D only (descriptive)")):
        rows = metrics[(metrics.task != "profiles") & (metrics.population == population) & (metrics.metric == "r2")]
        point_ci(ax, rows, target_names, offsets)
        ax.axhline(0, color=FIG["frame_color"], lw=FIG["frame_linewidth"])
        ax.set_ylabel("R² (95% CI)")
        ax.set_title(title, fontweight=FIG["title_weight"])
        style(ax)
    axes[1].set_xticks(range(len(target_names)), [EC["targets"][t]["label"] for t in target_names])
    axes[1].set_xlabel("Target")
    axes[0].legend(frameon=True, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "secondary_r2.png", dpi=FIG["dpi"], facecolor="white")
    plt.close(fig)

    rows = contrasts[(contrasts.task == "profiles") & (contrasts.metric == "balanced_accuracy")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=FIG["contrast_figsize"])
    for i, r in rows.iterrows():
        ax.errorbar([r.difference], [i], xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]], fmt="o",
                    color=FIG["colors"][r.contrast.split(" ")[0]], ms=FIG["marker_size"], capsize=FIG["capsize"])
    ax.axvline(0, color=FIG["frame_color"], lw=FIG["frame_linewidth"])
    ax.axvline(EC["criteria"]["balanced_accuracy_gain"], color=FIG["colors"]["threshold"], ls=FIG["reference_linestyle"],
               lw=FIG["frame_linewidth"], label="Meaningful gain threshold (+0.03)")
    ax.set_yticks(range(len(rows)), [f"{r.contrast} ({r.role})" for r in rows.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("Difference in balanced accuracy (95% CI)")
    ax.set_title("Paired contrasts, C1 to C3 balanced accuracy", fontweight=FIG["title_weight"])
    ax.legend(frameon=True)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "profiles_contrasts.png", dpi=FIG["dpi"], facecolor="white")
    plt.close(fig)


# ---------- main ----------

def main() -> None:
    timer = Timer()
    cohort, emb, handcrafted, clinical = load_inputs()
    fold = make_folds(cohort)
    ys = targets(clinical)
    t2d = np.flatnonzero((cohort["stratum"] == PRIMARY).to_numpy())
    populations = {"all strata": np.arange(len(cohort)), PRIMARY: t2d}
    pd.DataFrame({PID: cohort.index, "stratum": cohort["stratum"], "paper_label": cohort["paper_label"], "fold": fold}).to_csv(
        OUT_DIR / "folds.csv", index=False)

    factors = clinical.iloc[t2d].reset_index()
    paper_t2d = cohort["paper_label"].to_numpy()[t2d].astype(int)
    truth = np.zeros(len(t2d), int)
    proba = {fs: np.zeros((len(t2d), len(CLASSES))) for fs in SETS}
    reg_pred = {(p, t): {fs: np.full(len(rows), np.nan) for fs in SETS} for p, rows in populations.items() for t in ys}
    chosen, fold_rows, profile_pcs = {"C": {fs: [] for fs in SETS}, "alpha": {}}, [], {p: [] for p in populations}

    for k in range(D["n_folds"]):
        for population, rows in populations.items():
            is_train = fold[rows] != k
            test = ~is_train
            m, n_pcs = fold_matrices(rows, is_train, emb, handcrafted)
            profile_pcs[population].append(n_pcs)
            if population == PRIMARY:
                model = profiles.fit_profile_model(factors[is_train].reset_index(drop=True), PRIMARY)
                labels = profiles.assign_to_frozen_centroids(profiles.transform(factors, model), model)["label"].to_numpy().astype(int)
                truth[test] = labels[test]
                held = labels[test]
                fold_rows.append({"fold": k + 1, "n_train": int(is_train.sum()), "n_test": int(test.sum()),
                                  **{f"C{c}": int((held == c).sum()) for c in CLASSES},
                                  "ari_heldout_vs_paper": adjusted_rand_score(paper_t2d[test], held),
                                  "agreement_heldout_vs_paper": float(np.mean(paper_t2d[test] == held)),
                                  "agreement_train_vs_paper": float(np.mean(paper_t2d[is_train] == labels[is_train]))})
                for fs in SETS:
                    p, c = fit_logistic(m[fs][is_train], labels[is_train], m[fs][test])
                    proba[fs][test] = p
                    chosen["C"][fs].append(c)
            for target, y_all in ys.items():
                y = y_all[rows]
                train = is_train & ~np.isnan(y)
                for fs in SETS:
                    pred, alpha = fit_ridge(m[fs][train], y[train], m[fs][test])
                    reg_pred[(population, target)][fs][test] = pred
                    chosen["alpha"].setdefault(f"{population}/{target}/{fs}", []).append(alpha)

    metric_rows, contrast_rows = [], []
    point = {fs: class_metrics(truth, proba[fs]) for fs in SETS}
    draws, skipped = bootstrap(len(truth), lambda idx: {fs: class_metrics(truth[idx], proba[fs][idx]) for fs in SETS},
                               valid=lambda idx: len(np.unique(truth[idx])) == len(CLASSES))
    mr, cr = summarise("profiles", PRIMARY, "C1 to C3", point, draws, len(truth), skipped)
    metric_rows += mr
    contrast_rows += cr

    oof = []
    for (population, target), preds in reg_pred.items():
        rows = populations[population]
        y = ys[target][rows]
        obs = np.flatnonzero(~np.isnan(y))
        yo = y[obs]
        po = {fs: preds[fs][obs] for fs in SETS}
        point = {fs: {"r2": r2(yo, po[fs]), "mae": mae(yo, po[fs])} for fs in SETS}
        draws, skipped = bootstrap(len(obs), lambda idx: {fs: {"r2": r2(yo[idx], po[fs][idx]), "mae": mae(yo[idx], po[fs][idx])} for fs in SETS})
        task = "secondary pooled (pre-registered)" if population == "all strata" else "secondary within non-insulin T2D (descriptive)"
        mr, cr = summarise(task, population, target, point, draws, len(obs), skipped)
        metric_rows += mr
        contrast_rows += cr
        oof.append(pd.DataFrame({PID: cohort.index[rows][obs], "population": population, "target": target, "observed": yo,
                                 **{f"pred_{fs}": po[fs] for fs in SETS}}))

    metrics, contrasts = pd.DataFrame(metric_rows), pd.DataFrame(contrast_rows)
    folds_table = pd.DataFrame(fold_rows)
    pd.concat(oof).to_csv(OUT_DIR / "oof_secondary.csv", index=False)
    pd.DataFrame({PID: cohort.index[t2d], "paper_label": paper_t2d, "fold": fold[t2d] + 1, "fold_label_heldout": truth,
                  **{f"proba_{fs}_C{c}": proba[fs][:, i] for fs in SETS for i, c in enumerate(CLASSES)}}).to_csv(
        OUT_DIR / "oof_profiles.csv", index=False)
    folds_table.to_csv(OUT_DIR / "fold_profile_labels_unmasked.csv", index=False)

    masked_folds = folds_table.copy()
    for column in ["n_train", "n_test", *[f"C{c}" for c in CLASSES]]:
        masked_folds[column] = masked_folds[column].map(mask_count)
    write_aggregate(metrics, f"{PREFIX}_metrics")
    write_aggregate(contrasts, f"{PREFIX}_contrasts")
    write_aggregate(masked_folds, f"{PREFIX}_fold_profiles")
    make_figures(metrics, contrasts)

    prim = contrasts[(contrasts.task == "profiles") & (contrasts.metric == "balanced_accuracy")].set_index("contrast")
    pooled = contrasts[(contrasts.task.str.startswith("secondary pooled")) & (contrasts.metric == "r2")
                       & ~contrasts.target.isin(EC["sanity_targets"])]
    primary_gain = {c: bool(prim.loc[c, "meaningful_gain"]) for c in ("F2 minus F1", "F3 minus F1")}
    numbers = {
        "embedding_sha256": {k: v["sha256"] for k, v in EC["inputs"]["embeddings"].items()},
        "n_participants": len(cohort), "n_primary": len(t2d),
        "stratum_n": cohort["stratum"].value_counts().reindex(io.STRATA).to_dict(),
        "fold_sizes": pd.Series(fold).value_counts().sort_index().tolist(),
        "profile_pcs_per_fold": profile_pcs, "chosen_C": chosen["C"], "chosen_alpha": chosen["alpha"],
        "primary_balanced_accuracy": {fs: metrics[(metrics.task == "profiles") & (metrics.feature_set == fs)
                                                  & (metrics.metric == "balanced_accuracy")].iloc[0][["value", "ci_low", "ci_high"]].tolist() for fs in SETS},
        "primary_contrasts": prim[["difference", "ci_low", "ci_high", "meaningful_gain"]].to_dict(orient="index"),
        "primary_meaningful_gain": primary_gain,
        "f2_better_than_f0": bool(prim.loc["F2 minus F0", "ci_lower_above_zero"]),
        "pooled_continuous_meaningful_gains": pooled[pooled.meaningful_gain.fillna(False).astype(bool)][["target", "contrast"]].to_dict(orient="records"),
        "verdict": "meaningful gain" if any(primary_gain.values()) else "no meaningful gain",
        "runtime_s": timer.seconds()}
    write_numbers(EC["outputs"]["numbers_name"], numbers)

    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(masked_folds.to_string(index=False))
        print(metrics[metrics.task == "profiles"].pivot(index="feature_set", columns="metric", values=["value", "ci_low", "ci_high"]).loc[SETS])
        print(contrasts[contrasts.task == "profiles"][["contrast", "role", "metric", "difference", "ci_low", "ci_high", "meaningful_gain"]].to_string(index=False))
    print(f"Verdict (section 6): {numbers['verdict']}; F2 better than F0: {numbers['f2_better_than_f0']}")
    print(f"07 done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
