"""07b Post-results sensitivity and exploratory analyses for analysis 07 (not pre-registered).

Logged in cgm-autoencoder/PREREGISTRATION.md as decided after seeing the analysis 07 results. The
pre-registered result of analysis 07 stays primary.
  a. Per-fold C1 to C3 labels renumbered to the paper's frozen centroids (Hungarian matching on centroid
     distance in each fold's standardized space; no refit), pooled balanced accuracy and macro AUROC recomputed.
  b. Balanced accuracy as the mean of per-fold values (invariant to cluster numbering).
  c. Exploratory: age, C-peptide and waist-to-hip ratio predicted within non-insulin T2D with every feature set.
Reuses analysis 07's code, folds, out-of-fold profile predictions and bootstrap settings.
Inputs:   restricted/embedding_comparison/ (07 outputs); the inputs of analysis 07.
Outputs:  restricted/embedding_comparison/fold_alignment_unmasked.csv, oof_exploratory.csv;
          results/aggregate/embedding_comparison_sensitivity_*.csv; results/numbers/07b_embedding_comparison_sensitivity.json.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

from cgmprofiles import io, profiles
from cgmprofiles.config import REPO_ROOT, results_dir
from cgmprofiles.report import Timer, read_aggregate, write_aggregate, write_numbers

A = importlib.import_module("07_cgm_embedding_comparison")
SC = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison_sensitivity.yaml").read_text())
D, SETS, CLASSES, PID, PRIMARY, check = A.D, A.SETS, A.CLASSES, A.PID, A.PRIMARY, A.check
OUT_DIR = A.restricted_dir(SC["outputs"]["restricted_subdir"])
PREFIX = SC["outputs"]["aggregate_prefix"]
CONTRASTS = [tuple(pair) for pair in SC["contrasts"]]
BA = "balanced_accuracy"


def to_space(centroids: np.ndarray, source: dict, target: dict) -> np.ndarray:
    """Standardized centroids of one profile model expressed in another model's standardized space."""
    x = centroids * source["scaler_scale"] + source["scaler_mean"]
    for i, factor in enumerate(io.FACTORS):
        if factor in source["log_transformed"]:
            x[:, i] = np.expm1(x[:, i])
        if factor in target["log_transformed"]:
            x[:, i] = np.log1p(x[:, i])
    return (x - target["scaler_mean"]) / target["scaler_scale"]


def ci(values) -> tuple[float, float]:
    low, high = np.percentile(values, D["ci_tails"])
    return float(low), float(high)


def rows_for(analysis: str, point: dict, draws: list, skipped: int, metrics: list[str], extra: dict | None = None):
    """Metric rows and paired contrast rows (same resamples) for one analysis."""
    extra = extra or {}
    metric_rows = [{"analysis": analysis, **extra, "feature_set": fs, "metric": m, "value": point[fs][m],
                    "ci_low": ci([d[fs][m] for d in draws])[0], "ci_high": ci([d[fs][m] for d in draws])[1],
                    "n_resamples_used": len(draws), "n_resamples_skipped": skipped} for fs in SETS for m in metrics]
    contrast_rows = []
    for better, reference in CONTRASTS:
        for m in metrics:
            low, high = ci([d[better][m] - d[reference][m] for d in draws])
            diff = point[better][m] - point[reference][m]
            threshold = A.EC["criteria"]["balanced_accuracy_gain"] if m == BA else (A.EC["criteria"]["r2_gain"] if m == "r2" else np.nan)
            contrast_rows.append({"analysis": analysis, **extra, "contrast": f"{better} minus {reference}", "metric": m,
                                  "difference": diff, "ci_low": low, "ci_high": high, "ci_lower_above_zero": bool(low > 0),
                                  "meets_section6_rule": bool(diff >= threshold and low > 0) if np.isfinite(threshold) else None})
    return metric_rows, contrast_rows


def main() -> None:
    timer = Timer()
    cohort, emb, handcrafted, clinical = A.load_inputs()
    fold = A.make_folds(cohort)
    saved = pd.read_csv(OUT_DIR / SC["outputs"]["folds_file"], dtype={PID: str})
    check(saved[PID].tolist() == cohort.index.tolist() and (saved["fold"].to_numpy() == fold).all(), "folds differ from analysis 07")
    t2d = np.flatnonzero((cohort["stratum"] == PRIMARY).to_numpy())
    oof = pd.read_csv(OUT_DIR / SC["outputs"]["oof_profiles_file"], dtype={PID: str})
    check(oof[PID].tolist() == cohort.index[t2d].tolist(), "out-of-fold profile file order differs")
    fold_t2d = fold[t2d]
    truth = oof["fold_label_heldout"].to_numpy().astype(int)
    paper_label = oof["paper_label"].to_numpy().astype(int)
    proba = {fs: oof[[f"proba_{fs}_C{c}" for c in CLASSES]].to_numpy() for fs in SETS}

    split, full_clinical = io.load_split(), io.load_clinical_frame()
    _, paper_models = profiles.build_profiles(full_clinical, split)
    gap = profiles.compare_with_frozen_centroids(paper_models, results_dir("profile_derivation", "centroids"))[PRIMARY]
    check(gap == 0.0, f"rebuilt paper centroids differ from the frozen centroids by {gap}")
    paper = paper_models[PRIMARY]

    # a. alignment: renumber each fold's labels to the paper's display labels
    factors = clinical.iloc[t2d].reset_index()
    aligned_truth, aligned_proba = truth.copy(), {fs: np.zeros_like(p) for fs, p in proba.items()}
    alignment = []
    for k in range(D["n_folds"]):
        is_train, test = fold_t2d != k, fold_t2d == k
        model = profiles.fit_profile_model(factors[is_train].reset_index(drop=True), PRIMARY)
        labels = profiles.assign_to_frozen_centroids(profiles.transform(factors, model), model)["label"].to_numpy().astype(int)
        check((labels[test] == truth[test]).all(), f"fold {k + 1} refit does not reproduce the analysis 07 labels")
        cost = np.linalg.norm(model["centroids"][:, None, :] - to_space(paper["centroids"], paper, model)[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(cost)
        mapping = {int(model["display_clusters"][r]): int(paper["display_clusters"][c]) for r, c in zip(rows, cols)}
        aligned_truth[test] = [mapping[v] for v in truth[test]]
        for fs in SETS:
            for fold_label, paper_lab in mapping.items():
                aligned_proba[fs][test, paper_lab - 1] = proba[fs][test, fold_label - 1]
        for fold_label, paper_lab in mapping.items():
            alignment.append({"fold": k + 1, "fold_label": f"C{fold_label}", "paper_label": f"C{paper_lab}",
                              "matched_distance": float(cost[fold_label - 1, paper_lab - 1]),
                              "identity": fold_label == paper_lab,
                              "agreement_heldout_before": float(np.mean(truth[test] == paper_label[test])),
                              "agreement_heldout_after": float(np.mean(aligned_truth[test] == paper_label[test])),
                              "n_test": int(test.sum())})
    for fs in SETS:
        before = CLASSES[proba[fs].argmax(axis=1)] == truth
        after = CLASSES[aligned_proba[fs].argmax(axis=1)] == aligned_truth
        check((before == after).all(), f"alignment changed per-participant correctness for {fs}")
    alignment = pd.DataFrame(alignment)

    point = {fs: A.class_metrics(aligned_truth, aligned_proba[fs]) for fs in SETS}
    draws, skipped = A.bootstrap(len(t2d), lambda idx: {fs: A.class_metrics(aligned_truth[idx], aligned_proba[fs][idx]) for fs in SETS},
                                 valid=lambda idx: len(np.unique(aligned_truth[idx])) == len(CLASSES))
    m_rows, c_rows = rows_for("aligned pooled", point, draws, skipped, [BA, "macro_auroc"])

    # b. mean of per-fold balanced accuracy (fold labels; invariant to numbering)
    def per_fold_ba(idx, fs):
        values = []
        for k in range(D["n_folds"]):
            members = idx[fold_t2d[idx] == k]
            values.append(balanced_accuracy_score(truth[members], CLASSES[proba[fs][members].argmax(axis=1)]))
        return float(np.mean(values))

    every = np.arange(len(t2d))
    per_fold = pd.DataFrame([{"fold": k + 1, "feature_set": fs,
                              BA: balanced_accuracy_score(truth[fold_t2d == k], CLASSES[proba[fs][fold_t2d == k].argmax(axis=1)])}
                             for k in range(D["n_folds"]) for fs in SETS])
    point = {fs: {BA: per_fold_ba(every, fs)} for fs in SETS}
    draws, skipped = A.bootstrap(len(t2d), lambda idx: {fs: {BA: per_fold_ba(idx, fs)} for fs in SETS},
                                 valid=lambda idx: all(len(np.unique(truth[idx][fold_t2d[idx] == k])) == len(CLASSES) for k in range(D["n_folds"])))
    mr, cr = rows_for("per-fold mean", point, draws, skipped, [BA])
    m_rows += mr
    c_rows += cr

    # c. exploratory targets within non-insulin T2D
    preds = {t: {fs: np.full(len(t2d), np.nan) for fs in SETS} for t in SC["exploratory_targets"]}
    ys = {t: clinical.iloc[t2d][spec["column"]].to_numpy(float) for t, spec in SC["exploratory_targets"].items()}
    for k in range(D["n_folds"]):
        is_train, test = fold_t2d != k, fold_t2d == k
        m, _ = A.fold_matrices(t2d, is_train, emb, handcrafted)
        for target, y in ys.items():
            train = is_train & ~np.isnan(y)
            for fs in SETS:
                preds[target][fs][test] = A.fit_ridge(m[fs][train], y[train], m[fs][test])[0]
    e_rows, ec_rows, oof_rows = [], [], []
    for target, y in ys.items():
        obs = np.flatnonzero(~np.isnan(y))
        yo, po = y[obs], {fs: preds[target][fs][obs] for fs in SETS}
        point = {fs: {"r2": A.r2(yo, po[fs]), "mae": A.mae(yo, po[fs])} for fs in SETS}
        draws, skipped = A.bootstrap(len(obs), lambda idx: {fs: {"r2": A.r2(yo[idx], po[fs][idx]), "mae": A.mae(yo[idx], po[fs][idx])} for fs in SETS})
        mr, cr = rows_for("exploratory within non-insulin T2D", point, draws, skipped, ["r2", "mae"], {"target": target, "n": len(obs)})
        e_rows += mr
        ec_rows += cr
        oof_rows.append(pd.DataFrame({PID: cohort.index[t2d][obs], "target": target, "observed": yo, **{f"pred_{fs}": po[fs] for fs in SETS}}))

    alignment.to_csv(OUT_DIR / SC["outputs"]["alignment_file"], index=False)
    pd.concat(oof_rows).to_csv(OUT_DIR / SC["outputs"]["oof_exploratory_file"], index=False)
    masked_alignment = alignment.assign(n_test=alignment["n_test"].map(A.mask_count))
    write_aggregate(masked_alignment, f"{PREFIX}_alignment")
    write_aggregate(pd.DataFrame(m_rows), f"{PREFIX}_profiles")
    write_aggregate(pd.DataFrame(c_rows), f"{PREFIX}_profile_contrasts")
    write_aggregate(per_fold, f"{PREFIX}_per_fold_balanced_accuracy")
    write_aggregate(pd.DataFrame(e_rows), f"{PREFIX}_exploratory")
    write_aggregate(pd.DataFrame(ec_rows), f"{PREFIX}_exploratory_contrasts")

    primary = read_aggregate(f"{A.PREFIX}_contrasts")
    primary = primary[(primary.task == "profiles") & (primary.metric == BA)].set_index("contrast")
    contrasts = pd.DataFrame(c_rows)
    combined = []
    for better, reference in CONTRASTS:
        name = f"{better} minus {reference}"
        row = {"contrast": name}
        if name in primary.index:
            row["pre-registered"] = primary.loc[name, ["difference", "ci_low", "ci_high"]].tolist()
        for analysis in ("aligned pooled", "per-fold mean"):
            r = contrasts[(contrasts.analysis == analysis) & (contrasts.contrast == name) & (contrasts.metric == BA)].iloc[0]
            row[analysis] = [r.difference, r.ci_low, r.ci_high]
        combined.append(row)
    numbers = {"alignment": alignment.to_dict(orient="records"), "balanced_accuracy_contrasts": combined,
               "correctness_unchanged_by_alignment": True, "runtime_s": timer.seconds()}
    write_numbers(SC["outputs"]["numbers_name"], numbers)

    fmt = lambda v: "n/a" if not isinstance(v, list) else f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"  # noqa: E731
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(masked_alignment.to_string(index=False))
        print(pd.DataFrame([{k: (fmt(v) if k != "contrast" else v) for k, v in r.items()} for r in combined]).to_string(index=False))
        print(pd.DataFrame(m_rows).pivot_table(index="feature_set", columns=["analysis", "metric"], values="value").loc[SETS])
        print(per_fold.pivot(index="feature_set", columns="fold", values=BA).loc[SETS])
        e = pd.DataFrame(e_rows)
        e = e[e.metric == "r2"].assign(cell=lambda f: f.value.map("{:.3f}".format) + " (" + f.ci_low.map("{:.2f}".format) + ", " + f.ci_high.map("{:.2f}".format) + ")")
        print(e.pivot(index="target", columns="feature_set", values="cell")[SETS].to_string())
        print(pd.DataFrame(ec_rows).query("metric == 'r2'")[["target", "contrast", "difference", "ci_low", "ci_high"]].to_string(index=False))
    print(f"07b done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
