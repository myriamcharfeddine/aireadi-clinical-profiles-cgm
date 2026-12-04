"""07c Repeated cross-validation robustness check for C1 to C3 (post-results, not pre-registered).

Logged in cgm-autoencoder/PREREGISTRATION.md after seeing the analysis 07 results. Repeats the 5-fold
design of analysis 07 with outer fold seeds 2026 to 2045. In each fold, C1 to C3 are refit on the training
participants and renumbered to the paper's frozen centroids as in 07b; the models, grids and inner CV are
those of analysis 07. Per repeat: mean of per-fold balanced accuracy for each feature set, and the paired
differences of the logged contrasts. Non-insulin T2D, C1 to C3 only.
Inputs:   the inputs of analysis 07; restricted/embedding_comparison/folds.csv (seed 2026 check).
Outputs:  results/aggregate/embedding_comparison_repeated_cv_*.csv; results/numbers/07c_embedding_comparison_repeated_cv.json.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from cgmprofiles import io, profiles
from cgmprofiles.config import REPO_ROOT, results_dir
from cgmprofiles.report import Timer, write_aggregate, write_numbers

A = importlib.import_module("07_cgm_embedding_comparison")
B = importlib.import_module("07b_embedding_comparison_sensitivity")
RC = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison_repeated.yaml").read_text())
D, SETS, CLASSES, PID, PRIMARY, check = A.D, A.SETS, A.CLASSES, A.PID, A.PRIMARY, A.check
PREFIX = RC["outputs"]["aggregate_prefix"]
SEEDS = [RC["seed_start"] + r for r in range(RC["n_repeats"])]
CONTRASTS = [tuple(pair) for pair in RC["contrasts"]]


def folds_for_seed(cohort: pd.DataFrame, seed: int) -> np.ndarray:
    """Analysis 07's fold rule with another outer seed."""
    key = np.where(cohort["stratum"] == PRIMARY, "t2d_C" + cohort["paper_label"].fillna(0).astype(int).astype(str), cohort["stratum"])
    fold = np.full(len(cohort), -1)
    for k, (_, test) in enumerate(StratifiedKFold(D["n_folds"], shuffle=True, random_state=seed).split(np.zeros(len(key)), key)):
        check((fold[test] == -1).all(), "a participant appears in more than one fold")
        fold[test] = k
    check((fold >= 0).all(), "fold assignment incomplete")
    return fold


def main() -> None:
    timer = Timer()
    cohort, emb, handcrafted, clinical = A.load_inputs()
    check((folds_for_seed(cohort, D["seed"]) == A.make_folds(cohort)).all(), "seed 2026 folds differ from analysis 07")
    t2d = np.flatnonzero((cohort["stratum"] == PRIMARY).to_numpy())
    factors = clinical.iloc[t2d].reset_index()
    _, paper_models = profiles.build_profiles(io.load_clinical_frame(), io.load_split())
    gap = profiles.compare_with_frozen_centroids(paper_models, results_dir("profile_derivation", "centroids"))[PRIMARY]
    check(gap == 0.0, f"rebuilt paper centroids differ from the frozen centroids by {gap}")
    paper = paper_models[PRIMARY]

    fold_rows = []
    for repeat, seed in enumerate(SEEDS, start=1):
        fold_t2d = folds_for_seed(cohort, seed)[t2d]
        for k in range(D["n_folds"]):
            is_train, test = fold_t2d != k, fold_t2d == k
            model = profiles.fit_profile_model(factors[is_train].reset_index(drop=True), PRIMARY)
            labels = profiles.assign_to_frozen_centroids(profiles.transform(factors, model), model)["label"].to_numpy().astype(int)
            cost = np.linalg.norm(model["centroids"][:, None, :] - B.to_space(paper["centroids"], paper, model)[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(cost)
            mapping = {int(model["display_clusters"][r]): int(paper["display_clusters"][c]) for r, c in zip(rows, cols)}
            aligned = np.array([mapping[v] for v in labels])
            matrices, _ = A.fold_matrices(t2d, is_train, emb, handcrafted)
            for fs in SETS:
                proba, c = A.fit_logistic(matrices[fs][is_train], aligned[is_train], matrices[fs][test])
                fold_rows.append({"repeat": repeat, "seed": seed, "fold": k + 1, "feature_set": fs,
                                  "balanced_accuracy": balanced_accuracy_score(aligned[test], CLASSES[proba.argmax(axis=1)]),
                                  "chosen_C": c, "renumbered": any(a != b for a, b in mapping.items()),
                                  "agreement_heldout_vs_paper": float(np.mean(aligned[test] == cohort["paper_label"].to_numpy()[t2d][test]))})
        print(f"repeat {repeat} (seed {seed}) done at {timer.seconds()} s")

    per_fold = pd.DataFrame(fold_rows)
    per_repeat = per_fold.groupby(["repeat", "seed", "feature_set"], as_index=False)["balanced_accuracy"].mean()
    wide = per_repeat.pivot(index="repeat", columns="feature_set", values="balanced_accuracy")[SETS]
    low, mid, high = RC["percentiles"]
    summary = []
    for better, reference in CONTRASTS:
        diff = wide[better] - wide[reference]
        summary.append({"contrast": f"{better} minus {reference}", "n_repeats": len(diff),
                        "median_difference": float(np.percentile(diff, mid)), "p2_5": float(np.percentile(diff, low)),
                        "p97_5": float(np.percentile(diff, high)), "share_above_0": float(np.mean(diff > 0)),
                        "share_above_gain_threshold": float(np.mean(diff > RC["gain_threshold"]))})
    summary = pd.DataFrame(summary)
    set_summary = pd.DataFrame([{"feature_set": fs, "median": float(np.percentile(wide[fs], mid)), "p2_5": float(np.percentile(wide[fs], low)),
                                 "p97_5": float(np.percentile(wide[fs], high))} for fs in SETS])
    renumbering = per_fold.drop_duplicates(["repeat", "fold"])
    write_aggregate(per_fold, f"{PREFIX}_per_fold")
    write_aggregate(per_repeat, f"{PREFIX}_per_repeat")
    write_aggregate(summary, f"{PREFIX}_contrasts")
    write_aggregate(set_summary, f"{PREFIX}_feature_sets")
    write_numbers(RC["outputs"]["numbers_name"], {
        "seeds": SEEDS, "contrasts": summary.set_index("contrast").to_dict(orient="index"),
        "feature_sets": set_summary.set_index("feature_set").to_dict(orient="index"),
        "seed_2026_per_fold_mean": wide.iloc[0].to_dict(),
        "folds_renumbered": int(renumbering["renumbered"].sum()), "folds_total": len(renumbering),
        "min_agreement_heldout_vs_paper": float(renumbering["agreement_heldout_vs_paper"].min()),
        "runtime_s": timer.seconds()})

    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(set_summary.to_string(index=False))
        print(summary.to_string(index=False))
        print("seed 2026 per-fold mean:", wide.iloc[0].round(3).to_dict())
        print(f"folds renumbered: {int(renumbering['renumbered'].sum())} of {len(renumbering)}; "
              f"min held-out agreement with paper after alignment {renumbering['agreement_heldout_vs_paper'].min():.3f}")
    print(f"07c done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
