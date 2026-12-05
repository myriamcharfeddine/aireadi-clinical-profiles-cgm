"""Step 3: pre-registered GRADE comparison of F0 to F3 (both encoders), 20 repeats x 5 folds.

Environment: paper1-cgm. Run from the repository root:
    python scripts/04_comparison.py --analysis primary_c1c3     (also runs the continuous targets on the same folds)
    python scripts/04_comparison.py --analysis glargine_c1c3 | sens_no_whr | sens_complete_cases | secondary_ahlqvist
    python scripts/04_comparison.py --summarize
Reuses Paper 1's profile functions and analysis 07's fold matrices, ridge and grids (imported read-only; settings
changed only in memory). Profiles are refit on each training fold, held-out participants go to the nearest
training centroid, and cluster numbers are aligned to a full-sample reference fit by Hungarian matching.
The reference labels are used only to stratify folds and to align numbering. Nothing is retrained.
Writes only to grade_work/step3/ (aggregate tables, plus reference labels at participant level).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade_validation import config as C  # noqa: E402

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, C.THREADS_PER_PROCESS)

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from cgmprofiles import profiles  # noqa: E402

sys.path.insert(0, str(C.PAPER1_ANALYSES_DIR))
A = importlib.import_module(C.PAPER1_MODULE_07)
D, SETS = A.D, A.SETS


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


# ---------- data ----------

def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data = pd.read_parquet(C.DATASET_PARQUET).sort_values(C.PID).reset_index(drop=True)
    handcrafted = data[[c for c in data.columns if c.startswith(C.FEATURE_PREFIX_F1)]]
    handcrafted = handcrafted.rename(columns=lambda c: c[len(C.FEATURE_PREFIX_F1):])
    handcrafted.index = data[C.PID]
    emb = {}
    for variant in C.ENCODERS:
        prefix = C.FEATURE_PREFIX_F2.format(variant=variant)
        frame = data[[c for c in data.columns if c.startswith(prefix)]].rename(columns=lambda c: c[len(prefix):])
        frame.index = data[C.PID]
        check(list(frame.columns) == A.EMB_COLS, f"{variant} embedding columns differ from analysis 07")
        emb[variant] = frame
    return data, handcrafted, emb


# ---------- Paper 1 profile recipe with other inputs or k (in-memory only) ----------

@contextmanager
def recipe(inputs, k: int):
    old_factors, old_cfg = profiles.FACTORS, profiles.CFG
    cfg = copy.copy(old_cfg)
    k_cfg = copy.copy(old_cfg.k)
    setattr(k_cfg, C.PAPER1_PROFILE_STRATUM, k)
    cfg.k = k_cfg
    profiles.FACTORS, profiles.CFG = list(inputs), cfg
    try:
        yield
    finally:
        profiles.FACTORS, profiles.CFG = old_factors, old_cfg


def fit_and_assign(train: pd.DataFrame, everyone: pd.DataFrame, inputs, k: int) -> tuple[dict, np.ndarray]:
    with recipe(inputs, k):
        model = profiles.fit_profile_model(train.reset_index(drop=True), C.PAPER1_PROFILE_STRATUM)
        labels = profiles.assign_to_frozen_centroids(profiles.transform(everyone, model), model)["label"].to_numpy().astype(int)
    return model, labels


def to_space(centroids: np.ndarray, source: dict, target: dict, inputs) -> np.ndarray:
    x = centroids * source["scaler_scale"] + source["scaler_mean"]
    for i, factor in enumerate(inputs):
        if factor in source["log_transformed"]:
            x[:, i] = np.expm1(x[:, i])
        if factor in target["log_transformed"]:
            x[:, i] = np.log1p(x[:, i])
    return (x - target["scaler_mean"]) / target["scaler_scale"]


def align(model: dict, reference: dict, inputs) -> dict[int, int]:
    cost = np.linalg.norm(model["centroids"][:, None, :] - to_space(reference["centroids"], reference, model, inputs)[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return {int(model["display_clusters"][r]): int(reference["display_clusters"][c]) for r, c in zip(rows, cols)}


# ---------- models (analysis 07 settings; classes generalized to k) ----------

def fit_logistic(x_train, y_train, x_test, classes: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(D["logistic_c_grid"]))
    for tr, te in StratifiedKFold(D["inner_folds"], shuffle=True, random_state=D["seed"]).split(x_train, y_train):
        for i, c in enumerate(D["logistic_c_grid"]):
            scores[i] += balanced_accuracy_score(y_train[te], A.logistic(c).fit(x_train[tr], y_train[tr]).predict(x_train[te]))
    model = A.logistic(D["logistic_c_grid"][int(np.argmax(scores))]).fit(x_train, y_train)
    check(list(model.classes_) == list(classes), "a cluster is missing from a training fold")
    return classes[model.predict_proba(x_test).argmax(axis=1)]


def folds_for(key: np.ndarray, seed: int) -> np.ndarray:
    fold = np.full(len(key), -1)
    for k, (_, test) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(key)), key)):
        check((fold[test] == -1).all(), "a participant appears in more than one fold")
        fold[test] = k
    check((fold >= 0).all(), "fold assignment incomplete")
    return fold


def run(name: str) -> None:
    spec = C.ANALYSES[name]
    out_dir = C.STEP3_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    data, handcrafted, emb = load()
    inputs, k = list(spec["inputs"]), spec["k"]
    keep = data["arm"].isin(spec["arms"])
    if spec["complete_cases"]:
        keep &= data[inputs].notna().all(axis=1)
    rows = np.flatnonzero(keep.to_numpy())
    pop = data.iloc[rows].reset_index(drop=True)
    classes = np.arange(1, k + 1)

    reference, ref_labels = fit_and_assign(pop, pop, inputs, k)
    pd.DataFrame({C.PID: pop[C.PID], "arm": pop["arm"], "reference_label": ref_labels}).to_csv(out_dir / "reference_labels.csv", index=False)
    sizes = pd.crosstab(pop["arm"], ref_labels)
    key = (pop["arm"] + "_C" + pd.Series(ref_labels).astype(str)).to_numpy()
    arms = pop["arm"].to_numpy()
    continuous = name == "primary_c1c3"
    targets = {t: (np.log(pop[t].to_numpy(float)) if tr == "log" else pop[t].to_numpy(float)) for t, tr in C.CONTINUOUS_TARGETS.items()}

    fold_rows, cont_rows = [], []
    for repeat, seed in enumerate(C.CV_SEEDS, start=1):
        fold = folds_for(key, seed)
        preds = {t: {fs: np.full(len(pop), np.nan) for fs in SETS} for t in targets} if continuous else {}
        for f in range(C.N_FOLDS):
            is_train, test = fold != f, fold == f
            model, labels = fit_and_assign(pop[is_train], pop, inputs, k)
            mapping = align(model, reference, inputs)
            check(sorted(mapping.values()) == list(classes), "alignment is not a one-to-one renumbering")
            aligned = np.array([mapping[v] for v in labels])
            agreement = float(np.mean(aligned[test] == ref_labels[test]))
            ari = adjusted_rand_score(ref_labels[test], aligned[test])
            matrices, _ = A.fold_matrices(rows, is_train, emb, handcrafted)
            for fs in SETS:
                predicted = fit_logistic(matrices[fs][is_train], aligned[is_train], matrices[fs][test], classes)
                row = {"repeat": repeat, "seed": seed, "fold": f + 1, "feature_set": fs, "n_test": int(test.sum()),
                       "balanced_accuracy": balanced_accuracy_score(aligned[test], predicted),
                       "agreement_vs_reference": agreement, "ari_vs_reference": ari,
                       "renumbered": any(a != b for a, b in mapping.items())}
                if len(spec["arms"]) > 1:
                    for arm in spec["arms"]:
                        in_arm = arms[test] == arm
                        row[f"ba_{arm}"] = balanced_accuracy_score(aligned[test][in_arm], predicted[in_arm])
                fold_rows.append(row)
            if continuous:
                for t, y in targets.items():
                    train = is_train & ~np.isnan(y)
                    for fs in SETS:
                        preds[t][fs][test] = A.fit_ridge(matrices[fs][train], y[train], matrices[fs][test])[0]
        if continuous:
            for t, y in targets.items():
                obs = ~np.isnan(y)
                for fs in SETS:
                    cont_rows.append({"repeat": repeat, "seed": seed, "target": t, "feature_set": fs, "n": int(obs.sum()),
                                      "r2": A.r2(y[obs], preds[t][fs][obs])})
        print(f"{name}: repeat {repeat} (seed {seed}) done", flush=True)

    pd.DataFrame(fold_rows).to_csv(out_dir / "per_fold.csv", index=False)
    if continuous:
        pd.DataFrame(cont_rows).to_csv(C.STEP3_DIR / f"{C.CONTINUOUS_ANALYSIS}_per_repeat.csv", index=False)
    info = {"n": len(pop), "inputs": inputs, "k": k, "arms": list(spec["arms"]), "complete_cases": spec["complete_cases"],
            "reference_sizes_by_arm": {a: {f"C{c}": int(v) for c, v in r.items()} for a, r in sizes.iterrows()},
            "reference_log_transformed": reference["log_transformed"]}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))


# ---------- summary ----------

def contrast_rows(wide: pd.DataFrame, analysis: str, metric: str, extra: dict | None = None) -> list[dict]:
    low, mid, high = C.PERCENTILES
    out = []
    for better, reference in C.CONTRASTS:
        diff = wide[better] - wide[reference]
        out.append({"analysis": analysis, **(extra or {}), "metric": metric, "contrast": f"{better} vs {reference}",
                    "n_repeats": len(diff), "median": float(np.percentile(diff, mid)), "p2_5": float(np.percentile(diff, low)),
                    "p97_5": float(np.percentile(diff, high)), "share_above_0": float(np.mean(diff > 0)),
                    "share_above_0_03": float(np.mean(diff > C.REPORT_GAIN)),
                    "share_above_0_02": float(np.mean(diff > C.R2_GAIN)) if metric == "r2" else np.nan})
    return out


def summarize() -> None:
    contrasts, sets, agreement, arm_rows, infos = [], [], [], [], {}
    for name in C.ANALYSES:
        per_fold = pd.read_csv(C.STEP3_DIR / name / "per_fold.csv")
        infos[name] = json.loads((C.STEP3_DIR / name / "info.json").read_text())
        wide = per_fold.groupby(["repeat", "feature_set"])["balanced_accuracy"].mean().unstack()[SETS]
        contrasts += contrast_rows(wide, name, "per-fold-mean balanced accuracy")
        sets += [{"analysis": name, "feature_set": fs, "median_ba": float(wide[fs].median()),
                  "p2_5": float(np.percentile(wide[fs], C.PERCENTILES[0])), "p97_5": float(np.percentile(wide[fs], C.PERCENTILES[2]))} for fs in SETS]
        folds = per_fold.drop_duplicates(["repeat", "fold"])
        agreement.append({"analysis": name, "n": infos[name]["n"], "median_agreement": float(folds["agreement_vs_reference"].median()),
                          "min_agreement": float(folds["agreement_vs_reference"].min()), "median_ari": float(folds["ari_vs_reference"].median()),
                          "min_ari": float(folds["ari_vs_reference"].min()), "folds_renumbered": int(folds["renumbered"].sum()), "folds": len(folds)})
        if name == "primary_c1c3":
            for arm in C.PRIMARY_ARMS:
                arm_wide = per_fold.groupby(["repeat", "feature_set"])[f"ba_{arm}"].mean().unstack()[SETS]
                arm_rows += contrast_rows(arm_wide, "per-arm (descriptive)", "per-fold-mean balanced accuracy", {"arm": arm})
                sets += [{"analysis": f"per-arm {arm}", "feature_set": fs, "median_ba": float(arm_wide[fs].median()),
                          "p2_5": float(np.percentile(arm_wide[fs], C.PERCENTILES[0])),
                          "p97_5": float(np.percentile(arm_wide[fs], C.PERCENTILES[2]))} for fs in SETS]
    cont = pd.read_csv(C.STEP3_DIR / f"{C.CONTINUOUS_ANALYSIS}_per_repeat.csv")
    cont_rows, cont_sets = [], []
    for t in C.CONTINUOUS_TARGETS:
        wide = cont[cont.target == t].pivot(index="repeat", columns="feature_set", values="r2")[SETS]
        cont_rows += contrast_rows(wide, C.CONTINUOUS_ANALYSIS, "r2", {"target": C.CONTINUOUS_LABELS[t]})
        cont_sets += [{"target": C.CONTINUOUS_LABELS[t], "feature_set": fs, "median_r2": float(wide[fs].median()),
                       "n": int(cont.loc[cont.target == t, "n"].iloc[0])} for fs in SETS]

    contrasts, sets, agreement = pd.DataFrame(contrasts), pd.DataFrame(sets), pd.DataFrame(agreement)
    arm_rows, cont_rows, cont_sets = pd.DataFrame(arm_rows), pd.DataFrame(cont_rows), pd.DataFrame(cont_sets)
    aireadi = pd.read_csv(C.AIREADI_REPEATED_CONTRASTS)
    aireadi["contrast"] = aireadi["contrast"].str.replace(" minus ", " vs ", regex=False)
    primary = contrasts[contrasts.analysis == "primary_c1c3"].set_index("contrast")
    side = aireadi.set_index("contrast").join(primary, lsuffix="_aireadi", rsuffix="_grade")
    for frame, file in ((contrasts, "contrasts.csv"), (sets, "feature_sets.csv"), (agreement, "agreement.csv"), (arm_rows, "per_arm_contrasts.csv"),
                        (cont_rows, "continuous_contrasts.csv"), (cont_sets, "continuous_feature_sets.csv"), (side.reset_index(), "aireadi_vs_grade_primary.csv")):
        frame.to_csv(C.STEP3_DIR / f"summary_{file}", index=False)
    (C.STEP3_DIR / "summary_info.json").write_text(json.dumps(infos, indent=2))

    fmt = "{:.3f}".format
    with pd.option_context("display.width", 260, "display.max_rows", 200, "display.float_format", fmt):
        print(agreement.to_string(index=False))
        print(contrasts.drop(columns=["share_above_0_02", "metric"]).to_string(index=False))
        print(sets.pivot(index="analysis", columns="feature_set", values="median_ba")[SETS].to_string())
        print(arm_rows.drop(columns=["share_above_0_02", "metric", "analysis"]).to_string(index=False))
        print(cont_sets.pivot(index="target", columns="feature_set", values="median_r2")[SETS].to_string())
        print(cont_rows.drop(columns=["analysis", "metric"]).to_string(index=False))
        cols = ["median_difference", "p2_5_aireadi", "p97_5_aireadi", "share_above_0_aireadi", "share_above_gain_threshold",
                "median", "p2_5_grade", "p97_5_grade", "share_above_0_grade", "share_above_0_03"]
        print(side[[c for c in cols if c in side.columns]].to_string())
        print(json.dumps({n: i["reference_sizes_by_arm"] for n, i in infos.items()}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", choices=list(C.ANALYSES))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.analysis:
        run(args.analysis)
    else:
        parser.error("give --analysis or --summarize")


if __name__ == "__main__":
    main()
