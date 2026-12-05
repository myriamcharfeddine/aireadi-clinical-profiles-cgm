"""07e Embedding comparison within each glycemic stratum, with a device-report baseline (review Parts B, C and E).

Logged in cgm-autoencoder/PREREGISTRATION.md on 2026-12-05 after review, before running. Sensitivity and
exploratory; analyses 07 to 07c are unchanged. Design of 07c in every stratum: analysis 07 fold rule with
outer seeds 2026 to 2045; in each fold the stratum's profiles are refit on the training participants with the
Paper 1 recipe (healthy k = 2 complete cases, prediabetes k = 2, non-insulin T2D k = 3, insulin-treated T2D
k = 3, exploratory), held-out participants go to the nearest training centroid, and numbering is aligned to the
paper's frozen centroids by Hungarian matching. Models, grids and inner CV are those of analysis 07.
Feature sets: F0, F1a (device-report metrics), F1, F2 (primary encoder), F3 = F1 + F2, F3a = F1a + F2; in
non-insulin T2D also F1 + TBR < 54 (sensitivity). F0 to F3 in non-insulin T2D are checked to reproduce 07c fold
by fold. Profile metrics: per-fold-mean balanced accuracy and macro AUROC. Continuous targets within each stratum:
ridge R² of the pooled out-of-fold predictions per repeat (all participants of the stratum with the target).
Inputs:   the inputs of analysis 07; parquet CGM (TBR < 54); restricted/profile_labels (01).
Outputs:  restricted/embedding_by_stratum/device_report_features.parquet;
          results/aggregate/embedding_by_stratum_*.csv; results/numbers/07e_embedding_comparison_by_stratum.json;
          results/paper_additions/table_embedding_by_stratum*.{csv,tex}.
"""
from __future__ import annotations

import os

import yaml

from cgmprofiles.config import REPO_ROOT

EB = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison_by_stratum.yaml").read_text())
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, EB["threads_per_job"])

import importlib  # noqa: E402
import multiprocessing  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from cgmprofiles import cgm_groups as cg  # noqa: E402
from cgmprofiles import io, profiles  # noqa: E402
from cgmprofiles.config import get_config, restricted_dir, results_dir  # noqa: E402
from cgmprofiles.disclosure import masked_count  # noqa: E402
from cgmprofiles.report import Timer, read_aggregate, read_restricted, write_aggregate, write_numbers  # noqa: E402
from cgmprofiles.tables import simple_latex  # noqa: E402

A = importlib.import_module("07_cgm_embedding_comparison")
B = importlib.import_module("07b_embedding_comparison_sensitivity")
RCV = importlib.import_module("07c_embedding_comparison_repeated_cv")
CFG = get_config()
D, PID, check = A.D, A.PID, A.check
STRATA = list(EB["strata"])
SETS = list(EB["feature_sets"])
SENS_SETS = list(EB["sensitivity_sets"])
DR = EB["device_report"]
SEEDS = [EB["seed_start"] + r for r in range(EB["n_repeats"])]
LOW, MID, HIGH = EB["percentiles"]
PREFIX = EB["outputs"]["aggregate_prefix"]
OUT_DIR = restricted_dir(EB["outputs"]["restricted_subdir"])
PAPER_DIR = results_dir(EB["outputs"]["paper_folder"])
LABELS = CFG.labels.strata_short.raw
COMPLETE_CASE = profiles.COMPLETE_CASE
STATE: dict = {}      # filled in main() before the worker processes fork


# ---------- device-report features ----------

def device_report_features(cohort: pd.DataFrame, handcrafted: pd.DataFrame) -> pd.DataFrame:
    """TBR < 54 over all valid readings of the full record, checked against analysis 04's TBR < 70 and counts."""
    cgm = io.load_cgm(cohort.index.tolist())
    valid = cgm[cgm[io.GLUCOSE].notna()]
    grouped = valid.groupby(PID)[io.GLUCOSE]
    out = pd.DataFrame({"n_readings": grouped.size(),
                        "tbr_70_check": valid[io.GLUCOSE].lt(CFG.features.tbr_mgdl).groupby(valid[PID]).mean() * 100,
                        DR["tbr_severe_column"]: valid[io.GLUCOSE].lt(DR["tbr_severe_mgdl"]).groupby(valid[PID]).mean() * 100}).loc[cohort.index]
    check((out["n_readings"].to_numpy() == handcrafted["n_readings"].to_numpy()).all(), "valid reading counts differ from analysis 04")
    gap = float(np.abs(out["tbr_70_check"].to_numpy() - handcrafted["tbr_70_pct"].to_numpy()).max())
    check(gap <= DR["check_tolerance"], f"recomputed TBR < 70 differs from analysis 04 by {gap}")
    out.rename_axis(PID).reset_index().to_parquet(OUT_DIR / "device_report_features.parquet", index=False)
    return out[[DR["tbr_severe_column"]]]


@contextmanager
def scalar_features(minimal: list[str] | None = None, extra_extended: list[str] | None = None):
    """Paper 1 preprocessing (fit_preprocessing) with another scalar list, in memory only."""
    old_minimal, old_extended = cg.MINIMAL_FEATURES, cg.extended_scalar_features
    if minimal is not None:
        cg.MINIMAL_FEATURES = list(minimal)
    if extra_extended is not None:
        cg.extended_scalar_features = lambda window: old_extended(window) + list(extra_extended)
    try:
        yield
    finally:
        cg.MINIMAL_FEATURES, cg.extended_scalar_features = old_minimal, old_extended


def matrices(rows: np.ndarray, is_train: np.ndarray, sensitivity: bool) -> dict[str, np.ndarray]:
    """Every feature set for one population and fold; all transforms fit on the training rows."""
    emb, handcrafted = STATE["emb"], STATE["handcrafted"]
    base, _ = A.fold_matrices(rows, is_train, emb, handcrafted)
    frame = handcrafted.iloc[rows].reset_index()
    with scalar_features(minimal=DR["columns"]):
        f1a = cg.fit_preprocessing(frame, is_train, "minimal", CFG.cgm.full_window)["matrix"]
    m = {"F0": base["F0"], "F1a": f1a, "F1": base["F1"], "F2": base["F2"], "F3": base["F3"], "F3a": np.hstack([f1a, base["F2"]])}
    if sensitivity:
        with scalar_features(extra_extended=[DR["tbr_severe_column"]]):
            f1s = cg.fit_preprocessing(frame, is_train, "extended", CFG.cgm.full_window)["matrix"]
        m.update({"F1_tbr54": f1s, "F3_tbr54": np.hstack([f1s, base["F2"]])})
    return m


# ---------- models and metrics (analysis 07 settings, classes generalized to k) ----------

def fit_logistic(x_train, y_train, x_test, classes: np.ndarray) -> tuple[np.ndarray, float]:
    scores = np.zeros(len(D["logistic_c_grid"]))
    for tr, te in StratifiedKFold(D["inner_folds"], shuffle=True, random_state=D["seed"]).split(x_train, y_train):
        for i, c in enumerate(D["logistic_c_grid"]):
            scores[i] += balanced_accuracy_score(y_train[te], A.logistic(c).fit(x_train[tr], y_train[tr]).predict(x_train[te]))
    c = D["logistic_c_grid"][int(np.argmax(scores))]
    model = A.logistic(c).fit(x_train, y_train)
    check(list(model.classes_) == list(classes), "a profile class is missing from a training fold")
    return model.predict_proba(x_test), c


def macro_auroc(y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    if len(np.unique(y)) < len(classes):
        return np.nan
    if len(classes) == 2:
        return float(roc_auc_score(y, proba[:, 1]))
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))


def targets(clinical: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for name, spec in EB["targets"].items():
        y = clinical[spec["column"]].to_numpy(float)
        out[name] = np.log(y) if spec["transform"] == "log" else y
    return out


# ---------- one stratum, one repeat ----------

def run_repeat(task: tuple[str, int]) -> tuple[list, list, list]:
    stratum, seed = task
    cohort, clinical, paper = STATE["cohort"], STATE["clinical"], STATE["paper_models"][stratum]
    k = EB["strata"][stratum][0]
    classes = np.arange(1, k + 1)
    sensitivity = stratum == EB["sensitivity_stratum"]
    sets = SETS + (SENS_SETS if sensitivity else [])
    fold_all = RCV.folds_for_seed(cohort, seed)
    in_stratum = (cohort["stratum"] == stratum).to_numpy()
    profile_rows = np.flatnonzero(in_stratum & STATE["profile_eligible"])
    target_rows = np.flatnonzero(in_stratum)
    factors = clinical.iloc[profile_rows].reset_index()
    paper_labels = STATE["paper_labels"].reindex(cohort.index[profile_rows]).to_numpy()
    ys = {t: y[target_rows] for t, y in STATE["targets"].items()}
    fold_p, fold_t = fold_all[profile_rows], fold_all[target_rows]
    preds = {t: {fs: np.full(len(target_rows), np.nan) for fs in SETS} for t in ys}
    fold_rows, align_rows = [], []
    for f in range(D["n_folds"]):
        is_train, test = fold_p != f, fold_p == f
        model = profiles.fit_profile_model(factors[is_train].reset_index(drop=True), stratum)
        labels = profiles.assign_to_frozen_centroids(profiles.transform(factors, model), model)["label"].to_numpy().astype(int)
        cost = np.linalg.norm(model["centroids"][:, None, :] - B.to_space(paper["centroids"], paper, model)[None, :, :], axis=2)
        r, c = linear_sum_assignment(cost)
        mapping = {int(model["display_clusters"][i]): int(paper["display_clusters"][j]) for i, j in zip(r, c)}
        check(sorted(mapping.values()) == list(classes), "alignment is not a one-to-one renumbering")
        aligned = np.array([mapping[v] for v in labels])
        align_rows.append({"stratum": stratum, "seed": seed, "fold": f + 1, "renumbered": any(a != b for a, b in mapping.items()),
                           "agreement_heldout_vs_paper": float(np.mean(aligned[test] == paper_labels[test]))})
        m = matrices(profile_rows, is_train, sensitivity)
        for fs in sets:
            proba, chosen = fit_logistic(m[fs][is_train], aligned[is_train], m[fs][test], classes)
            fold_rows.append({"stratum": stratum, "seed": seed, "fold": f + 1, "feature_set": fs,
                              "balanced_accuracy": balanced_accuracy_score(aligned[test], classes[proba.argmax(axis=1)]),
                              "macro_auroc": macro_auroc(aligned[test], proba, classes), "chosen_C": chosen})
        is_train_t = fold_t != f
        mt = m if np.array_equal(profile_rows, target_rows) else matrices(target_rows, is_train_t, False)
        for t, y in ys.items():
            train = is_train_t & ~np.isnan(y)
            for fs in SETS:
                preds[t][fs][~is_train_t] = A.fit_ridge(mt[fs][train], y[train], mt[fs][~is_train_t])[0]
    cont_rows = []
    for t, y in ys.items():
        obs = ~np.isnan(y)
        for fs in SETS:
            cont_rows.append({"stratum": stratum, "seed": seed, "target": t, "feature_set": fs, "r2": A.r2(y[obs], preds[t][fs][obs])})
    return fold_rows, cont_rows, align_rows


# ---------- summaries ----------

def contrast_rows(wide: pd.DataFrame, pairs, extra: dict) -> list[dict]:
    out = []
    for better, reference in pairs:
        diff = (wide[better] - wide[reference]).to_numpy()
        out.append({**extra, "contrast": f"{better} minus {reference}", "n_repeats": len(diff), "median": float(np.percentile(diff, MID)),
                    "p2_5": float(np.percentile(diff, LOW)), "p97_5": float(np.percentile(diff, HIGH)),
                    "share_above_0": float(np.mean(diff > 0)), "share_above_gain_threshold": float(np.mean(diff > EB["gain_threshold"]))})
    return out


def set_rows(wide: pd.DataFrame, sets: list[str], extra: dict) -> list[dict]:
    return [{**extra, "feature_set": fs, "median": float(np.percentile(wide[fs], MID)), "p2_5": float(np.percentile(wide[fs], LOW)),
             "p97_5": float(np.percentile(wide[fs], HIGH))} for fs in sets]


def fmt(row) -> str:
    """'0.012 [-0.020, 0.041]': median [2.5th, 97.5th percentile]."""
    r = lambda x: round(float(x), 3) + 0.0  # noqa: E731  (no negative zero)
    return f"{r(row['median']):.3f} [{r(row['p2_5']):.3f}, {r(row['p97_5']):.3f}]"


def target_n_rows(cohort: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stratum in STRATA:
        in_s = (cohort["stratum"] == stratum).to_numpy()
        complete = CFG.profiles.missing_data[stratum] == COMPLETE_CASE
        prof = in_s & STATE["profile_eligible"]
        rule = ("complete cases on the six inputs (Paper 1)" if complete else
                "missing inputs imputed (iterative imputation fit on the training fold); labs after the last CGM reading set to missing")
        rows.append({"cohort": "AI-READI", "branch": f"07e profiles, {LABELS[stratum]}", "target": f"C1 to C{EB['strata'][stratum][0]}",
                     "n_analyzable": masked_count(int(prof.sum())), "n_missing": masked_count(int(in_s.sum() - prof.sum())), "rule": rule})
        for factor in io.FACTORS:
            miss = int(clinical.loc[prof, factor].isna().sum())
            rows.append({"cohort": "AI-READI", "branch": f"07e profiles, {LABELS[stratum]}", "target": f"input: {CFG.labels.variables[factor]}",
                         "n_analyzable": masked_count(int(prof.sum()) - miss), "n_missing": masked_count(miss),
                         "rule": "imputed, not excluded" if not complete else "excluded (complete cases)"})
        for t, spec in EB["targets"].items():
            y = STATE["targets"][t][in_s]
            rows.append({"cohort": "AI-READI", "branch": f"07e continuous, {LABELS[stratum]}", "target": spec["label"],
                         "n_analyzable": masked_count(int((~np.isnan(y)).sum())), "n_missing": masked_count(int(np.isnan(y).sum())),
                         "rule": "lab dated after the last CGM reading set to missing" if spec["column"] in EB["dated_labs"] else "missing at baseline"})
    return pd.DataFrame(rows)


def main() -> None:
    timer = Timer()
    cohort, emb, handcrafted, clinical = A.load_inputs()
    handcrafted = handcrafted.join(device_report_features(cohort, handcrafted))
    _, paper_models = profiles.build_profiles(io.load_clinical_frame(), io.load_split())
    gaps = profiles.compare_with_frozen_centroids(paper_models, results_dir("profile_derivation", "centroids"))
    check(max(gaps.values()) <= CFG.gate_tolerance, f"rebuilt paper centroids differ from the frozen centroids: {gaps}")
    for stratum, (k, _) in EB["strata"].items():
        check(CFG.profiles.k[stratum] == k, f"k for {stratum} differs from config/paper1.yaml")
    paper_labels = read_restricted("profile_labels").assign(**{PID: lambda f: f[PID].astype(str)}).set_index(PID)["label"]
    complete = clinical[io.FACTORS].notna().all(axis=1).to_numpy()
    case_rule = cohort["stratum"].map(lambda s: CFG.profiles.missing_data[s] == COMPLETE_CASE).to_numpy()
    STATE.update(cohort=cohort, emb=emb, handcrafted=handcrafted, clinical=clinical, paper_models=paper_models,
                 paper_labels=paper_labels, profile_eligible=~case_rule | complete, targets=targets(clinical))

    tasks = [(s, seed) for s in STRATA for seed in SEEDS]
    with ProcessPoolExecutor(EB["n_jobs"], mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(run_repeat, tasks))
    per_fold = pd.DataFrame([r for res in results for r in res[0]])
    cont = pd.DataFrame([r for res in results for r in res[1]])
    align = pd.DataFrame([r for res in results for r in res[2]])
    print(f"models done at {timer.seconds()} s")

    ref = read_aggregate("embedding_comparison_repeated_cv_per_fold")
    mine = per_fold[(per_fold.stratum == EB["reuse_check_stratum"]) & per_fold.feature_set.isin(ref.feature_set.unique())]
    merged = mine.merge(ref, on=["seed", "fold", "feature_set"], suffixes=("", "_07c"))
    check(len(merged) == len(mine) > 0, "07c per-fold rows not matched")
    reuse_gap = float(np.abs(merged["balanced_accuracy"] - merged["balanced_accuracy_07c"]).max())
    check(reuse_gap <= EB["reuse_check_tolerance"], f"non-insulin T2D F0 to F3 differ from 07c by {reuse_gap}")

    per_repeat = per_fold.groupby(["stratum", "seed", "feature_set"], as_index=False)[["balanced_accuracy", "macro_auroc"]].mean()
    contrasts, sets_summary, cont_contrasts, cont_sets = [], [], [], []
    pairs = [tuple(p) for p in EB["contrasts"]]
    for stratum in STRATA:
        sens = stratum == EB["sensitivity_stratum"]
        for metric in ("balanced_accuracy", "macro_auroc"):
            wide = per_repeat[per_repeat.stratum == stratum].pivot(index="seed", columns="feature_set", values=metric)
            extra = {"stratum": stratum, "metric": f"per-fold-mean {metric.replace('_', ' ')}"}
            sets_summary += set_rows(wide, SETS + (SENS_SETS if sens else []), extra)
            contrasts += contrast_rows(wide, pairs, {**extra, "role": "main"})
            if sens:
                contrasts += contrast_rows(wide, [tuple(p) for p in EB["sensitivity_contrasts"]], {**extra, "role": "sensitivity F1 + TBR < 54"})
        for t in EB["targets"]:
            wide = cont[(cont.stratum == stratum) & (cont.target == t)].pivot(index="seed", columns="feature_set", values="r2")
            extra = {"stratum": stratum, "target": EB["targets"][t]["label"], "metric": "R² of pooled out-of-fold predictions"}
            cont_sets += set_rows(wide, SETS, extra)
            cont_contrasts += contrast_rows(wide, pairs, extra)
    contrasts, sets_summary = pd.DataFrame(contrasts), pd.DataFrame(sets_summary)
    cont_contrasts, cont_sets = pd.DataFrame(cont_contrasts), pd.DataFrame(cont_sets)
    alignment = align.groupby("stratum").agg(folds=("fold", "size"), folds_renumbered=("renumbered", "sum"),
                                             median_agreement_heldout_vs_paper=("agreement_heldout_vs_paper", "median"),
                                             min_agreement_heldout_vs_paper=("agreement_heldout_vs_paper", "min")).reindex(STRATA).reset_index()
    n_table = target_n_rows(cohort, clinical)
    for frame, name in ((per_fold, "per_fold"), (per_repeat, "per_repeat"), (sets_summary, "feature_sets"), (contrasts, "contrasts"),
                        (cont, "continuous_per_repeat"), (cont_sets, "continuous_feature_sets"), (cont_contrasts, "continuous_contrasts"),
                        (alignment, "alignment"), (n_table, "target_n")):
        write_aggregate(frame, f"{PREFIX}_{name}")

    # paper tables
    ba = contrasts[(contrasts.metric == "per-fold-mean balanced accuracy") & (contrasts.role == "main")].set_index(["stratum", "contrast"])
    auc = contrasts[(contrasts.metric == "per-fold-mean macro auroc") & (contrasts.role == "main")].set_index(["stratum", "contrast"])
    bas = sets_summary[sets_summary.metric == "per-fold-mean balanced accuracy"].set_index(["stratum", "feature_set"])
    rows = []
    for stratum in STRATA:
        prof_n = int(((cohort["stratum"] == stratum).to_numpy() & STATE["profile_eligible"]).sum())
        rows.append({"Stratum": LABELS[stratum] + (" (exploratory)" if EB["strata"][stratum][1] == "exploratory" else ""),
                     "n": masked_count(prof_n), "k": EB["strata"][stratum][0],
                     "BA F1": fmt(bas.loc[(stratum, "F1")]), "BA F1a": fmt(bas.loc[(stratum, "F1a")]),
                     "F3 - F1": fmt(ba.loc[(stratum, "F3 minus F1")]), "F3a - F1a": fmt(ba.loc[(stratum, "F3a minus F1a")]),
                     "F2 - F1": fmt(ba.loc[(stratum, "F2 minus F1")]), "F2 - F0": fmt(ba.loc[(stratum, "F2 minus F0")]),
                     "AUROC F3 - F1": fmt(auc.loc[(stratum, "F3 minus F1")]), "AUROC F3a - F1a": fmt(auc.loc[(stratum, "F3a minus F1a")])})
    table = pd.DataFrame(rows)
    table.to_csv(PAPER_DIR / f"{EB['outputs']['table_profiles']}.csv", index=False)
    note = ("Median [2.5th, 97.5th percentile] across 20 repeats of 5-fold cross-validation (seeds 2026 to 2045). BA: per-fold-mean balanced accuracy "
            "(chance 1/k). Profiles refit per training fold with the Paper 1 recipe and aligned to the paper's centroids. F0 mean glucose; F1a device-report "
            "metrics; F1 Paper 1 extended features; F2 autoencoder embedding; F3 = F1 + F2; F3a = F1a + F2. Healthy: complete cases. Counts of 1 to 4 shown as <5.")
    (PAPER_DIR / f"{EB['outputs']['table_profiles']}.tex").write_text(
        simple_latex(table.astype(str), "Embedding comparison for clinical profiles within each glycemic stratum, AI-READI.", "tab:embedding-by-stratum",
                     note, "l" + "c" * (table.shape[1] - 1)).replace(" - ", " $-$ "))
    crow = []
    cs = cont_sets.set_index(["stratum", "target", "feature_set"])
    cc = cont_contrasts.set_index(["stratum", "target", "contrast"])
    for stratum in STRATA:
        for t, spec in EB["targets"].items():
            n_obs = int((~np.isnan(STATE["targets"][t][(cohort["stratum"] == stratum).to_numpy()])).sum())
            crow.append({"Stratum": LABELS[stratum], "Target": spec["label"], "n": masked_count(n_obs),
                         **{f"R² {fs}": f"{cs.loc[(stratum, spec['label'], fs), 'median']:.3f}" for fs in ("F0", "F1a", "F1", "F2", "F3", "F3a")},
                         "F3 - F1": fmt(cc.loc[(stratum, spec["label"], "F3 minus F1")]), "F3a - F1a": fmt(cc.loc[(stratum, spec["label"], "F3a minus F1a")])})
    ctable = pd.DataFrame(crow)
    ctable.to_csv(PAPER_DIR / f"{EB['outputs']['table_continuous']}.csv", index=False)
    (PAPER_DIR / f"{EB['outputs']['table_continuous']}.tex").write_text(
        simple_latex(ctable.astype(str), "Continuous targets within each glycemic stratum, AI-READI (ridge R²).", "tab:embedding-by-stratum-continuous",
                     "Median R² of the pooled out-of-fold predictions across 20 repeats; differences as median [2.5th, 97.5th percentile]. "
                     "Labs dated after the last CGM reading set to missing. HbA1c is a sanity target.", "ll" + "c" * (ctable.shape[1] - 2)).replace(" - ", " $-$ "))

    sens = contrasts[contrasts.role == "sensitivity F1 + TBR < 54"]
    write_numbers(EB["outputs"]["numbers_name"], {
        "seeds": SEEDS, "reuse_check_max_abs_difference_vs_07c": reuse_gap,
        "n_profiles": {s: masked_count(int(((cohort["stratum"] == s).to_numpy() & STATE["profile_eligible"]).sum())) for s in STRATA},
        "contrasts": {f"{r.stratum} | {r.metric} | {r.contrast}": {"median": r.median, "p2_5": r.p2_5, "p97_5": r.p97_5,
                                                                    "share_above_0": r.share_above_0, "share_above_gain_threshold": r.share_above_gain_threshold}
                      for r in contrasts.itertuples()},
        "continuous_contrasts": {f"{r.stratum} | {r.target} | {r.contrast}": {"median": r.median, "p2_5": r.p2_5, "p97_5": r.p97_5,
                                                                               "share_above_0": r.share_above_0}
                                 for r in cont_contrasts.itertuples()},
        "sensitivity_f1_tbr54": sens.drop(columns=["stratum", "role"]).to_dict(orient="records"),
        "alignment": alignment.set_index("stratum").to_dict(orient="index"), "runtime_s": timer.seconds()})

    with pd.option_context("display.width", 260, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        print(alignment.to_string(index=False))
        print(sets_summary.pivot_table(index=["stratum", "feature_set"], columns="metric", values="median").to_string())
        print(contrasts.to_string(index=False))
        print(cont_sets.pivot_table(index=["stratum", "target"], columns="feature_set", values="median")[SETS].to_string())
        print(cont_contrasts[cont_contrasts.contrast.isin(["F3 minus F1", "F3a minus F1a"])].to_string(index=False))
    print(f"reuse check vs 07c: max |difference| {reuse_gap}")
    print(f"07e done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
