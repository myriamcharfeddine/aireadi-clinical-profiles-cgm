"""December review additions for GRADE (review Parts D, E and F; PREREGISTRATION.md rows of 2026-12-05 after review).

Environment: paper1-cgm. Run from the repository root:
    python scripts/07_review_additions.py --comparison       F0 to F3, F1a, F3a in the primary comparison (step 3 design),
                                                              per-arm profile prediction and continuous targets
    python scripts/07_review_additions.py --complete-cases   core replication estimates in complete cases (step 3b code)
    python scripts/07_review_additions.py --summarize        summaries, Table S4 without the replication verdicts, target n
Reuses step 3 (load, profile refit and alignment, folds, contrasts), step 3b (population, profiles, reverse and prediction
analyses), step 6 (claim labels, table writer) and Paper 1 analysis 07e (device-report preprocessing, classifier). F0 to F3
are checked to reproduce step 3 fold by fold. Earlier outputs are not changed, except Table S4, regenerated on request
without its "Replicated" columns. Writes to grade_work/review/ and grade_work/paper/ (aggregate tables only, counts of 1
to 4 shown as <5), then copies the aggregate files into the paper repository.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_validation import config as C  # noqa: E402

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = C.REVIEW_THREADS

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import shutil  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from cgmprofiles import cgm_groups as cg  # noqa: E402
from cgmprofiles import io  # noqa: E402
from cgmprofiles.config import get_config  # noqa: E402
from grade_validation import cgm as gcgm  # noqa: E402

S3 = importlib.import_module("04_comparison")          # also puts paper1 analyses/ on the path
S3B = importlib.import_module("05_paper1_replication")
S6 = importlib.import_module("06_paper_outputs")
E = importlib.import_module(C.REVIEW_PAPER1_MODULE_07E)
A, D = S3.A, S3.D
P1 = get_config()
FULL = P1.cgm.full_window
SETS = list(C.REVIEW_SETS)
CONTRASTS = [f"{b} vs {r}" for b, r in C.REVIEW_CONTRASTS]
ANALYSIS = "primary_c1c3"
LOW, MID, HIGH = C.PERCENTILES
LAB_RULE = f"labs within {C.LAB_WINDOW_DAYS} days of CGM; waist-to-hip from the nearest annual visit"
STATE: dict = {}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def mask(n) -> str:
    return C.MASK_SMALL if 1 <= int(n) <= C.SMALL_MAX else str(int(n))


# ---------- device-report feature TBR < 54 ----------

def tbr_severe(data: pd.DataFrame, handcrafted: pd.DataFrame) -> pd.Series:
    """TBR < 54 over every valid reading of the 15-minute full record, checked against step 2's TBR < 70 and counts."""
    cgm = gcgm.long_frame(data[C.PID].tolist())
    valid = cgm[cgm[io.GLUCOSE].notna()]
    by = valid[io.PID]
    n = valid.groupby(by).size().loc[data[C.PID]].to_numpy()
    tbr70 = (valid[io.GLUCOSE].lt(P1.features.tbr_mgdl).groupby(by).mean() * 100).loc[data[C.PID]].to_numpy()
    check((n == handcrafted["n_readings"].to_numpy()).all(), "valid reading counts differ from step 2")
    gap = float(np.abs(tbr70 - handcrafted["tbr_70_pct"].to_numpy()).max())
    check(gap <= C.REVIEW_CHECK_TOLERANCE, f"recomputed TBR < 70 differs from step 2 by {gap}")
    return pd.Series((valid[io.GLUCOSE].lt(C.TBR_SEVERE_MGDL).groupby(by).mean() * 100).loc[data[C.PID]].to_numpy(),
                     index=handcrafted.index, name=C.TBR_SEVERE_COLUMN)


def matrices(rows: np.ndarray, is_train: np.ndarray) -> dict[str, np.ndarray]:
    base, _ = A.fold_matrices(rows, is_train, STATE["emb"], STATE["handcrafted"])
    frame = STATE["handcrafted"].iloc[rows].reset_index()
    with E.scalar_features(minimal=E.DR["columns"]):
        f1a = cg.fit_preprocessing(frame, is_train, "minimal", FULL)["matrix"]
    return {"F0": base["F0"], "F1a": f1a, "F1": base["F1"], "F2": base["F2"], "F3": base["F3"], "F3a": np.hstack([f1a, base["F2"]])}


# ---------- comparison (step 3 design) ----------

def run_repeat(task: tuple[int, int]) -> tuple[list, list]:
    repeat, seed = task
    pop, rows, inputs, k = STATE["pop"], STATE["rows"], STATE["inputs"], STATE["k"]
    reference, ref_labels, key, arms, targets = STATE["reference"], STATE["ref_labels"], STATE["key"], STATE["arms"], STATE["targets"]
    classes = np.arange(1, k + 1)
    fold = S3.folds_for(key, seed)
    preds = {t: {fs: np.full(len(pop), np.nan) for fs in SETS} for t in targets}
    fold_rows = []
    for f in range(C.N_FOLDS):
        is_train, test = fold != f, fold == f
        model, labels = S3.fit_and_assign(pop[is_train], pop, inputs, k)
        mapping = S3.align(model, reference, inputs)
        check(sorted(mapping.values()) == list(classes), "alignment is not a one-to-one renumbering")
        aligned = np.array([mapping[v] for v in labels])
        m = matrices(rows, is_train)
        for fs in SETS:
            proba, _ = E.fit_logistic(m[fs][is_train], aligned[is_train], m[fs][test], classes)
            predicted = classes[proba.argmax(axis=1)]
            row = {"repeat": repeat, "seed": seed, "fold": f + 1, "feature_set": fs,
                   "balanced_accuracy": balanced_accuracy_score(aligned[test], predicted),
                   "macro_auroc": E.macro_auroc(aligned[test], proba, classes)}
            for arm in C.PRIMARY_ARMS:
                in_arm = arms[test] == arm
                row[f"ba_{arm}"] = balanced_accuracy_score(aligned[test][in_arm], predicted[in_arm])
                row[f"auroc_{arm}"] = E.macro_auroc(aligned[test][in_arm], proba[in_arm], classes)
            fold_rows.append(row)
        for t, y in targets.items():
            train = is_train & ~np.isnan(y)
            for fs in SETS:
                preds[t][fs][test] = A.fit_ridge(m[fs][train], y[train], m[fs][test])[0]
    cont_rows = []
    for t, y in targets.items():
        for scope in ("pooled", *C.PRIMARY_ARMS):
            obs = ~np.isnan(y) & ((arms == scope) if scope != "pooled" else True)
            for fs in SETS:
                cont_rows.append({"repeat": repeat, "seed": seed, "target": t, "scope": scope, "feature_set": fs, "n": int(obs.sum()),
                                  "r2": A.r2(y[obs], preds[t][fs][obs])})
    return fold_rows, cont_rows


def comparison() -> None:
    out = C.REVIEW_DIR
    out.mkdir(parents=True, exist_ok=True)
    spec = C.ANALYSES[ANALYSIS]
    data, handcrafted, emb = S3.load()
    handcrafted = handcrafted.join(tbr_severe(data, handcrafted))
    inputs, k = list(spec["inputs"]), spec["k"]
    rows = np.flatnonzero(data["arm"].isin(spec["arms"]).to_numpy())
    pop = data.iloc[rows].reset_index(drop=True)
    reference, ref_labels = S3.fit_and_assign(pop, pop, inputs, k)
    saved = pd.read_csv(C.STEP3_DIR / ANALYSIS / "reference_labels.csv", dtype=C.READ_DTYPE)
    check(saved[C.PID].tolist() == pop[C.PID].tolist() and (saved["reference_label"].to_numpy() == ref_labels).all(), "reference labels differ from step 3")
    STATE.update(pop=pop, rows=rows, inputs=inputs, k=k, reference=reference, ref_labels=ref_labels, emb=emb, handcrafted=handcrafted,
                 key=(pop["arm"] + "_C" + pd.Series(ref_labels).astype(str)).to_numpy(), arms=pop["arm"].to_numpy(),
                 targets={t: (np.log(pop[t].to_numpy(float)) if tr == "log" else pop[t].to_numpy(float)) for t, tr in C.CONTINUOUS_TARGETS.items()})
    with ProcessPoolExecutor(C.REVIEW_JOBS, mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(run_repeat, list(enumerate(C.CV_SEEDS, start=1))))
    per_fold = pd.DataFrame([r for res in results for r in res[0]])
    cont = pd.DataFrame([r for res in results for r in res[1]])

    step3 = pd.read_csv(C.STEP3_DIR / ANALYSIS / "per_fold.csv")
    merged = per_fold.merge(step3, on=["seed", "fold", "feature_set"], suffixes=("", "_step3"))
    check(len(merged) == len(step3[step3.feature_set.isin(SETS)]) > 0, "step 3 per-fold rows not matched")
    gaps = {c: float(np.abs(merged[c] - merged[f"{c}_step3"]).max()) for c in ["balanced_accuracy", *[f"ba_{a}" for a in C.PRIMARY_ARMS]]}
    check(max(gaps.values()) <= C.REVIEW_CHECK_TOLERANCE, f"F0 to F3 differ from step 3: {gaps}")
    step3_cont = pd.read_csv(C.STEP3_DIR / f"{C.CONTINUOUS_ANALYSIS}_per_repeat.csv")
    mc = cont[cont.scope == "pooled"].merge(step3_cont, on=["seed", "target", "feature_set"], suffixes=("", "_step3"))
    cont_gap = float(np.abs(mc["r2"] - mc["r2_step3"]).max())
    check(len(mc) == len(step3_cont[step3_cont.feature_set.isin(SETS)]) and cont_gap <= C.REVIEW_CHECK_TOLERANCE, f"continuous R² differ from step 3 by {cont_gap}")
    per_fold.to_csv(out / "per_fold.csv", index=False)
    cont.to_csv(out / "continuous_per_repeat.csv", index=False)
    (out / "comparison_info.json").write_text(json.dumps({"n": len(pop), "step3_max_abs_difference": gaps, "continuous_max_abs_difference": cont_gap,
                                                          "tbr_54_median": float(handcrafted[C.TBR_SEVERE_COLUMN].iloc[rows].median())}, indent=2))
    print(json.dumps(gaps), cont_gap)


# ---------- complete-case replication (step 3b code) ----------

def complete_cases() -> None:
    out = C.REVIEW_DIR
    out.mkdir(parents=True, exist_ok=True)
    gcgm.configure_15min()
    data, features = S3B.population("primary")
    cc = data[io.FACTORS].notna().all(axis=1).to_numpy()
    data, features = data[cc].reset_index(drop=True), features[cc].reset_index(drop=True)
    data, _ = S3B.derive_profiles(data, C.POPULATIONS_3B["primary"]["paper1_stratum"])
    rev_rows, rev_eta, _, rev_info = S3B.reverse_analysis(data, features)
    pred_rows = S3B.prediction_analysis(data, features)
    stats = pd.DataFrame(rev_rows + pred_rows)
    stats.to_csv(out / "complete_case_claims_statistics.csv", index=False)
    rev_eta.to_csv(out / "complete_case_reverse_clinical_eta.csv", index=False)
    info = {"n": len(data), "n_train": int((data.split == "train").sum()), "profile_sizes": {f"C{c}": int((data.label == c).sum()) for c in S3B.GROUPS},
            "cgm_train_group_sizes": rev_info["train_group_sizes"], "min_train_group_ok": rev_info["min_train_group_ok"]}
    (out / "complete_case_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


# ---------- summaries, Table S4, target n ----------

def summary_rows(wide: pd.DataFrame, extra: dict) -> list[dict]:
    out = []
    for better, reference in C.REVIEW_CONTRASTS:
        diff = (wide[better] - wide[reference]).to_numpy()
        out.append({**extra, "contrast": f"{better} vs {reference}", "n_repeats": len(diff), "median": float(np.percentile(diff, MID)),
                    "p2_5": float(np.percentile(diff, LOW)), "p97_5": float(np.percentile(diff, HIGH)),
                    "share_above_0": float(np.mean(diff > 0)), "share_above_0_03": float(np.mean(diff > C.REPORT_GAIN))})
    return out


def set_rows(wide: pd.DataFrame, extra: dict) -> list[dict]:
    return [{**extra, "feature_set": fs, "median": float(np.percentile(wide[fs], MID)), "p2_5": float(np.percentile(wide[fs], LOW)),
             "p97_5": float(np.percentile(wide[fs], HIGH))} for fs in SETS]


def table_s4() -> list[str]:
    """Table S4 as in the paper: Finding | AI-READI | GRADE | GRADE glargine (95% CI), no replication verdicts."""
    c = pd.read_csv(C.STEP3B_DIR / "summary_claims.csv")
    out = pd.DataFrame({"Finding": c["claim"].map(S6.pretty),
                        "AI-READI [95% CI]": [S6.fmt_ci(r.aireadi, r.aireadi_ci_low, r.aireadi_ci_high) for r in c.itertuples()],
                        "GRADE [95% CI]": [S6.fmt_ci(r.primary, r.primary_ci_low, r.primary_ci_high) for r in c.itertuples()],
                        "GRADE glargine [95% CI]": [S6.fmt_ci(r.glargine, r.glargine_ci_low, r.glargine_ci_high) for r in c.itertuples()]})
    patterns = pd.read_csv(C.PAPER_DIR / "forward_patterns_matched.csv")
    full = patterns[patterns.window == C.FEATURE_WINDOW]
    extra = [{"Finding": f"Pairwise pattern, matched phenotypes: {S6.METRIC_LABELS[m]} (full record)",
              "AI-READI [95% CI]": "; ".join(full[full.metric == m].aireadi), "GRADE [95% CI]": "; ".join(full[full.metric == m].grade_matched),
              "GRADE glargine [95% CI]": "not assessed"} for m in S6.METRIC_LABELS]
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    return S6.write_table(out, "table_s4_replication", "Paper 1 findings in AI-READI and GRADE.",
                          "Point estimates with 95% CIs. GRADE: three non-insulin arms pooled; glargine arm exploratory. Null values: 0; 0.5 for AUROC; "
                          "1/3 for balanced accuracy. AI-READI held-out ARI between windows is rounded to 2 decimals in Paper 1 because its n is masked. "
                          "Pairwise patterns use Dunn tests with Holm correction within each metric, in AI-READI phenotype labels.")


def target_n(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pops = {"primary (three non-insulin arms)": data[data.arm.isin(C.PRIMARY_ARMS)], "glargine": data[data.arm.isin(C.SECONDARY_ARMS)]}
    for name, pop in pops.items():
        rows.append({"cohort": "GRADE", "branch": f"Profiles (step 3 comparison and step 3b replication), {name}", "target": "C1 to C3",
                     "n_analyzable": mask(len(pop)), "n_missing": "0", "rule": f">= {C.MIN_VALID_DAYS} valid CGM days; missing inputs imputed"})
        for factor in io.FACTORS:
            miss = int(pop[factor].isna().sum())
            rows.append({"cohort": "GRADE", "branch": f"Profiles, {name}", "target": f"input: {P1.labels.variables[factor]}", "n_analyzable": mask(len(pop) - miss),
                         "n_missing": mask(miss), "rule": f"imputed, not excluded ({LAB_RULE})"})
    primary = pops["primary (three non-insulin arms)"]
    cc = int(primary[io.FACTORS].notna().all(axis=1).sum())
    rows.append({"cohort": "GRADE", "branch": "Complete-case sensitivity, primary", "target": "C1 to C3 and core replication estimates",
                 "n_analyzable": mask(cc), "n_missing": mask(len(primary) - cc), "rule": f"all six profile inputs observed ({LAB_RULE})"})
    for scope in ("pooled", *C.PRIMARY_ARMS):
        pop = primary if scope == "pooled" else primary[primary.arm == scope]
        for t in C.CONTINUOUS_TARGETS:
            miss = int(pop[t].isna().sum())
            rows.append({"cohort": "GRADE", "branch": f"Continuous targets, primary, {scope if scope != 'pooled' else 'arms pooled'}",
                         "target": C.CONTINUOUS_LABELS[t], "n_analyzable": mask(len(pop) - miss), "n_missing": mask(miss),
                         "rule": LAB_RULE if t != "target_bmi" else "BMI at the CGM visit"})
    return pd.DataFrame(rows)


def summarize() -> None:
    out = C.REVIEW_DIR
    per_fold = pd.read_csv(out / "per_fold.csv")
    cont = pd.read_csv(out / "continuous_per_repeat.csv")
    contrasts, sets = [], []
    for metric, prefix in (("balanced_accuracy", "ba"), ("macro_auroc", "auroc")):
        label = f"per-fold-mean {metric.replace('_', ' ')}"
        wide = per_fold.groupby(["repeat", "feature_set"])[metric].mean().unstack()[SETS]
        contrasts += summary_rows(wide, {"scope": "arms pooled", "metric": label})
        sets += set_rows(wide, {"scope": "arms pooled", "metric": label})
        for arm in C.PRIMARY_ARMS:
            wide = per_fold.groupby(["repeat", "feature_set"])[f"{prefix}_{arm}"].mean().unstack()[SETS]
            contrasts += summary_rows(wide, {"scope": arm, "metric": label})
            sets += set_rows(wide, {"scope": arm, "metric": label})
    cont_contrasts, cont_sets = [], []
    for (t, scope), block in cont.groupby(["target", "scope"], sort=False):
        n = int(block["n"].iloc[0])
        if scope != "pooled" and n < C.ARM_MIN_ANALYZABLE_N:
            continue
        wide = block.pivot(index="repeat", columns="feature_set", values="r2")[SETS]
        extra = {"target": C.CONTINUOUS_LABELS[t], "scope": scope, "n": mask(n), "metric": "R² of pooled out-of-fold predictions"}
        cont_contrasts += summary_rows(wide, extra)
        cont_sets += set_rows(wide, extra)
    contrasts, sets, cont_contrasts, cont_sets = map(pd.DataFrame, (contrasts, sets, cont_contrasts, cont_sets))

    full_stats = pd.read_csv(C.STEP3B_DIR / "primary" / "claims_statistics.csv").set_index("statistic")
    full_eta = pd.read_csv(C.STEP3B_DIR / "primary" / "reverse_clinical_eta.csv").set_index("factor")
    cc_stats = pd.read_csv(out / "complete_case_claims_statistics.csv").set_index("statistic")
    cc_eta = pd.read_csv(out / "complete_case_reverse_clinical_eta.csv").set_index("factor")
    full_info = json.loads((C.STEP3B_DIR / "primary" / "info.json").read_text())
    cc_info = json.loads((out / "complete_case_info.json").read_text())
    cc_rows = []
    for key, label in C.CORE_REPLICATION.items():
        if key.startswith("eta "):
            f = key.split(" ", 1)[1]
            a, b = full_eta.loc[f, ["eta_squared", "ci_low", "ci_high"]], cc_eta.loc[f, ["eta_squared", "ci_low", "ci_high"]]
        else:
            a, b = full_stats.loc[key, ["value", "ci_low", "ci_high"]], cc_stats.loc[key, ["value", "ci_low", "ci_high"]]
        cc_rows.append({"estimate": label, f"all participants (n = {full_info['n']})": S6.fmt_ci(*a),
                        f"complete cases (n = {mask(cc_info['n'])})": S6.fmt_ci(*b), "value_all": a.iloc[0], "value_complete_cases": b.iloc[0]})
    cc_table = pd.DataFrame(cc_rows)
    step3_cc = pd.read_csv(C.STEP3_DIR / "summary_contrasts.csv")
    step3_cc = step3_cc[step3_cc.analysis.isin([ANALYSIS, "sens_complete_cases"])]
    step3_sets = pd.read_csv(C.STEP3_DIR / "summary_feature_sets.csv")
    step3_sets = step3_sets[step3_sets.analysis.isin([ANALYSIS, "sens_complete_cases"])]

    data, _, _ = S3.load()
    n_table = target_n(data)
    files = {"comparison_contrasts.csv": contrasts, "comparison_feature_sets.csv": sets, "continuous_contrasts.csv": cont_contrasts,
             "continuous_feature_sets.csv": cont_sets, "complete_case_replication.csv": cc_table,
             "complete_case_comparison_contrasts.csv": step3_cc, "complete_case_comparison_feature_sets.csv": step3_sets, "target_n_grade.csv": n_table}
    for name, frame in files.items():
        frame.to_csv(out / f"summary_{name}", index=False)
    s4 = table_s4()

    shared = C.PAPER1_PAPER_RESULTS / "summaries" / "review"
    shared.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copy2(out / f"summary_{name}", shared / f"summary_{name}")
    for name in ("comparison_info.json", "complete_case_info.json"):
        shutil.copy2(out / name, shared / name)
    for name in s4:
        shutil.copy2(C.PAPER_DIR / name, C.PAPER1_PAPER_RESULTS / "paper" / name)

    with pd.option_context("display.width", 260, "display.max_rows", 300, "display.float_format", "{:.3f}".format):
        print(sets.pivot_table(index=["scope", "feature_set"], columns="metric", values="median").to_string())
        print(contrasts.to_string(index=False))
        print(cont_sets.pivot_table(index=["target", "scope"], columns="feature_set", values="median")[SETS].to_string())
        print(cont_contrasts[cont_contrasts.contrast.isin(["F3 vs F1", "F3a vs F1a"])].to_string(index=False))
        print(cc_table.drop(columns=["value_all", "value_complete_cases"]).to_string(index=False))
        print(step3_cc[step3_cc.contrast.isin(["F2 vs F1", "F3 vs F1", "F2 vs F0"])].drop(columns=["share_above_0_02"]).to_string(index=False))
    print("Table S4:", s4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", action="store_true")
    parser.add_argument("--complete-cases", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not (args.comparison or args.complete_cases or args.summarize):
        parser.error("give --comparison, --complete-cases or --summarize")
    if args.comparison:
        comparison()
    if args.complete_cases:
        complete_cases()
    if args.summarize:
        summarize()


if __name__ == "__main__":
    main()
