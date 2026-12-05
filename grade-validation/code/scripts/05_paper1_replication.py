"""Step 3b: replicate Paper 1's core claims in GRADE with Paper 1's own code and settings.

Environment: paper1-cgm. Run from the repository root:
    python scripts/05_paper1_replication.py --population primary     (three non-insulin arms pooled)
    python scripts/05_paper1_replication.py --population glargine    (exploratory)
    python scripts/05_paper1_replication.py --summarize
Design (PREREGISTRATION.md section 11, step 3b rows): participants with >= 5 valid days; profiles fit on a 71%
training subset drawn within arm (seed 2026) and everyone assigned to the frozen centroids (Paper 1's design);
CGM at 15 min sampling (grade_validation.cgm); Paper 1 seeds, resample and permutation counts; prediction CIs by
bootstrap only. Writes only to grade_work/step3b/ (aggregate tables; profile labels at participant level).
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
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import chi2_contingency, kruskal  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score  # noqa: E402

from cgmprofiles import agreement as ag  # noqa: E402
from cgmprofiles import cgm_groups as cg  # noqa: E402
from cgmprofiles import forward, io, profiles, stats, temporal  # noqa: E402
from cgmprofiles import prediction as pr  # noqa: E402
from cgmprofiles import windows as wn  # noqa: E402
from cgmprofiles.cgm_metrics import CV, MEAN, METRICS, TIR, WINDOWS, window_metrics  # noqa: E402
from cgmprofiles.config import get_config  # noqa: E402
from grade_validation import cgm as gcgm  # noqa: E402

P1 = get_config()
SEEDS, N_BOOT, N_PERM = P1.seeds, P1.bootstrap.n_default, P1.permutation.n_agreement
HBA1C = P1.columns.hba1c
FULL = P1.cgm.full_window
GROUPS = [1, 2, 3]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def ci_row(name: str, value: float, low: float, high: float, null: float, **extra) -> dict:
    return {"statistic": name, "value": float(value), "ci_low": float(low), "ci_high": float(high), "null": null,
            "ci_excludes_null": bool(low > null or high < null), **extra}


# ---------- population, training subset and profiles ----------

def population(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = C.POPULATIONS_3B[name]
    data = pd.read_parquet(C.DATASET_PARQUET)
    data = data[data["arm"].isin(spec["arms"])].sort_values(C.PID).reset_index(drop=True)
    sex = pd.read_csv(C.PARTICIPANT_CSV, dtype=C.READ_DTYPE, usecols=[C.PID, C.SEX_COLUMN]).set_index(C.PID)[C.SEX_COLUMN]
    data["female"] = (data[C.PID].map(sex) == C.FEMALE_VALUE).astype(int)
    rng = np.random.default_rng(C.TRAIN_SEED)
    is_train = np.zeros(len(data), bool)
    for arm in spec["arms"]:
        idx = np.flatnonzero(data["arm"].to_numpy() == arm)
        is_train[idx[rng.permutation(len(idx))[:int(round(C.TRAIN_FRACTION * len(idx)))]]] = True
    data["split"] = np.where(is_train, "train", "held-out")
    features = data[[c for c in data.columns if c.startswith(C.FEATURE_PREFIX_F1)]].rename(columns=lambda c: c[len(C.FEATURE_PREFIX_F1):])
    features.insert(0, io.PID, data[C.PID])
    return data, features


def derive_profiles(data: pd.DataFrame, stratum: str) -> tuple[pd.DataFrame, dict]:
    train = data[data.split == "train"].reset_index(drop=True)
    model = profiles.fit_profile_model(train, stratum)
    assigned = profiles.assign_to_frozen_centroids(profiles.transform(data, model), model)
    out = data.assign(label=assigned["label"].to_numpy().astype(int), relative_margin=assigned["relative_margin"].to_numpy())
    return out, model


# ---------- analyses ----------

def forward_analysis(data: pd.DataFrame, cgm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    by_window = {}
    for window, hours in P1.cgm.windows.raw.items():
        m = window_metrics(cgm, hours).set_index(io.PID).loc[data[C.PID]].reset_index()
        by_window[window] = m.assign(label=data["label"].to_numpy())
    eta_ci, dunn = forward.eta_intervals_and_tests(data, by_window)
    profile_means = pd.concat([by_window[w].groupby("label")[METRICS].mean().assign(window=w) for w in WINDOWS]).reset_index()
    return eta_ci, dunn, profile_means, by_window


def profile_table(data: pd.DataFrame, arms: tuple) -> pd.DataFrame:
    """Table 1 style: median [IQR] or n (%) by profile; counts of 1 to 4 masked, one complement masked per block column."""
    rows = [{"variable": "n", **{f"C{c}": int((data.label == c).sum()) for c in GROUPS}, "all": len(data), "p_value": np.nan}]
    continuous = [("Age, years", "participants_age"), ("BMI, kg/m2", "bmi_baseline"), ("HbA1c, %", "hba1c_percent_baseline"),
                  ("C-peptide, ng/mL", "c_peptide_ngml_baseline"), ("TG/HDL ratio (mg/dL)", "tg_hdl_ratio"),
                  ("Waist-to-hip ratio", "waist_to_hip_ratio_baseline")]
    fmt = lambda s: f"{s.median():.2f} [{s.quantile(0.25):.2f}, {s.quantile(0.75):.2f}]"  # noqa: E731
    for label, column in continuous:
        groups = [data.loc[data.label == c, column].dropna() for c in GROUPS]
        rows.append({"variable": label, **{f"C{c}": fmt(g) for c, g in zip(GROUPS, groups)}, "all": fmt(data[column].dropna()),
                     "p_value": float(kruskal(*groups).pvalue), "missing_n": int(data[column].isna().sum())})
    blocks = [("Female", data["female"].map({1: "female", 0: "male"}), ["female"])]
    if len(arms) > 1:
        blocks.append(("Arm", data["arm"], list(arms)))
    for block, series, levels in blocks:
        table = pd.crosstab(series, data["label"]).reindex(index=sorted(series.unique()), columns=GROUPS, fill_value=0)
        p = float(chi2_contingency(table.to_numpy(), correction=False)[1])
        cells = {}
        for level in levels:
            for c in GROUPS:
                cells[(level, c)] = int(table.loc[level, c])
        masked = {k for k, v in cells.items() if 1 <= v <= C.SMALL_MAX}
        for c in GROUPS:   # complementary masking within each profile column of the block
            in_col = [k for k in cells if k[1] == c]
            if len([k for k in in_col if k in masked]) == 1:
                masked.add(min((k for k in in_col if k not in masked), key=lambda k: cells[k]))
        for level in levels:
            row = {"variable": f"{block}: {level}", "p_value": p}
            for c in GROUPS:
                n_c = int((data.label == c).sum())
                v = cells[(level, c)]
                row[f"C{c}"] = (C.MASK_SMALL if 1 <= v <= C.SMALL_MAX else C.MASK_COMPLEMENT) if (level, c) in masked else f"{v} ({100 * v / n_c:.1f}%)"
            total = int(table.loc[level].sum())
            row["all"] = C.MASK_SMALL if 1 <= total <= C.SMALL_MAX else f"{total} ({100 * total / len(data):.1f}%)"
            rows.append(row)
    return pd.DataFrame(rows)


def reverse_analysis(data: pd.DataFrame, features: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, np.ndarray, dict]:
    is_train = (data.split == "train").to_numpy()
    prep = cg.fit_preprocessing(features, is_train, "extended", FULL)
    km = cg.kmeans_partition(prep["matrix"], is_train, features[MEAN].to_numpy(float), P1.cgm_groups.k_primary)
    groups, profile = km["labels"], data["label"].to_numpy()
    observed = ag.agreement(groups, profile)
    null = ag.permutation_null(groups, profile, np.random.default_rng(SEEDS.b4_permutation), N_PERM)
    ci = ag.bootstrap_agreement(groups, profile, np.random.default_rng(SEEDS.b4_bootstrap), N_BOOT)
    rows = [ci_row(f"reverse {m}", v, *ci[m], 0.0, perm_p=stats.upper_p(null[m], v), null_mean=float(null[m].mean())) for m, v in observed.items()]
    rng = np.random.default_rng(SEEDS.b3_bootstrap)
    eta_rows = []
    for factor in io.FACTORS:
        values = data[factor].to_numpy(float)
        eta, p, n = stats.kruskal_eta_squared(values, groups)
        low, high = stats.bootstrap_eta_squared(values, groups, rng, N_BOOT)
        eta_rows.append({"factor": factor, "n": n, "eta_squared": eta, "ci_low": low, "ci_high": high, "p_value": p})
    info = {"train_group_sizes": np.bincount(groups[is_train], minlength=4)[1:].tolist(), "profile_pcs": prep.get("profile_pcs"),
            "min_train_group_ok": bool(np.bincount(groups[is_train])[1:].min() >= P1.cgm_groups.min_cluster_n),
            "contingency_all": pd.crosstab(groups, profile).to_dict()}
    return rows, pd.DataFrame(eta_rows), groups, info


def prediction_analysis(data: pd.DataFrame, features: pd.DataFrame) -> list[dict]:
    profile = data["label"].to_numpy().astype(int)
    classes = np.unique(profile)
    fold_list = pr.folds(profile)
    matrices = pr.fold_matrices(features, "extended", FULL, fold_list)
    rows = []
    for factor in io.FACTORS:
        y = data[factor].to_numpy(float)
        obs = ~np.isnan(y)
        oof, _ = pr.ridge_cv(matrices, y, fold_list)
        yo, po = y[obs], oof[:, 0][obs]
        low, high = pr.bootstrap_ci(lambda idx: r2_score(yo[idx], po[idx]), len(yo), SEEDS.b5_bootstrap)
        rows.append(ci_row(f"R2 CGM to {factor}", r2_score(yo, po), low, high, 0.0, n=int(obs.sum())))
    hba1c_mats = pr.hba1c_matrices(data[HBA1C].to_numpy(float), fold_list)
    specs = {"CGM features": matrices, "HbA1c plus CGM features": [np.hstack([h, m]) for h, m in zip(hba1c_mats, matrices)],
             "HbA1c alone": hba1c_mats}
    fitted = Parallel(n_jobs=C.PREDICTION_JOBS)(delayed(pr.logistic_cv)(m, profile, fold_list) for m in specs.values())
    proba = {name: f[0] for name, f in zip(specs, fitted)}

    def metric_at(p_matrix, idx, metric):
        if metric == "balanced_accuracy":
            return balanced_accuracy_score(profile[idx], classes[p_matrix[idx].argmax(axis=1)])
        return roc_auc_score(profile[idx], p_matrix[idx], multi_class="ovr", average="macro", labels=classes)

    chance = {"balanced_accuracy": 1 / len(classes), "macro_auroc": 0.5}
    every = np.arange(len(profile))
    for name in specs:
        for metric in ("macro_auroc", "balanced_accuracy"):
            low, high = pr.bootstrap_ci(lambda idx: metric_at(proba[name], idx, metric), len(profile), SEEDS.b5_bootstrap, skip_errors=True)
            rows.append(ci_row(f"profiles from {name}: {metric}", metric_at(proba[name], every, metric), low, high, chance[metric]))
        if name == "HbA1c plus CGM features":
            for metric in ("macro_auroc", "balanced_accuracy"):
                gain = metric_at(proba[name], every, metric) - metric_at(proba["HbA1c alone"], every, metric)
                low, high = pr.bootstrap_ci(lambda idx: metric_at(proba[name], idx, metric) - metric_at(proba["HbA1c alone"], idx, metric),
                                            len(profile), SEEDS.b5_bootstrap, skip_errors=True)
                rows.append(ci_row(f"gain HbA1c plus CGM over HbA1c: {metric}", gain, low, high, 0.0))
    return rows


def temporal_analysis(data: pd.DataFrame, cgm: pd.DataFrame) -> tuple[list[dict], dict]:
    elig = wn.eligibility(cgm, C.TEMPORAL_DESIGN).set_index(io.PID).loc[data[C.PID]]
    keep = elig["eligible"].to_numpy()
    sub = data[keep].reset_index(drop=True)
    ids = sub[C.PID].tolist()
    is_train = (sub.split == "train").to_numpy()
    zones = pd.Series(C.TIMEZONE_NO_CONVERSION, index=ids)
    feats = temporal.window_features(cgm, C.TEMPORAL_DESIGN, zones, ids)
    gap = temporal.feature_gate(cgm, C.TEMPORAL_DESIGN, ids, feats)
    check(gap <= P1.gate_tolerance, f"window features differ from a direct recomputation by {gap}")
    frozen = cg.fit_frozen(feats["A"], is_train, FULL)
    labels_a = frozen["partition"]["labels"]
    labels_b = cg.nearest_labels(cg.apply_frozen(frozen["info"], feats["B"]), frozen["partition"]["centroids"])
    heldout = ~is_train
    offset = P1.temporal.designs[C.TEMPORAL_DESIGN]["seed_offset"]
    between = ag.window_agreement(labels_a[heldout], labels_b[heldout], len(GROUPS), SEEDS.t2_bootstrap + offset * 10, SEEDS.t2_permutation + offset * 10)
    rows = [ci_row(f"temporal held-out {m} between windows", r["value"], r["ci_low"], r["ci_high"], 0.0 if m != "percent_agreement" else np.nan,
                   perm_p=r["p_permutation"]) for m, r in between.items() if m in ("ARI", "kappa", "percent_agreement")]
    profile_rows = temporal.t3_agreement(labels_a, labels_b, sub["label"].to_numpy(int), offset)
    for r in profile_rows:
        if r["statistic"] == "ARI":
            for w in ("A", "B"):
                rows.append(ci_row(f"temporal ARI with profiles, window {w}", r[f"{w}_value"], r[f"{w}_ci_low"], r[f"{w}_ci_high"], 0.0,
                                   perm_p=r[f"{w}_p_permutation"]))
    info = {"eligible": int(keep.sum()), "of": len(data), "heldout_eligible": int(heldout.sum()),
            "train_group_sizes_window_a": np.bincount(labels_a[is_train], minlength=4)[1:].tolist()}
    return rows, info


def glp1_check(data: pd.DataFrame, cv_full: np.ndarray, arms: tuple) -> pd.DataFrame:
    """Descriptive: CV by arm, and CV by profile within each arm (mean, KW eta squared)."""
    frame = data.assign(cv=cv_full)
    rows = []
    if len(arms) > 1:
        eta, p, n = stats.kruskal_eta_squared(frame["cv"].to_numpy(float), frame["arm"].to_numpy())
        rows.append({"level": "by arm", "group": "all", "n": n, "eta_squared": eta, "p_value": p,
                     **{f"mean_cv_{a}": float(frame.loc[frame.arm == a, "cv"].mean()) for a in arms}})
    for arm in arms:
        f = frame[frame.arm == arm]
        eta, p, n = stats.kruskal_eta_squared(f["cv"].to_numpy(float), f["label"].to_numpy())
        rows.append({"level": "by profile within arm", "group": arm, "n": n, "eta_squared": eta, "p_value": p,
                     **{f"mean_cv_C{c}": float(f.loc[f.label == c, "cv"].mean()) for c in GROUPS},
                     **{f"n_C{c}": int((f.label == c).sum()) for c in GROUPS}})
    return pd.DataFrame(rows)


def run(name: str) -> None:
    out = C.STEP3B_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    sine = gcgm.configure_15min()
    spec = C.POPULATIONS_3B[name]
    data, features = population(name)
    data, model = derive_profiles(data, spec["paper1_stratum"])
    data[[C.PID, "arm", "split", "label", "relative_margin"]].to_csv(out / "profile_labels.csv", index=False)
    cgm = gcgm.long_frame(data[C.PID].tolist())
    full = window_metrics(cgm, None).set_index(io.PID).loc[data[C.PID]]
    check(np.allclose(full[MEAN].to_numpy(), features[MEAN].to_numpy()), "full-record mean glucose differs from the step 2 features")

    eta_ci, dunn, profile_means, by_window = forward_analysis(data, cgm)
    table = profile_table(data, spec["arms"])
    rev_rows, rev_eta, groups, rev_info = reverse_analysis(data, features)
    pred_rows = prediction_analysis(data, features)
    temp_rows, temp_info = temporal_analysis(data, cgm)
    glp1 = glp1_check(data, by_window[FULL][CV].to_numpy(float), spec["arms"])

    for frame, file in ((eta_ci, "forward_eta_squared_ci"), (dunn, "forward_dunn_holm"), (profile_means, "forward_profile_means"),
                        (table, "profile_table"), (rev_eta, "reverse_clinical_eta"), (glp1, "glp1_check"),
                        (pd.DataFrame(rev_rows + pred_rows + temp_rows), "claims_statistics")):
        frame.to_csv(out / f"{file}.csv", index=False)
    info = {"n": len(data), "n_train": int((data.split == "train").sum()), "mage_sine_check": sine,
            "profile_sizes": {f"C{c}": int((data.label == c).sum()) for c in GROUPS},
            "profile_sizes_train": {f"C{c}": int(((data.label == c) & (data.split == "train")).sum()) for c in GROUPS},
            "profile_log_transformed": model["log_transformed"], "profile_centroids_z": model["centroids"].round(3).tolist(),
            "reverse": rev_info, "temporal": temp_info}
    (out / "info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=1, default=str)[:3000])


# ---------- summary ----------

def summarize() -> None:
    agg = lambda f: pd.read_csv(C.AIREADI_AGG / f"{f}.csv")  # noqa: E731
    a_eta = agg("forward_eta_squared_ci").set_index(["window", "metric"])
    a_rev = agg("reverse_agreement")
    a_rev = a_rev[a_rev.partition == "kmeans3_extended_window_full"].set_index("metric")
    a_cd = agg("reverse_clinical_differences")
    a_cd = a_cd[(a_cd.partition == "kmeans3_extended_window_full") & (a_cd.subset == "all")].set_index("factor")
    a_pred = agg("reverse_prediction")
    a_r2 = a_pred[(a_pred.direction == "CGM to clinical variable") & (a_pred.feature_set == "extended") & (a_pred.window == FULL)].set_index("target")
    a_cls = a_pred[a_pred.target == "C1/C2/C3"]
    a_temp = agg("temporal_agreement")
    a_temp = a_temp[(a_temp.design == C.TEMPORAL_DESIGN) & (a_temp.set == "held-out")].set_index("metric")
    a_t3 = agg("temporal_profile_agreement")
    a_t3 = a_t3[(a_t3.design == C.TEMPORAL_DESIGN) & (a_t3.statistic == "ARI")].iloc[0]

    def a_cls_row(feature_set, metric):
        r = a_cls[(a_cls.feature_set == feature_set) & (a_cls.metric == metric) & ((a_cls.window == FULL) | (feature_set == "HbA1c alone"))].iloc[0]
        return r.value, r.ci_low, r.ci_high

    def a_gain(metric):
        r = a_cls[(a_cls.feature_set == "extended") & (a_cls.window == FULL) & (a_cls.metric == f"{metric} gain, HbA1c plus CGM minus HbA1c alone")].iloc[0]
        return r.value, r.ci_low, r.ci_high

    results = {}
    for name in C.POPULATIONS_3B:
        d = C.STEP3B_DIR / name
        results[name] = {"eta": pd.read_csv(d / "forward_eta_squared_ci.csv").set_index(["window", "metric"]),
                         "stats": pd.read_csv(d / "claims_statistics.csv").set_index("statistic"),
                         "rev_eta": pd.read_csv(d / "reverse_clinical_eta.csv").set_index("factor")}

    claims = []
    for window in WINDOWS:
        for metric in METRICS:
            a = a_eta.loc[(window, metric)]
            claims.append((f"Forward: rank eta2 of {metric} across C1-C3 ({window})", (a.eta_squared, a.ci_low, a.ci_high),
                           lambda r, w=window, m=metric: tuple(r["eta"].loc[(w, m), ["eta_squared", "ci_low", "ci_high"]]), 0.0))
    for metric in ("ARI", "NMI", "CramersV"):
        a = a_rev.loc[metric]
        claims.append((f"Reverse: {metric} CGM groups vs profiles", (a.value, a.ci_low, a.ci_high),
                       lambda r, m=metric: tuple(r["stats"].loc[f"reverse {m}", ["value", "ci_low", "ci_high"]]), 0.0))
    for factor in io.FACTORS:
        a = a_cd.loc[factor]
        claims.append((f"Reverse: eta2 of {factor} across CGM groups", (a.eta_squared, a.ci_low, a.ci_high),
                       lambda r, f=factor: tuple(r["rev_eta"].loc[f, ["eta_squared", "ci_low", "ci_high"]]), 0.0))
    for factor in ("hba1c_percent_baseline", "c_peptide_ngml_baseline", "tg_hdl_ratio", "participants_age", "bmi_baseline", "waist_to_hip_ratio_baseline"):
        a = a_r2.loc[factor]
        claims.append((f"Prediction: R2 CGM to {factor}", (a.value, a.ci_low, a.ci_high),
                       lambda r, f=factor: tuple(r["stats"].loc[f"R2 CGM to {f}", ["value", "ci_low", "ci_high"]]), 0.0))
    for label, fs, key in (("CGM alone", "extended", "CGM features"), ("HbA1c alone", "HbA1c alone", "HbA1c alone")):
        for metric, null in (("macro_auroc", 0.5), ("balanced_accuracy", 1 / 3)):
            claims.append((f"Prediction: profiles from {label}, {metric}", a_cls_row(fs, metric),
                           lambda r, k=key, m=metric: tuple(r["stats"].loc[f"profiles from {k}: {m}", ["value", "ci_low", "ci_high"]]), null))
    for metric in ("macro_auroc", "balanced_accuracy"):
        claims.append((f"Prediction: gain of HbA1c + CGM over HbA1c, {metric}", a_gain(metric),
                       lambda r, m=metric: tuple(r["stats"].loc[f"gain HbA1c plus CGM over HbA1c: {m}", ["value", "ci_low", "ci_high"]]), 0.0))
    a = a_temp.loc["ARI"]
    claims.append(("Temporal: held-out ARI between 3-day windows", (a.value, a.ci_low, a.ci_high),
                   lambda r: tuple(r["stats"].loc["temporal held-out ARI between windows", ["value", "ci_low", "ci_high"]]), 0.0))
    for w in ("A", "B"):
        claims.append((f"Temporal: ARI with profiles, window {w}", (a_t3[f"{w}_value"], a_t3[f"{w}_ci_low"], a_t3[f"{w}_ci_high"]),
                       lambda r, w=w: tuple(r["stats"].loc[f"temporal ARI with profiles, window {w}", ["value", "ci_low", "ci_high"]]), 0.0))

    rows = []
    for claim, a, getter, null in claims:
        row = {"claim": claim, "null": null, "aireadi": a[0], "aireadi_ci_low": a[1], "aireadi_ci_high": a[2],
               "aireadi_excludes_null": bool(a[1] > null or a[2] < null)}
        for name in C.POPULATIONS_3B:
            g = getter(results[name])
            row.update({f"{name}": g[0], f"{name}_ci_low": g[1], f"{name}_ci_high": g[2]})
            same_direction = np.sign(g[0] - null) == np.sign(a[0] - null)
            excludes = g[1] > null or g[2] < null
            if row["aireadi_excludes_null"]:
                verdict = "yes" if (same_direction and excludes) else ("partly" if same_direction else "no")
            else:   # AI-READI found no effect: replicated when GRADE also finds none
                verdict = "yes (null replicated)" if not excludes else "no (effect in GRADE)"
            row[f"{name}_replicated"] = verdict
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(C.STEP3B_DIR / "summary_claims.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_rows", 100, "display.max_colwidth", 70, "display.float_format", "{:.3f}".format):
        print(table.drop(columns=["null", "aireadi_excludes_null"]).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", choices=list(C.POPULATIONS_3B))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.population:
        run(args.population)
    else:
        parser.error("give --population or --summarize")


if __name__ == "__main__":
    main()
