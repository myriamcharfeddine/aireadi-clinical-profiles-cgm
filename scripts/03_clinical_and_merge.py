"""Step 2.4 and 2.5: clinical table (profile inputs, Ahlqvist inputs, targets, timing gaps) and the merged dataset.

Environment: paper1-cgm (pandas only). Run from the repository root: python scripts/03_clinical_and_merge.py
Reads grade/ and GRADE_V1/Data/annual.csv read-only; writes only to grade_work/. No profiles, no models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade_validation import config as C  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def nearest_lipids(rep: pd.DataFrame, cgm_start: pd.Series) -> pd.DataFrame:
    """Nearest grade_repeated draw with both TG and HDL within LAB_WINDOW_DAYS of CGM start."""
    r = rep.dropna(subset=["tg", "hdl", "lab_date"]).copy()
    r = r[r[C.PID].isin(cgm_start.index)]
    r["gap"] = (pd.to_datetime(r["lab_date"]) - r[C.PID].map(cgm_start)).dt.days
    r = r[r["gap"].abs() <= C.LAB_WINDOW_DAYS]
    best = r.loc[r["gap"].abs().groupby(r[C.PID]).idxmin()].set_index(C.PID)
    return best[["tg", "hdl", "gap", "month"]].rename(columns={"gap": "gap_days_lipids", "month": "lipid_visit_month"})


def nearest_whr(cgm_years: pd.Series) -> pd.DataFrame:
    """Nearest annual (G44) waist-to-hip ratio: mean of available waist and hip measures at that visit."""
    annual = pd.read_csv(C.ANNUAL_CSV, dtype=C.READ_DTYPE, usecols=[C.PID, C.ANNUAL_VISIT_COLUMN, *C.WAIST_COLUMNS, *C.HIP_COLUMNS])
    annual = annual[annual[C.PID].isin(cgm_years.index)].copy()
    annual["waist"] = annual[list(C.WAIST_COLUMNS)].mean(axis=1)
    annual["hip"] = annual[list(C.HIP_COLUMNS)].mean(axis=1)
    annual = annual.dropna(subset=["waist", "hip"])
    annual = annual[annual["hip"] > 0]
    annual["month"] = pd.to_numeric(annual[C.ANNUAL_VISIT_COLUMN].astype(str).str.replace("*", "", regex=False), errors="coerce")
    annual["gap"] = (annual["month"] / 12 - annual[C.PID].map(cgm_years)) * C.DAYS_PER_YEAR
    best = annual.loc[annual["gap"].abs().groupby(annual[C.PID]).idxmin()].set_index(C.PID)
    out = pd.DataFrame({"waist_to_hip_ratio_baseline": best["waist"] / best["hip"], "gap_days_whr": best["gap"].round(0),
                        "whr_visit_month": best["month"]})
    return out


def bmi_gap(rep: pd.DataFrame, cgm_years: pd.Series, bmi_cgmvisit: pd.Series) -> pd.Series:
    """Gap of the clinic visit nearest CGM start (the rule behind bmi_cgmvisit), checked against its value."""
    r = rep.dropna(subset=["bmi", "visitYrs"])
    r = r[r[C.PID].isin(cgm_years.index)].copy()
    r["gap"] = (r["visitYrs"] - r[C.PID].map(cgm_years)) * C.DAYS_PER_YEAR
    best = r.loc[r["gap"].abs().groupby(r[C.PID]).idxmin()].set_index(C.PID)
    both = bmi_cgmvisit.dropna().index.intersection(best.index)
    check(np.allclose(best.loc[both, "bmi"], bmi_cgmvisit.loc[both], atol=1e-3), "nearest-visit BMI does not reproduce bmi_cgmvisit")
    return best["gap"].round(0)


def main() -> None:
    part = pd.read_csv(C.PARTICIPANT_CSV, dtype=C.READ_DTYPE).set_index(C.PID)
    rep = pd.read_csv(C.REPEATED_CSV, dtype=C.READ_DTYPE)
    features = pd.read_csv(C.FEATURES_CSV, dtype=C.READ_DTYPE).set_index(C.PID)
    ids = features.index
    p = part.loc[ids]
    cgm_start = pd.to_datetime(p["cgm_start"]).dt.tz_localize(None).dt.normalize()
    rand = pd.to_datetime(p["rand_date"])
    cgm_years = (cgm_start - rand).dt.days / C.DAYS_PER_YEAR

    clinical = pd.DataFrame(index=ids)
    clinical["arm"] = p[C.ARM]
    clinical["population"] = np.where(p[C.ARM].isin(C.PRIMARY_ARMS), C.POPULATION_PRIMARY, C.POPULATION_SECONDARY)
    clinical["gap_days_randomization_to_cgm"] = (cgm_start - rand).dt.days
    # profile inputs, nearest CGM, under Paper 1's column names
    for paper_name, grade_column in C.PROFILE_INPUTS.items():
        if grade_column is not None:
            clinical[paper_name] = p[grade_column]
    clinical["c_peptide_ngml_baseline"] = clinical["c_peptide_ngml_baseline"] * C.CPEP_NMOL_TO_NGML
    clinical["gap_days_cgmvisit_labs"] = p["lab_days_from_cgm"]
    clinical["gap_days_bmi"] = bmi_gap(rep, cgm_years, p["bmi_cgmvisit"])
    lipids = nearest_lipids(rep, cgm_start)
    clinical = clinical.join(lipids)
    valid_ratio = clinical["hdl"].gt(C.MIN_VALID_HDL) & clinical["tg"].notna()
    clinical["tg_hdl_ratio"] = np.where(valid_ratio, clinical["tg"] / clinical["hdl"], np.nan)
    clinical = clinical.join(nearest_whr(cgm_years))
    # Ahlqvist-like inputs, baseline
    for name, grade_column in C.AHLQVIST_INPUTS.items():
        clinical[name] = p[grade_column]
    # continuous targets (nearest CGM)
    clinical["target_bmi"] = clinical["bmi_baseline"]
    clinical["target_log_tg"] = np.log(clinical["tg"])
    clinical["target_hdl"] = clinical["hdl"]
    clinical["target_log_tg_hdl"] = np.log(clinical["tg_hdl_ratio"])
    clinical["target_cpeptide"] = clinical["c_peptide_ngml_baseline"]
    clinical["target_hba1c"] = clinical["hba1c_percent_baseline"]
    clinical.index.name = C.PID
    clinical.to_csv(C.CLINICAL_CSV)

    emb = {v: pd.read_csv(str(C.EMBEDDINGS_CSV).format(variant=v), dtype=C.READ_DTYPE).set_index(C.PID) for v in C.ENCODERS}
    for v, e in emb.items():
        check(e.index.sort_values().equals(ids.sort_values()), f"{v} embeddings cover different participants")
    feature_cols = [c for c in features.columns if c not in ("arm", "n_valid_days")]
    dataset = clinical.join(features[["n_valid_days"]]).join(features[feature_cols].add_prefix("f1_"))
    dataset["f0_mean_glucose"] = features[C.F0_COLUMN]
    for v, e in emb.items():
        dataset = dataset.join(e.drop(columns=["arm", "n_valid_days"]).add_prefix(f"f2_{v}_"))
    dataset = dataset.reset_index()
    check(dataset[C.PID].is_unique and len(dataset) == len(ids), "merged dataset row count")
    dataset.to_parquet(C.DATASET_PARQUET, index=False)

    variables = [*C.PROFILE_INPUTS, *C.AHLQVIST_INPUTS, *C.TARGETS]
    gaps = ["gap_days_randomization_to_cgm", "gap_days_cgmvisit_labs", "gap_days_bmi", "gap_days_lipids", "gap_days_whr"]
    miss = dataset.groupby("arm")[variables].apply(lambda d: d.isna().sum()).T[list(C.ARMS)]
    miss["primary_pooled"] = miss[list(C.PRIMARY_ARMS)].sum(axis=1)
    miss["all"] = miss[list(C.ARMS)].sum(axis=1)
    miss.loc["n_participants"] = [int((dataset.arm == a).sum()) for a in C.ARMS] + \
        [int(dataset.arm.isin(C.PRIMARY_ARMS).sum()), len(dataset)]
    miss["complete_profile_inputs"] = np.nan
    miss.to_csv(C.MISSINGNESS_CSV)
    complete6 = dataset[list(C.PROFILE_INPUTS)].notna().all(axis=1)
    complete5 = dataset[[c for c in C.PROFILE_INPUTS if c != "waist_to_hip_ratio_baseline"]].notna().all(axis=1)
    completeness = {"all_6_profile_inputs": dataset[complete6].groupby("arm").size().reindex(C.ARMS, fill_value=0).to_dict(),
                    "5_inputs_without_whr": dataset[complete5].groupby("arm").size().reindex(C.ARMS, fill_value=0).to_dict(),
                    "all_5_ahlqvist_inputs": dataset[dataset[list(C.AHLQVIST_INPUTS)].notna().all(axis=1)].groupby("arm").size().reindex(C.ARMS, fill_value=0).to_dict()}
    gap_summary = {g: {k: float(v) for k, v in dataset[g].abs().quantile([0.25, 0.5, 0.75, 0.95]).items()} for g in gaps}
    whr = dataset["waist_to_hip_ratio_baseline"]
    whr_check = {"median": float(whr.median()), "outside_plausible": int(((whr < C.WHR_PLAUSIBLE[0]) | (whr > C.WHR_PLAUSIBLE[1])).sum())}

    path = C.STEP2_SUMMARY_JSON
    existing = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**existing, "clinical": {"completeness_by_arm": completeness, "abs_gap_days_quantiles": gap_summary,
                                                         "whr_check": whr_check, "dataset_shape": list(dataset.shape)}}, indent=2))
    with pd.option_context("display.width", 250):
        print(miss.drop(columns="complete_profile_inputs").to_string())
        print(json.dumps(completeness, indent=1))
        print("absolute gap days (p25, p50, p75, p95):", {g: [round(v) for v in q.values()] for g, q in gap_summary.items()})
        print("waist-to-hip:", whr_check, "| dataset shape:", dataset.shape)


if __name__ == "__main__":
    main()
