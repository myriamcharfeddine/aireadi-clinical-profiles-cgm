"""Paper outputs for the GRADE validation: profile matching, figures 4 and 5, supplementary tables S3 to S5.

Environment: paper1-cgm. Run from the repository root: python scripts/06_paper_outputs.py
Inputs are aggregate tables from steps 3 and 3b and paper1's aggregate results. Participant-level files are
read only to compute the six-input profile centroids used for matching (PREREGISTRATION.md, 2026-12-05 row:
labels renamed only, no refit, no statistic changed). Every output is aggregate and goes to grade_work/paper/.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grade_validation import config as C  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from cgmprofiles import io  # noqa: E402
from cgmprofiles.tables import simple_latex  # noqa: E402

GROUPS = [1, 2, 3]
CONTRASTS = {"primary": [("F2", "F1"), ("F3", "F1"), ("F2", "F0")],
             "hallbroll": [("F2_hallbroll", "F1"), ("F3_hallbroll", "F1"), ("F2_hallbroll", "F0")]}
CONTRAST_LABELS = ["F2 vs F1", "F3 vs F1", "F2 vs F0"]
STEP3B_PRIMARY = C.STEP3B_DIR / "primary"
FACTOR_LABELS = {"participants_age": "Age", "bmi_baseline": "BMI", "hba1c_percent_baseline": "HbA1c",
                 "c_peptide_ngml_baseline": "C-peptide", "tg_hdl_ratio": "TG/HDL", "waist_to_hip_ratio_baseline": "Waist-to-hip"}
METRIC_LABELS = {"mean_glucose": "Mean glucose", "time_in_range_pct": "Time in range", "coefficient_of_variation_pct": "CV"}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def style(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(C.COLOR_FRAME)
        spine.set_linewidth(C.FRAME_LINEWIDTH)


def save(fig, name: str) -> list[str]:
    files = []
    for suffix in (".pdf", ".png"):
        fig.savefig(C.PAPER_DIR / f"{name}{suffix}", dpi=C.FIG_DPI, facecolor="white")
        files.append(f"{name}{suffix}")
    plt.close(fig)
    return files


def fmt_ci(v, low, high, digits=3) -> str:
    if pd.isna(low) or pd.isna(high):
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def mask(n: int) -> str:
    return C.MASK_SMALL if 1 <= int(n) <= C.SMALL_MAX else str(int(n))


# ---------- part A: matching and patterns ----------

def standardized_centroids(frame: pd.DataFrame, label_column: str) -> pd.DataFrame:
    z = (frame[io.FACTORS] - frame[io.FACTORS].mean()) / frame[io.FACTORS].std(ddof=1)
    return z.groupby(frame[label_column]).mean().reindex(GROUPS)


def match_profiles() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    a = pd.read_parquet(C.AIREADI_PROFILE_LABELS)
    a = a[a.canonical_stratum == C.AIREADI_PRIMARY_STRATUM]
    labels = pd.read_csv(STEP3B_PRIMARY / "profile_labels.csv", dtype=C.READ_DTYPE)
    data = pd.read_parquet(C.DATASET_PARQUET).merge(labels[[C.PID, "label"]], on=C.PID)
    ca, cg = standardized_centroids(a, "label"), standardized_centroids(data, "label")
    cost = np.linalg.norm(cg.to_numpy()[:, None, :] - ca.to_numpy()[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    mapping = {int(GROUPS[r]): int(GROUPS[c]) for r, c in zip(rows, cols)}        # GRADE label -> AI-READI phenotype
    distances = pd.DataFrame(cost, index=[f"GRADE C{g}" for g in GROUPS], columns=[f"AI-READI C{g}" for g in GROUPS])
    centroids = pd.concat([ca.assign(cohort="AI-READI"), cg.assign(cohort="GRADE")]).rename(columns=FACTOR_LABELS)
    return mapping, distances, centroids.reset_index().rename(columns={"label": "profile"})


def pair_pattern(z: float, p: float, a: int, b: int, alpha: float = 0.05) -> str:
    if p >= alpha:
        return f"C{a} ~ C{b}"
    return f"C{a} > C{b}" if z > 0 else f"C{a} < C{b}"


def matched_patterns(mapping: dict) -> pd.DataFrame:
    """Dunn-Holm pairs in AI-READI phenotype labels for both cohorts (positive z: first group ranks higher)."""
    a = pd.read_csv(C.AIREADI_AGG / "forward_dunn_holm.csv")
    g = pd.read_csv(STEP3B_PRIMARY / "forward_dunn_holm.csv")
    rows = []
    for (window, metric), ga in a.groupby(["window", "metric"]):
        gg = g[(g.window == window) & (g.metric == metric)]
        grade_pairs = {}
        for r in gg.itertuples():
            x, y = (int(s.strip()[1:]) for s in r.pair.split("vs"))
            mx, my, z = mapping[x], mapping[y], r.z
            if mx > my:
                mx, my, z = my, mx, -z
            grade_pairs[(mx, my)] = (z, r.p_holm_within_3)
        matches = []
        for r in ga.itertuples():
            x, y = (int(s.strip()[1:]) for s in r.pair.split("vs"))
            ai = pair_pattern(r.z, r.p_holm_within_3, x, y)
            gr = pair_pattern(*grade_pairs[(x, y)], x, y)
            matches.append(ai == gr)
            rows.append({"window": window, "metric": metric, "pair": f"C{x} vs C{y}", "aireadi": ai, "grade_matched": gr, "same": ai == gr})
        verdict = "holds" if all(matches) else ("partly" if any(matches) else "does not hold")
        for row in rows[-len(matches):]:
            row["pattern"] = verdict
    return pd.DataFrame(rows)


# ---------- part B: figures ----------

def per_repeat_differences() -> tuple[dict, dict, dict]:
    a = pd.read_csv(C.AIREADI_REPEATED_PER_REPEAT).pivot(index="seed", columns="feature_set", values="balanced_accuracy")
    g = pd.read_csv(C.STEP3_DIR / "primary_c1c3" / "per_fold.csv").groupby(["seed", "feature_set"])["balanced_accuracy"].mean().unstack()
    check(len(a) == len(g) == len(C.CV_SEEDS), "expected 20 repeats in both cohorts")
    diffs = {cohort: {enc: [(w[b] - w[r]).to_numpy() for b, r in CONTRASTS[enc]] for enc in CONTRASTS} for cohort, w in (("AI-READI", a), ("GRADE", g))}
    star = {enc: [float(a.loc[C.AIREADI_PREREGISTERED_SEED, b] - a.loc[C.AIREADI_PREREGISTERED_SEED, r]) for b, r in CONTRASTS[enc]] for enc in CONTRASTS}
    return diffs, star, {"AI-READI": a, "GRADE": g}


def figure_4(diffs: dict, star: dict, encoder: str, name: str, title: str) -> list[str]:
    sns.set_theme(style="whitegrid", rc={"font.family": C.FIG_FONT, "axes.facecolor": "white", "figure.facecolor": "white"})
    rng = np.random.default_rng(C.JITTER_SEED)
    fig, ax = plt.subplots(figsize=C.FIG4_SIZE)
    colors = {"AI-READI": C.COLOR_AIREADI, "GRADE": C.COLOR_GRADE}
    values = []
    for i in range(len(CONTRAST_LABELS)):
        for j, cohort in enumerate(colors):
            centre = i + (2 * j - 1) * C.STRIP_OFFSET
            v = diffs[cohort][encoder][i]
            values.append(v)
            ax.scatter(centre + rng.uniform(-C.JITTER_HALF_WIDTH, C.JITTER_HALF_WIDTH, len(v)), v, s=C.POINT_SIZE, color=colors[cohort],
                       alpha=C.POINT_ALPHA, edgecolor="none", zorder=3)
            ax.hlines(np.median(v), centre - C.MEDIAN_HALF_WIDTH, centre + C.MEDIAN_HALF_WIDTH, color=colors[cohort], linewidth=C.MEDIAN_LINEWIDTH, zorder=4)
            if cohort == "AI-READI":
                ax.scatter([centre], [star[encoder][i]], marker="*", s=C.STAR_SIZE, color=C.COLOR_STAR, edgecolor="white", linewidth=0.6, zorder=5)
    ax.axhline(0, color=C.COLOR_ZERO, linewidth=C.FRAME_LINEWIDTH, zorder=2)
    ax.axhline(C.BA_GAIN, color=C.COLOR_REFERENCE, linestyle="--", linewidth=1.2, zorder=2)
    allv = np.concatenate(values + [np.array(star[encoder]), [0.0, C.BA_GAIN]])
    span = allv.max() - allv.min()
    ax.set_ylim(allv.min() - C.Y_FOOT_FRACTION * span, allv.max() + C.Y_HEADROOM_FRACTION * span)
    ax.set_xticks(range(len(CONTRAST_LABELS)), CONTRAST_LABELS)
    ax.set_xlim(-0.5, len(CONTRAST_LABELS) - 0.5)
    ax.set_xlabel("Contrast")
    ax.set_ylabel("Difference in balanced accuracy")
    ax.set_title(title, fontweight=C.FIG_TITLE_WEIGHT)
    style(ax)
    handles = [Line2D([], [], marker="o", linestyle="none", color=C.COLOR_AIREADI, label="AI-READI"),
               Line2D([], [], marker="o", linestyle="none", color=C.COLOR_GRADE, label="GRADE"),
               Line2D([], [], color=C.COLOR_FRAME, linewidth=C.MEDIAN_LINEWIDTH, label="Median of 20 repeats"),
               Line2D([], [], marker="*", linestyle="none", color=C.COLOR_STAR, markersize=13, label=f"AI-READI pre-registered split (seed {C.AIREADI_PREREGISTERED_SEED})"),
               Line2D([], [], color=C.COLOR_REFERENCE, linestyle="--", linewidth=1.2, label=f"Prespecified threshold (+{C.BA_GAIN:g})")]
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=True, fontsize="small")
    fig.tight_layout()
    return save(fig, name)


def figure_5_data() -> dict[str, pd.DataFrame]:
    claims = pd.read_csv(C.STEP3B_DIR / "summary_claims.csv").set_index("claim")
    pick = lambda claim, label: {"label": label, "a": claims.loc[claim, "aireadi"], "a_low": claims.loc[claim, "aireadi_ci_low"],  # noqa: E731
                                 "a_high": claims.loc[claim, "aireadi_ci_high"], "g": claims.loc[claim, "primary"],
                                 "g_low": claims.loc[claim, "primary_ci_low"], "g_high": claims.loc[claim, "primary_ci_high"]}
    panel_a = [pick(f"Forward: rank eta2 of {m} across C1-C3 (window_full)", f"{METRIC_LABELS[m]} across profiles") for m in METRIC_LABELS]
    panel_a.append(pick("Reverse: eta2 of hba1c_percent_baseline across CGM groups", "HbA1c across CGM groups"))
    panel_b = [pick("Reverse: ARI CGM groups vs profiles", "CGM groups vs profiles"), pick("Temporal: held-out ARI between 3-day windows", "Between 3-day windows")]
    panel_c = [pick(f"Prediction: R2 CGM to {f}", FACTOR_LABELS[f]) for f in
               ("hba1c_percent_baseline", "c_peptide_ngml_baseline", "tg_hdl_ratio", "participants_age", "bmi_baseline")]
    panel_d = [pick("Prediction: profiles from HbA1c alone, macro_auroc", "HbA1c alone"), pick("Prediction: profiles from CGM alone, macro_auroc", "CGM alone")]
    a_pred = pd.read_csv(C.AIREADI_AGG / "reverse_prediction.csv")
    a_both = a_pred[(a_pred.direction == "CGM to C1/C2/C3, variant (a)") & (a_pred.feature_set == "extended") & (a_pred.window == C.FEATURE_WINDOW)
                    & (a_pred.metric == "macro_auroc gain, HbA1c plus CGM minus HbA1c alone")].iloc[0]
    g_stats = pd.read_csv(STEP3B_PRIMARY / "claims_statistics.csv").set_index("statistic").loc["profiles from HbA1c plus CGM features: macro_auroc"]
    panel_d.append({"label": "HbA1c + CGM", "a": a_both.hba1c_plus_cgm, "a_low": np.nan, "a_high": np.nan,
                    "g": g_stats.value, "g_low": g_stats.ci_low, "g_high": g_stats.ci_high})
    return {"A": pd.DataFrame(panel_a), "B": pd.DataFrame(panel_b), "C": pd.DataFrame(panel_c), "D": pd.DataFrame(panel_d)}


def figure_5(panels: dict[str, pd.DataFrame]) -> list[str]:
    sns.set_theme(style="whitegrid", rc={"font.family": C.FIG_FONT, "axes.facecolor": "white", "figure.facecolor": "white"})
    spec = {"A": ("A. Forward and reverse effect sizes", "Rank eta squared (95% CI)", 0.0),
            "B": ("B. Agreement (adjusted Rand index)", "ARI (95% CI)", 0.0),
            "C": ("C. Prediction from CGM features", "R² (95% CI)", 0.0),
            "D": ("D. Profile prediction", "Macro AUROC (95% CI)", 0.5)}
    fig, axes = plt.subplots(2, 2, figsize=C.FIG5_SIZE)
    for ax, (key, (title, ylabel, ref)) in zip(axes.flat, spec.items()):
        d = panels[key]
        x = np.arange(len(d))
        for cohort, prefix, color, sign in (("AI-READI", "a", C.COLOR_AIREADI, -1), ("GRADE", "g", C.COLOR_GRADE, 1)):
            has_ci = d[f"{prefix}_low"].notna()
            xs = x + sign * C.CI_OFFSET
            ax.errorbar(xs[has_ci], d.loc[has_ci, prefix], yerr=[d.loc[has_ci, prefix] - d.loc[has_ci, f"{prefix}_low"],
                                                                 d.loc[has_ci, f"{prefix}_high"] - d.loc[has_ci, prefix]],
                        fmt="o", color=color, ms=C.CI_MARKER_SIZE, capsize=C.CI_CAPSIZE, label=cohort)
            if (~has_ci).any():
                ax.plot(xs[~has_ci], d.loc[~has_ci, prefix], "o", color=color, ms=C.CI_MARKER_SIZE, mfc="white", mew=1.6,
                        label=f"{cohort}, no CI reported")
        ax.axhline(ref, color=C.COLOR_REFERENCE, linestyle="--", linewidth=1.0)
        ax.set_xticks(x, [textwrap.fill(t, C.FIG5_LABEL_WRAP) for t in d["label"]])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight=C.FIG_TITLE_WEIGHT, loc="left")
        ax.legend(frameon=True, fontsize="small")
        style(ax)
    fig.suptitle("Paper 1 claims in AI-READI and GRADE", fontweight=C.FIG_TITLE_WEIGHT)
    fig.tight_layout()
    return save(fig, "figure_5_replication")


# ---------- part C: tables ----------

def write_table(frame: pd.DataFrame, name: str, caption: str, footnote: str) -> list[str]:
    frame.to_csv(C.PAPER_DIR / f"{name}.csv", index=False)
    (C.PAPER_DIR / f"{name}.tex").write_text(simple_latex(frame.astype(str), caption, f"tab:{name.replace('_', '-')}", footnote,
                                                          "l" + "c" * (frame.shape[1] - 1)))
    return [f"{name}.csv", f"{name}.tex"]


def phenotype_columns(mapping: dict) -> list[tuple[int, str]]:
    inverse = {v: k for k, v in mapping.items()}
    return [(inverse[p], f"AI-READI C{p} phenotype (GRADE C{inverse[p]})") for p in GROUPS]


def table_s3(mapping: dict) -> list[str]:
    t = pd.read_csv(STEP3B_PRIMARY / "profile_table.csv")
    t.loc[t.variable == "n", ["C1", "C2", "C3", "all"]] = t.loc[t.variable == "n", ["C1", "C2", "C3", "all"]].map(lambda v: mask(float(v)))
    cols = phenotype_columns(mapping)
    out = pd.DataFrame({"Characteristic": t["variable"].replace({"Female: female": "Female"})})
    for g, header in cols:
        out[header] = t[f"C{g}"]
    out["All"] = t["all"]
    out["P"] = t["p_value"].map(lambda p: "" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}"))
    out["Missing, n"] = t["missing_n"].map(lambda m: "" if pd.isna(m) else mask(m))
    return write_table(out, "table_s3_grade_profiles", "GRADE profile characteristics, three non-insulin arms, columns ordered by matched AI-READI phenotype.",
                       "Median [IQR] or n (%). Values nearest CGM (age at CGM; labs within 60 days; waist-to-hip from the nearest annual visit). "
                       "Profiles fit on a 71% training subset and assigned to frozen centroids; matched to AI-READI phenotypes by Hungarian matching "
                       "on within-cohort standardized centroids (labels renamed only). Counts of 1 to 4 would be shown as <5. P: Kruskal-Wallis or chi-square, descriptive.")


CLAIM_LABELS = {"Forward: rank eta2 of ": "Forward eta squared: ", " across C1-C3 (window_48h)": ", first 48 h", " across C1-C3 (window_full)": ", full record",
                "Reverse: eta2 of ": "Reverse eta squared across CGM groups: ", " across CGM groups": "", "Prediction: R2 CGM to ": "R² from CGM: ",
                "mean_glucose": "mean glucose", "time_in_range_pct": "time in range", "coefficient_of_variation_pct": "CV",
                "participants_age": "age", "bmi_baseline": "BMI", "hba1c_percent_baseline": "HbA1c", "c_peptide_ngml_baseline": "C-peptide",
                "tg_hdl_ratio": "TG/HDL", "waist_to_hip_ratio_baseline": "waist-to-hip", "macro_auroc": "macro AUROC",
                "balanced_accuracy": "balanced accuracy", "CramersV": "Cramer's V (bias-corrected)"}


def pretty(claim: str) -> str:
    for k, v in CLAIM_LABELS.items():
        claim = claim.replace(k, v)
    return claim


def table_s4(patterns: pd.DataFrame) -> list[str]:
    c = pd.read_csv(C.STEP3B_DIR / "summary_claims.csv")
    out = pd.DataFrame({"Claim": c["claim"].map(pretty),
                        "AI-READI": [fmt_ci(r.aireadi, r.aireadi_ci_low, r.aireadi_ci_high) for r in c.itertuples()],
                        "GRADE primary arms [95% CI]": [fmt_ci(r.primary, r.primary_ci_low, r.primary_ci_high) for r in c.itertuples()],
                        "Replicated": c["primary_replicated"],
                        "GRADE glargine [95% CI]": [fmt_ci(r.glargine, r.glargine_ci_low, r.glargine_ci_high) for r in c.itertuples()],
                        "Replicated (glargine)": c["glargine_replicated"]})
    full = patterns[patterns.window == C.FEATURE_WINDOW].groupby("metric").first()
    extra = [{"Claim": f"Pairwise pattern, matched phenotypes: {METRIC_LABELS[m]} (full record)",
              "AI-READI": "; ".join(patterns[(patterns.window == C.FEATURE_WINDOW) & (patterns.metric == m)].aireadi),
              "GRADE primary arms [95% CI]": "; ".join(patterns[(patterns.window == C.FEATURE_WINDOW) & (patterns.metric == m)].grade_matched),
              "Replicated": full.loc[m, "pattern"], "GRADE glargine [95% CI]": "not assessed", "Replicated (glargine)": ""} for m in METRIC_LABELS]
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    return write_table(out, "table_s4_replication", "Replication of Paper 1 claims in GRADE.",
                       "Replicated = same direction with the GRADE 95% CI excluding the null (0; 0.5 for AUROC; 1/3 for balanced accuracy). "
                       "Where AI-READI found no effect, replicated means GRADE also finds none; 'no (effect in GRADE)' marks a small effect in GRADE. "
                       "AI-READI held-out ARI between windows is rounded to 2 decimals in Paper 1 because its n is masked. Glargine arm is exploratory. "
                       "Pairwise patterns use Dunn tests with Holm correction within each metric, in AI-READI phenotype labels.")


def table_s5(mapping: dict) -> list[str]:
    g = pd.read_csv(STEP3B_PRIMARY / "glp1_check.csv")
    by_arm = g[g.level == "by arm"].iloc[0]
    rows = [{"Comparison": "CV by arm (all three arms)", **{a: f"{by_arm[f'mean_cv_{a}']:.1f}" for a in C.PRIMARY_ARMS},
             "Eta squared": f"{by_arm.eta_squared:.3f}", "P": "<0.001" if by_arm.p_value < 0.001 else f"{by_arm.p_value:.3f}", "n": mask(by_arm.n)}]
    inverse = {v: k for k, v in mapping.items()}
    out1 = pd.DataFrame(rows)
    rows2 = []
    for r in g[g.level == "by profile within arm"].itertuples():
        row = {"Arm": r.group}
        for p in GROUPS:
            gl = inverse[p]
            row[f"AI-READI C{p} phenotype (GRADE C{gl}): mean CV (n)"] = f"{getattr(r, f'mean_cv_C{gl}'):.1f} ({mask(getattr(r, f'n_C{gl}'))})"
        row.update({"Eta squared": f"{r.eta_squared:.3f}", "P": "<0.001" if r.p_value < 0.001 else f"{r.p_value:.3f}"})
        rows2.append(row)
    out2 = pd.DataFrame(rows2)
    out1.to_csv(C.PAPER_DIR / "table_s5_cv_by_arm_part_a.csv", index=False)
    files = ["table_s5_cv_by_arm_part_a.csv"]
    files += write_table(out2, "table_s5_cv_by_arm", "Coefficient of variation by arm and by matched profile within arm, GRADE three non-insulin arms.",
                         f"Full-record CV (%). Mean CV by arm: " + ", ".join(f"{a} {by_arm[f'mean_cv_{a}']:.1f}" for a in C.PRIMARY_ARMS)
                         + f" (rank eta squared {by_arm.eta_squared:.3f}, Kruskal-Wallis p "
                         + ("<0.001" if by_arm.p_value < 0.001 else f"{by_arm.p_value:.3f}") + "). Within-arm eta squared across matched profiles; descriptive.")
    return files


def main() -> None:
    C.PAPER_DIR.mkdir(parents=True, exist_ok=True)
    mapping, distances, centroids = match_profiles()
    patterns = matched_patterns(mapping)
    distances.to_csv(C.PAPER_DIR / "profile_matching_distances.csv")
    centroids.to_csv(C.PAPER_DIR / "profile_matching_centroids.csv", index=False)
    patterns.to_csv(C.PAPER_DIR / "forward_patterns_matched.csv", index=False)
    files = ["profile_matching_distances.csv", "profile_matching_centroids.csv", "forward_patterns_matched.csv"]

    diffs, star, _ = per_repeat_differences()
    files += figure_4(diffs, star, "primary", "figure_4_embedding_two_cohorts", "Gain from the learned CGM representation in two cohorts")
    files += figure_4(diffs, star, "hallbroll", "figure_s_embedding_two_cohorts_hallbroll", "Gain from the Hall and Broll encoder in two cohorts")
    panels = figure_5_data()
    files += figure_5(panels)
    pd.concat([d.assign(panel=k) for k, d in panels.items()]).to_csv(C.PAPER_DIR / "figure_5_source_data.csv", index=False)
    files.append("figure_5_source_data.csv")
    notes = ("Figure 5 notes. AI-READI values from paper1 results/aggregate; GRADE values from the three non-insulin arms pooled. "
             "Panel D: AI-READI did not report a CI for the HbA1c + CGM AUROC (Paper 1 reported a CI for the gain over HbA1c only), "
             "so that point is drawn open without a CI. Panel B: the AI-READI ARI between 3-day windows and its CI are rounded to 2 decimals "
             "in Paper 1 because the held-out n is masked. Dashed lines: null values (0; 0.5 for AUROC).\n"
             "Figure 4 notes. One point per repeat of 5-fold cross-validation (seeds 2026 to 2045), per-fold-mean balanced accuracy, "
             "C1 to C3 refit and aligned per fold. Red star: AI-READI pre-registered split (seed 2026). GRADE: three non-insulin arms pooled.\n")
    (C.PAPER_DIR / "figure_caption_notes.txt").write_text(notes)
    files.append("figure_caption_notes.txt")
    files += table_s3(mapping) + table_s4(patterns) + table_s5(mapping)
    (C.PAPER_DIR / "profile_matching.json").write_text(json.dumps({"grade_to_aireadi": {f"C{k}": f"C{v}" for k, v in mapping.items()},
                                                                   "matched_distances": {f"GRADE C{k} -> AI-READI C{v}": float(distances.iloc[k - 1, v - 1])
                                                                                         for k, v in mapping.items()}}, indent=2))
    files.append("profile_matching.json")

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print("mapping GRADE -> AI-READI:", mapping)
        print(distances.to_string())
        print(centroids.to_string(index=False))
        print(patterns.to_string(index=False))
    print("files:", files)


if __name__ == "__main__":
    main()
