"""09 Review tables and workflow figure: Table S2 (CGM metrics), Table S6 (target-specific n) and Figure 1 (review Parts C, E, G).

Aggregate inputs only, except one row count of a restricted file (the number of participants in the two 3-day
windows, which analysis 05 masks as NR in its tracked table). Every n in Figure 1 is read from a tracked output,
the GlucoBench training summary, the GRADE aggregate summaries or the GRADE configuration; none is typed here.
Inputs:   results/numbers/ (01, 03, 07, 07e, 08); results/aggregate/embedding_by_stratum_target_n.csv;
          grade-validation/results/ (step 2 counts, review target n); cgm-autoencoder/results/train_summary.json;
          config/paper1.yaml and config/embedding_comparison_by_stratum.yaml (metric definitions).
Outputs:  results/paper_additions/table_s2_cgm_metrics.{csv,tex}, table_s6_target_n.{csv,tex},
          figure_1_workflow.{pdf,png}.
"""
from __future__ import annotations

import ast
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from cgmprofiles import io  # noqa: E402
from cgmprofiles.config import REPO_ROOT, get_config, restricted_dir, results_dir  # noqa: E402
from cgmprofiles.disclosure import masked_count  # noqa: E402
from cgmprofiles.plotting import style  # noqa: E402
from cgmprofiles.report import Timer, read_aggregate, read_numbers  # noqa: E402
from cgmprofiles.tables import simple_latex  # noqa: E402

CFG = get_config()
RC = yaml.safe_load((REPO_ROOT / "config" / "review_additions.yaml").read_text())
EB = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison_by_stratum.yaml").read_text())
OUT = results_dir(RC["outputs"]["folder"])
FIG = RC["figure"]
DARK_RED, NAVY, TEAL, BRIGHT_RED, GREY = style.SUMMARY_PALETTE
COLORS = {"aireadi": NAVY, "autoencoder": TEAL, "grade": DARK_RED, "held_out": BRIGHT_RED}
LABELS = CFG.labels.strata_short.raw
YES, NO = "yes", "no"


def grade_constants() -> dict:
    """Module-level constants of the GRADE configuration, read without importing it (it needs CGM_ROOT)."""
    tree = ast.parse((REPO_ROOT / RC["grade_config"]).read_text())
    allowed = {"__builtins__": {}, "tuple": tuple, "range": range}      # e.g. CV_SEEDS = tuple(range(2026, 2046))
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        names = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
        if not names <= set(allowed):
            continue
        value = eval(compile(ast.Expression(node.value), "grade_config", "eval"), allowed)  # noqa: S307 (literals, tuple and range only)
        target = node.targets[0]
        if isinstance(target, ast.Name):
            out[target.id] = value
        elif isinstance(target, ast.Tuple):
            out.update({t.id: x for t, x in zip(target.elts, value)})
    return out


def tex(table: pd.DataFrame, caption: str, label: str, note: str, spec: str) -> str:
    out = simple_latex(table.astype(str), caption, label, note, spec)
    return out.replace("≥", r"$\geq$").replace("≤", r"$\leq$").replace(">", "$>$").replace("×", r"$\times$")


# ---------- Table S2: CGM metrics ----------

def table_s2(g: dict) -> pd.DataFrame:
    f, low_high = CFG.features, CFG.cgm.tir_mgdl
    dr = EB["device_report"]
    gmi = RC["gmi"]
    every = "All valid readings of the full record"
    rows = [
        ("Mean glucose", "Mean of readings (mg/dL)", every, YES, YES),
        ("SD", f"Standard deviation of readings (ddof = {CFG.cgm.sd_ddof}, mg/dL)", every, YES, YES),
        ("CV", "SD / mean x 100 (%)", every, YES, YES),
        ("TIR", f"{low_high[0]:g} ≤ glucose ≤ {low_high[1]:g} mg/dL, both bounds inclusive (%)", every, YES, YES),
        ("TBR < 70", f"Glucose < {f.tbr_mgdl:g} mg/dL (%)", every, YES, YES),
        ("TBR < 54", f"Glucose < {dr['tbr_severe_mgdl']:g} mg/dL (%)", every, YES, "no (added in one sensitivity analysis)"),
        ("TAR > 180", f"Glucose > {f.tar_mgdl:g} mg/dL (%)", every, YES, YES),
        ("TAR > 250", f"Glucose > {f.tar_high_mgdl:g} mg/dL (%)", every, YES, YES),
        ("GMI", f"{gmi['intercept']} + {gmi['slope']} x mean glucose (%)", every, "no (linear in mean glucose)", NO),
        ("MAGE", f"Moving-average MAGE: crossings of {f.mage_short_ma}- and {f.mage_long_ma}-reading trailing means; excursions > "
                 f"{f.mage_sd_multiplier:g} SD of the run, averaged (mg/dL)",
         f"Runs split at gaps > {f.max_interpolation_gap_min} min, shorter gaps interpolated; runs ≥ {f.min_run_h} h; run-length weighted", NO, YES),
        ("Autocorrelation", f"Lags {', '.join(f'{v} h' for v in f.acf_lags_h.raw.values())} (24 h: full record only)",
         f"Observed reading pairs within runs (gaps > {f.max_interpolation_gap_min} min split runs)", NO, YES),
        ("Circadian power share", f"Lomb-Scargle power in the {f.circadian_band_h[0]:g} to {f.circadian_band_h[1]:g} h band among periods of "
                                  f"{f.spectrum_band_h[0]:g} to {f.spectrum_band_h[1]:g} h", every, NO, YES),
        ("Daily profile", f"Hourly means on local time, centred ({f.hours_per_day} values); principal components to "
                          f"{CFG.cgm_groups.profile_variance_target:.0%} of variance, at most {CFG.cgm_groups.max_profile_pcs}, fit on training folds",
         every, NO, YES),
    ]
    table = pd.DataFrame(rows, columns=["Metric", "Definition and threshold", "Denominator", "In F1a", "In F1"])
    table.to_csv(OUT / f"{RC['table_s2_name']}.csv", index=False)
    note = (f"F1a: device-report baseline. F1: Paper 1 extended features (forward and reverse analyses, unchanged). F0 is mean glucose alone. "
            f"Full record: every valid reading from the participant's first CGM row; features require ≥ {f.min_readings_full:,} valid readings "
            f"({f.sampling_min}-minute sampling). In F1 and F1a, missing values are replaced by the training-fold median, features with |skew| > "
            f"{CFG.cgm_groups.skew_log_threshold:g} are log(1 + x) transformed and all are standardized on the training fold. "
            f"GRADE: the same definitions on {g['SAMPLING_MIN']}-minute clock bins (glucose clipped to {g['GL_MIN']:g} to {g['GL_MAX']:g} mg/dL; "
            f"MAGE windows {g['MAGE_SHORT_MA']} and {g['MAGE_LONG_MA']} readings; floor {g['MIN_READINGS_FULL']} readings).")
    (OUT / f"{RC['table_s2_name']}.tex").write_text(tex(table, "CGM metrics: definitions, thresholds, denominators and feature sets.", "tab:s2-cgm-metrics",
                                                         note, "p{2.6cm}p{6.2cm}p{4.2cm}p{1.8cm}p{1.8cm}"))
    return table


# ---------- Table S6: target-specific n ----------

def paper1_rows() -> pd.DataFrame:
    n = read_numbers("01_cohort")
    labels = {column: label for _, block in CFG.tables.baseline_sections for _, column, label in block}
    t2d = n["t2d_n"]
    rows = [{"cohort": "AI-READI", "branch": "Paper 1 profiles and CGM branch, Non-insulin T2D", "target": "C1 to C3; CGM groups",
             "n_analyzable": masked_count(t2d), "n_missing": "0", "rule": "all participants in the split file; missing inputs imputed"}]
    for factor in io.FACTORS:
        miss = int(n["table1_missing"].get(labels[factor], 0))
        rows.append({"cohort": "AI-READI", "branch": "Paper 1 profiles and CGM to clinical prediction, Non-insulin T2D",
                     "target": f"input: {CFG.labels.variables[factor]}", "n_analyzable": masked_count(t2d - miss), "n_missing": masked_count(miss),
                     "rule": "imputed for profiles; observed values only for prediction; labs after the last CGM reading set to missing"})
    return pd.DataFrame(rows)


def table_s6() -> pd.DataFrame:
    grade = pd.read_csv(REPO_ROOT / RC["grade_results"] / "summaries" / "review" / "summary_target_n_grade.csv", dtype=str, keep_default_na=False)
    table = pd.concat([paper1_rows(), read_aggregate("embedding_by_stratum_target_n").astype(str), grade], ignore_index=True)
    table.to_csv(OUT / f"{RC['table_s6_name']}.csv", index=False)
    shown = table.rename(columns={"cohort": "Cohort", "branch": "Analysis branch", "target": "Target", "n_analyzable": "Analyzable n",
                                  "n_missing": "Missing n", "rule": "Missingness rule"})
    note = ("AI-READI: laboratory values dated after the participant's last CGM reading are set to missing; healthy profiles use complete cases. "
            "GRADE: laboratory values within 60 days of CGM; waist-to-hip ratio from the nearest annual visit. Profile inputs are imputed (not excluded) "
            "except in complete-case analyses. Counts of 1 to 4 are shown as <5.")
    (OUT / f"{RC['table_s6_name']}.tex").write_text(tex(shown, "Analyzable and missing n by analysis branch and target, AI-READI and GRADE.",
                                                         "tab:s6-target-n", note, "p{1.4cm}p{4.4cm}p{3.2cm}p{1.4cm}p{1.2cm}p{4.8cm}"))
    return table


# ---------- Figure 1: workflow ----------

def box(ax, x: float, y: float, w: float, h: float, text: str, color: str, held_out: bool = False, bold_first: bool = False) -> dict:
    edge = COLORS["held_out"] if held_out else color
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad={FIG['box_pad']}", linewidth=FIG["line_width"] * (1.6 if held_out else 1.2),
                                edgecolor=edge, facecolor="white", linestyle="--" if held_out else "-", zorder=2))
    lines = text.split("\n")
    if bold_first:
        ax.text(x, y + h / 2 - 0.018, lines[0], ha="center", va="top", fontsize=FIG["box_text_size"], fontweight=FIG["title_weight"], color=color, zorder=3)
        ax.text(x, y + h / 2 - 0.046, "\n".join(lines[1:]), ha="center", va="top", fontsize=FIG["box_text_size"], color=style.NEUTRAL_DARK, zorder=3,
                linespacing=1.35)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=FIG["box_text_size"], color=style.NEUTRAL_DARK, zorder=3, linespacing=1.35)
    return {"x": x, "y": y, "w": w, "h": h}


def arrow(ax, a: dict, b: dict, side_a: str = "bottom", side_b: str = "top", color: str = style.NEUTRAL_DARK, style_: str = "-") -> None:
    def anchor(bx, side):
        pad = FIG["box_pad"]
        return {"bottom": (bx["x"], bx["y"] - bx["h"] / 2 - pad), "top": (bx["x"], bx["y"] + bx["h"] / 2 + pad),
                "left": (bx["x"] - bx["w"] / 2 - pad, bx["y"]), "right": (bx["x"] + bx["w"] / 2 + pad, bx["y"])}[side]
    ax.add_patch(FancyArrowPatch(anchor(a, side_a), anchor(b, side_b), arrowstyle="-|>", mutation_scale=FIG["arrow_scale"], linewidth=FIG["line_width"],
                                 color=color, linestyle=style_, zorder=1, shrinkA=0, shrinkB=0))


def figure_1(g: dict) -> dict:
    n01, n03, n07, n08 = (read_numbers(k) for k in ("01_cohort", "03_reverse", "07_embedding_comparison", "08_cohort_eligibility"))
    gb = json.loads((REPO_ROOT / RC["glucobench_summary"]).read_text())
    counts = pd.read_csv(REPO_ROOT / RC["grade_results"] / "summaries" / "step2" / "step2_filter_counts_by_arm.csv", index_col=0)
    temporal_n = len(pd.read_parquet(restricted_dir() / f"{RC['temporal_labels']}.parquet"))
    assert n08["stages"]["raw"] == n01["n_parquet"] and n08["stages"]["after_segmentation"] == n01["n_cohort"]
    assert n01["t2d_train_n"] + n01["t2d_assigned_frozen_n"] == n01["t2d_n"] == sum(n03["group_sizes"].values())
    pa, ga = list(g["PRIMARY_ARMS"]), list(g["SECONDARY_ARMS"])
    values = {"aireadi_processed": n01["n_parquet"], "aireadi_cohort": n01["n_cohort"], "strata": n01["stratum_n"], "t2d": n01["t2d_n"],
              "t2d_train": n01["t2d_train_n"], "t2d_assigned": n01["t2d_assigned_frozen_n"], "cgm_groups": n03["group_sizes"], "temporal": temporal_n,
              "glucobench_participants": gb["n_train_participants"] + gb["n_val_participants"], "glucobench_days": gb["n_train_days"] + gb["n_val_days"],
              "embedded": n07["n_participants"], "embedded_t2d": n07["n_primary"],
              "grade_randomized": int(counts.loc["randomized", "all"]), "grade_cgm": int(counts.loc["has_cgm", "all"]),
              "grade_eligible": int(counts.loc["with_5_or_more_valid_days", "all"]), "grade_primary": int(counts.loc["with_5_or_more_valid_days", pa].sum()),
              "grade_glargine": int(counts.loc["with_5_or_more_valid_days", ga].sum())}
    assert values["grade_primary"] + values["grade_glargine"] == values["grade_eligible"] == int(counts.loc["passes_feature_coverage_floor", "all"])
    v = {k: (f"{x:,}" if isinstance(x, int) else x) for k, x in values.items()}

    style.setup_base()
    fig, ax = plt.subplots(figsize=FIG["size"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    cols = {"aireadi": 0.17, "autoencoder": 0.5, "grade": 0.83}
    w, half, off = FIG["box_width"], FIG["half_width"], FIG["half_offset"]
    for key, title in (("aireadi", "AI-READI (development cohort)"), ("autoencoder", "Autoencoder (GlucoBench, public)"),
                       ("grade", "GRADE (external validation)")):
        ax.text(cols[key], 0.975, title, ha="center", va="center", fontsize=FIG["header_text_size"], fontweight=FIG["title_weight"], color=COLORS[key])

    c, x = COLORS["aireadi"], cols["aireadi"]
    strata = n01["stratum_n"]
    b1 = box(ax, x, 0.905, w, 0.06, f"{v['aireadi_processed']} participants processed\n(CGM and wearable data)", c)
    b2 = box(ax, x, 0.78, w, 0.125, f"Analysis cohort: {v['aireadi_cohort']}\n(≥ 108 h of data, gap-free 49 h segment\nof CGM and wearable data)\n"
             + ", ".join(f"{LABELS[s]} {strata[s]:,}" for s in io.STRATA[:2]) + ",\n" + ", ".join(f"{LABELS[s]} {strata[s]:,}" for s in io.STRATA[2:]), c)
    b3 = box(ax, x, 0.66, w, 0.045, f"Non-insulin T2D: {v['t2d']}", c)
    k_prof, k_cgm = CFG.profiles.k[io.PRIMARY], CFG.cgm_groups.k_primary
    p1 = box(ax, x - off, 0.555, half, 0.1, f"Profile branch\n{len(io.FACTORS)} clinical variables, k = {k_prof}\n{v['t2d_train']} training: profiles fit", c, bold_first=True)
    p2 = box(ax, x - off, 0.43, half, 0.075, f"{v['t2d_assigned']} held out:\nassigned to the\nfrozen centroids", c, held_out=True)
    g1 = box(ax, x + off, 0.555, half, 0.1, f"CGM branch\nCGM features, k = {k_cgm}\ngroups " + ", ".join(f"{n:,}" for n in v["cgm_groups"].values()),
             c, bold_first=True)
    pr = box(ax, x, 0.29, w, 0.085, f"Prediction of profiles and clinical variables\n{CFG.prediction.n_folds}-fold cross-validation x {CFG.prediction.n_repeats} repeats"
             f"\n(evaluated on held-out folds)", c, held_out=True)
    tw = box(ax, x, 0.155, w, 0.085, f"Temporal windows: {v['temporal']}\ntwo 3-day windows; CGM groups fit on window A\ntraining participants, held-out agreement", c, held_out=True)
    for a_, b_ in ((b1, b2), (b2, b3), (p1, p2)):
        arrow(ax, a_, b_)
    arrow(ax, b3, p1)
    arrow(ax, b3, g1)
    arrow(ax, p2, pr)
    arrow(ax, g1, pr)
    arrow(ax, pr, tw)

    c, x = COLORS["autoencoder"], cols["autoencoder"]
    a1 = box(ax, x, 0.895, w, 0.08, f"GlucoBench: {v['glucobench_participants']} participants, {v['glucobench_days']} days\n"
             f"(three public datasets, 24 h days)", c)
    a2 = box(ax, x - off, 0.775, half, 0.075, f"Training\n{gb['n_train_participants']:,} participants, {gb['n_train_days']:,} days", c)
    a3 = box(ax, x + off, 0.775, half, 0.075, f"Validation (held out)\n{gb['n_val_participants']:,} participants, {gb['n_val_days']:,} days", c, held_out=True)
    a4 = box(ax, x, 0.645, w, 0.07, "Encoder trained once, then frozen\n(never retrained or tuned on AI-READI or GRADE)", c)
    a5 = box(ax, x - off, 0.505, half, 0.09, f"AI-READI\n{v['embedded']} embedded\n({v['embedded_t2d']} non-insulin T2D)", c, bold_first=True)
    a6 = box(ax, x + off, 0.505, half, 0.09, f"GRADE\n{v['grade_eligible']} embedded\n(all eligible)", c, bold_first=True)
    em = box(ax, x, 0.35, w, 0.085, "Feature-set comparison\nmean glucose, handcrafted features, embedding\nand combinations (analyses 07 to 07e)", c)
    arrow(ax, a1, a2)
    arrow(ax, a1, a3)
    arrow(ax, a2, a4)
    arrow(ax, a3, a4)
    arrow(ax, a4, a5)
    arrow(ax, a4, a6)
    arrow(ax, a5, em)
    arrow(ax, a6, em)
    arrow(ax, em, pr, "left", "right", color=GREY)

    c, x = COLORS["grade"], cols["grade"]
    r1 = box(ax, x, 0.905, w, 0.06, f"{v['grade_randomized']} randomized", c)
    r2 = box(ax, x, 0.8, w, 0.05, f"{v['grade_cgm']} with CGM", c)
    r3 = box(ax, x, 0.685, w, 0.075, f"{v['grade_eligible']} eligible\n(≥ {g['MIN_VALID_DAYS']} valid days of ≥ {g['MIN_OBSERVED_SLOTS']}/{g['SLOTS_PER_DAY']} "
             f"{g['BIN_MINUTES']}-minute slots)", c)
    r4 = box(ax, x - off, 0.55, half, 0.115, f"Primary\n{v['grade_primary']}\n" + ",\n".join(", ".join(a.lower() for a in pa).rsplit(", ", 1)), c, bold_first=True)
    r5 = box(ax, x + off, 0.55, half, 0.115, f"Glargine\n{v['grade_glargine']}\n(exploratory)", c, bold_first=True)
    r6 = box(ax, x, 0.36, w, 0.12, f"Profiles and models refit in GRADE\nreplication: profiles fit on a {g['PAPER1_TRAIN_N'] / g['PAPER1_COHORT_N']:.0%} training subset,\n"
             f"the rest assigned to frozen centroids;\ncomparison: {g['N_FOLDS']}-fold cross-validation x {len(g['CV_SEEDS'])} repeats\nencoder unchanged", c, held_out=True)
    for a_, b_ in ((r1, r2), (r2, r3)):
        arrow(ax, a_, b_)
    arrow(ax, r3, r4)
    arrow(ax, r3, r5)
    arrow(ax, r4, r6)
    arrow(ax, r5, r6)
    arrow(ax, a6, r6, "right", "left", color=GREY, style_="--")

    handles = [Line2D([], [], color=COLORS["held_out"], linestyle="--", linewidth=1.6, label="Held out: participants not used to fit the model they are evaluated with"),
               Line2D([], [], color=GREY, linewidth=1.0, label="Embeddings passed to the analysis (encoder frozen)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=True, fontsize=FIG["box_text_size"])
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT / f"{RC['figure_1_name']}{suffix}", dpi=FIG["dpi"], facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return values


def main() -> None:
    timer = Timer()
    g = grade_constants()
    s2 = table_s2(g)
    s6 = table_s6()
    values = figure_1(g)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 70):
        print(s2[["Metric", "In F1a", "In F1"]].to_string(index=False))
        print(s6.to_string(index=False))
    print(json.dumps(values, indent=1))
    print(f"09 done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
