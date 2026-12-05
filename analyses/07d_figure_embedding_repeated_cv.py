"""07d Figure 4: gain from the learned CGM representation across repeated splits (aggregate data only).

Inputs:   results/aggregate/embedding_comparison_repeated_cv_per_repeat.csv (07c: per-fold-mean balanced
          accuracy per repeat and feature set); results/aggregate/embedding_comparison_sensitivity_profile_contrasts.csv
          (07b: the seed 2026 per-fold-mean differences, marked as the pre-registered split);
          config/embedding_comparison.yaml (prespecified threshold).
Outputs:  results/paper_additions/figure_4_embedding_repeated_cv.pdf and .png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from cgmprofiles.config import REPO_ROOT, results_dir  # noqa: E402
from cgmprofiles.report import read_aggregate  # noqa: E402

EC = yaml.safe_load((REPO_ROOT / "config" / "embedding_comparison.yaml").read_text())
OUT_NAME = "figure_4_embedding_repeated_cv"
OUT_SUBDIR = "paper_additions"
REPEATED_TABLE = "embedding_comparison_repeated_cv_per_repeat"
SENSITIVITY_TABLE = "embedding_comparison_sensitivity_profile_contrasts"
SEED_2026_ANALYSIS = "per-fold mean"
SEED_2026 = 2026
N_REPEATS = 20

CONTRASTS = [("F2", "F1", "F2 vs F1"), ("F3", "F1", "F3 vs F1"), ("F2", "F0", "F2 vs F0")]
ENCODERS = {"primary": {"suffix": "", "label": "Primary encoder", "color": "#003366"},
            "hallbroll": {"suffix": "_hallbroll", "label": "Hall and Broll encoder", "color": "#888888"}}
COLOR_STAR = "#FF0000"
COLOR_ZERO = "#000000"
COLOR_THRESHOLD = "#888888"
COLOR_FRAME = "#000000"
THRESHOLD = EC["criteria"]["balanced_accuracy_gain"]
THRESHOLD_LABEL = "Prespecified threshold"
TITLE = "Gain from the learned CGM representation across repeated splits"
Y_LABEL = "Difference in balanced accuracy"
X_LABEL = "Contrast"
FIGSIZE = (8.0, 5.2)
DPI = 300
FONT_FAMILY = "sans-serif"
TITLE_WEIGHT = "bold"
FRAME_LINEWIDTH = 1.0
ZERO_LINEWIDTH = 1.0
THRESHOLD_LINEWIDTH = 1.2
THRESHOLD_LINESTYLE = "--"
STRIP_OFFSET = 0.18        # horizontal distance of each encoder strip from the contrast position
JITTER_HALF_WIDTH = 0.06
JITTER_SEED = 2026
POINT_SIZE = 28
POINT_ALPHA = 0.75
MEDIAN_HALF_WIDTH = 0.09
MEDIAN_LINEWIDTH = 2.6
STAR_SIZE = 260
STAR_EDGE = "#FFFFFF"
LEGEND_LOCATION = "upper left"
LEGEND_COLUMNS = 2
Y_HEADROOM_FRACTION = 0.36  # space above the data for the legend, as a share of the data range
Y_FOOT_FRACTION = 0.06


def differences(per_repeat: pd.DataFrame) -> dict:
    wide = per_repeat.pivot(index="seed", columns="feature_set", values="balanced_accuracy")
    if len(wide) != N_REPEATS:
        raise SystemExit(f"Stop: expected {N_REPEATS} repeats, found {len(wide)}")
    return {(enc, label): (wide[better + spec["suffix"]] - wide[reference]) for better, reference, label in CONTRASTS
            for enc, spec in ENCODERS.items()}


def main() -> None:
    diffs = differences(read_aggregate(REPEATED_TABLE))
    seed_2026 = read_aggregate(SENSITIVITY_TABLE)
    seed_2026 = seed_2026[(seed_2026.analysis == SEED_2026_ANALYSIS) & (seed_2026.metric == "balanced_accuracy")].set_index("contrast")["difference"]
    for better, reference, label in CONTRASTS:
        if not np.isclose(seed_2026[f"{better} minus {reference}"], diffs[("primary", label)].loc[SEED_2026]):
            raise SystemExit(f"Stop: 07b and 07c disagree for the seed {SEED_2026} split on {label}")

    sns.set_theme(style="whitegrid", rc={"font.family": FONT_FAMILY, "axes.facecolor": "white", "figure.facecolor": "white"})
    rng = np.random.default_rng(JITTER_SEED)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, (better, reference, label) in enumerate(CONTRASTS):
        for j, (enc, spec) in enumerate(ENCODERS.items()):
            centre = i + (2 * j - 1) * STRIP_OFFSET
            values = diffs[(enc, label)].to_numpy()
            ax.scatter(centre + rng.uniform(-JITTER_HALF_WIDTH, JITTER_HALF_WIDTH, len(values)), values, s=POINT_SIZE,
                       color=spec["color"], alpha=POINT_ALPHA, edgecolor="none", zorder=3)
            ax.hlines(np.median(values), centre - MEDIAN_HALF_WIDTH, centre + MEDIAN_HALF_WIDTH, color=spec["color"],
                      linewidth=MEDIAN_LINEWIDTH, zorder=4)
            if enc == "primary":
                ax.scatter([centre], [seed_2026[f"{better} minus {reference}"]], marker="*", s=STAR_SIZE, color=COLOR_STAR,
                           edgecolor=STAR_EDGE, linewidth=0.6, zorder=5)
    ax.axhline(0, color=COLOR_ZERO, linewidth=ZERO_LINEWIDTH, zorder=2)
    ax.axhline(THRESHOLD, color=COLOR_THRESHOLD, linestyle=THRESHOLD_LINESTYLE, linewidth=THRESHOLD_LINEWIDTH, zorder=2)
    ax.set_xticks(range(len(CONTRASTS)), [label for _, _, label in CONTRASTS])
    ax.set_xlim(-0.5, len(CONTRASTS) - 0.5)
    all_values = np.concatenate([v.to_numpy() for v in diffs.values()] + [seed_2026.to_numpy(), [0.0, THRESHOLD]])
    span = all_values.max() - all_values.min()
    ax.set_ylim(all_values.min() - Y_FOOT_FRACTION * span, all_values.max() + Y_HEADROOM_FRACTION * span)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(TITLE, fontweight=TITLE_WEIGHT)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLOR_FRAME)
        spine.set_linewidth(FRAME_LINEWIDTH)
    handles = [Line2D([], [], marker="o", linestyle="none", color=spec["color"], label=spec["label"])
               for spec in ENCODERS.values()]
    handles += [Line2D([], [], color=COLOR_FRAME, linewidth=MEDIAN_LINEWIDTH, label="Median of 20 repeats"),
                Line2D([], [], marker="*", linestyle="none", color=COLOR_STAR, markersize=13, label=f"Pre-registered split (seed {SEED_2026})"),
                Line2D([], [], color=COLOR_THRESHOLD, linestyle=THRESHOLD_LINESTYLE, linewidth=THRESHOLD_LINEWIDTH, label=f"{THRESHOLD_LABEL} (+{THRESHOLD:g})")]
    ax.legend(handles=handles, loc=LEGEND_LOCATION, ncol=LEGEND_COLUMNS, frameon=True, fontsize="small")
    fig.tight_layout()
    out = results_dir(OUT_SUBDIR)
    for suffix in (".pdf", ".png"):
        fig.savefig(out / f"{OUT_NAME}{suffix}", dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"07d wrote {out.relative_to(REPO_ROOT)}/{OUT_NAME}.pdf and .png")


if __name__ == "__main__":
    main()
