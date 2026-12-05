# Paper map

Each manuscript item, the script that produces it and the tracked output that holds it. The first sections use the item names of the 19 October 2026 draft (`docs/paper1_draft_2026-10-19.pdf`); the December 2026 draft additions (learned CGM representation, GRADE validation, review analyses) are listed in their own section below, with the December item names where they are fixed. Every quoted number is checked against these outputs by `tests/test_paper_numbers.py`. Numbers are stored unrounded in `results/numbers/<script>.json`.

## Tables and figures

| Item | Script | Output |
|---|---|---|
| Table 1 | `analyses/01_cohort_and_profiles.py` | `results/tables/table1_baseline.{csv,tex}` |
| Supplementary Table S1 (full Table 1) | `01` | `results/tables/tableS1_baseline_full.{csv,tex}` |
| Supplementary Table S2 (other strata) | `01` | `results/tables/tableS2_baseline_other_strata.{csv,tex}` |
| Table 2 | values from `02`; drawn by `06` | `results/tables/table2_forward.{csv,tex}` |
| Table 3 | values from `02` (forward) and `03` (reverse); drawn by `06` | `results/tables/table3_bidirectional.{csv,tex}` |
| Fig 1 (summary version, as in the manuscript) | values from `02` (participant points from `restricted/`); drawn by `06` | `results/figures/figure_1_cgm_outcomes_across_clinical_profiles/figure_1_cgm_outcomes_by_profile_summary.{pdf,png}` |
| Fig 1 (profile version) | same values; drawn by `06` | `results/figures/figure_1_cgm_outcomes_across_clinical_profiles/figure_1_cgm_outcomes_by_profile.{pdf,png}` and `_caption.tex` |
| Fig 2 (summary version, as in the manuscript) | A to C from `03`, D from `04` (pooled cohort); drawn by `06` | `results/figures/figure_2_cgm_groups_versus_clinical_profiles/figure_2_reverse_direction_summary.{pdf,png}` |
| Fig 2 (correspondence version) | same values, plus the R² of `03`; drawn by `06` | `results/figures/figure_2_cgm_groups_versus_clinical_profiles/figure_2_correspondence.{pdf,png}` and `_caption.tex` |
| Fig 3 | `04` (other strata), `02` and `03` (non-insulin T2D reference); drawn by `06` | `results/figures/figure_3_correspondence_across_glycemic_strata/figure_3_glycemic_strata_summary.{pdf,png}` |
| Fig 3 without panel C | same values (panels A and B only); drawn by `06` | `results/figures/figure_3_correspondence_across_glycemic_strata/figure_3_glycemic_strata_summary_panels_a_b.{pdf,png}` |

`results/figures/` holds one folder per manuscript figure and nothing else. Each folder contains:
- the figure files (.pdf, .png);
- `make_figure_N.py`, which redraws only that figure (`python results/figures/<folder>/make_figure_N.py`, using `cgmprofiles.figures`);
- `source_data/`, with the aggregate tables the figure plots and its plotted values (`*_plotted.json`).

`tests/test_figures.py` checks the plotted values against the source tables, and checks that both versions of Figs 1 and 2 show the same values. The tables are in `results/tables/`.

The temporal analysis (`05`) still produces the numbers quoted in the Abstract and Discussion (`results/numbers/05_temporal.json`). Its supplementary figure is not part of the figure set (author decision, 2026-10-20; see `docs/decisions.md`).

## Numbers quoted in the text

The JSON key comes first, then where it comes from in `results/aggregate/`.

### Methods 2.1 and 2.2 (`01`, `results/numbers/01_cohort.json`)

- **1,892 processed, 1,591 passed; 564 / 405 / 458 / 164 by stratum:** `n_parquet`, `n_cohort`, `stratum_n`.
- **325 training participants, 133 assigned to frozen centroids:** `t2d_train_n`, `t2d_assigned_frozen_n`.
- **100 initializations; three profiles (diabetes strata), two (healthy, prediabetes):** `kmeans_n_init`, `k`.
- **Table 1 footnote missing values (30, 25, 23, 1):** `table1_missing`.
- **Section 3.1 GLP-1/GIP shares (57%, 32%, 34%):** `glp1_percent_by_profile`.

### Section 3.1 (`02`, `results/numbers/02_forward.json`)

- **Abstract η² 0.042 to 0.078; full-record 0.052 to 0.078; Table 2:** `eta_squared`, `eta_squared_ci`. Source: `forward_eta_squared_ci.csv` (2,000 resamples).
- **All omnibus p < 0.0001:** `max_p_t2d`. Source: `forward_kruskal_wallis.csv`.
- **Table 2 between-profile patterns:** `forward_pairwise_differences.csv`. The Dunn-Holm support comes from `forward_dunn_holm.csv`.
- **C1 − C3 CV −0.76 [−2.06, 0.63] (48 h) and −1.37 [−2.49, −0.21] (full); C1 − C2 2.26 [0.99, 3.56]; C2 − C3 −3.02:** `cv_c1_minus_c3`, `cv_c1_minus_c2`, `cv_c2_minus_c3`. Source: `forward_pairwise_differences.csv` (1,000 resamples within groups; see `docs/MANUSCRIPT_FIXES.md`).
- **CV η² 0.021 / 0.139 (full) and 0.013 / 0.111 (48 h):** `cv_eta_training_only`, `cv_eta_heldout`. Source: `forward_sensitivity_subsets.csv`.
- **Split p = 0.043 (full), 0.084 (48 h):** `split_dependence_p`. Source: `forward_split_dependence.csv`.
- **C2 − C1 CV −2.77 [−4.46, −1.05] without the GLP-1/GIP flag, 0.51 [−0.99, 2.02] with it:** `glp1_cv_c2_minus_c1`. Source: `forward_glp1_contrasts.csv`.

### Section 3.2 (`03`, `results/numbers/03_reverse.json`)

- **Groups 188 / 182 / 88; median mean glucose 120 / 147 / 185; median CV 16.4 / 21.1 / 24.8:** `group_sizes`, `median_mean_glucose`, `median_cv`. Source: `reverse_primary_groups.csv`.
- **Silhouette favoured two groups:** `silhouette`. Source: `reverse_partition_diagnostics.csv`.
- **ARI 0.039 [0.020, 0.068], p = 0.001; Cramér's V 0.205:** `ari`, `cramers_v`. Source: `reverse_agreement.csv`.
- **HbA1c η² 0.422; other variables 0.002 to 0.061; Table 3 reverse rows:** `reverse_eta`, `non_hba1c_eta_range`. Source: `forward_vs_reverse_eta_squared.csv`.
- **R² HbA1c 0.590 [0.455, 0.682], age 0.104, BMI 0.062, waist-to-hip 0.050, C-peptide 0.000, TG/HDL 0.002:** `cgm_to_clinical_r2`. Source: `reverse_prediction.csv`.
- **Clinical to mean glucose and TIR R² about 0.51, falling to 0.02 and 0.04 without HbA1c; CV 0.079 to 0.051:** `clinical_to_cgm_r2`.
- **AUROC 0.649 [0.612, 0.686]; balanced accuracy 0.448 [0.400, 0.496]; chance 0.333; p = 0.005:** `profile_auroc`, `profile_balanced_accuracy`, `chance_balanced_accuracy`.
- **AUROC 0.605 → 0.660, gain 0.055 [0.017, 0.094]:** `hba1c_alone_auroc`, `hba1c_plus_cgm_auroc`, `auroc_gain`.
- **"3 of 15 partition and participant-subset combinations":** `age_cells_at_or_above_medium`, `age_cells_total`. Source: the age rows of `reverse_clinical_differences.csv`.

### Section 3.3 (`04`, `results/numbers/04_strata.json`)

- **Healthy η² 0.021 [0.003, 0.054]; prediabetes 0.071 [0.028, 0.124]; CV η² ≤ 0.002:** `forward_mean_glucose_full`, `forward_cv_max_healthy_prediabetes`. Source: `strata_forward.csv`.
- **88 healthy and 89 prediabetes participants assigned to C2:** `assigned_c2`. Source: `strata_specificity_assignment.csv`.
- **C2 minus rest: +0.17 [−0.77, 1.12] in healthy, −1.04 [−1.88, −0.12] in prediabetes (Holm p = 0.065), −2.39 [−3.41, −1.43] in non-insulin T2D:** `cv_c2_minus_rest`, `cv_c2_minus_rest_t2d`. Source: `strata_specificity.csv`, `forward_c2_vs_rest.csv`.
- **"Approximately 40%" (37% at 48 h, 44% full record):** `prediabetes_share_of_t2d`.
- **ARI 0.004 to 0.013 in other strata; AUROC 0.685 and 0.741 against 0.664 and 0.628 with HbA1c alone:** `ari_other_strata`, `auroc`. Source: `strata_agreement.csv`, `strata_prediction.csv`.
- **Insulin-treated C-peptide 0.085 [0.019, 0.197] full record, 0.021 at 48 h:** `insulin_c_peptide`. Source: `strata_clinical_differences.csv`.
- **Pooled ARI with stratum 0.160 [0.136, 0.187], p = 0.001; 0.037 against 0.039; combined labels 0.093 against null mean 0.088, p = 0.001 (Fig 2D):** `pooled_*`, `t2d_only_ari`. Source: `pooled_agreement.csv`.

### Temporal (`05`, `results/numbers/05_temporal.json`)

- **ARI 0.42 between windows (held-out):** `heldout_ari`. It is rounded to 2 decimals because the held-out n is masked. Source: `temporal_agreement.csv`.
- **ARI with the profiles 0.030 and 0.036:** `profile_ari_window_a`, `profile_ari_window_b`. Source: `temporal_profile_agreement.csv`.

## December 2026 draft additions

Analyses 07 to 07e use the frozen GlucoBench encoder from `cgm-autoencoder/` (torch lives only there; see the README). Their design and every deviation, including the review analyses decided on 2026-12-05, are logged in `cgm-autoencoder/PREREGISTRATION.md`.

| Item | Script | Output |
|---|---|---|
| Figure 1 (study workflow; every n read from outputs) | `analyses/09_review_tables_and_workflow.py` | `results/paper_additions/figure_1_workflow.{pdf,png}` |
| Methods 2.1 eligibility (table and two sentences) | `analyses/08_cohort_eligibility.py` | `results/paper_additions/cohort_eligibility.{csv,tex}`, `cohort_eligibility_methods.tex`; `results/numbers/08_cohort_eligibility.json` |
| Table S2 (CGM metrics: thresholds, denominators, F1a or F1) | `09` | `results/paper_additions/table_s2_cgm_metrics.{csv,tex}` |
| Embedding comparison, non-insulin T2D (pre-registered) | `analyses/07_cgm_embedding_comparison.py`, `07b` (sensitivity) | `results/aggregate/embedding_comparison_*.csv`; `results/numbers/07_*.json`, `07b_*.json` |
| Repeated cross-validation (20 x 5 folds) and its figure | `07c`, `07d` | `results/aggregate/embedding_comparison_repeated_cv_*.csv`; `results/paper_additions/figure_4_embedding_repeated_cv.{pdf,png}` |
| Embedding comparison within each stratum, F1a and F3a, F1 + TBR < 54 (review Parts B and C) | `analyses/07e_embedding_comparison_by_stratum.py` | `results/paper_additions/table_embedding_by_stratum{,_continuous}.{csv,tex}`; `results/aggregate/embedding_by_stratum_*.csv`; `results/numbers/07e_embedding_comparison_by_stratum.json` |
| Table S6 (target-specific analyzable and missing n, both cohorts) | `09` (from `07e` and the GRADE review summary) | `results/paper_additions/table_s6_target_n.{csv,tex}` |
| Figure 4 (embedding gains in AI-READI and GRADE), Figure 5 (Paper 1 findings in both cohorts), Tables S3 and S5 | `grade-validation/code/scripts/06_paper_outputs.py` | `grade-validation/results/paper/` |
| Table S4 (Paper 1 findings: AI-READI, GRADE, GRADE glargine, 95% CIs) | `grade-validation/code/scripts/07_review_additions.py --summarize` | `grade-validation/results/paper/table_s4_replication.{csv,tex}` |
| GRADE: F1a and F3a, arm-level results, complete-case replication (review Part D) | `grade-validation/code/scripts/07_review_additions.py` | `grade-validation/results/summaries/review/` |

GRADE entry points (`grade-validation/code/README.md`): scripts 01 to 03 build the analysis dataset, 04 is the pre-registered comparison, 05 the replication of Paper 1's findings, 06 the paper figures and tables, 07 the review additions. GRADE data stay outside every repository; only aggregate outputs are copied here.
