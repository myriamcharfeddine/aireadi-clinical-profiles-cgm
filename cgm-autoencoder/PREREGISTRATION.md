# Pre-registration: CGM autoencoder vs handcrafted features

Drafted 2026-10-29. First committed 2026-12-04, before any autoencoder training.
Data preparation (GlucoBench windows, split and normalization) was run on 2026-12-04 before this commit. No model had been trained.
Any change after drafting goes in the deviations log at the bottom, with a reason.

## 1. Question

Do embeddings from an autoencoder pretrained on GlucoBench predict clinical profiles (C1–C3) and clinical variables in AI-READI better than the existing handcrafted CGM features?

## 2. Targets

**Primary**
- C1–C3 clinical profile, 3 classes, in the T2D derivation group.

**Secondary** (continuous, all participants with the value)
- BMI
- HOMA-IR (log-transformed) `[confirm column]`
- Triglycerides (log-transformed) `triglycerides_mgdl_baseline`
- HDL cholesterol `hdl_cholesterol_mgdl_baseline`
- HbA1c: sanity target only. It is close to a function of mean glucose, so it is not used to judge the comparison.

## 3. Feature sets

| ID | Name | Inputs |
| --- | --- | --- |
| F0 | Glycemia reference | Mean glucose only |
| F1 | Handcrafted | Existing handcrafted CGM feature set, unchanged |
| F2 | Learned | Autoencoder participant embedding |
| F3 | Combined | F1 plus F2 |

## 4. Evaluation design

- 5 participant-level folds, stratified by glycemic stratum and, in the T2D group, by C1–C3. Seed 2026. Fold file saved and reused for every feature set.
- C1–C3 centroids are derived on training folds only. Held-out participants are assigned to the nearest training centroid.
- Scaling and imputation are fit on training folds only.
- Downstream models, identical for all feature sets:
  - C1–C3: L2 multinomial logistic regression, C chosen by inner 3-fold CV from {0.01, 0.1, 1, 10}.
  - Continuous targets: ridge regression, alpha chosen by inner 3-fold CV from {0.1, 1, 10, 100}.
- Out-of-fold predictions from all 5 folds are pooled before computing metrics.

## 5. Metrics and uncertainty

- C1–C3: balanced accuracy (primary), macro AUROC (secondary).
- Continuous targets: R² (primary), MAE (secondary).
- 95% CIs by participant bootstrap, 2,000 resamples on pooled out-of-fold predictions.
- Differences between feature sets use paired resamples (same participants in each resample).

## 6. What counts as a meaningful gain

Primary contrasts: F2 vs F1, and F3 vs F1, on C1–C3 balanced accuracy.

- **Meaningful gain:** difference of at least +0.03 balanced accuracy, with the 95% CI lower bound above 0.
- **Continuous targets:** difference of at least +0.02 R², with the CI lower bound above 0. Reported as supporting evidence, not as the main verdict.
- **Beyond glycemia:** F2 is also compared with F0. If F2 is not better than F0, the embedding is read as mostly encoding glucose level.
- No multiplicity correction. C1–C3 is the single primary target; the rest is descriptive.

**Possible outcomes**
- Meaningful gain: learned representations add clinical information beyond handcrafted features.
- No meaningful gain: keep the handcrafted baseline and report this as a negative result.

## 7. Autoencoder configuration

**Pretraining data**
- GlucoBench: Colas, Hall, Broll (non-T1D). Weinstock and Dubosson (T1D) excluded.
- AI-READI is never used for autoencoder training or tuning.

**Preprocessing**
- Units mg/dL, clipped to 40–400.
- Resampled to 15 min (mean within each 15 min bin).
- 24 h windows of 96 points, midnight to midnight where timestamps allow.
- A window is kept if at least 70% of points are observed (68 of 96).
- Missing points are set to 0 after normalization and flagged in a mask channel.
- Global z-score using the GlucoBench training mean and SD, saved as constants.
- GlucoBench split by participant: 85% train, 15% validation, seed 2026.

**Model**
- Input: 2 channels (glucose, mask) x 96 points.
- Encoder: Conv1d 32 → 64 → 128 channels, kernel 5, stride 2, ReLU, then linear to a latent of size 32.
- Decoder: mirror of the encoder with transposed convolutions.
- Loss: mean squared error on observed points only (masked MSE).

**Training**
- AdamW, learning rate 1e-3, weight decay 1e-4, batch size 128.
- Up to 200 epochs, early stopping with patience 20 on validation masked MSE.
- Single seed (2026) for the primary results.

**Participant embedding**
- Each valid AI-READI day is encoded with the frozen encoder.
- Participant embedding = mean and SD of daily latents (64 dimensions).
- Participants need at least 5 valid days; others are excluded and counted.

## 8. Stop conditions

Halt and report, rather than adjust silently, if:
- Validation masked MSE does not beat a trivial baseline (each day reconstructed as its own mean).
- Training produces NaN or diverges.
- AI-READI reconstruction error is more than 2 times the GlucoBench validation error. This is reported as domain shift; the autoencoder is not retuned on AI-READI.
- Any participant ID appears in more than one fold (checked by assertion).

No autoencoder setting is changed after seeing AI-READI downstream results. Any later change is recorded in the deviations log below, with a reason.

## 9. Deviations log

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-04 | HOMA-IR replaced by log TG/HDL ratio as insulin resistance target | HOMA is not available in AI-READI |
| 2026-12-04 | Colas timestamps are rebased to recording start (all begin 2012-01-01 00:00), so Colas windows run 24 h from recording start, not clock midnight. Kept, as section 7 allows ("where timestamps allow") | Found during data preparation, before training |
| 2026-12-04 | Added a sensitivity encoder trained on Hall and Broll only (clock-aligned days), same configuration and seed. Primary encoder unchanged | Tests whether unaligned Colas windows affect results |
| 2026-12-04 | AI-READI reconstruction error also reported by glycemic stratum | Pretraining data is mostly non-diabetic (about 27 of 270 participants with T2D) |
| 2026-12-04 | Divergence defined as train loss above 10 times its first-epoch value | Not defined in the draft; never triggered |

The Colas, sensitivity encoder and AI-READI by-stratum rows above were decided on 2026-12-04 before any training. They were missing from commit 37ab0ee because of a truncated paste and were added after training in this commit.

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-04 | Folds stratified using the paper's C1–C3 labels; labels refit per training fold for evaluation; per-fold agreement with paper labels reported | Stratification only balances folds and fits no model |
| 2026-12-04 | Logistic regression uses class_weight="balanced"; C chosen by inner-CV balanced accuracy, alpha by squared error | Not specified in the draft; matches paper1 |
| 2026-12-04 | F0 uses paper1's mean_glucose from the F1 feature table | Makes F0 a strict subset of F1 |
| 2026-12-04 | Secondary targets pooled across all strata with no stratum covariate (primary); also reported within non-insulin T2D (descriptive) | Pooled R² partly reflects between-stratum differences |
| 2026-12-04 | Lab values dated after the last CGM reading set to missing | Matches paper1 |
| 2026-12-04 | Bootstrap seed 2026, percentile CIs, shared resample indices for paired contrasts, resamples that lose a class skipped | Not specified in the draft |

Rows above decided on 2026-12-04 after embedding but before any downstream model was fit.

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-04 | Per-fold C1–C3 labels aligned to the paper's frozen centroids by Hungarian matching on centroid distance (renumbering only, no refit), then pooled metrics recomputed | Cluster numbering by mean HbA1c flipped across folds |
| 2026-12-04 | Balanced accuracy also reported as the mean of per-fold values | Invariant to cluster numbering |
| 2026-12-04 | Exploratory: age, C-peptide and waist-to-hip ratio predicted within non-insulin T2D with F0 to F3 | Profile inputs not covered by the secondary targets; checks where the C1–C3 signal comes from |
| 2026-12-04 | Repeated cross-validation: 20 repeats of the 5-fold design (seeds 2026 to 2045), C1–C3 refit and aligned per fold, F0 to F3 for both encoders, C1–C3 only | Fold-to-fold spread was large in the single split |

Decided on 2026-12-04 AFTER seeing the comparison results. Sensitivity and exploratory only.

## 10. Out of scope for the first comparison

GRADE, Framingham, feature documentation, shape-only embeddings, multiple seeds, per-stratum breakdown (only if time allows).

## 11. GRADE external validation

Committed 2026-12-04, after the AI-READI comparison and after a GRADE inventory and quality check (file
structure, counts, CGM wear and capture distributions, recomputation of the provided CGM summary metrics;
no outcome comparison, no feature set evaluated), and before the GRADE analysis dataset was built.

**Populations**
- Primary: glimepiride, liraglutide and sitagliptin arms pooled.
- Secondary: glargine arm separately.
- Per-arm results are descriptive.

**CGM**
- Clip to 40 to 400 mg/dL; 15 min bins (floor); midnight-to-midnight days on local time.
- A valid day has at least 68 of 96 slots observed; participants need at least 5 valid days.
- Encoders frozen, never retrained or tuned on GRADE.

**Handcrafted features**
- Paper 1 set computed at 15 min sampling.
- MAGE moving-average windows rescaled to 2 and 11 readings; coverage floor rescaled to 333 readings.
- No time zone conversion (GRADE times are local).

**Labs**
- Nearest CGM: the _cgmvisit columns; triglycerides and HDL from grade_repeated within 60 days of CGM start.
- Waist-to-hip ratio: nearest annual (G44) measurement from the GRADE_V1 raw annual.csv.

**Primary target**
- C1–C3 by the Paper 1 recipe (6 variables, k = 3, iterative imputation), refit within each training fold,
  cluster numbering aligned by Hungarian matching to a full-sample reference fit.
- Sensitivity: profiles without waist-to-hip ratio.

**Secondary targets**
- Ahlqvist-like clusters (k = 4; age at diagnosis, BMI, HbA1c, HOMA1-B and HOMA1-IR C-peptide versions, all at
  baseline; no GAD), refit and aligned the same way.
- Continuous: BMI, log triglycerides, HDL, log TG/HDL, C-peptide, HbA1c (sanity).

**Feature sets:** F0 to F3 and both encoders, as in AI-READI.

**Evaluation**
- 5-fold participant-level CV repeated 20 times (seeds 2026 to 2045) from the start, stratified by arm and profile.
- Primary metric: per-fold-mean balanced accuracy.
- Same models, grids, bootstrap and +0.03 rule as in AI-READI.
- Primary contrasts F3 vs F1, F2 vs F1 and F2 vs F0, reported as the median and the 2.5th to 97.5th percentile across repeats.

**Domain check:** GRADE reconstruction error by arm vs GlucoBench validation error; a ratio above 2 is flagged and nothing is retuned.

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-05 | Handcrafted features computed on clock-aligned 15-minute bins (readings shifted by at most 14 min), the same bins as the encoder days | 80 sensor restarts began a new 15-minute phase; needed for the 15-minute rule |
| 2026-12-05 | Domain check flagged the primary encoder (ratio 2.14 overall). Analysis proceeds unchanged, flag reported | Pre-registered rule: flag, do not retune |
| 2026-12-05 | Sensitivity: primary comparison repeated in complete cases on all six profile inputs | C-peptide and lipids missing in about a quarter of participants |
| 2026-12-05 | Continuous C-peptide target log-transformed (log C-peptide) | Specified in the step 3 analysis plan; this section listed C-peptide without a transform |

Decided on 2026-12-05 after building the analysis dataset, before any profile derivation or model fit.

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-05 | Replication of Paper 1 core claims in GRADE, same methods as Paper 1, primary arms pooled, glargine exploratory. Replicated = same direction with the GRADE 95% CI excluding the null; magnitudes reported side by side | External validation requested in Paper 1 limitations |
| 2026-12-05 | Implementation: participants with at least 5 valid days (step 2); profiles fit on a training subset of 71% (Paper 1's 1,131 of 1,591), drawn within each arm with seed 2026, everyone assigned to the frozen centroids; CGM groups fit on the same training subset; Paper 1 seeds, resample and permutation counts otherwise; prediction CIs by bootstrap only (no permutation nulls); Table 1 rebuilt for GRADE variables with counts of 1 to 4 masked | GRADE has no Paper 1 split file; prediction permutation nulls are not needed for the replication criterion |

Decided on 2026-12-05 after the step 3 autoencoder comparison, before running any of the analyses below.

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-05 | For presentation, GRADE profiles matched to AI-READI phenotypes by Hungarian matching on within-cohort standardized centroids of the six inputs; labels renamed only, no refit, no change to any statistic | Profile numbering follows HbA1c order and differs between cohorts |

| Date | Deviation | Reason |
| --- | --- | --- |
| 2026-12-05 | Part B. AI-READI embedding comparison within each glycemic stratum: healthy (k = 2, complete cases as in Paper 1), prediabetes (k = 2), non-insulin T2D (k = 3; F0 to F3 reused from the repeated cross-validation, checked to reproduce it exactly) and insulin-treated T2D (k = 3, exploratory). Repeated cross-validation design (5 folds x 20 repeats, seeds 2026 to 2045, analysis 07 fold rule, profiles refit per training fold with the Paper 1 recipe, nearest-centroid assignment, Hungarian alignment to the paper's frozen centroids). Feature sets F0, F1a, F1, F2 (primary encoder), F3 = F1 + F2, F3a = F1a + F2. Profile targets: per-fold-mean balanced accuracy and macro AUROC. Continuous targets within each stratum: BMI, log TG, HDL, log TG/HDL, log C-peptide, HbA1c (sanity), ridge R² of the pooled out-of-fold predictions per repeat. Paired differences F3 - F1, F3a - F1a, F2 - F1, F2 - F0 across repeats: median, 2.5th to 97.5th percentile, share > 0 and share > +0.03. Analyzable n and target missingness reported per stratum and target | Review: is the result specific to non-insulin T2D? |
| 2026-12-05 | Part C. Device-report baseline F1a: mean glucose, SD, CV, TIR 70 to 180 mg/dL (inclusive), TBR < 70, TBR < 54, TAR > 180, TAR > 250, percentages over all valid readings of the full record; same training-fold preprocessing as F1 (median imputation, log(1 + x) for skew > 1, standardization). GMI (3.31 + 0.02392 x mean glucose) documented, not an input (linear in mean glucose). Paper 1 F1 unchanged in the forward and reverse analyses. One sensitivity: F1 + TBR < 54 for profile prediction in non-insulin T2D | Review: compare with the metrics a CGM device report gives |
| 2026-12-05 | Part D. GRADE: F1a and F3a added to the primary comparison (three non-insulin arms pooled, step 3 design, TBR < 54 from the same 15-minute bins). Arm-level: profile prediction per arm from the pooled primary analysis, and continuous targets per arm (R² of the pooled out-of-fold predictions within the arm) where the arm's analyzable n >= 200; F0 to F3, F1a and F3a; paired differences as in Part B. Complete-case sensitivity: the already-run complete-case comparison reported, and ARI, HbA1c eta squared across CGM groups, CGM to HbA1c R² and AUROC gain over HbA1c re-estimated in participants with all six profile inputs, keeping each participant's training or held-out assignment | Review |
| 2026-12-05 | Part E. One supplementary table, both cohorts: analyzable n, missing n and missingness rule for each analysis branch and target | Review: transparency |

Decided on 2026-12-05 after review, before running these analyses. All are sensitivity or exploratory; no pre-registered result changes.
