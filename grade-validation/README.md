# GRADE external validation

External validation in GRADE (NIDDK) of two things from this repository: the AI-READI comparison of CGM feature
sets (handcrafted features vs frozen GlucoBench autoencoder embeddings, analyses 07 to 07d) and Paper 1's core
claims. The design and every deviation are pre-registered in `../cgm-autoencoder/PREREGISTRATION.md`, section 11.

Only aggregate results are here. GRADE data and participant-level outputs are never stored in a repository; counts
of 1 to 4 are masked.

- `code/`: the analysis code, with its own README (scripts 01 to 06; set `CGM_ROOT` to run).
- `results/paper/`: Figure 4 (embedding gains, AI-READI and GRADE), its Hall and Broll supplementary version,
  Figure 5 (Paper 1 claims in both cohorts) and Tables S3 to S5 (CSV and LaTeX), with caption notes, Figure 5
  source data and the profile matching used for presentation.
- `results/summaries/`: aggregate tables behind the figures and tables. `step2` cohort filters and reconstruction
  error by arm; `step3` the pre-registered F0 to F3 comparison (20 repeats x 5 folds); `step3b` the replication of
  Paper 1's analyses (three non-insulin arms pooled, glargine exploratory).

Main results: in GRADE the learned embedding adds nothing over the handcrafted features (F2 vs F1 median -0.013,
F3 vs F1 -0.005 in per-fold-mean balanced accuracy; no repeat above +0.03) but carries information beyond mean
glucose (F2 vs F0 +0.033). Paper 1's effect sizes replicate (modest forward differences, weak reverse agreement,
HbA1c-dominated CGM groups, profile prediction above chance, reproducible CGM groups across windows); the specific
profile ordering of glucose and variability does not transfer once profiles are matched by phenotype.
