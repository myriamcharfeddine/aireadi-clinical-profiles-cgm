# GRADE external validation (code)

External validation in GRADE of (1) the AI-READI comparison of CGM feature sets (F0 mean glucose, F1 Paper 1
handcrafted features, F2 frozen GlucoBench autoencoder embeddings, F3 = F1 + F2) and (2) Paper 1's core claims.
The design and every deviation are pre-registered in `cgm-autoencoder/PREREGISTRATION.md`, section 11.

GRADE data and participant-level outputs never enter a repository: they stay in `$CGM_ROOT/Data/grade_work/`.
Only aggregate results are shared (see `results/` next to this code in the paper repository). `.gitignore` blocks
data file types.

- `grade_validation/config.py`: every path, threshold and setting. `grade_validation/cgm.py`: shared 15 min CGM helpers.
- `scripts/01_cgm_days_and_features.py` (paper1-cgm env): clip 40 to 400 mg/dL, 15 min clock bins, local
  midnight-to-midnight days, valid day >= 68 of 96 slots, >= 5 valid days; Paper 1 features at 15 min sampling
  (MAGE windows 2 and 11, coverage floor 333, no time zone conversion).
- `scripts/02_embed_and_reconstruct.py` (ssmcgm env): frozen encoders (hash-checked), participant embeddings,
  per-day reconstruction error, domain check by arm. Nothing is retrained.
- `scripts/03_clinical_and_merge.py`: profile inputs nearest CGM, Ahlqvist-like inputs at baseline, targets, gaps.
- `scripts/04_comparison.py`: pre-registered F0 to F3 comparison, 20 repeats x 5 folds, profiles refit and aligned per fold.
- `scripts/05_paper1_replication.py`: Paper 1's forward, reverse, prediction and temporal analyses with Paper 1's code.
- `scripts/06_paper_outputs.py`: profile matching for presentation, Figures 4 and 5, Tables S3 to S5.
- `scripts/07_review_additions.py`: December review additions (PREREGISTRATION.md rows of 2026-12-05 after review): device-report
  baseline F1a and F3a in the primary comparison, per-arm profile prediction and continuous targets, core replication estimates in
  complete cases, Table S4 without the replication verdicts, and the GRADE rows of the target-specific n table. Reuses scripts 04 to 06
  and Paper 1 analysis 07e by import; F0 to F3 are checked to reproduce step 3 fold by fold.

Set `CGM_ROOT` (the folder holding `Data/`, `cgm-autoencoder/` and `paper1-clinical-profiles/`), then run the
scripts in order from this folder. paper1-clinical-profiles and cgm-autoencoder are imported read-only.
