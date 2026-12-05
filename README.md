# GRADE external validation (code only)

External validation in GRADE of the AI-READI comparison of CGM feature sets (F0 mean glucose, F1 Paper 1
handcrafted features, F2 frozen GlucoBench autoencoder embeddings, F3 = F1 + F2). The design is pre-registered in
`cgm-autoencoder/PREREGISTRATION.md`, section 11.

This repository is local and has no remote. GRADE data and every output, participant-level or aggregate, stay in
`/home/myriamcharfeddine/CGM/Data/grade_work/`, outside any repository. `.gitignore` blocks data file types.

- `grade_validation/config.py`: every path, threshold and setting.
- `scripts/01_cgm_days_and_features.py` (paper1-cgm env): clip 40 to 400 mg/dL, 15 min clock bins, local
  midnight-to-midnight days, valid day >= 68 of 96 slots, >= 5 valid days; Paper 1 features at 15 min sampling
  (imported read-only from paper1-clinical-profiles, MAGE windows 2 and 11, coverage floor 333, no time zone conversion).
- `scripts/02_embed_and_reconstruct.py` (ssmcgm env): frozen encoders from cgm-autoencoder (hash-checked),
  participant embeddings (mean and SD of daily latents), per-day reconstruction error, domain check by arm.
- `scripts/03_clinical_and_merge.py` (paper1-cgm env): profile inputs nearest CGM (Paper 1 column names),
  Ahlqvist-like inputs at baseline, continuous targets, timing gaps; merged analysis dataset and missingness.

Run the three scripts in order from this folder. Nothing here fits a model; paper1-clinical-profiles and
cgm-autoencoder are only imported, never edited.
