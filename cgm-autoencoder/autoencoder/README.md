# GlucoBench CGM autoencoder

Pretrains the pre-registered 1D convolutional autoencoder (see `../PREREGISTRATION.md`) on daily CGM windows from GlucoBench. AI-READI is never used for autoencoder training or tuning; its frozen encoder is applied to AI-READI only in a later, separate step.

- `config.py`: every path, threshold, seed, model and training setting, and figure color.
- `prepare_glucobench.py`: reads `id, time, gl` from the non-T1D GlucoBench CSVs (Colas, Hall, Broll from `iglu.csv`; Weinstock and Dubosson excluded) read-only, clips to 40 to 400 mg/dL, averages into 15 min bins, keeps midnight-to-midnight days with at least 68 of 96 slots, splits by participant (15% validation, stratified by source, seed 2026) and z-scores with train-only statistics.
- `model.py`: the autoencoder (2 x 96 input, latent 32), masked MSE, and `encode(model, x_norm, mask)` for reuse on AI-READI.
- `train_autoencoder.py`: AdamW training with early stopping on validation masked MSE, deterministic, seed 2026; halts on NaN, divergence or failure to beat the per-day mean baseline; writes the loss curve and reconstruction figures.

Run from the cgm-autoencoder folder with the `ssmcgm` conda env (torch, pandas, matplotlib, seaborn), after setting `GLUCOBENCH_DIR` (the GlucoBench clone) and, for the embedding step, `AIREADI_DATA_DIR` (as in paper1):
`python -m autoencoder.prepare_glucobench`, then `python -m autoencoder.train_autoencoder --variant primary` and `--variant hallbroll`, then `python -m autoencoder.embed_aireadi` (frozen encoders, outputs in the gitignored `outputs/aireadi/`).

Outputs go to the gitignored `outputs/autoencoder/`: `glucobench_days.npz`, `day_index.csv`, `norm_stats.json`, `prep_summary.json`, `ae_seed2026.pt` (weights with config and norm stats embedded), `train_log.csv`, `train_summary.json` and `figures/`. The sensitivity encoder writes the same files with the suffix `_hallbroll`.

Colas timestamps in GlucoBench are rebased: every Colas participant starts at 2012-01-01 00:00:00, so Colas "days" begin at recording start, not at clock midnight. Colas stays in the primary encoder as pre-registered; figures therefore use "Hours from window start (h)". The `hallbroll` sensitivity encoder (same architecture, training settings, seed and split, normalization from its own train subset) shows the result without Colas. The primary encoder is the main result.

Shared results (tracked, GlucoBench only, no AI-READI data): `results/checkpoints/` (both trained encoders, loadable with `torch.load(..., weights_only=False)` and `ConvAutoencoder`), `results/figures/` (loss curves) and `results/train_summary*.json`. AI-READI outputs are never tracked.
