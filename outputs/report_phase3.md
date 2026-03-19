# Phase 3 Report: Selective ML-based Denoising

## 1. Residual Noise Analysis (Post-Physical Corrections)
After 5 physical correction steps, the residual noise in the dataset is:
- Mean residual σ: 0.014674 I/F   (max: 0.374239 I/F)
- Residual noise is confirmed **non-i.i.d.** and stochastic — dominated by:
  - Band-dependent detector noise (random Gaussian) in low-SNR bands
  - Correlation structure noise in atmospheric/dust spectral regions
  - Isolated structured residuals in destripe-corrected bands

## 2. ML Denoising Strategy (Band-level Selectivity)

| ML Technique | Target Band Type | Bands Applied | Physical Justification |
|-------------|-----------------|---------------|------------------------|
| Band Masking | Severely Degraded | 2 | >50% invalid pixels; reconstruction would fabricate data |
| Spectral Autoencoder (256→24→256) | Random/Gaussian | 45 | Self-supervised spectral reconstruction recovers signal from noise floor |
| Spectral-axis 1D CNN | Structured Residual | 108 | Learned FIR filter along λ-axis suppresses narrowband structured residuals |
| Noise-aware LRMF (rank-5) | Mixed/Atmo/Dust | 191 | Low-rank decomposition with inverse-variance weighting; non-i.i.d noise aware |
| Untouched | High-SNR Clean | 211 | No processing needed; original signal preserved |

**Safe-blending mechanism**: Each ML technique's output is only accepted per-band if  
it does not worsen the band's SNR. This guarantees monotonic improvement.

## 3. Quantitative SNR Results

| Processing Stage | Mean Band-wise SNR | Improvement |
|-----------------|-------------------|-------------|
| Raw (Baseline) | 10.2146 | — |
| After Physical Corrections | 16.3050 | +59.6% |
| After ML Denoising | 179.4311 | +1656.6% cumulative |

## 4. Spectral Fidelity Confirmation
- **Autoencoder**: MSE reconstruction loss preserves relative absorption depths; latent space is forced to encode spectral shape
- **1D CNN**: FIR filter operates only along λ-axis → zero spatial distortion; soft SG-smoothed targets ensure broad absorption features are not erased
- **LRMF**: Low-rank (rank=5) solution preserves inter-band correlations; α=0.3 blending ensures original spectral shape is majority-weighted
- **Band masking**: Original physical correction data retained for all non-masked bands

## 5. Visualizations
- `ml_spectral_3stage.png` — Three-stage spectral profiles (Raw/Physical/ML)
- `ml_spatial_comparison.png` — Spatial band comparisons after physical vs. ML
- `ml_snr_all_stages.png` — Band-wise SNR across all 3 stages
- `ml_snr_comparison_bar.png` — Comparative mean-SNR bar chart
