# Phase 2 Report: Physical Preprocessing Corrections

## 1. Corrections Applied

| Step | Correction | Target Bands | Physical Justification |
|------|-----------|-------------|------------------------|
| 1 | Radiometric Normalization | All 435 valid bands | Equalizes PRNU (pixel response non-uniformity) across detector columns |
| 2 | Illumination Normalization | All valid bands | Removes across-track solar angle gradients and row-wise illumination offsets |
| 3 | Spike Removal (Median Filter) | 44 spike bands | Eliminates isolated cosmic ray / hot pixel outliers without gaussian blurring |
| 4 | Column-wise Destriping | 109 stripe bands | Removes detector column gain differences and thermal drift striping |
| 5 | Spectral Smoothing (SG Filter) | 192 atmo/dust bands | Suppresses high-frequency atmospheric and aerosol scattering artifacts |

## 2. SNR Progression

| Stage | Mean SNR | Improvement |
|-------|----------|-------------|
| Baseline (Raw) | 10.2146 | — |
| After Radiometric Norm | 10.2147 | |
| After Illumination Norm | 10.3940 | |
| After Spike Removal | 10.4191 | |
| After Destriping | 16.0919 | |
| After Spectral Smoothing | 16.3050 | Total: +59.6% |

## 3. Visualizations
- `phys_snr_progression.png` — Bar chart of SNR improvement per stage
- `phys_spectral_before_after.png` — Spectral profiles before/after for 2 pixels
- `phys_spatial_before_after.png` — Spatial maps before/after for 3 bands
- `phys_snr_bandwise_comparison.png` — Band-wise SNR before vs. after

## 4. Why Each Correction Was Selected (Noise-Aware Decision)
- **Radiometric + Illumination**: Applied universally as they correct instrument-level systematic offsets that affect all bands regardless of noise type.
- **Spike removal**: Applied only to bands with confirmed spike signatures (high spatial impulse residuals). Using median filter preserves step-changes in genuine surface features.
- **Destriping**: Applied only to bands showing column-correlated noise (column std variation > P75). This avoids over-smoothing genuinely heterogeneous spatial scenes.
- **Spectral Smoothing**: Applied only to atmospheric/dust bands. SG filter chosen because it preserves the polynomial shape of mineral absorption features (unlike box-car smoothing which blurs band edges).
