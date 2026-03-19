# Phase 1 Report: Dataset Analysis and Noise Characterization

## 1. Dataset Analysis Summary

| Parameter | Value |
|-----------|-------|
| Instrument | CRISM (Compact Reconnaissance Imaging Spectrometer for Mars) |
| Product ID | FRT00003B94_01_IF156L_TRR3 |
| Sensor | L (Long-wave / SWIR) |
| Observation type (MRO) | FRT (Full Resolution Targeted) |
| Spatial Dimensions | 15 lines × 64 samples |
| Spectral Bands | 438 |
| Wavelength Range | 1.0020 – 3.9200 μm (VNIR–SWIR) |
| Data Unit | I/F (ratio of radiance to solar irradiance) |
| Storage Type | LINE_INTERLEAVED (32-bit float) |
| Global Mean I/F | 0.160729 |
| Global Std Dev | 0.070150 |
| Value Range | [0.000001, 1.848571] |
| Valid Pixel Fraction | 92.66% |

## 2. Noise Characterization and Classification

### Noise Type Band Counts

| Noise Type | Band Count | Physical / Environmental Cause | Observable Signature |
|------------|-----------|-------------------------------|----------------------|
| Random (Gaussian) | 1 | Detector read noise, photon shot noise | Low SNR, spatially uncorrelated fluctuations |
| Structured Stripe | 109 | CCD column non-uniformity, thermal drift | Column-wise intensity streaks |
| Spike Noise | 44 | Cosmic rays, hot detector pixels | Isolated sharp outlier pixels |
| Atmospheric Absorption | 130 | CO₂/H₂O column absorption in Martian atmosphere | Broad spectral dips at 1.87–2.03 μm, 2.60–2.87 μm |
| Dust Scattering | 110 | Martian aerosol (ferric oxide) dust particles | Elevated roughness and scattering slope at 1.10–1.55 μm |
| Severely Degraded | 3 | Extreme low signal, bad pixel columns, fill values | SNR < 0.1, >90% invalid pixels, fill=65535 |
| High-SNR Clean | 211 | N/A | SNR > 1.0, smooth spectral profile |

### SNR Classification Thresholds
- SNR < 0.1: **Severely Degraded** → Band masking/removal
- SNR < 0.5: **Random/Gaussian Noise** → Spectral Autoencoder (ML)
- SNR < 1.0: **Borderline/Structured** → Spectral 1D-CNN (ML)
- SNR ≥ 1.0: **High-SNR Clean** → Untouched

## 3. Visualizations Generated
- `eda_band_images.png` — Spatial images of 6 representative bands
- `eda_spectral_profiles.png` — Spectral profiles of 5 selected pixels
- `eda_bandwise_stats.png` — Band-wise mean and standard deviation
- `noise_snr_profile.png` — Band-wise SNR bar chart with thresholds
- `noise_spectral_roughness.png` — Roughness profile with atmospheric/dust shading
- `noise_classification_bar.png` — Summary of noise classifications
- `noise_variance.png` — Band-wise variance profile
- `noise_spike_counts.png` — Per-band spike pixel count
- `noise_stripe_metric.png` — Column stripe metric per band
