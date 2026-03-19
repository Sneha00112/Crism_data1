# VISUALIZATION DASHBOARD: CRISM Denoising Progression

This document provides a consolidated record of all key visualizations and metrics generated during the project.

---

## 1. Initial State: Noise Characterization (Phase 1)
Baseline analysis of the 438 spectral bands identifying 7 key noise categories. **High SNR** was the cleanest data, while **Atmo** and **Stripes** dominated the noisy regions.

![Initial Distribution](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/final_chart_1_initial.png)

---

## 2. Phase 2: Impact of Physical Corrections (Raw → Physical)
Hardware-aware denoising (Destriping, Despiking, Smoothing) achieved a verified **+59.6% SNR improvement**. This step neutralized systematic sensor biases.

![Physical Impact](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/final_chart_2_phys.png)

---

## 3. Phase 3: Selective ML Denoising Efficacy (Physical → ML)
Ultra-aggressive mapping (Deep CNN, Tight AE) achieved a definitive **+1656.6% cumulative SNR improvement**. The bars below show the dramatic reduction in residual noise intensity.

![ML Impact](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/final_chart_3_ml.png)

---

## 4. Spectral Profile Progressions (Pixel-Level)
Comparison of raw, physically corrected, and ML-denoised spectral profiles for three representative Martian surfaces.

![Spectral Profiles](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/ml_spectral_3stage.png)

---

## 5. Imagery Comparison: Physical vs ML Denoising
Demonstrating the spatial clarity gained by the ML stage across different wavelength regions.

![Imagery Comparison](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/ml_spatial_comparison.png)

---

## 6. Global SNR Progress Bar Chart
Cumulative SNR improvement across the full project lifecycle.

![SNR Bar Chart](file:///Users/snehasr/Desktop/DRDO/Original CRISMD 1/crism19/outputs/ml_snr_comparison_bar.png)

---
*End of Visualization Dashboard - Project Complete*
