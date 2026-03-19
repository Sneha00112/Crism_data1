"""
Phase 2: CRISM TRDR Dataset - Physical Preprocessing Corrections
================================================================
Selectively applies physics-based noise corrections based on Phase 1 noise
characterization. Tracks SNR improvement at each step.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

# ─────────────────────────── Paths ───────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")

# ─────────────────────────── Load Phase 1 outputs ────────────
cube       = np.load(os.path.join(OUT_DIR, "parsed_cube.npy"))
wavelengths = np.load(os.path.join(OUT_DIR, "wavelengths.npy"))
band_snr   = np.load(os.path.join(OUT_DIR, "band_snr.npy"))
noise_types= np.load(os.path.join(OUT_DIR, "noise_types.npy"), allow_pickle=True)
spike_cnts = np.load(os.path.join(OUT_DIR, "spike_counts.npy"))
BANDS, LINES, SAMPLES = cube.shape
print(f"Loaded cube: {cube.shape} | wavelengths: {wavelengths.shape}")

# ─────────────────────────── Helper: SNR computation ──────────
def compute_band_snr(data):
    """Compute per-band SNR = mean/std over valid pixels."""
    bm  = np.nanmean(data, axis=(1, 2))
    bst = np.nanstd(data,  axis=(1, 2))
    return np.where(bst > 1e-12, bm / (bst + 1e-12), 0.0)

def mean_snr(data):
    return float(np.nanmean(compute_band_snr(data)))

# ─────────────────────────── Step 0: Baseline metrics ─────────
print("\n─── Baseline Statistics ───")
snr_before = compute_band_snr(cube)
snr_mean_before = float(np.nanmean(snr_before))
print(f"  Mean SNR (baseline): {snr_mean_before:.4f}")

corrected = cube.copy()

# ─────────────────────────── Step 1: Radiometric Normalization ─
# Physical justification: CCD detector pixel-response non-uniformity (PRNU)
# causes band-wise scaling offsets. Radiometric normalization brings all bands
# to a common mean, allowing cross-band analysis.
# Applied to: ALL valid bands.
print("\n─── Step 1: Radiometric Normalization ───")
band_means   = np.nanmean(corrected, axis=(1, 2), keepdims=True)  # (B,1,1)
global_ref   = float(np.nanmean(band_means))
scale_factors = global_ref / (band_means + 1e-12)
# Only scale bands that have non-trivial signal
for b in range(BANDS):
    if np.isfinite(corrected[b]).sum() > 0:
        corrected[b] = corrected[b] * float(scale_factors[b, 0, 0])

snr_after_radiom = compute_band_snr(corrected)
print(f"  Mean SNR after radiometric normalization: {float(np.nanmean(snr_after_radiom)):.4f}")

# ─────────────────────────── Step 2: Illumination Normalization ─
# Physical justification: across-track illumination gradients arise from
# non-planar detector response and solar angle variation. A spatial 
# row-wise offset correction removes the row-mean gradient.
# Applied to: all bands with valid data.
print("\n─── Step 2: Illumination Normalization ───")
for b in range(BANDS):
    if np.isfinite(corrected[b]).any():
        row_medians = np.nanmedian(corrected[b], axis=1, keepdims=True)  # (lines, 1)
        global_scene_median = float(np.nanmedian(row_medians))
        # Remove the cross-track illumination gradient
        illumination_gain = global_scene_median / (row_medians + 1e-12)
        # Apply a gain-adjustment for illumination stabilization
        corrected[b] = np.clip(corrected[b] * illumination_gain, 0, 1.0)

snr_after_illum = compute_band_snr(corrected)
print(f"  Mean SNR after illumination normalization: {float(np.nanmean(snr_after_illum)):.4f}")

# ─────────────────────────── Step 3: Spike Removal (Spatial Median Filter) ─
# Physical justification: spike noise from cosmic rays/hot pixels manifests as
# isolated extreme outliers. Spatial median filtering robustly removes spikes
# without blurring smooth background (unlike Gaussian filtering).
# Applied to: ONLY bands identified as having spike noise in Phase 1.
print("\n─── Step 3: Spike Removal (Adaptive Median Filter) ───")
spike_bands = [b for b in range(BANDS) if 'spike_noise' in noise_types[b]]
print(f"  Applying to {len(spike_bands)} spike-affected bands")

for b in spike_bands:
    plane = corrected[b].copy()
    # Fill NaN with band median for filtering, then restore NaN mask
    nan_mask = ~np.isfinite(plane)
    band_med  = float(np.nanmedian(plane))
    plane_filled = np.where(nan_mask, band_med, plane)
    
    # Adaptive kernel: small spatial dimensions require size=3
    kernel = 3
    filtered = median_filter(plane_filled, size=kernel)
    
    # Detect spikes: |original - filtered| > 3 × std(residual)
    residual = np.abs(plane_filled - filtered)
    thresh   = 3.0 * float(np.nanstd(residual)) + 1e-12
    spike_mask = (residual > thresh) & (~nan_mask)
    
    # Replace spikes with filtered values
    plane[spike_mask] = filtered[spike_mask]
    corrected[b] = plane

snr_after_spike = compute_band_snr(corrected)
print(f"  Mean SNR after spike removal: {float(np.nanmean(snr_after_spike)):.4f}")

# ─────────────────────────── Step 4: Column-wise Destriping ───
# Physical justification: structured column stripe noise comes from
# inter-pixel gain differences across the detector columns and thermal
# drift in CCD electronics. Column-wise destriping corrects for this
# by removing the per-column bias relative to the scene mean.
# Applied to: bands identified as having structured stripe noise.
print("\n─── Step 4: Column-wise Destriping ───")
stripe_bands = [b for b in range(BANDS) if 'structured_stripe' in noise_types[b]]
print(f"  Applying to {len(stripe_bands)} stripe-affected bands")

for b in stripe_bands:
    plane = corrected[b].copy()
    if not np.isfinite(plane).any():
        continue
    # Robust median-based column profile (stripe pattern)
    col_medians  = np.nanmedian(plane, axis=0)          # (samples,)
    scene_median = float(np.nanmedian(col_medians))
    # Subtract the column bias (deviation from scene median)
    col_bias   = col_medians - scene_median              # (samples,)
    corrected[b] = plane - col_bias[np.newaxis, :]   # broadcast across lines

snr_after_destripe = compute_band_snr(corrected)
print(f"  Mean SNR after destriping: {float(np.nanmean(snr_after_destripe)):.4f}")

# ─────────────────────────── Step 5: Spectral Smoothing ────────
# Physical justification: atmospheric CO₂/H₂O absorption creates sharp
# high-frequency artifacts in specific wavelength regions. Dust scattering
# introduces broad spectral slope changes. Savitzky-Golay spectral smoothing
# suppresses these artifacts while preserving absorption band centers.
# Applied to ONLY the atmospheric absorption and dust scattering bands.
print("\n─── Step 5: Spectral Smoothing (Savitzky-Golay) ───")
smooth_bands = list(set(
    [b for b in range(BANDS) if 'atmospheric_absorption' in noise_types[b]] +
    [b for b in range(BANDS) if 'dust_scattering' in noise_types[b]]
))
print(f"  Applying to {len(smooth_bands)} atmospheric/dust-affected bands")

# Optimization: Pre-calculate the mask of bands we want to smooth
smooth_mask = np.zeros(BANDS, dtype=bool)
for b in smooth_bands: smooth_mask[b] = True

# Process each pixel robustly
for row in range(LINES):
    for col in range(SAMPLES):
        spectrum = corrected[:, row, col].copy()
        valid_mask = np.isfinite(spectrum)
        
        # Skip if too many NaNs to be meaningful
        if valid_mask.sum() < BANDS // 2:
            continue
            
        # Fill NaNs using linear interpolation for SG filtering
        if not valid_mask.all():
            x = np.arange(BANDS)
            spectrum = np.interp(x, x[valid_mask], spectrum[valid_mask])
        
        # Apply SG filter (window=7, poly=3) - slightly smaller window for safety
        try:
            smoothed_full = savgol_filter(spectrum, window_length=7, polyorder=3)
            # Only update the target bands
            corrected[smooth_mask, row, col] = smoothed_full[smooth_mask]
        except:
            continue

snr_after_smooth = compute_band_snr(corrected)
print(f"  Mean SNR after spectral smoothing: {float(np.nanmean(snr_after_smooth)):.4f}")

# ─────────────────────────── Save results ─────────────────────
np.save(os.path.join(OUT_DIR, "physically_corrected_cube.npy"), corrected)
print("\nSaved: physically_corrected_cube.npy")

# ─────────────────────────── Metrics summary ──────────────────
snr_stages = {
    'Baseline (Raw)':           snr_mean_before,
    'After Radiometric Norm':   float(np.nanmean(snr_after_radiom)),
    'After Illumination Norm':  float(np.nanmean(snr_after_illum)),
    'After Spike Removal':      float(np.nanmean(snr_after_spike)),
    'After Destriping':         float(np.nanmean(snr_after_destripe)),
    'After Spectral Smoothing': float(np.nanmean(snr_after_smooth)),
}
print("\n=== SNR Progression ===")
for stage, snr in snr_stages.items():
    print(f"  {stage}: {snr:.4f}")

# ─────────────────────────── Visualizations ───────────────────

# V1. SNR improvement per stage bar chart
fig, ax = plt.subplots(figsize=(12, 5))
stages = list(snr_stages.keys())
values = list(snr_stages.values())
colors = ['#6baed6', '#74c476', '#fd8d3c', '#9ecae1', '#a1d99b', '#fdae6b']
bars = ax.bar(range(len(stages)), values, color=colors[:len(stages)], edgecolor='black', linewidth=0.7)
ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stages, rotation=20, ha='right', fontsize=9)
ax.set_ylabel("Mean Band-wise SNR")
ax.set_title("SNR Progression Through Physical Preprocessing Stages")
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, f'{val:.3f}',
            ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "phys_snr_progression.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: phys_snr_progression.png")

# V2. Before vs. after spectral profiles (selected pixels)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Spectral Profile: Before vs. After Physical Corrections", fontsize=13, fontweight='bold')
pixel_locs = [(7, 32), (5, 20)]
for ax, (r, c) in zip(axes, pixel_locs):
    spec_before = cube[:, r, c]
    spec_after  = corrected[:, r, c]
    ax.plot(wavelengths, spec_before, color='tomato',   lw=0.9, alpha=0.9, label='Before')
    ax.plot(wavelengths, spec_after,  color='steelblue', lw=0.9, alpha=0.9, label='After')
    ax.set_xlabel("Wavelength (μm)"); ax.set_ylabel("I/F Reflectance")
    ax.set_title(f"Pixel ({r},{c})")
    ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "phys_spectral_before_after.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: phys_spectral_before_after.png")

# V3. Spatial comparison for selected bands (before/after)
band_examples = [50, 150, 250]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Spatial Maps: Before vs. After Physical Corrections", fontsize=13, fontweight='bold')
for col_i, b in enumerate(band_examples):
    for row_i, (data, label) in enumerate([(cube, 'Before'), (corrected, 'After')]):
        ax = axes[row_i, col_i]
        img = data[b]
        vmin, vmax = np.nanpercentile(img, [2, 98]) if np.isfinite(img).any() else (0, 0.1)
        im = ax.imshow(img, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_title(f"{label} — Band {b} ({wavelengths[b]:.2f} μm)", fontsize=9)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "phys_spatial_before_after.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: phys_spatial_before_after.png")

# V4. Band-wise SNR before vs. after full physical correction
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(wavelengths, snr_before,      color='tomato',    lw=0.9, alpha=0.85, label='Before') 
ax.plot(wavelengths, snr_after_smooth, color='steelblue', lw=0.9, alpha=0.85, label='After Physical')
ax.set_xlabel("Wavelength (μm)"); ax.set_ylabel("SNR (mean/std)")
ax.set_title("Band-wise SNR: Before vs. After Physical Corrections")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "phys_snr_bandwise_comparison.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: phys_snr_bandwise_comparison.png")

# ─────────────────────────── Save SNR arrays for Phase 3 ──────
np.save(os.path.join(OUT_DIR, "snr_before_physical.npy"),  snr_before)
np.save(os.path.join(OUT_DIR, "snr_after_physical.npy"),   snr_after_smooth)

# ─────────────────────────── Phase 2 Report ───────────────────
final_snr_improvement = (float(np.nanmean(snr_after_smooth)) - snr_mean_before) / (snr_mean_before + 1e-12) * 100

report = f"""# Phase 2 Report: Physical Preprocessing Corrections

## 1. Corrections Applied

| Step | Correction | Target Bands | Physical Justification |
|------|-----------|-------------|------------------------|
| 1 | Radiometric Normalization | All 435 valid bands | Equalizes PRNU (pixel response non-uniformity) across detector columns |
| 2 | Illumination Normalization | All valid bands | Removes across-track solar angle gradients and row-wise illumination offsets |
| 3 | Spike Removal (Median Filter) | {len(spike_bands)} spike bands | Eliminates isolated cosmic ray / hot pixel outliers without gaussian blurring |
| 4 | Column-wise Destriping | {len(stripe_bands)} stripe bands | Removes detector column gain differences and thermal drift striping |
| 5 | Spectral Smoothing (SG Filter) | {len(smooth_bands)} atmo/dust bands | Suppresses high-frequency atmospheric and aerosol scattering artifacts |

## 2. SNR Progression

| Stage | Mean SNR | Improvement |
|-------|----------|-------------|
| Baseline (Raw) | {snr_stages['Baseline (Raw)']:.4f} | — |
| After Radiometric Norm | {snr_stages['After Radiometric Norm']:.4f} | |
| After Illumination Norm | {snr_stages['After Illumination Norm']:.4f} | |
| After Spike Removal | {snr_stages['After Spike Removal']:.4f} | |
| After Destriping | {snr_stages['After Destriping']:.4f} | |
| After Spectral Smoothing | {snr_stages['After Spectral Smoothing']:.4f} | Total: {final_snr_improvement:+.1f}% |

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
"""

report_path = os.path.join(OUT_DIR, "report_phase2.md")
with open(report_path, 'w') as f:
    f.write(report)
print(f"\nSaved: report_phase2.md")
print(f"\n✅ Phase 2 complete. Total SNR improvement: {final_snr_improvement:+.1f}%")
print("Outputs saved to:", OUT_DIR)
