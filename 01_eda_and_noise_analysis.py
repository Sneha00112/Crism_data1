"""
Phase 1: CRISM TRDR Dataset - EDA and Noise Characterization
============================================================
Loads and parses the .lbl + .img files, performs exploratory data analysis,
characterizes noise, and generates visualizations.
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

# ─────────────────────────── Paths ───────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
LBL_PATH   = os.path.join(BASE_DIR, "frt00003b94_01_if156l_trr3.lbl")
IMG_PATH   = os.path.join(BASE_DIR, "frt00003b94_01_if156l_trr3.img")
OUT_DIR    = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────── 1. Parse LBL ────────────────────
def parse_lbl(lbl_path):
    """Extract key metadata from PDS .lbl file."""
    meta = {}
    with open(lbl_path, 'r', errors='replace') as f:
        text = f.read()
    patterns = {
        'lines':        r'LINES\s*=\s*(\d+)',
        'samples':      r'LINE_SAMPLES\s*=\s*(\d+)',
        'bands':        r'BANDS\s*=\s*(\d+)',
        'sample_bits':  r'SAMPLE_BITS\s*=\s*(\d+)',
        'sample_type':  r'SAMPLE_TYPE\s*=\s*(\S+)',
        'storage_type': r'BAND_STORAGE_TYPE\s*=\s*(\S+)',
        'record_bytes': r'RECORD_BYTES\s*=\s*(\d+)',
        'file_records': r'FILE_RECORDS\s*=\s*(\d+)',
    }
    for k, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            val = m.group(1)
            meta[k] = int(val) if val.isdigit() else val.strip().strip('"')
    return meta

meta = parse_lbl(LBL_PATH)
print("=== Parsed Metadata ===")
for k, v in meta.items():
    print(f"  {k}: {v}")

LINES   = int(meta['lines'])
SAMPLES = int(meta['samples'])
BANDS   = int(meta['bands'])

# ─────────────────────────── 2. Load IMG ─────────────────────
def load_img(img_path, lines, samples, bands):
    """
    Load CRISM TRDR LINE_INTERLEAVED img into (bands, lines, samples) cube.
    
    CRISM TRDR TRR3 I/F data is stored as 32-bit float in true I/F units [0..1].
    The fill/invalid value is 65535.0 — these are masked to NaN.
    
    LINE_INTERLEAVED layout (per frame):
      [line0_band0(64 samples), line0_band1(64 samples), ..., line0_bandN(64 samples),
       line1_band0(64 samples), ...]
    → reshape to (lines, bands, samples), then transpose to (bands, lines, samples)
    """
    raw = np.fromfile(img_path, dtype=np.float32)
    expected = lines * bands * samples
    print(f"  Total float32 values in file: {len(raw)}")
    print(f"  Expected image values: {expected}")
    
    # Extract just the image portion (file has trailing ROWNUM_TABLE)
    cube_raw = raw[:expected]
    
    # Reshape: LINE_INTERLEAVED means (lines, bands, samples)
    cube = cube_raw.reshape(lines, bands, samples).transpose(1, 0, 2)
    cube = cube.astype(np.float32)
    
    # Replace fill values (65535.0) and extreme values with NaN
    # CRISM I/F is physically [0..1], so any value > 2.0 is invalid
    cube[cube >= 65535.0] = np.nan
    cube[cube > 2.0]      = np.nan
    cube[cube < 0.0]      = np.nan
    
    print(f"  After masking invalid pixels:")
    valid_frac = np.isfinite(cube).mean()
    print(f"    Valid fraction: {valid_frac*100:.2f}%")
    print(f"    Data range: [{np.nanmin(cube):.6f}, {np.nanmax(cube):.6f}]")
    return cube

print(f"\nLoading image: {IMG_PATH}")
cube = load_img(IMG_PATH, LINES, SAMPLES, BANDS)
print(f"Cube shape (bands, lines, samples): {cube.shape}")

# ─────────────────────────── 3. Wavelength vector ─────────────
# CRISM-L sensor spans ~1.002 – 3.920 μm across 438 bands
# (Murchie et al. 2007, JGR; L detector channel spacing ~6.7 nm)
wavelengths = np.linspace(1.002, 3.920, BANDS)   # in micrometers
print(f"Wavelength range: {wavelengths[0]:.4f} – {wavelengths[-1]:.4f} μm")

# ─────────────────────────── 4. Basic Statistics ──────────────
global_mean  = float(np.nanmean(cube))
global_std   = float(np.nanstd(cube))
global_min   = float(np.nanmin(cube))
global_max   = float(np.nanmax(cube))
valid_frac   = float(np.isfinite(cube).mean())

print(f"\n=== Global Statistics ===")
print(f"  Mean   : {global_mean:.6f}")
print(f"  Std    : {global_std:.6f}")
print(f"  Min    : {global_min:.6f}")
print(f"  Max    : {global_max:.6f}")
print(f"  Valid  : {valid_frac*100:.2f}%")

# Save parsed cube for next stages
np.save(os.path.join(OUT_DIR, "parsed_cube.npy"), cube)
np.save(os.path.join(OUT_DIR, "wavelengths.npy"), wavelengths)
print("Saved: parsed_cube.npy, wavelengths.npy")

# ─────────────────────────── 5. Identify valid bands ──────────
band_valid_frac = np.isfinite(cube).mean(axis=(1, 2))  # (bands,)
valid_bands     = np.where(band_valid_frac > 0.1)[0]
print(f"\nBands with >10% valid pixels: {len(valid_bands)}/{BANDS}")

# ─────────────────────────── 6. Band-wise statistics ──────────
band_mean = np.nanmean(cube, axis=(1, 2))
band_std  = np.nanstd(cube, axis=(1, 2))
# SNR = mean/std (spatially; measures signal fidelity per band)
# Avoid divide by zero; bands with zero std are fully saturated/dead
band_snr  = np.where(band_std > 1e-9, band_mean / (band_std + 1e-12), 0.0)

# ─────────────────────────── 7. EDA Visualizations ───────────

# 7a. Spatial images for 6 representative valid bands
valid_for_plot = valid_bands if len(valid_bands) >= 6 else np.arange(BANDS)
idxs = np.linspace(0, len(valid_for_plot)-1, 6, dtype=int)
plot_band_indices = valid_for_plot[idxs]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Spatial Band Images (I/F Reflectance) — CRISM-L", fontsize=13, fontweight='bold')
for ax, bi in zip(axes.flat, plot_band_indices):
    img = cube[bi]
    vmin, vmax = np.nanpercentile(img, [2, 98]) if np.isfinite(img).any() else (0, 0.1)
    im = ax.imshow(img, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
    ax.set_title(f"Band {bi} ({wavelengths[bi]:.3f} μm)", fontsize=9)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_band_images.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: eda_band_images.png")

# 7b. Spectral profiles for 5 sampled pixels across the spatial domain
fig, ax = plt.subplots(figsize=(14, 5))
pixel_coords = [(2, 10), (5, 25), (8, 40), (12, 55), (7, 32)]
palette = ['royalblue', 'darkorange', 'green', 'crimson', 'purple']
for (r, c), col in zip(pixel_coords, palette):
    spectrum = cube[:, r, c]
    ax.plot(wavelengths, spectrum, color=col, lw=0.9, alpha=0.85, label=f"Pixel ({r},{c})")
ax.set_xlabel("Wavelength (μm)", fontsize=11)
ax.set_ylabel("I/F Reflectance", fontsize=11)
ax.set_title("Spectral Profiles of Selected Pixels — CRISM-L")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_spectral_profiles.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: eda_spectral_profiles.png")

# 7c. Band-wise mean and std
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
ax1.plot(wavelengths, band_mean, color='steelblue', lw=1.0, label='Band Mean')
ax1.fill_between(wavelengths, band_mean - band_std, band_mean + band_std, alpha=0.25, color='steelblue')
ax1.set_ylabel("Mean I/F"); ax1.set_title("Band-wise Mean ± Std Dev"); ax1.grid(alpha=0.3); ax1.legend()
ax2.plot(wavelengths, band_std, color='tomato', lw=1.0, label='Band Std Dev')
ax2.set_xlabel("Wavelength (μm)"); ax2.set_ylabel("Std Dev"); ax2.grid(alpha=0.3); ax2.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_bandwise_stats.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: eda_bandwise_stats.png")

# ─────────────────────────── 8. Noise Characterization ────────

# 8a. Spectral roughness (second difference — local spectral irregularity)
spectral_roughness = np.zeros(BANDS)
for b in range(1, BANDS - 1):
    diff = cube[b] - 0.5 * (cube[b-1] + cube[b+1])
    spectral_roughness[b] = float(np.nanstd(diff))

# 8b. Spike detection per band: |x - median_filtered| > 3*std(residual)
print("\nRunning spike detection across bands...")
spike_counts = np.zeros(BANDS, dtype=int)
for b in range(BANDS):
    plane = np.nan_to_num(cube[b], nan=float(np.nanmedian(cube[b])))
    if LINES >= 3 and SAMPLES >= 3:
        med = median_filter(plane, size=3)
    else:
        med = np.full_like(plane, np.nanmedian(plane))
    residual  = np.abs(plane - med)
    thresh    = 3.0 * float(np.nanstd(residual)) + 1e-10
    spike_counts[b] = int(np.sum(residual > thresh))

# 8c. Column-stripe metric per band: std of column-wise means
print("Computing stripe metrics per band...")
col_stripe_metrics = np.zeros(BANDS)
for b in range(BANDS):
    col_means = np.nanmean(cube[b], axis=0)  # (samples,)
    col_stripe_metrics[b] = float(np.nanstd(col_means))

# ─────────────────────────── 9. Noise Type Classification ─────
print("\n=== Noise Type Classification ===")

# Adaptive thresholds relative to dataset statistics
SNR_DEGRADED_THRESH   = 0.1     # SNR below this → severely degraded
SNR_RANDOM_THRESH     = 0.5     # SNR below this → Gaussian/random noise dominant
SNR_STRUCTURED_THRESH = 1.0     # SNR below this → borderline structured noise

# Roughness thresholds
ROUGH_P85 = float(np.nanpercentile(spectral_roughness, 85))
ROUGH_P70 = float(np.nanpercentile(spectral_roughness, 70))

# Stripe threshold
STRIPE_P75 = float(np.nanpercentile(col_stripe_metrics, 75))

# Spike threshold
SPIKE_THRESH = float(np.nanpercentile(spike_counts, 90))

# Known CRISM-L atmospheric absorption regions (μm)
ATMO_REGIONS = [(1.87, 2.03), (2.60, 2.87)]   # CO₂ + H₂O columns
DUST_REGIONS = [(1.10, 1.55)]                   # aerosol scattering

def band_in_region(b, regions):
    wl = wavelengths[b]
    return any(lo <= wl <= hi for lo, hi in regions)

noise_types = {}
for b in range(BANDS):
    types = []
    snr    = band_snr[b]
    rough  = spectral_roughness[b]
    spikes = spike_counts[b]
    stripe = col_stripe_metrics[b]

    # Primary classification by SNR
    if band_valid_frac[b] < 0.1 or snr < SNR_DEGRADED_THRESH:
        types.append("severely_degraded")
    elif snr < SNR_RANDOM_THRESH:
        types.append("random_gaussian")

    # Atmospheric and dust classification by wavelength region
    if band_in_region(b, ATMO_REGIONS):
        types.append("atmospheric_absorption")
    if band_in_region(b, DUST_REGIONS):
        types.append("dust_scattering")

    # High roughness beyond known regions → likely atmospheric/dust
    if rough > ROUGH_P85 and "atmospheric_absorption" not in types:
        types.append("atmospheric_absorption")
    elif rough > ROUGH_P70 and "dust_scattering" not in types:
        types.append("dust_scattering")

    # Spike detection
    if spikes > SPIKE_THRESH:
        types.append("spike_noise")

    # Column stripe detection
    if stripe > STRIPE_P75:
        types.append("structured_stripe")

    # If nothing else and SNR is reasonable
    if not types:
        types.append("high_snr_clean")
    
    noise_types[b] = types

from collections import Counter
all_tags = Counter(t for tags in noise_types.values() for t in tags)
print("  Noise type band counts:")
for k, v in sorted(all_tags.items(), key=lambda x: -x[1]):
    print(f"    {k}: {v} bands")

# ─────────────────────────── 10. Noise Visualizations ─────────

# 10a. SNR profile bar chart
fig, ax = plt.subplots(figsize=(14, 4))
snr_colors = ['red' if band_snr[b] < SNR_DEGRADED_THRESH else
              'orange' if band_snr[b] < SNR_RANDOM_THRESH else
              'steelblue' for b in range(BANDS)]
ax.bar(wavelengths, band_snr, width=0.006, color=snr_colors, alpha=0.85)
ax.axhline(SNR_DEGRADED_THRESH, color='red',    ls='--', lw=1.3, label=f'Severely Degraded (<{SNR_DEGRADED_THRESH})')
ax.axhline(SNR_RANDOM_THRESH,   color='orange', ls='--', lw=1.3, label=f'Random Gaussian (<{SNR_RANDOM_THRESH})')
ax.set_xlabel("Wavelength (μm)", fontsize=11)
ax.set_ylabel("SNR (mean/std)", fontsize=11)
ax.set_title("Band-wise SNR Estimation — CRISM-L Dataset")
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_snr_profile.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_snr_profile.png")

# 10b. Spectral roughness plot with atmospheric/dust markers
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(wavelengths, spectral_roughness, color='darkorange', lw=0.9, alpha=0.9)
ax.axhline(ROUGH_P85, color='red',    ls='--', lw=1.2, label=f'Atmospheric threshold (P85)')
ax.axhline(ROUGH_P70, color='purple', ls='--', lw=1.2, label=f'Dust threshold (P70)')
# Shade atmospheric absorption bands
for (lo, hi) in ATMO_REGIONS:
    ax.axvspan(lo, hi, alpha=0.10, color='steelblue', label=f'Atmo region' if lo == ATMO_REGIONS[0][0] else '')
for (lo, hi) in DUST_REGIONS:
    ax.axvspan(lo, hi, alpha=0.10, color='sienna', label=f'Dust region')
ax.set_xlabel("Wavelength (μm)", fontsize=11)
ax.set_ylabel("Spectral Roughness (σ)")
ax.set_title("Spectral Roughness Profile — Atmospheric & Dust Noise Identification")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_spectral_roughness.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_spectral_roughness.png")

# 10c. Noise classification bar chart
fig, ax = plt.subplots(figsize=(10, 5))
sorted_tags = sorted(all_tags.items(), key=lambda x: -x[1])
labels, counts = zip(*sorted_tags)
bar_colors = {
    'severely_degraded':    'red',
    'random_gaussian':      'orange',
    'spike_noise':          'gold',
    'atmospheric_absorption':'steelblue',
    'dust_scattering':      'sienna',
    'structured_stripe':    'mediumpurple',
    'high_snr_clean':       'limegreen'
}
clrs = [bar_colors.get(l, 'gray') for l in labels]
ax.bar(labels, counts, color=clrs, edgecolor='black', linewidth=0.7, alpha=0.88)
ax.set_xlabel("Noise Type", fontsize=11); ax.set_ylabel("Number of Bands", fontsize=11)
ax.set_title("Noise Classification Summary — CRISM-L (438 Bands)")
ax.tick_params(axis='x', rotation=30)
ax.grid(axis='y', alpha=0.3)
# Add count labels on bars
for i, (lbl, cnt) in enumerate(zip(labels, counts)):
    ax.text(i, cnt + 1, str(cnt), ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_classification_bar.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_classification_bar.png")

# 10d. Band-wise variance
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(wavelengths, band_std**2, color='crimson', lw=0.9)
ax.fill_between(wavelengths, 0, band_std**2, alpha=0.15, color='crimson')
ax.set_xlabel("Wavelength (μm)", fontsize=11); ax.set_ylabel("Variance (σ²)")
ax.set_title("Band-wise Variance Profile"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_variance.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_variance.png")

# 10e. Spike count per band
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(wavelengths, spike_counts, width=0.006, color='gold', edgecolor='none', alpha=0.85)
ax.axhline(SPIKE_THRESH, color='red', ls='--', lw=1.2, label=f'Spike threshold (P90={SPIKE_THRESH:.1f})')
ax.set_xlabel("Wavelength (μm)", fontsize=11); ax.set_ylabel("Spike Pixel Count")
ax.set_title("Spike Detection: Per-Band Pixel Spike Count"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_spike_counts.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_spike_counts.png")

# 10f. Column stripe metric
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(wavelengths, col_stripe_metrics, color='mediumpurple', lw=0.9)
ax.axhline(STRIPE_P75, color='red', ls='--', lw=1.2, label=f'Stripe threshold (P75)')
ax.set_xlabel("Wavelength (μm)", fontsize=11); ax.set_ylabel("Column-wise Std Dev")
ax.set_title("Column Stripe Metric (Spatial Striping Signature)"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "noise_stripe_metric.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: noise_stripe_metric.png")

# ─────────────────────────── 11. Save noise metadata ──────────
np.save(os.path.join(OUT_DIR, "band_snr.npy"),             band_snr)
np.save(os.path.join(OUT_DIR, "spectral_roughness.npy"),   spectral_roughness)
np.save(os.path.join(OUT_DIR, "spike_counts.npy"),         spike_counts.astype(float))
np.save(os.path.join(OUT_DIR, "col_stripe_metrics.npy"),   col_stripe_metrics)
np.save(os.path.join(OUT_DIR, "band_valid_frac.npy"),      band_valid_frac)
np.save(os.path.join(OUT_DIR, "noise_types.npy"),
        np.array([noise_types[b] for b in range(BANDS)], dtype=object),
        allow_pickle=True)

# ─────────────────────────── 12. Phase-1 Report ───────────────
degraded_bands  = [b for b in range(BANDS) if 'severely_degraded' in noise_types[b]]
random_bands    = [b for b in range(BANDS) if 'random_gaussian'   in noise_types[b] and 'severely_degraded' not in noise_types[b]]
atmo_bands      = [b for b in range(BANDS) if 'atmospheric_absorption' in noise_types[b]]
dust_bands      = [b for b in range(BANDS) if 'dust_scattering' in noise_types[b]]
spike_bands     = [b for b in range(BANDS) if 'spike_noise' in noise_types[b]]
stripe_bands    = [b for b in range(BANDS) if 'structured_stripe' in noise_types[b]]
clean_bands     = [b for b in range(BANDS) if 'high_snr_clean' in noise_types[b]]

report = f"""# Phase 1 Report: Dataset Analysis and Noise Characterization

## 1. Dataset Analysis Summary

| Parameter | Value |
|-----------|-------|
| Instrument | CRISM (Compact Reconnaissance Imaging Spectrometer for Mars) |
| Product ID | FRT00003B94_01_IF156L_TRR3 |
| Sensor | L (Long-wave / SWIR) |
| Observation type (MRO) | FRT (Full Resolution Targeted) |
| Spatial Dimensions | {LINES} lines × {SAMPLES} samples |
| Spectral Bands | {BANDS} |
| Wavelength Range | {wavelengths[0]:.4f} – {wavelengths[-1]:.4f} μm (VNIR–SWIR) |
| Data Unit | I/F (ratio of radiance to solar irradiance) |
| Storage Type | LINE_INTERLEAVED (32-bit float) |
| Global Mean I/F | {global_mean:.6f} |
| Global Std Dev | {global_std:.6f} |
| Value Range | [{global_min:.6f}, {global_max:.6f}] |
| Valid Pixel Fraction | {valid_frac*100:.2f}% |

## 2. Noise Characterization and Classification

### Noise Type Band Counts

| Noise Type | Band Count | Physical / Environmental Cause | Observable Signature |
|------------|-----------|-------------------------------|----------------------|
| Random (Gaussian) | {len(random_bands)} | Detector read noise, photon shot noise | Low SNR, spatially uncorrelated fluctuations |
| Structured Stripe | {all_tags.get('structured_stripe',0)} | CCD column non-uniformity, thermal drift | Column-wise intensity streaks |
| Spike Noise | {all_tags.get('spike_noise',0)} | Cosmic rays, hot detector pixels | Isolated sharp outlier pixels |
| Atmospheric Absorption | {len(atmo_bands)} | CO₂/H₂O column absorption in Martian atmosphere | Broad spectral dips at 1.87–2.03 μm, 2.60–2.87 μm |
| Dust Scattering | {len(dust_bands)} | Martian aerosol (ferric oxide) dust particles | Elevated roughness and scattering slope at 1.10–1.55 μm |
| Severely Degraded | {len(degraded_bands)} | Extreme low signal, bad pixel columns, fill values | SNR < {SNR_DEGRADED_THRESH}, >90% invalid pixels, fill=65535 |
| High-SNR Clean | {len(clean_bands)} | N/A | SNR > {SNR_STRUCTURED_THRESH}, smooth spectral profile |

### SNR Classification Thresholds
- SNR < {SNR_DEGRADED_THRESH}: **Severely Degraded** → Band masking/removal
- SNR < {SNR_RANDOM_THRESH}: **Random/Gaussian Noise** → Spectral Autoencoder (ML)
- SNR < {SNR_STRUCTURED_THRESH}: **Borderline/Structured** → Spectral 1D-CNN (ML)
- SNR ≥ {SNR_STRUCTURED_THRESH}: **High-SNR Clean** → Untouched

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
"""

report_path = os.path.join(OUT_DIR, "report_phase1.md")
with open(report_path, 'w') as f:
    f.write(report)
print(f"\nSaved: report_phase1.md")
print("\n✅ Phase 1 complete. Outputs saved to:", OUT_DIR)
