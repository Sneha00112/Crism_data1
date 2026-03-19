"""
Phase 6: Final Data Subsetting and Clean Export
===============================================
Removes spectral bands with low SNR (< 2.0) to provide a high-quality 
dataset for final scientific analysis.
"""

import os
import numpy as np

# ─────────────────────────── Paths ───────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
OUT_DIR   = os.path.join(BASE_DIR, "outputs")

# Load necessary data
print("Loading final processed data...")
cube        = np.load(os.path.join(OUT_DIR, "ml_denoised_cube.npy"))
snr         = np.load(os.path.join(OUT_DIR, "snr_after_ml.npy"))
wavelengths = np.load(os.path.join(OUT_DIR, "wavelengths.npy"))

# ─────────────────────────── Subsetting Logic ────────────────
SNR_THRESHOLD = 2.0  # Common threshold for usable CRISM signal

# Create boolean mask
# SNR should be higher than threshold AND not NaN
valid_mask = (snr >= SNR_THRESHOLD) & (~np.isnan(snr))

# Perform subsetting
clean_cube        = cube[valid_mask, :, :]
clean_wavelengths = wavelengths[valid_mask]

# Calculation for reporting
total_bands    = len(snr)
removed_count  = total_bands - np.sum(valid_mask)
removed_indices = np.where(~valid_mask)[0]

# ─────────────────────────── Export ──────────────────────────
np.save(os.path.join(OUT_DIR, "clean_subset_cube.npy"), clean_cube)
np.save(os.path.join(OUT_DIR, "clean_wavelengths.npy"), clean_wavelengths)

print(f"\n--- Final Data Subsetting Report ---")
print(f"SNR Threshold Applied: {SNR_THRESHOLD}")
print(f"Total Bands Initially: {total_bands}")
print(f"Bands Removed:        {removed_count}")
print(f"Bands Remaining:      {np.sum(valid_mask)}")
print(f"Clean Cube Shape:     {clean_cube.shape}")

if removed_count > 0:
    print(f"\nRemoved Band Indices: {removed_indices.tolist()}")
    print(f"Subset wavelengths saved to clean_wavelengths.npy")

print("\nSaved high-quality dataset: clean_subset_cube.npy")
print("Export complete.")
