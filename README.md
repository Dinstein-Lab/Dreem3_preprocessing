# Dreem EEG Processing Pipeline

A two-stage pipeline for processing raw EEG recordings from the Dreem headband device.
**Stage 1** converts raw EDF files into per-epoch feature matrices.
**Stage 2** applies a two-step data quality filtering procedure and produces the final cleaned dataset.

---

## Overview

### Stage 1 — Raw Data Processing (`dreem_processor.main.py`)

For each subject and each night:

1. Load the raw EDF file (MNE-Python).
2. Rename and type EEG channels (`F7-O1`, `F8-O2`, `F8-O1`, `F7-O2`) and accelerometer channels (`Resp_x/y/z`).
3. Apply bandpass filtering (0.5–25 Hz) and create bipolar EEG references.
4. Detect non-wear periods from accelerometer variance; crop the recording at the first sustained non-wear segment.
5. Extract **movement features** from the accelerometer (12 per epoch: median, max, RMS, std, zero crossings, entropy, low/high/very-high frequency power, total power, spectral entropy).
6. Extract **EEG features** on 30-second epochs:
   - *Time-domain*: variance, kurtosis, Hjorth mobility & complexity, max amplitude, median diff.
   - *Spectral*: absolute and relative power in δ/θ/α/β/σ bands, relative-log power, root total power, spectral slope & intercept, spectral moment, spectral entropy, spectral edge.
7. Run YASA sleep staging (per EEG channel) and optionally load Dreem's native hypnogram.
8. Save per-night feature CSVs, PSD arrays (`.npy`), movement features, and hypnograms.

### Stage 2 — Data Quality Filtering (`power_filter.py`)

**Step One — per-subject noise detection**

For each subject, statistics (median + IQR) are computed over a configurable epoch window around sleep onset. Epochs where kurtosis, max amplitude, variance, or root total power exceed `median + N × IQR` are flagged. Nights with >30% flagged epochs (within the first N epochs after sleep onset) are excluded. Subjects with fewer than 3 valid nights are dropped.

**Step Two — global cross-subject filtering**

Channel-averaged features are computed. Global thresholds are derived from the 95th percentile of each noise feature across all subjects (within the configurable epoch range). Epochs exceeding any threshold are set to NaN. The same night- and subject-exclusion rules are applied. Surviving NaNs are filled by per-subject/per-night linear interpolation.

Diagnostic plots are produced at each step (mean ± CI and per-subject traces over time).

---

## Repository Structure

```
dreem_processing/
├── parameters.yaml              # All configurable parameters
├── dreem_processor.main.py      # Stage 1 entry point
├── dreem_processor.py           # DreemProcessor class
├── eeg_feature_util.py          # EEG preprocessing & feature extraction utilities
├── power_filter.py              # Stage 2 quality filtering pipeline
├── __init__.py
└── legacy/                      # Archived older versions (not part of active pipeline)
```

---

## Requirements

```
python >= 3.9
numpy
pandas
scipy
mne
yasa
matplotlib
seaborn
pyyaml
tqdm
```

Install with:

```bash
pip install numpy pandas scipy mne yasa matplotlib seaborn pyyaml tqdm
```

---

## Configuration

All parameters are controlled by `parameters.yaml`. Before running, update the three path variables at the top of the file:

```yaml
DATA_PATH:     '/path/to/raw/dreem/data/'   # Root directory of EDF files
OUTPUT_PATH:   '/path/to/output/'           # Where processed features are written
METADATA_PATH: '/path/to/metadata/'         # Where metadata CSVs are stored
```

### Expected Metadata Files

| File | Contents |
|------|----------|
| `subjects_ids.csv` | Columns: `id`, `SPID`, `tz_str` |
| `20241125_participant_data.csv` | Columns: `subject_sp_id` (index), `age_at_registration_years`, `registration_year`, `sex` |
| `SSP_participants.csv` | Columns: `SPID`, `asd` (boolean) |
| `df_dreem_git.csv` or `df_yasa_all.csv` | Sleep-onset times: columns `SPID`, `date`, `SO` |

### Key Processing Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SO_algorithm` | `dreem` | Sleep-onset source: `dreem` or `YASA` |
| `epoch_length` | `30` | Epoch duration in seconds |
| `max_processes` | `2` | Parallel workers for Stage 1 |
| `overwrite` | `True` | Re-process files even if output exists |
| `quantile` | `0.75` | Quantile used to compute IQR in Step One |
| `iqr_threshold` | `3` | Outlier multiplier (threshold = median + N × IQR) |
| `epochs_from_onset` | `80` | Epochs after sleep onset checked for night exclusion |
| `percentile_max` | `0.95` | Global noise threshold (Step Two) |

---

## Usage

### Stage 1 — Feature Extraction

Process all subjects:

```bash
python dreem_processing/dreem_processor.main.py
```

Process a single subject (0-indexed):

```bash
python dreem_processing/dreem_processor.main.py 3
```

### Stage 2 — Quality Filtering

Run both filtering steps for all subjects:

```bash
python dreem_processing/power_filter.py
```

Run Step One for a single subject (0-indexed):

```bash
python dreem_processing/power_filter.py 3
```

---

## Output Structure

### Stage 1 (per subject, per night)

```
<OUTPUT_PATH>/<SPID>/
├── eeg_features/
│   └── features_<SPID>_<date>.csv        # Per-epoch EEG feature matrix
├── fft/
│   ├── psd_<SPID>_<date>.npy             # Power spectral density arrays
│   └── freq_array.npy                    # Frequency axis
├── hypno/
│   ├── yasa/
│   │   └── dreem_yasa_<SPID>_<date>.csv  # YASA sleep staging (per channel)
│   └── overnight_measures/
│       └── dreem_night_measures_*.csv    # YASA / Dreem sleep statistics
├── movement_features/
│   └── sleep_movement_features_<SPID>_<date>.csv
└── nonwear/
    ├── movement_features_<SPID>_<date>.csv
    └── nonwear_info_<SPID>_<date>.json
```

### Stage 2

```
<OUTPUT_PATH>.parent/
├── step_one_results/
│   ├── clean_data_step_one.csv
│   ├── clean_data_step_one_mean_features.csv
│   ├── summary_step_one.csv
│   ├── df_noise_flags_step_one.csv
│   ├── step_summary_table.csv
│   └── *.png                              # Diagnostic plots
└── step_two_results/
    ├── clean_data_step_two.csv
    ├── clean_data_step_two_interp_<params>.csv   # Final cleaned dataset
    ├── summary_step_two.csv
    ├── step_summary_table.csv
    ├── parameters.yaml                    # Parameter snapshot for reproducibility
    └── *.png                              # Diagnostic plots
```

---

## EEG Features Reference

### Time-Domain (per channel)

| Feature | Description |
|---------|-------------|
| `variance` | Signal variance |
| `kurtosis` | Statistical kurtosis |
| `mobility` | Hjorth mobility |
| `complexity` | Hjorth complexity |
| `max_amplitude` | Maximum absolute value |
| `median_diff` | Median of first-order differences |

### Spectral (per channel × band)

Bands: δ (0.75–4 Hz), θ (4.1–8 Hz), α (8.1–12 Hz), β (12.1–16 Hz), σ (16.1–25 Hz)

| Feature | Description |
|---------|-------------|
| `absolute_<band>` | Absolute band power (Welch) |
| `relative_power_<band>` | Band power / total power |
| `relative_log_power_<band>` | Log-normalised relative band power |
| `root_total_power` | √(total power) ∝ signal std |
| `spectral_slope` | Slope of log-log power spectrum |
| `spectral_intercept` | Intercept of log-log power spectrum |
| `spectral_moment` | Frequency expectation under relative power |
| `spectral_entropy` | Spectral entropy (normalised) |
| `spectral_edge` | Frequency below which 90% of power lies |

---

## Notes

- All epoch times are aligned to the detected sleep-onset (`SO`) timestamp and expressed as `epoch_relative_to_so` (epoch index) and `minutes_to_sleep_onset` (minutes).
- The non-wear detection algorithm looks for a 90-epoch (45-minute) window of near-zero accelerometer activity; the recording is truncated at that point.
- YASA staging requires subject age and sex, read from the participant metadata file.
- Processing can be parallelised across nights (within a subject) via `max_processes` in `parameters.yaml`.
