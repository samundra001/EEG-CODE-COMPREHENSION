#!/usr/bin/env python3
"""
04_feature_extraction_extended.py

EXTENDED ERP FEATURE EXTRACTION
=================================
Extracts 10 theoretically motivated ERP features from single-trial EEG
for all PASS subjects. Excludes doubly_anomalous trials.

WHY MORE FEATURES:
  The 2-feature version (N400 mean, P600 mean) gave 35.6% balanced accuracy.
  The classifier was essentially learning one thing: syntactic trials have
  slightly lower amplitude. Adding peak amplitude, peak latency, an early
  control window, and a left-anterior channel cluster gives the classifier
  more dimensions to separate the three conditions.

THE 10 FEATURES:
  1.  early_mean      mean amplitude at N400 cluster, 100–300ms
                      captures N200/P200 early components (control window)
                      tells us if conditions differ even before the N400

  2.  n400_mean       mean amplitude at N400 cluster, 300–500ms
                      canonical N400 window — semantic violation signal
                      expected: semantically_implausible < well_formed

  3.  n400_peak_amp   most negative (peak) amplitude at N400 cluster, 300–500ms
                      single-number summary of the peak deflection
                      more sensitive to sharp peaks than the window mean

  4.  n400_peak_lat   latency (ms) of the most negative point in 300–500ms
                      N400 tends to peak around 400ms — shifts may indicate
                      processing difficulty differences between conditions

  5.  broad_n400_mean mean amplitude at N400 cluster, 200–600ms
                      broader window that captures slow-rising N400 variants
                      useful if the effect is spread across a wider time range

  6.  p600_mean       mean amplitude at P600 cluster, 500–800ms
                      canonical P600 window — syntactic violation signal
                      expected: syntactically_invalid > well_formed

  7.  p600_peak_amp   most positive (peak) amplitude at P600 cluster, 500–800ms
                      single-number summary of the peak positivity

  8.  p600_peak_lat   latency (ms) of the most positive point in 500–800ms
                      P600 peaks around 600ms — latency shifts may reflect
                      different repair/reanalysis demands per condition

  9.  lan_mean        mean amplitude at left-anterior cluster [F3, FC1], 300–500ms
                      Left Anterior Negativity — a syntactic ERP component
                      that precedes or co-occurs with the P600 in some paradigms
                      expected: syntactically_invalid more negative here

  10. right_frontal_mean  mean amplitude at right-frontal cluster [F4, FC2], 300–500ms
                      right-frontal counterpart to LAN — used to compute
                      frontal asymmetry (lan_mean - right_frontal_mean)
                      asymmetry has been linked to syntactic processing

ELECTRODE CLUSTERS (based on your 34-channel cap layout):
  N400 cluster        : Fz, FC1, FC2, Cz       (fallback used — FCz absent)
  P600 cluster        : Cz, CP1, CP2, Pz        (fallback used — CPz absent)
  LAN cluster         : F3, FC1                 (left anterior)
  Right frontal       : F4, FC2                 (right anterior)

TIME WINDOWS:
  Early    : 100ms to 300ms   (pre-N400 control)
  N400     : 300ms to 500ms   (canonical N400)
  Broad N400: 200ms to 600ms  (wider N400 variant)
  P600     : 500ms to 800ms   (canonical P600)
  Baseline : -100ms to 0ms

OUTPUT:
  outputs/features_extended/X_features.npy       shape (n_trials, 10)
  outputs/features_extended/y_labels.npy         shape (n_trials,)
  outputs/features_extended/trial_metadata.csv   one row per trial
  outputs/features_extended/feature_summary.txt  sanity check report
  outputs/features_extended/channel_list.txt     electrode list

LABEL MAPPING:
  0 = well_formed
  1 = semantically_implausible
  2 = syntactically_invalid

USAGE:
  python 04_feature_extraction_extended.py

REQUIREMENTS:
  pip install mne numpy pandas
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================================================================
# BLOCK 1 — CONFIGURATION
# ==============================================================================

SCRIPTS_DIR   = Path(__file__).parent
BASE_DIR      = SCRIPTS_DIR.parent
DATA_DIR      = BASE_DIR / "data"
OUTPUT_BASE   = BASE_DIR / "outputs"
LABELED_DIR   = OUTPUT_BASE / "labeled"
BATCH_DIR     = OUTPUT_BASE / "batch"
FEATURES_DIR  = OUTPUT_BASE / "features_extended"

# Epoch time window
TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

# ── Electrode clusters ──────────────────────────────────────────────────────
# Based on the 34-channel cap confirmed in the diagnostic run.
# FCz and CPz are absent from this dataset — fallbacks already verified.

N400_PRIMARY   = ["Fz", "FCz", "Cz"]
N400_FALLBACK  = ["Fz", "FC1", "FC2", "Cz"]

P600_PRIMARY   = ["Cz", "CPz", "Pz"]
P600_FALLBACK  = ["Cz", "CP1", "CP2", "Pz"]

LAN_CHANNELS       = ["F3", "FC1"]    # left anterior — LAN component
RIGHT_FP_CHANNELS  = ["F4", "FC2"]    # right frontal — asymmetry counterpart

# ── Time windows (seconds) ───────────────────────────────────────────────────
EARLY_TMIN      = 0.100   # early component control
EARLY_TMAX      = 0.300

N400_TMIN       = 0.300   # canonical N400
N400_TMAX       = 0.500

BROAD_N400_TMIN = 0.200   # broader N400 window
BROAD_N400_TMAX = 0.600

P600_TMIN       = 0.500   # canonical P600
P600_TMAX       = 0.800

# ── Feature names in order ───────────────────────────────────────────────────
# This list must match exactly the order in which features are computed
# in extract_subject_features(). Used for labeling columns in the report.
FEATURE_NAMES = [
    "early_mean",           # 1
    "n400_mean",            # 2
    "n400_peak_amp",        # 3
    "n400_peak_lat_ms",     # 4
    "broad_n400_mean",      # 5
    "p600_mean",            # 6
    "p600_peak_amp",        # 7
    "p600_peak_lat_ms",     # 8
    "lan_mean",             # 9
    "right_frontal_mean",   # 10
]

ARTIFACT_THRESHOLD_UV = 100.0   # reject trials with any amplitude feature > ±100μV
                                 # (applied to mean-amplitude features only,
                                 #  not latency features)

KEEP_CONDITIONS = [
    "well_formed",
    "semantically_implausible",
    "syntactically_invalid",
]

LABEL_MAP = {
    "well_formed":              0,
    "semantically_implausible": 1,
    "syntactically_invalid":    2,
}


# ==============================================================================
# BLOCK 2 — SUBJECT LOADER
# ==============================================================================

def load_pass_subjects(pass_list_path: Path) -> list[str]:
    if not pass_list_path.exists():
        print(f"\n  ERROR: pass_subjects.txt not found at {pass_list_path}")
        sys.exit(1)
    subjects = [
        l.strip() for l in pass_list_path.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    if not subjects:
        print("  ERROR: pass_subjects.txt is empty.")
        sys.exit(1)
    return subjects


# ==============================================================================
# BLOCK 3 — FILE LOCATOR
# ==============================================================================

def find_subject_files(
    subject: str, data_dir: Path, labeled_dir: Path
) -> tuple[Path | None, Path | None]:
    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set")) if eeg_dir.exists() else []
    set_path  = set_files[0] if set_files else None
    csv_path  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    return set_path, csv_path if csv_path.exists() else None


# ==============================================================================
# BLOCK 4 — CHANNEL RESOLVER
# ==============================================================================

def resolve_channels(
    available: list[str],
    primary: list[str],
    fallback: list[str],
    name: str,
) -> tuple[list[str], str]:
    """Try primary first, then fallback. Returns (matched_names, strategy)."""
    avail_set   = set(available)
    avail_upper = {ch.upper(): ch for ch in available}

    def find(target_list):
        return [
            ch if ch in avail_set else avail_upper.get(ch.upper())
            for ch in target_list
            if ch in avail_set or ch.upper() in avail_upper
        ]

    primary_match = find(primary)
    if len(primary_match) == len(primary):
        return primary_match, "primary"

    fallback_match = find(fallback)
    if len(fallback_match) > len(primary_match):
        missing = [c for c in fallback if c not in avail_set
                   and c.upper() not in avail_upper]
        if missing:
            print(f"    NOTE: {name} fallback still missing {missing}, "
                  f"using: {fallback_match}")
        return fallback_match, "fallback"

    if primary_match:
        missing = [c for c in primary if c not in avail_set
                   and c.upper() not in avail_upper]
        print(f"    NOTE: {name} missing {missing}, partial: {primary_match}")
        return primary_match, "partial"

    raise ValueError(
        f"No channels found for {name}. "
        f"Primary: {primary}. Fallback: {fallback}. "
        f"Available: {available[:20]}"
    )


def resolve_fixed_channels(
    available: list[str],
    target: list[str],
    name: str,
) -> list[str]:
    """
    Resolve a fixed channel list (no fallback).
    Drops missing channels with a warning.
    Returns whatever subset exists in the data.
    """
    avail_set   = set(available)
    avail_upper = {ch.upper(): ch for ch in available}
    matched = []
    missing = []
    for ch in target:
        if ch in avail_set:
            matched.append(ch)
        elif ch.upper() in avail_upper:
            matched.append(avail_upper[ch.upper()])
        else:
            missing.append(ch)
    if missing:
        print(f"    NOTE: {name} missing {missing}, using: {matched}")
    if not matched:
        raise ValueError(f"No channels at all found for {name}: {target}")
    return matched


# ==============================================================================
# BLOCK 5 — TIME INDEX RESOLVER
# ==============================================================================

def time_to_idx(times: np.ndarray, tmin: float, tmax: float) -> tuple[int, int]:
    return (
        int(np.searchsorted(times, tmin, side="left")),
        int(np.searchsorted(times, tmax, side="right")),
    )


# ==============================================================================
# BLOCK 6 — CHANNEL DIAGNOSTIC
# ==============================================================================

def run_channel_diagnostic(set_path: Path, output_dir: Path) -> list[str]:
    import mne
    mne.set_log_level("ERROR")

    epochs   = mne.read_epochs_eeglab(str(set_path), verbose=False)
    ch_names = epochs.ch_names
    sfreq    = epochs.info["sfreq"]
    times    = epochs.times

    print(f"\n{'='*70}")
    print(f"  CHANNEL DIAGNOSTIC")
    print(f"{'='*70}")
    print(f"  Sampling frequency : {sfreq} Hz")
    print(f"  Channels           : {len(ch_names)}")
    print(f"  Epoch range        : {times[0]:.3f}s to {times[-1]:.3f}s")
    print(f"  Full epoch samples : {len(times)}")
    print(f"  After crop         : {((times>=TMIN)&(times<=TMAX)).sum()} samples")
    print(f"\n  Full channel list:")
    for i in range(0, len(ch_names), 8):
        print("    " + "  ".join(f"{c:<8}" for c in ch_names[i:i+8]))

    avail = set(ch_names)
    for label, chs in [
        ("N400 primary",     N400_PRIMARY),
        ("N400 fallback",    N400_FALLBACK),
        ("P600 primary",     P600_PRIMARY),
        ("P600 fallback",    P600_FALLBACK),
        ("LAN",              LAN_CHANNELS),
        ("Right frontal",    RIGHT_FP_CHANNELS),
    ]:
        statuses = [f"{c}:{'OK' if c in avail else 'MISS'}" for c in chs]
        print(f"  {label:<18}: {' '.join(statuses)}")

    print(f"{'='*70}\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "channel_list.txt").write_text(
        "\n".join([f"sfreq={sfreq}", f"n_channels={len(ch_names)}", ""] + ch_names),
        encoding="utf-8"
    )
    return ch_names


# ==============================================================================
# BLOCK 7 — SINGLE SUBJECT FEATURE EXTRACTOR
# ------------------------------------------------------------------------------
# For each of the 120 C-event trials per subject we compute 10 features.
#
# Feature computation detail:
#
# MEAN AMPLITUDE features (features 1, 2, 5, 6, 9, 10):
#   eeg[:, ch_idx, t0:t1].mean(axis=2).mean(axis=1)
#   First average across time samples → (n_trials, n_ch)
#   Then average across channels → (n_trials,)
#   Units: microvolts
#
# PEAK AMPLITUDE features (features 3, 7):
#   For N400: min across both channels AND time → most negative point
#   For P600: max across both channels AND time → most positive point
#   We first average across channels, then find the min/max across time.
#   This gives one number per trial.
#
# PEAK LATENCY features (features 4, 8):
#   The time (in ms) at which the peak amplitude occurs.
#   Computed from the channel-averaged signal, then argmin/argmax gives
#   the sample index → converted to ms using the times array.
#   A latency near 400ms = canonical N400. Near 600ms = canonical P600.
#   Shifts in latency across conditions are a meaningful neuroscience finding.
#
# ARTIFACT REJECTION:
#   Applied to amplitude-only features (not latency).
#   Any trial where |feature| > 100μV in any amplitude column → rejected.
#   Latency features (0–800ms range) are not thresholded.
# ==============================================================================

def extract_subject_features(
    subject: str,
    set_path: Path,
    csv_path: Path,
    clusters: dict,     # pre-resolved channel indices per cluster name
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame] | None:
    """
    Extract 10 ERP features for one subject.

    clusters dict keys: n400, p600, lan, right_fp
    Each value is a list of integer channel indices into epochs.ch_names.

    Returns (X, y, metadata) or None on failure.
    """
    import mne
    mne.set_log_level("ERROR")

    try:
        # ── Load and preprocess ─────────────────────────────────────────────
        epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)

        # set standard electrode positions so MNE knows where each electrode sits
        epochs.set_montage("standard_1020"")

        # interpolate the two missing midline electrodes from their neighbours
        # FCz estimated from Fz, FC1, FC2, Cz
        # CPz estimated from Cz, CP1, CP2, Pz
        epochs.info["bads"] = ["FCz", "CPz"]   # mark as bad so interpolation fills them
        epochs = epochs.interpolate_bads(reset_bads=True)

        # now apply average reference
        epochs.set_eeg_reference("average", projection=False, verbose=False)

        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)

        # Volts → microvolts
        eeg_all = epochs.get_data() * 1e6
        # shape: (480, 34, 230)

        times = epochs.times   # shape: (230,)

        # ── Load and filter trial table ─────────────────────────────────────
        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        if len(df) == 0:
            print(f"    WARNING: no valid trials for {subject}")
            return None

        # ── Select C-event epochs ───────────────────────────────────────────
        epoch_idx = df["epoch2_id"].values.astype(int)
        valid     = epoch_idx < eeg_all.shape[0]
        if not valid.all():
            print(f"    WARNING: {(~valid).sum()} epoch2_id out of range")
            df        = df[valid].reset_index(drop=True)
            epoch_idx = epoch_idx[valid]

        eeg = eeg_all[epoch_idx]
        # shape: (120, 34, 230)

        # ── Resolve time indices ─────────────────────────────────────────────
        t_early0,      t_early1      = time_to_idx(times, EARLY_TMIN,      EARLY_TMAX)
        t_n400_0,      t_n400_1      = time_to_idx(times, N400_TMIN,       N400_TMAX)
        t_broad0,      t_broad1      = time_to_idx(times, BROAD_N400_TMIN, BROAD_N400_TMAX)
        t_p600_0,      t_p600_1      = time_to_idx(times, P600_TMIN,       P600_TMAX)

        # ── Unpack channel indices ───────────────────────────────────────────
        n400_idx   = clusters["n400"]
        p600_idx   = clusters["p600"]
        lan_idx    = clusters["lan"]
        rfp_idx    = clusters["right_fp"]

        # ── Helper: channel-averaged signal in a time window ────────────────
        def chan_avg(ch_idx, t0, t1):
            # returns (n_trials, n_timepoints_in_window)
            return eeg[:, ch_idx, t0:t1].mean(axis=1)

        # ── Feature 1: early_mean ────────────────────────────────────────────
        # Mean amplitude at N400 cluster in 100–300ms.
        # This is the pre-N400 window — it captures early visual/attention
        # components (P1, N1, P2). Should ideally be similar across conditions.
        # If it differs, that tells us conditions diverged before the N400.
        early_mean = chan_avg(n400_idx, t_early0, t_early1).mean(axis=1)

        # ── Feature 2: n400_mean ─────────────────────────────────────────────
        # Mean amplitude at N400 cluster in 300–500ms.
        # The canonical N400 feature. Negative = semantic violation signal.
        n400_mean = chan_avg(n400_idx, t_n400_0, t_n400_1).mean(axis=1)

        # ── Feature 3: n400_peak_amp ─────────────────────────────────────────
        # Most negative point in the channel-averaged N400 signal.
        # More sensitive than the window mean to sharp N400 peaks.
        # Units: microvolts.
        n400_signal   = chan_avg(n400_idx, t_n400_0, t_n400_1)
        # shape: (n_trials, n_window_samples)
        n400_peak_amp = n400_signal.min(axis=1)

        # ── Feature 4: n400_peak_lat_ms ──────────────────────────────────────
        # Time in milliseconds of the most negative point in 300–500ms.
        # Canonical N400 peaks ~400ms. Later peaks may indicate slower processing.
        n400_peak_idx     = n400_signal.argmin(axis=1)
        n400_window_times = times[t_n400_0:t_n400_1]
        n400_peak_lat_ms  = n400_window_times[n400_peak_idx] * 1000
        # shape: (n_trials,)   units: milliseconds

        # ── Feature 5: broad_n400_mean ───────────────────────────────────────
        # Mean amplitude in the broader 200–600ms window.
        # Captures slow-onset or extended N400 variants. In some language
        # paradigms the N400 begins as early as 200ms and lasts past 500ms.
        broad_n400_mean = chan_avg(n400_idx, t_broad0, t_broad1).mean(axis=1)

        # ── Feature 6: p600_mean ─────────────────────────────────────────────
        # Mean amplitude at P600 cluster in 500–800ms.
        # Canonical P600 feature. Positive = syntactic repair signal.
        p600_mean = chan_avg(p600_idx, t_p600_0, t_p600_1).mean(axis=1)

        # ── Feature 7: p600_peak_amp ─────────────────────────────────────────
        # Most positive point in the channel-averaged P600 signal.
        p600_signal   = chan_avg(p600_idx, t_p600_0, t_p600_1)
        p600_peak_amp = p600_signal.max(axis=1)

        # ── Feature 8: p600_peak_lat_ms ──────────────────────────────────────
        # Time in milliseconds of the most positive point in 500–800ms.
        # Canonical P600 peaks ~600ms.
        p600_peak_idx     = p600_signal.argmax(axis=1)
        p600_window_times = times[t_p600_0:t_p600_1]
        p600_peak_lat_ms  = p600_window_times[p600_peak_idx] * 1000

        # ── Feature 9: lan_mean ──────────────────────────────────────────────
        # Mean amplitude at left-anterior channels [F3, FC1] in 300–500ms.
        # The Left Anterior Negativity (LAN) is a negative deflection at left
        # frontal sites that occurs during syntactic processing. It can precede
        # or co-occur with the P600. If syntactic violations produce a LAN here,
        # this feature will be more negative for syntactically_invalid trials.
        lan_mean = chan_avg(lan_idx, t_n400_0, t_n400_1).mean(axis=1)

        # ── Feature 10: right_frontal_mean ───────────────────────────────────
        # Mean amplitude at right-frontal channels [F4, FC2] in 300–500ms.
        # Used as the right-hemisphere counterpart to LAN.
        # lan_mean - right_frontal_mean = frontal asymmetry index.
        # (The classifier can learn this asymmetry implicitly if it exists.)
        right_frontal_mean = chan_avg(rfp_idx, t_n400_0, t_n400_1).mean(axis=1)

        # ── Stack all features ───────────────────────────────────────────────
        X = np.column_stack([
            early_mean,           # feature 1
            n400_mean,            # feature 2
            n400_peak_amp,        # feature 3
            n400_peak_lat_ms,     # feature 4
            broad_n400_mean,      # feature 5
            p600_mean,            # feature 6
            p600_peak_amp,        # feature 7
            p600_peak_lat_ms,     # feature 8
            lan_mean,             # feature 9
            right_frontal_mean,   # feature 10
        ]).astype(np.float32)
        # shape: (n_trials, 10)

        y = df["condition"].map(LABEL_MAP).values.astype(np.int32)

        # ── Drop NaN rows ────────────────────────────────────────────────────
        if np.isnan(X).any():
            print(f"    WARNING: NaN in features for {subject} — dropping rows")
            valid = ~np.isnan(X).any(axis=1)
            X, y  = X[valid], y[valid]
            df    = df[valid].reset_index(drop=True)

        # ── Artifact rejection ───────────────────────────────────────────────
        # Apply threshold only to amplitude features (columns 0,1,2,4,5,6,8,9)
        # NOT to latency features (columns 3, 7) — latency is always 0–800ms.
        amp_cols     = [0, 1, 2, 4, 5, 6, 8, 9]
        artifact_mask = np.all(
            np.abs(X[:, amp_cols]) < ARTIFACT_THRESHOLD_UV,
            axis=1
        )
        n_rejected = int((~artifact_mask).sum())
        if n_rejected > 0:
            print(f"    [artifact] {n_rejected} trials rejected "
                  f"(>{ARTIFACT_THRESHOLD_UV}μV threshold)")
        X   = X[artifact_mask]
        y   = y[artifact_mask]
        df  = df[artifact_mask].reset_index(drop=True)

        # ── Build metadata ───────────────────────────────────────────────────
        metadata = pd.DataFrame({
            "subject":   subject,
            "trial_id":  df.index,
            "epoch2_id": df["epoch2_id"].values,
            "condition": df["condition"].values,
            "label":     y,
        })
        for i, fname in enumerate(FEATURE_NAMES):
            metadata[fname] = np.round(X[:, i], 4)

        return X, y, metadata

    except Exception as e:
        import traceback
        print(f"    ERROR: {subject}: {e}")
        traceback.print_exc()
        return None


# ==============================================================================
# BLOCK 8 — SUMMARY REPORT
# ==============================================================================

def build_summary_report(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    failed: list[str],
    clusters_info: dict,
    output_dir: Path,
) -> str:

    sep  = "=" * 70
    dash = "-" * 70
    lines = []

    lines += [
        sep,
        "EXTENDED ERP FEATURE EXTRACTION — SUMMARY REPORT",
        sep, "",
        f"Total trials extracted  : {len(X)}",
        f"Features per trial      : {X.shape[1]}",
        f"Feature names           : {FEATURE_NAMES}",
        f"Subjects processed      : {metadata['subject'].nunique()}",
        f"Subjects failed/skipped : {len(failed)}",
        "",
        f"Electrode clusters used:",
        f"  N400  : {clusters_info.get('n400_names', '?')}  ({clusters_info.get('n400_strat','?')})",
        f"  P600  : {clusters_info.get('p600_names', '?')}  ({clusters_info.get('p600_strat','?')})",
        f"  LAN   : {clusters_info.get('lan_names',  '?')}",
        f"  R.fp  : {clusters_info.get('rfp_names',  '?')}",
        "",
        f"Time windows:",
        f"  Early      : {int(EARLY_TMIN*1000)}–{int(EARLY_TMAX*1000)}ms",
        f"  N400       : {int(N400_TMIN*1000)}–{int(N400_TMAX*1000)}ms",
        f"  Broad N400 : {int(BROAD_N400_TMIN*1000)}–{int(BROAD_N400_TMAX*1000)}ms",
        f"  P600       : {int(P600_TMIN*1000)}–{int(P600_TMAX*1000)}ms",
        f"  Baseline   : {int(BASELINE[0]*1000)}–{int(BASELINE[1]*1000)}ms",
        "",
    ]

    lines += [dash, "TRIAL COUNTS PER CONDITION", dash]
    for label, cond in sorted((v,k) for k,v in LABEL_MAP.items()):
        lines.append(f"  {cond:<30} label={label}  n={int((y==label).sum())}")
    lines.append("")

    lines += [dash, "PER-FEATURE SUMMARY BY CONDITION", dash]
    lines.append(
        f"  {'Feature':<22}  {'wf_mean':>10}  {'sem_mean':>10}  "
        f"{'syn_mean':>10}  {'overall_std':>12}"
    )
    lines.append(f"  {'-'*22}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*12}")

    for i, fname in enumerate(FEATURE_NAMES):
        wf_mean  = X[y==0, i].mean()
        sem_mean = X[y==1, i].mean()
        syn_mean = X[y==2, i].mean()
        overall_std = X[:, i].std()
        unit = "ms" if "lat" in fname else "μV"
        lines.append(
            f"  {fname:<22}  {wf_mean:>+10.3f}  {sem_mean:>+10.3f}  "
            f"{syn_mean:>+10.3f}  {overall_std:>10.3f} {unit}"
        )
    lines.append("")

    lines += [
        dash,
        "EXPECTED DIRECTION CHECKS",
        dash,
        "  n400_mean   sem < wf?  "
        f"{'YES' if X[y==1,1].mean() < X[y==0,1].mean() else 'NO (reversed)'}  "
        f"(sem={X[y==1,1].mean():+.3f}  wf={X[y==0,1].mean():+.3f})",

        "  p600_mean   syn > wf?  "
        f"{'YES' if X[y==2,5].mean() > X[y==0,5].mean() else 'NO (reversed)'}  "
        f"(syn={X[y==2,5].mean():+.3f}  wf={X[y==0,5].mean():+.3f})",

        "  lan_mean    syn < wf?  "
        f"{'YES (LAN present)' if X[y==2,8].mean() < X[y==0,8].mean() else 'NO'}  "
        f"(syn={X[y==2,8].mean():+.3f}  wf={X[y==0,8].mean():+.3f})",
        "",
    ]

    lines += [dash, "AMPLITUDE RANGE SANITY CHECK (should be ±1 to ±15 μV typically)", dash]
    for i, fname in enumerate(FEATURE_NAMES):
        if "lat" in fname:
            lines.append(
                f"  {fname:<22}  min={X[:,i].min():>7.1f}ms  "
                f"max={X[:,i].max():>7.1f}ms  mean={X[:,i].mean():>7.1f}ms"
            )
        else:
            lines.append(
                f"  {fname:<22}  min={X[:,i].min():>+8.2f}μV  "
                f"max={X[:,i].max():>+8.2f}μV  mean={X[:,i].mean():>+8.2f}μV"
            )
    lines.append("")

    lines += [dash, "OUTPUT FILES", dash]
    lines += [
        f"  X_features.npy      shape {X.shape}  dtype {X.dtype}",
        f"  y_labels.npy        shape {y.shape}  dtype {y.dtype}",
        f"  trial_metadata.csv  {len(metadata)} rows × {len(metadata.columns)} cols",
        f"  feature_summary.txt this report",
        "",
        "NEXT STEP:",
        "  Run 05_classify_loso.py --features-dir outputs/features_extended",
        "  Chance level (3-class): 33.3%",
        "  Previous 2-feature result: 35.63%",
        "  Expected improvement: 37-45% with 10 features",
        sep,
    ]

    report = "\n".join(lines)
    (output_dir / "feature_summary.txt").write_text(report, encoding="utf-8")
    return report


# ==============================================================================
# BLOCK 9 — ARGUMENT PARSER AND MAIN
# ==============================================================================

def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extended ERP feature extraction")
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",   default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(FEATURES_DIR))
    p.add_argument("--subjects",    nargs="+", default=None)
    p.add_argument("--verbose",     action="store_true")
    return p.parse_args()


def main() -> None:
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = (
        args.subjects if args.subjects
        else load_pass_subjects(Path(args.pass_list))
    )
    print(f"\n  Loaded {len(subjects)} subjects")

    print(f"\n{'='*70}")
    print(f"  EXTENDED ERP FEATURE EXTRACTION  ({len(FEATURE_NAMES)} features)")
    print(f"{'='*70}")
    print(f"  Features        : {FEATURE_NAMES}")
    print(f"  Conditions      : {KEEP_CONDITIONS}")
    print(f"  Output dir      : {output_dir}")
    print(f"{'='*70}")

    # Channel diagnostic on first subject
    first_set = next(
        (find_subject_files(s, data_dir, labeled_dir)[0] for s in subjects
         if find_subject_files(s, data_dir, labeled_dir)[0] is not None),
        None
    )
    if first_set is None:
        print("  ERROR: no .set file found.")
        sys.exit(1)

    first_sub = next(
        s for s in subjects
        if find_subject_files(s, data_dir, labeled_dir)[0] is not None
    )
    print(f"\n  Channel diagnostic on {first_sub}...")
    available = run_channel_diagnostic(first_set, output_dir)

    # Resolve clusters once for all subjects (same cap layout)
    n400_names, n400_strat = resolve_channels(
        available, N400_PRIMARY, N400_FALLBACK, "N400"
    )
    p600_names, p600_strat = resolve_channels(
        available, P600_PRIMARY, P600_FALLBACK, "P600"
    )
    lan_names  = resolve_fixed_channels(available, LAN_CHANNELS,      "LAN")
    rfp_names  = resolve_fixed_channels(available, RIGHT_FP_CHANNELS, "Right frontal")

    print(f"  N400 cluster ({n400_strat}) : {n400_names}")
    print(f"  P600 cluster ({p600_strat}) : {p600_names}")
    print(f"  LAN cluster               : {lan_names}")
    print(f"  Right frontal             : {rfp_names}\n")

    # Build integer channel index lookup (same for all subjects, same cap)
    # We look up by name against the first subject's ch_names.
    import mne
    mne.set_log_level("ERROR")
    _ep = mne.read_epochs_eeglab(str(first_set), verbose=False)
    _ch = _ep.ch_names

    clusters = {
        "n400":    [_ch.index(c) for c in n400_names],
        "p600":    [_ch.index(c) for c in p600_names],
        "lan":     [_ch.index(c) for c in lan_names],
        "right_fp":[_ch.index(c) for c in rfp_names],
    }
    clusters_info = {
        "n400_names": n400_names, "n400_strat": n400_strat,
        "p600_names": p600_names, "p600_strat": p600_strat,
        "lan_names":  lan_names,
        "rfp_names":  rfp_names,
    }

    # Main extraction loop
    all_X, all_y, all_meta = [], [], []
    failed = []

    for i, subject in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subject} ...", end=" ", flush=True)

        set_path, csv_path = find_subject_files(subject, data_dir, labeled_dir)
        if set_path is None:
            print("SKIP — no .set file")
            failed.append(subject)
            continue
        if csv_path is None:
            print("SKIP — no labeled CSV")
            failed.append(subject)
            continue

        result = extract_subject_features(
            subject, set_path, csv_path, clusters, verbose=args.verbose
        )
        if result is None:
            print("FAIL")
            failed.append(subject)
            continue

        X_sub, y_sub, meta_sub = result
        all_X.append(X_sub)
        all_y.append(y_sub)
        all_meta.append(meta_sub)

        wf  = int((y_sub==0).sum())
        sem = int((y_sub==1).sum())
        syn = int((y_sub==2).sum())
        print(f"OK  n={len(X_sub):>3}  wf={wf}  sem={sem}  syn={syn}  "
              f"N400={X_sub[:,1].mean():+.2f}μV  P600={X_sub[:,5].mean():+.2f}μV")

    if not all_X:
        print("\n  ERROR: no subjects processed.")
        sys.exit(1)

    X        = np.concatenate(all_X, axis=0)
    y        = np.concatenate(all_y, axis=0)
    metadata = pd.concat(all_meta, ignore_index=True)

    print(f"\n{'='*70}")
    print(f"  STACKING COMPLETE")
    print(f"  X shape  : {X.shape}   (trials × features)")
    print(f"  y shape  : {y.shape}")
    print(f"  Labels   : {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"{'='*70}\n")

    np.save(output_dir / "X_features.npy", X)
    np.save(output_dir / "y_labels.npy",   y)
    metadata.to_csv(output_dir / "trial_metadata.csv", index=False)

    print(f"  [SAVED] X_features.npy      {X.shape}")
    print(f"  [SAVED] y_labels.npy        {y.shape}")
    print(f"  [SAVED] trial_metadata.csv  {len(metadata)} rows")

    report = build_summary_report(X, y, metadata, failed, clusters_info, output_dir)
    print(f"  [SAVED] feature_summary.txt\n")
    print(report)


if __name__ == "__main__":
    main()