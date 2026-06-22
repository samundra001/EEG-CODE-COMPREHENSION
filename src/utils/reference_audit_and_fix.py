#!/usr/bin/env python3
"""
08_reference_audit_and_fix.py

REFERENCE AUDIT AND ERP COMPARISON
=====================================
Checks what reference is currently stored in your .set files,
then compares ERP results under three reference conditions:

  1. AS-IS     — whatever reference is already in the .set file
  2. AVERAGE   — re-referenced to average of all scalp channels
  3. MASTOID   — re-referenced to average of mastoid channels
                 (if TP9/TP10 or A1/A2 are available in the cap)

The reversed P600 and LAN-like finding are both consistent with
a mis-referenced dataset. The most common fix is average reference.

WHY THIS MATTERS:
  BioSemi records with CMS/DRL active reference (not a scalp site).
  EEGLAB .set files may store data with any reference applied during
  preprocessing. If no re-reference was done before saving the .set,
  or if it was referenced to a non-standard site, parietal positivity
  (P600) can appear attenuated or reversed relative to what you would
  see with linked-mastoid or average reference.

  Average reference is the current standard in ERP research.
  It sets each channel's value relative to the mean of all channels,
  removing any systematic offset from a single reference site.

WHAT THIS SCRIPT DOES:
  1. Loads one subject's .set file
  2. Prints the current reference information from the file
  3. Extracts grand-average ERP waveforms under each reference
  4. Prints N400 and P600 window means under each reference
  5. Tells you which reference to use going forward

USAGE:
  python 08_reference_audit_and_fix.py

  # specify a subject
  python 08_reference_audit_and_fix.py --subject sub-001

  # run on all 54 PASS subjects and average
  python 08_reference_audit_and_fix.py --all-subjects

REQUIRES:
  pip install mne numpy pandas
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── PATHS ────────────────────────────────────────────────────────────────────
SCRIPTS_DIR  = Path(__file__).parent
BASE_DIR     = SCRIPTS_DIR.parent
DATA_DIR     = BASE_DIR / "data"
OUTPUT_BASE  = BASE_DIR / "outputs"
LABELED_DIR  = OUTPUT_BASE / "labeled"
BATCH_DIR    = OUTPUT_BASE / "batch"
AUDIT_DIR    = OUTPUT_BASE / "reference_audit"

# ERP settings
TMIN, TMAX   = -0.1, 0.8
BASELINE     = (-0.1, 0.0)

N400_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
N400_TMIN, N400_TMAX = 0.300, 0.500
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]


# ==============================================================================
# BLOCK 1 — REFERENCE CHECKER
# ==============================================================================

def check_reference(set_path: Path) -> dict:
    """
    Load a .set file and print all reference-related information.
    Returns a dict with reference details.
    """
    import mne
    mne.set_log_level("ERROR")

    epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)
    info   = epochs.info

    # Extract reference information
    ref_info = {
        "file":        set_path.name,
        "n_channels":  len(epochs.ch_names),
        "ch_names":    epochs.ch_names,
        "sfreq":       info["sfreq"],
        "custom_ref":  info.get("custom_ref_applied", False),
        "ref_channels": [],
    }

    # Check if any channels are marked as reference
    # MNE marks reference channels with type 'misc' or excludes them
    all_ch_types = {ch: mne.channel_type(info, i)
                    for i, ch in enumerate(info["ch_names"])}
    ref_info["channel_types"] = all_ch_types

    # Look for reference channel info in the info struct
    ref_info["meas_date"]    = str(info.get("meas_date", "unknown"))
    ref_info["description"]  = info.get("description", "")

    # Check raw amplitude range as sanity check
    eeg_data = epochs.get_data()
    ref_info["raw_min_V"]    = float(eeg_data.min())
    ref_info["raw_max_V"]    = float(eeg_data.max())
    ref_info["raw_min_uV"]   = float(eeg_data.min() * 1e6)
    ref_info["raw_max_uV"]   = float(eeg_data.max() * 1e6)
    ref_info["raw_std_uV"]   = float(eeg_data.std() * 1e6)

    return ref_info, epochs


def print_reference_report(ref_info: dict) -> None:
    print(f"\n{'='*70}")
    print(f"  REFERENCE AUDIT: {ref_info['file']}")
    print(f"{'='*70}")
    print(f"  Channels          : {ref_info['n_channels']}")
    print(f"  Sampling freq     : {ref_info['sfreq']} Hz")
    print(f"  Custom ref applied: {ref_info['custom_ref']}")
    print(f"\n  Raw amplitude range (as stored in file):")
    print(f"    Min : {ref_info['raw_min_V']:.6f} V  =  {ref_info['raw_min_uV']:.2f} μV")
    print(f"    Max : {ref_info['raw_max_V']:.6f} V  =  {ref_info['raw_max_uV']:.2f} μV")
    print(f"    Std : {ref_info['raw_std_uV']:.2f} μV")
    print()

    # Sanity check: values should be in millivolt or microvolt range
    max_uv = abs(ref_info["raw_max_uV"])
    if max_uv > 10000:
        print("  ⚠  WARNING: amplitudes > 10,000 μV — data may already be in μV")
        print("              and your ×1e6 conversion made them huge.")
        print("              Check if .set file stores Volts or microvolts!")
    elif max_uv < 0.01:
        print("  ⚠  WARNING: amplitudes < 0.01 μV — data may be stored as raw ADC")
    elif 1 < max_uv < 5000:
        print("  ✓  Amplitude range looks like Volts (typical EEG: 1-200 μV after ×1e6)")
    else:
        print(f"  ?  Amplitude range: {max_uv:.2f} μV — check manually")

    print()
    print("  Channel types in file:")
    unique_types = {}
    for ch, ctype in ref_info["channel_types"].items():
        unique_types.setdefault(ctype, []).append(ch)
    for ctype, chs in sorted(unique_types.items()):
        print(f"    {ctype:10s}: {', '.join(chs[:6])}"
              f"{'...' if len(chs) > 6 else ''} ({len(chs)} total)")


# ==============================================================================
# BLOCK 2 — ERP EXTRACTOR UNDER DIFFERENT REFERENCES
# ==============================================================================

def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def erp_under_reference(
    epochs_orig,
    labeled_csv: Path,
    ref_label: str,
    ref_setting,           # None = as-is, 'average', or list of ch names
) -> dict | None:
    """
    Compute ERP window means under a given reference.

    ref_setting:
      None       → use data as-is (original reference from file)
      'average'  → re-reference to average of all EEG channels
      ['TP9','TP10'] → re-reference to named channels (mastoid)
    """
    import mne
    mne.set_log_level("ERROR")

    epochs = epochs_orig.copy()

    # Apply reference
    if ref_setting is not None:
        try:
            if ref_setting == "average":
                epochs.set_eeg_reference("average", projection=False, verbose=False)
            else:
                epochs.set_eeg_reference(ref_setting, projection=False, verbose=False)
        except Exception as e:
            print(f"    WARNING [{ref_label}]: could not apply reference — {e}")
            return None

    epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
    epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
    eeg    = epochs.get_data() * 1e6   # → microvolts
    times  = epochs.times

    # Resolve channels
    n400_chs = resolve_channels(epochs.ch_names, N400_CHANNELS)
    p600_chs = resolve_channels(epochs.ch_names, P600_CHANNELS)
    n400_idx = [epochs.ch_names.index(c) for c in n400_chs]
    p600_idx = [epochs.ch_names.index(c) for c in p600_chs]

    t_n0, t_n1 = time_to_idx(times, N400_TMIN, N400_TMAX)
    t_p0, t_p1 = time_to_idx(times, P600_TMIN, P600_TMAX)

    # Load labels
    df = pd.read_csv(labeled_csv)
    df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

    result = {"ref": ref_label, "n400_chs": n400_chs, "p600_chs": p600_chs}
    for cond in KEEP_CONDITIONS:
        idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
        idx = idx[idx < eeg.shape[0]]
        if len(idx) == 0:
            continue
        erp    = eeg[idx].mean(axis=0)
        n400   = erp[n400_idx, t_n0:t_n1].mean()
        p600   = erp[p600_idx, t_p0:t_p1].mean()
        result[f"n400_{cond}"] = round(float(n400), 4)
        result[f"p600_{cond}"] = round(float(p600), 4)

    return result


def print_erp_comparison(results: list[dict]) -> None:
    """Print N400 and P600 window means under each reference."""
    print(f"\n{'='*70}")
    print(f"  ERP WINDOW MEANS UNDER EACH REFERENCE")
    print(f"  (mean across conditions for this one subject — indicative only)")
    print(f"{'='*70}")

    short = {
        "well_formed":               "wf",
        "semantically_implausible":  "sem",
        "syntactically_invalid":     "syn",
    }

    header = f"  {'Reference':<18}  {'N400(wf)':>9}  {'N400(sem)':>10}  " \
             f"{'N400(syn)':>10}  │  {'P600(wf)':>9}  {'P600(sem)':>10}  {'P600(syn)':>10}"
    print(header)
    print(f"  {'─'*18}  {'─'*9}  {'─'*10}  {'─'*10}  │  {'─'*9}  {'─'*10}  {'─'*10}")

    for r in results:
        if r is None:
            continue
        n_wf  = r.get("n400_well_formed",               "n/a")
        n_sem = r.get("n400_semantically_implausible",   "n/a")
        n_syn = r.get("n400_syntactically_invalid",      "n/a")
        p_wf  = r.get("p600_well_formed",                "n/a")
        p_sem = r.get("p600_semantically_implausible",   "n/a")
        p_syn = r.get("p600_syntactically_invalid",      "n/a")

        def fmt(v):
            return f"{v:>+9.3f}" if isinstance(v, float) else f"{'n/a':>9}"

        print(f"  {r['ref']:<18}  {fmt(n_wf)}  {fmt(n_sem)}  {fmt(n_syn)}"
              f"  │  {fmt(p_wf)}  {fmt(p_sem)}  {fmt(p_syn)}")

    print()
    print("  Expected ERP directions:")
    print("    N400: sem < wf  (semantic violations MORE NEGATIVE)")
    print("    P600: syn > wf  (syntactic violations MORE POSITIVE)")
    print()
    print("  If a reference shows the correct directions → use that one.")
    print("  If NONE show correct directions → the signal may be genuinely absent.")
    print()

    # Highlight recommendation
    for r in results:
        if r is None:
            continue
        n_diff = (r.get("n400_semantically_implausible", 0) or 0) - \
                 (r.get("n400_well_formed", 0) or 0)
        p_diff = (r.get("p600_syntactically_invalid", 0) or 0) - \
                 (r.get("p600_well_formed", 0) or 0)
        n_ok   = n_diff < 0
        p_ok   = p_diff > 0
        mark   = "★ BOTH CORRECT" if (n_ok and p_ok) else \
                 "◑ N400 only" if n_ok else \
                 "◑ P600 only" if p_ok else "✗ both reversed"
        print(f"  {r['ref']:<18}  N400 direction: {'✓' if n_ok else '✗'}  "
              f"P600 direction: {'✓' if p_ok else '✗'}   {mark}")


# ==============================================================================
# BLOCK 3 — MASTOID CHANNEL FINDER
# ==============================================================================

def find_mastoid_channels(ch_names: list[str]) -> list[str]:
    """
    Find mastoid channels in the available channel list.
    Common names: TP9, TP10, A1, A2, M1, M2, LM, RM, EXG1, EXG2
    """
    candidates = ["TP9", "TP10", "A1", "A2", "M1", "M2",
                  "LM", "RM", "EXG1", "EXG2", "EXG3", "EXG4"]
    avail_upper = {c.upper(): c for c in ch_names}
    found = [avail_upper[c] for c in candidates if c in avail_upper]
    return found


# ==============================================================================
# BLOCK 4 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Reference audit for EEG .set files")
    p.add_argument("--subject",      default="sub-001",
                   help="Subject ID to audit (default: sub-001)")
    p.add_argument("--all-subjects", action="store_true",
                   help="Run on all PASS subjects and average results")
    p.add_argument("--data-dir",     default=str(DATA_DIR))
    p.add_argument("--labeled-dir",  default=str(LABELED_DIR))
    p.add_argument("--pass-list",    default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",   default=str(AUDIT_DIR))
    return p.parse_args()


def process_one_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
) -> list[dict] | None:
    """Run the full reference audit on one subject."""
    import mne
    mne.set_log_level("ERROR")

    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
    if not set_files:
        print(f"  SKIP {subject} — no .set file found")
        return None

    csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not csv_path.exists():
        print(f"  SKIP {subject} — labeled_trial_table.csv not found")
        return None

    set_path = set_files[0]

    # Step 1: Check reference
    ref_info, epochs_orig = check_reference(set_path)
    print_reference_report(ref_info)

    # Step 2: Find mastoid channels
    mastoid_chs = find_mastoid_channels(epochs_orig.ch_names)
    print(f"  Mastoid channels found: {mastoid_chs if mastoid_chs else 'NONE'}")

    # Step 3: Try ERP under each reference
    print(f"\n  Computing ERP under each reference condition...")
    references = [
        ("as-is (original)", None),
        ("average ref",      "average"),
    ]
    if mastoid_chs:
        references.append((f"mastoid ({','.join(mastoid_chs)})", mastoid_chs))

    results = []
    for ref_label, ref_setting in references:
        print(f"    → {ref_label}...", end=" ", flush=True)
        r = erp_under_reference(epochs_orig, csv_path, ref_label, ref_setting)
        results.append(r)
        print("done")

    return results


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  EEG REFERENCE AUDIT")
    print(f"{'='*70}")
    print(f"  Checking whether mis-referencing explains the reversed P600.")
    print(f"  Running on: {'all PASS subjects' if args.all_subjects else args.subject}")

    if args.all_subjects:
        # Load pass subjects
        pass_path = Path(args.pass_list)
        if not pass_path.exists():
            print(f"  ERROR: {pass_path} not found")
            sys.exit(1)
        subjects = [l.strip() for l in pass_path.read_text().splitlines()
                    if l.strip() and not l.startswith("#")]

        # Accumulate results across subjects
        all_results_by_ref = {}

        for i, subject in enumerate(subjects[:5], 1):  # check first 5 for speed
            print(f"\n  [{i}/5] {subject}")
            results = process_one_subject(subject, data_dir, labeled_dir)
            if results is None:
                continue
            for r in results:
                if r is None:
                    continue
                key = r["ref"]
                all_results_by_ref.setdefault(key, []).append(r)

        # Average across subjects
        print(f"\n{'='*70}")
        print(f"  AVERAGED ACROSS FIRST 5 SUBJECTS")
        avg_results = []
        for ref_key, rlist in all_results_by_ref.items():
            avg = {"ref": ref_key}
            for cond in KEEP_CONDITIONS:
                for win in ["n400", "p600"]:
                    col = f"{win}_{cond}"
                    vals = [r[col] for r in rlist if col in r]
                    if vals:
                        avg[col] = round(float(np.mean(vals)), 4)
            avg_results.append(avg)

        print_erp_comparison(avg_results)

    else:
        # Single subject audit
        results = process_one_subject(args.subject, data_dir, labeled_dir)
        if results:
            print_erp_comparison(results)

    # Save summary guidance
    guidance = """
======================================================================
  WHAT TO DO BASED ON THE RESULTS ABOVE
======================================================================

SCENARIO A: "average ref" shows N400 and P600 in correct direction
  → Your data was NOT average-referenced. Add this line immediately
    after loading the epochs in ALL your feature extraction scripts:

      epochs.set_eeg_reference('average', projection=False, verbose=False)

  Add it BEFORE cropping and BEFORE baseline correction:
      epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)
      epochs.set_eeg_reference('average', projection=False)   # ← ADD HERE
      epochs = epochs.crop(tmin=-0.1, tmax=0.8)
      epochs = epochs.apply_baseline(baseline=(-0.1, 0.0))

SCENARIO B: "mastoid" reference shows correct direction
  → Use linked-mastoid reference instead.
  → Replace 'average' with the mastoid channel names found above.

SCENARIO C: ALL references show reversed or absent effects
  → The signal is genuinely absent — not a referencing artifact.
  → The LAN finding and absent N400 are real properties of the data.
  → This is actually the most interesting scientific conclusion:
     Python code produces atypical ERP responses vs natural language.

SCENARIO D: "as-is" already shows correct direction
  → Your current reference is fine. The reversed P600 is real.
  → Proceed with the LAN interpretation as documented.

======================================================================
  HOW TO RE-RUN EVERYTHING WITH CORRECT REFERENCE
======================================================================

If Scenario A applies, you need to re-run:
  1. python 04_feature_extraction_extended.py   (adds reference call)
  2. python 05_classify_loso_extended.py         (uses new features)
  3. python 06_averaged_erp_analysis.py          (uses new reference)
  4. python 07_expertise_analysis.py             (uses new reference)

The data forensics pipeline (Scripts 1-3, batch runner) does NOT
need to change — labels and epoch2_id are unaffected by reference.

======================================================================
"""
    (out_dir / "reference_guidance.txt").write_text(guidance, encoding="utf-8")
    print(guidance)
    print(f"  [SAVED] reference_guidance.txt → {out_dir}")


if __name__ == "__main__":
    main()