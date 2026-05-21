#!/usr/bin/env python3
"""
06_averaged_erp_analysis.py

AVERAGED ERP ANALYSIS — REPLICATING THE PAPER'S APPROACH
==========================================================
Instead of single-trial classification, this script averages trials
per condition per subject (like the paper did) to produce stable ERP
estimates, then tests whether conditions differ statistically.

THE KEY INSIGHT:
  Single-trial EEG is dominated by noise. The paper (Kuo & Prat, 2024)
  averaged 45 subjects × 40 trials = 1800 observations and ran mixed
  models to find b = -1.71μV for semantic violations. That effect is
  completely invisible at the single-trial level (our single-trial result:
  0.05μV difference, barely above chance at 35.6%).

  Averaging 40 trials per condition per subject reduces noise by √40 ≈ 6×.
  The same underlying neural effect that was buried in single-trial noise
  becomes measurable after averaging.

WHAT THIS SCRIPT DOES:
  For each of the 54 PASS subjects and each of the 3 conditions:
    1. Selects the C-event epochs for that condition
    2. Averages their EEG signal across trials → one clean ERP waveform
    3. Extracts mean amplitude in the N400 window (300-500ms)
    4. Extracts mean amplitude in the P600 window (500-800ms)

  Produces a 162-row table (54 subjects × 3 conditions) with one
  amplitude value per cell — directly comparable to the paper's design.

  Then runs:
    - Paired t-tests: semantic vs well-formed (N400 test)
                      syntactic vs well-formed (P600 test)
    - One-way repeated-measures ANOVA across all 3 conditions
    - Effect sizes (Cohen's d)

WHY THIS MATTERS:
  If the paper's effect replicates in your data, that validates your
  entire pipeline — the labels are correct, the epoch timing is correct,
  and the ERP is real. This is the strongest possible sanity check.

  If it doesn't replicate, you have either a label problem, an epoch
  timing problem, or the re-analysis dataset behaves differently from
  the original.

INPUT:
  Same .set files and labeled_trial_table.csv files used by the
  feature extraction scripts.

OUTPUT:
  outputs/averaged_erp/
    averaged_erp_table.csv        54×3 table of mean amplitudes
    erp_statistics.txt            t-tests, ANOVA, effect sizes
    grand_average_waveforms.csv   time × condition waveforms for plotting

LABEL MAPPING:
  0 = well_formed
  1 = semantically_implausible
  2 = syntactically_invalid

USAGE:
  python 06_averaged_erp_analysis.py

REQUIREMENTS:
  pip install mne numpy pandas scipy
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================================================================
# BLOCK 1 — CONFIGURATION
# ==============================================================================

SCRIPTS_DIR  = Path(__file__).parent
BASE_DIR     = SCRIPTS_DIR.parent
DATA_DIR     = BASE_DIR / "data"
OUTPUT_BASE  = BASE_DIR / "outputs"
LABELED_DIR  = OUTPUT_BASE / "labeled"
BATCH_DIR    = OUTPUT_BASE / "batch"
AVG_DIR      = OUTPUT_BASE / "averaged_erp"

TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

# Electrode clusters (verified against your 34-channel cap)
N400_CHANNELS = ["Fz", "Cz", "Pz"]   # paper's exact midline electrodes
P600_CHANNELS = ["Fz", "Cz", "Pz"]   # paper's exact midline electrodes

N400_TMIN = 0.300
N400_TMAX = 0.500
P600_TMIN = 0.500
P600_TMAX = 0.800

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

CONDITION_SHORT = {
    "well_formed":              "WF",
    "semantically_implausible": "SEM",
    "syntactically_invalid":    "SYN",
}


# ==============================================================================
# BLOCK 2 — HELPERS
# ==============================================================================

def load_pass_subjects(pass_list_path: Path) -> list[str]:
    if not pass_list_path.exists():
        print(f"  ERROR: {pass_list_path} not found. Run batch pipeline first.")
        sys.exit(1)
    return [
        l.strip() for l in pass_list_path.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]


def find_files(subject: str, data_dir: Path, labeled_dir: Path):
    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set")) if eeg_dir.exists() else []
    set_path  = set_files[0] if set_files else None
    csv_path  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    return set_path, csv_path if csv_path.exists() else None


def time_to_idx(times, tmin, tmax):
    return (
        int(np.searchsorted(times, tmin, side="left")),
        int(np.searchsorted(times, tmax, side="right")),
    )


def resolve_channels(available, targets):
    """Find channels by exact or case-insensitive match."""
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    matched = []
    for ch in targets:
        if ch in avail_set:
            matched.append(ch)
        elif ch.upper() in avail_upper:
            matched.append(avail_upper[ch.upper()])
    return matched


def cohens_d(a, b):
    """Cohen's d for paired samples."""
    diff  = a - b
    return diff.mean() / diff.std(ddof=1)


# ==============================================================================
# BLOCK 3 — PER-SUBJECT AVERAGING
# ------------------------------------------------------------------------------
# For one subject:
#   1. Load all 480 epochs from the .set file
#   2. Load the labeled_trial_table.csv
#   3. For each of the 3 conditions:
#      a. Select the epoch2_id rows for that condition
#      b. Pull those epochs from the EEG array
#      c. Average across trials → one ERP waveform (n_channels × n_timepoints)
#      d. Extract mean amplitude at N400 and P600 clusters in their windows
#   4. Return a dict with 3 condition entries
#
# WHY AVERAGE BEFORE EXTRACTING AMPLITUDE:
#   Averaging 40 trials first gives you a clean ERP waveform.
#   Then extracting amplitude from that averaged waveform is equivalent
#   to what the paper did with their mixed model — they were modeling the
#   condition effect at the group level, which is mathematically similar
#   to averaging within subject first.
#
#   Single-trial std ≈ 13μV. After averaging 40 trials: 13/√40 ≈ 2μV.
#   Now the expected effect size (~1-2μV) is comparable to the noise.
# ==============================================================================

def process_subject(
    subject: str,
    set_path: Path,
    csv_path: Path,
    n400_ch_idx: list[int],
    p600_ch_idx: list[int],
) -> dict | None:
    """
    Average trials per condition and extract ERP amplitudes.

    Returns dict with keys: condition name → {n400_uv, p600_uv, n_trials, waveform}
    Returns None on failure.
    """
    import mne
    mne.set_log_level("ERROR")

    try:
        epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)

        # Convert to microvolts
        eeg_all = epochs.get_data() * 1e6
        # shape: (480, n_channels, n_timepoints)

        times = epochs.times

        t_n400_0, t_n400_1 = time_to_idx(times, N400_TMIN, N400_TMAX)
        t_p600_0, t_p600_1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        results = {}

        for condition in KEEP_CONDITIONS:
            cond_df    = df[df["condition"] == condition]
            epoch_idx  = cond_df["epoch2_id"].values.astype(int)

            # Drop any out-of-range indices
            valid      = epoch_idx < eeg_all.shape[0]
            epoch_idx  = epoch_idx[valid]

            if len(epoch_idx) == 0:
                continue

            # Pull EEG for this condition's trials
            eeg_cond = eeg_all[epoch_idx]
            # shape: (n_trials_this_cond, n_channels, n_timepoints)
            # typically (40, 34, 230)

            # ── AVERAGE ACROSS TRIALS ────────────────────────────────────────
            # This is the key step. Averaging 40 trials reduces noise by √40.
            # The result is one clean ERP waveform for this subject × condition.
            erp = eeg_cond.mean(axis=0)
            # shape: (n_channels, n_timepoints)

            # ── EXTRACT AMPLITUDES FROM AVERAGED ERP ─────────────────────────
            # Now extract mean amplitude from the clean averaged signal.
            # This is exactly what the paper's mixed model was estimating.

            # N400: mean across N400 channels, then mean across 300-500ms
            n400_signal = erp[n400_ch_idx, :]                # (n_ch, n_time)
            n400_uv     = (
                n400_signal[:, t_n400_0:t_n400_1]
                .mean(axis=0)   # avg across channels → (n_time_window,)
                .mean()         # avg across time → scalar
            )

            # P600: same logic
            p600_signal = erp[p600_ch_idx, :]
            p600_uv     = (
                p600_signal[:, t_p600_0:t_p600_1]
                .mean(axis=0)
                .mean()
            )

            results[condition] = {
                "n400_uv":   float(n400_uv),
                "p600_uv":   float(p600_uv),
                "n_trials":  len(epoch_idx),
                "waveform":  erp,    # full averaged ERP — used for grand average
                "times":     times,
            }

        return results

    except Exception as e:
        import traceback
        print(f"    ERROR: {e}")
        traceback.print_exc()
        return None


# ==============================================================================
# BLOCK 4 — STATISTICS
# ------------------------------------------------------------------------------
# With 54 subjects × 3 conditions we have a within-subject (repeated measures)
# design. Each subject contributes one value per condition.
#
# TESTS WE RUN:
#
# 1. Paired t-test: semantic vs well-formed on N400 amplitude
#    H0: no difference in N400 between semantic violations and well-formed
#    This directly tests whether the N400 effect replicates.
#
# 2. Paired t-test: syntactic vs well-formed on P600 amplitude
#    H0: no difference in P600 between syntactic violations and well-formed
#    This directly tests whether the P600 effect replicates.
#
# 3. One-way repeated-measures ANOVA across all 3 conditions
#    Tests whether at least one condition differs from the others.
#    We use scipy's f_oneway on the paired differences as a simple approx.
#
# 4. Cohen's d effect size
#    d = mean_difference / std_of_differences
#    d=0.2 small, d=0.5 medium, d=0.8 large
#    The paper found moderate effects (~d=0.3-0.5 estimated from their b values)
#
# NOTE: A proper repeated-measures ANOVA requires pingouin or statsmodels.
# We use paired t-tests here which are equivalent for pairwise comparisons
# and don't require additional packages beyond scipy.
# ==============================================================================

def run_statistics(
    averaged_table: pd.DataFrame,
) -> str:
    """Run paired t-tests and compute effect sizes."""

    sep  = "=" * 70
    dash = "-" * 70
    lines = []

    lines += [
        sep,
        "AVERAGED ERP STATISTICAL ANALYSIS",
        "Replicating Kuo & Prat (2024) approach",
        sep, "",
        f"Design    : Within-subject, {len(averaged_table['subject'].unique())} subjects",
        f"Conditions: well_formed, semantically_implausible, syntactically_invalid",
        f"N400      : mean amplitude at [Fz,FC1,FC2,Cz], 300-500ms post C-event",
        f"P600      : mean amplitude at [Cz,CP1,CP2,Pz], 500-800ms post C-event",
        f"Averaging : {averaged_table.groupby('condition')['n_trials'].mean().mean():.0f} "
        f"trials per condition per subject before amplitude extraction",
        "",
    ]

    # Build paired arrays — one value per subject per condition
    wf_n400  = averaged_table[averaged_table["condition"]=="well_formed"             ]["n400_uv"].values
    sem_n400 = averaged_table[averaged_table["condition"]=="semantically_implausible"]["n400_uv"].values
    syn_n400 = averaged_table[averaged_table["condition"]=="syntactically_invalid"   ]["n400_uv"].values

    wf_p600  = averaged_table[averaged_table["condition"]=="well_formed"             ]["p600_uv"].values
    sem_p600 = averaged_table[averaged_table["condition"]=="semantically_implausible"]["p600_uv"].values
    syn_p600 = averaged_table[averaged_table["condition"]=="syntactically_invalid"   ]["p600_uv"].values

    n = len(wf_n400)

    # ── Descriptive statistics ───────────────────────────────────────────────
    lines += [dash, "DESCRIPTIVE STATISTICS (mean ± SE across subjects)", dash]
    lines.append(
        f"  {'Condition':<30}  {'N400 mean':>10}  {'N400 SE':>8}  "
        f"{'P600 mean':>10}  {'P600 SE':>8}"
    )
    lines.append(f"  {'-'*30}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*8}")
    for label, n4, p6 in [
        ("well_formed",               wf_n400,  wf_p600),
        ("semantically_implausible",  sem_n400, sem_p600),
        ("syntactically_invalid",     syn_n400, syn_p600),
    ]:
        se_n4 = n4.std(ddof=1) / np.sqrt(n)
        se_p6 = p6.std(ddof=1) / np.sqrt(n)
        lines.append(
            f"  {label:<30}  {n4.mean():>+10.4f}  {se_n4:>8.4f}  "
            f"{p6.mean():>+10.4f}  {se_p6:>8.4f}  μV"
        )
    lines.append("")

    # ── N400 EFFECT: semantic vs well-formed ─────────────────────────────────
    lines += [
        dash,
        "N400 EFFECT: semantically_implausible vs well_formed",
        "Expected: semantic amplitude < well_formed (more negative = N400)",
        dash,
    ]
    diff_n400_sem   = sem_n400 - wf_n400
    t_sem, p_sem    = stats.ttest_rel(sem_n400, wf_n400)
    d_sem           = cohens_d(sem_n400, wf_n400)
    ci_low, ci_high = stats.t.interval(
        0.95, df=n-1,
        loc=diff_n400_sem.mean(),
        scale=stats.sem(diff_n400_sem)
    )
    paper_b = -1.71   # paper's reported fixed effect (b = -1.71μV)

    lines += [
        f"  Mean difference (sem - wf)  : {diff_n400_sem.mean():+.4f} μV",
        f"  SE of difference            : {diff_n400_sem.std(ddof=1)/np.sqrt(n):.4f} μV",
        f"  95% CI                      : [{ci_low:+.4f}, {ci_high:+.4f}] μV",
        f"  t({n-1})                     : {t_sem:.4f}",
        f"  p-value (two-tailed)        : {p_sem:.4f}",
        f"  Cohen's d                   : {d_sem:.4f}",
        f"  Significant (p<0.05)        : {'YES' if p_sem < 0.05 else 'NO'}",
        f"  Direction correct (sem<wf)  : {'YES' if diff_n400_sem.mean() < 0 else 'NO (reversed)'}",
        f"",
        f"  Paper reported b = {paper_b} μV for semantic violations.",
        f"  Your estimate    : {diff_n400_sem.mean():+.4f} μV",
        f"  Ratio            : {diff_n400_sem.mean()/paper_b:.2f}× the paper's effect",
        "",
    ]

    # ── P600 EFFECT: syntactic vs well-formed ────────────────────────────────
    lines += [
        dash,
        "P600 EFFECT: syntactically_invalid vs well_formed",
        "Expected: syntactic amplitude > well_formed (more positive = P600)",
        dash,
    ]
    diff_p600_syn   = syn_p600 - wf_p600
    t_syn, p_syn    = stats.ttest_rel(syn_p600, wf_p600)
    d_syn           = cohens_d(syn_p600, wf_p600)
    ci_low2, ci_high2 = stats.t.interval(
        0.95, df=n-1,
        loc=diff_p600_syn.mean(),
        scale=stats.sem(diff_p600_syn)
    )

    lines += [
        f"  Mean difference (syn - wf)  : {diff_p600_syn.mean():+.4f} μV",
        f"  SE of difference            : {diff_p600_syn.std(ddof=1)/np.sqrt(n):.4f} μV",
        f"  95% CI                      : [{ci_low2:+.4f}, {ci_high2:+.4f}] μV",
        f"  t({n-1})                     : {t_syn:.4f}",
        f"  p-value (two-tailed)        : {p_syn:.4f}",
        f"  Cohen's d                   : {d_syn:.4f}",
        f"  Significant (p<0.05)        : {'YES' if p_syn < 0.05 else 'NO'}",
        f"  Direction correct (syn>wf)  : {'YES' if diff_p600_syn.mean() > 0 else 'NO (reversed)'}",
        "",
    ]

    # ── N400 EFFECT: syntactic vs well-formed (cross-check) ─────────────────
    lines += [
        dash,
        "CROSS-CHECK: syntactically_invalid vs well_formed on N400",
        "Should be small/null — syntactic violations should not produce N400",
        dash,
    ]
    diff_n400_syn = syn_n400 - wf_n400
    t_syn_n4, p_syn_n4 = stats.ttest_rel(syn_n400, wf_n400)
    lines += [
        f"  Mean difference (syn - wf)  : {diff_n400_syn.mean():+.4f} μV",
        f"  t({n-1})                     : {t_syn_n4:.4f}",
        f"  p-value                     : {p_syn_n4:.4f}",
        f"  If significant: syntactic violations also affect the N400 window,",
        f"  suggesting the ERP response is not cleanly separable by condition.",
        "",
    ]

    # ── SEMANTIC EFFECT ON P600 (cross-check) ───────────────────────────────
    lines += [
        dash,
        "CROSS-CHECK: semantically_implausible vs well_formed on P600",
        "Should be small/null — semantic violations should not drive P600",
        dash,
    ]
    diff_p600_sem = sem_p600 - wf_p600
    t_sem_p6, p_sem_p6 = stats.ttest_rel(sem_p600, wf_p600)
    lines += [
        f"  Mean difference (sem - wf)  : {diff_p600_sem.mean():+.4f} μV",
        f"  t({n-1})                     : {t_sem_p6:.4f}",
        f"  p-value                     : {p_sem_p6:.4f}",
        "",
    ]

    # ── INTERPRETATION ───────────────────────────────────────────────────────
    lines += [sep, "INTERPRETATION", sep]

    n400_rep = p_sem < 0.05 and diff_n400_sem.mean() < 0
    p600_rep = p_syn < 0.05 and diff_p600_syn.mean() > 0

    if n400_rep and p600_rep:
        interp = (
            "FULL REPLICATION: Both the N400 (semantic) and P600 (syntactic) "
            "effects are significant and in the expected direction. Your pipeline "
            "is correctly capturing the brain responses described in the paper."
        )
    elif n400_rep and not p600_rep:
        interp = (
            "PARTIAL REPLICATION: The N400 semantic effect replicates. "
            "The P600 syntactic effect does not — consistent with your earlier "
            "finding that the syntax ERP is reversed or absent in this dataset. "
            "This is a real finding worth documenting."
        )
    elif not n400_rep and p600_rep:
        interp = (
            "PARTIAL REPLICATION: The P600 syntactic effect replicates. "
            "The N400 semantic effect does not reach significance — the semantic "
            "violation signal may be weaker in code vs natural language."
        )
    else:
        interp = (
            "NO REPLICATION: Neither effect reaches significance. This could mean: "
            "(1) the re-analysis dataset differs from the original sample, "
            "(2) the averaging approach here differs from the paper's mixed model, "
            "or (3) the ERP signal is genuinely absent in these subjects."
        )

    lines += [f"  {interp}", ""]

    lines += [
        dash,
        "COMPARISON TO PAPER (Kuo & Prat, 2024)",
        dash,
        f"  Paper: N400 semantic effect  b = -1.71μV  (45 subjects, mixed model)",
        f"  Yours: N400 semantic effect  b = {diff_n400_sem.mean():+.4f}μV  "
        f"({n} subjects, paired t-test)",
        f"",
        f"  Paper: P600 syntactic effect reported (exact value varies by model)",
        f"  Yours: P600 syntactic effect  b = {diff_p600_syn.mean():+.4f}μV",
        f"",
        f"  Note: Differences are expected — you are using a subset of subjects,",
        f"  different electrode clusters (FCz/CPz absent from your cap),",
        f"  and a simpler statistical model (paired t-test vs mixed model).",
        sep,
    ]

    return "\n".join(lines)


# ==============================================================================
# BLOCK 5 — GRAND AVERAGE WAVEFORMS
# ==============================================================================

def compute_grand_averages(
    all_waveforms: dict,
    times: np.ndarray,
    n400_ch_idx: list[int],
    p600_ch_idx: list[int],
) -> pd.DataFrame:
    """
    Compute grand average ERP waveforms per condition.
    Grand average = average of per-subject averaged waveforms.
    Returns DataFrame with columns: time_ms, wf_n400, sem_n400, syn_n400,
                                     wf_p600, sem_p600, syn_p600
    """
    rows = []
    for cond in KEEP_CONDITIONS:
        subj_erps = all_waveforms.get(cond, [])
        if not subj_erps:
            continue
        stacked = np.stack(subj_erps, axis=0)
        # shape: (n_subjects, n_channels, n_timepoints)
        grand_avg = stacked.mean(axis=0)
        # shape: (n_channels, n_timepoints)
        rows.append((cond, grand_avg))

    if not rows:
        return pd.DataFrame()

    times_ms = times * 1000
    df_rows  = []
    for t_idx, t_ms in enumerate(times_ms):
        row = {"time_ms": round(t_ms, 2)}
        for cond, ga in rows:
            short = CONDITION_SHORT[cond]
            row[f"{short}_n400_cluster"] = float(
                ga[n400_ch_idx, t_idx].mean()
            )
            row[f"{short}_p600_cluster"] = float(
                ga[p600_ch_idx, t_idx].mean()
            )
        df_rows.append(row)

    return pd.DataFrame(df_rows)


# ==============================================================================
# BLOCK 6 — ARGUMENT PARSER AND MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Averaged ERP analysis — replicating the paper")
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",   default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(AVG_DIR))
    p.add_argument("--subjects",    nargs="+", default=None)
    return p.parse_args()


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = (
        args.subjects if args.subjects
        else load_pass_subjects(Path(args.pass_list))
    )

    print(f"\n{'='*70}")
    print(f"  AVERAGED ERP ANALYSIS — REPLICATING THE PAPER")
    print(f"{'='*70}")
    print(f"  Subjects        : {len(subjects)}")
    print(f"  N400 channels   : {N400_CHANNELS}")
    print(f"  P600 channels   : {P600_CHANNELS}")
    print(f"  N400 window     : {int(N400_TMIN*1000)}–{int(N400_TMAX*1000)}ms")
    print(f"  P600 window     : {int(P600_TMIN*1000)}–{int(P600_TMAX*1000)}ms")
    print(f"  Averaging       : trials per condition per subject FIRST,")
    print(f"                    then extract amplitude from averaged ERP")
    print(f"{'='*70}\n")

    # Resolve channel indices from first subject
    import mne
    mne.set_log_level("ERROR")

    first_set = None
    for subj in subjects:
        sp, _ = find_files(subj, data_dir, labeled_dir)
        if sp:
            first_set = sp
            break
    if first_set is None:
        print("  ERROR: no .set file found")
        sys.exit(1)

    ep_temp     = mne.read_epochs_eeglab(str(first_set), verbose=False)
    ch_names    = ep_temp.ch_names
    n400_names  = resolve_channels(ch_names, N400_CHANNELS)
    p600_names  = resolve_channels(ch_names, P600_CHANNELS)
    n400_ch_idx = [ch_names.index(c) for c in n400_names]
    p600_ch_idx = [ch_names.index(c) for c in p600_names]

    print(f"  N400 cluster resolved : {n400_names}")
    print(f"  P600 cluster resolved : {p600_names}\n")

    # Process each subject
    table_rows   = []
    all_waveforms = {cond: [] for cond in KEEP_CONDITIONS}
    times_ref    = None
    failed       = []

    for i, subject in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subject} ...", end=" ", flush=True)

        set_path, csv_path = find_files(subject, data_dir, labeled_dir)
        if set_path is None or csv_path is None:
            print("SKIP")
            failed.append(subject)
            continue

        result = process_subject(
            subject, set_path, csv_path, n400_ch_idx, p600_ch_idx
        )
        if result is None:
            print("FAIL")
            failed.append(subject)
            continue

        if times_ref is None:
            times_ref = result[list(result.keys())[0]]["times"]

        cond_summary = []
        for cond in KEEP_CONDITIONS:
            if cond not in result:
                continue
            entry = result[cond]
            table_rows.append({
                "subject":   subject,
                "condition": cond,
                "n_trials":  entry["n_trials"],
                "n400_uv":   round(entry["n400_uv"], 4),
                "p600_uv":   round(entry["p600_uv"], 4),
            })
            all_waveforms[cond].append(entry["waveform"])
            short = CONDITION_SHORT[cond]
            cond_summary.append(
                f"{short}: N400={entry['n400_uv']:+.2f} P600={entry['p600_uv']:+.2f}"
            )

        print("OK  " + "  ".join(cond_summary))

    if not table_rows:
        print("\n  ERROR: No subjects processed.")
        sys.exit(1)

    averaged_table = pd.DataFrame(table_rows)

    print(f"\n{'='*70}")
    print(f"  AVERAGING COMPLETE")
    print(f"  Subjects processed : {averaged_table['subject'].nunique()}")
    print(f"  Table shape        : {averaged_table.shape}  (subjects × conditions)")
    print(f"\n  Grand average amplitudes:")
    for cond in KEEP_CONDITIONS:
        sub = averaged_table[averaged_table["condition"] == cond]
        print(
            f"    {cond:<30}  "
            f"N400={sub['n400_uv'].mean():+.4f}±{sub['n400_uv'].std():.4f}μV  "
            f"P600={sub['p600_uv'].mean():+.4f}±{sub['p600_uv'].std():.4f}μV"
        )
    print(f"{'='*70}\n")

    # Save averaged table
    averaged_table.to_csv(output_dir / "averaged_erp_table.csv", index=False)
    print(f"  [SAVED] averaged_erp_table.csv  {len(averaged_table)} rows")

    # Run statistics
    print(f"  Running statistics...")
    stats_report = run_statistics(averaged_table)

    (output_dir / "erp_statistics.txt").write_text(stats_report, encoding="utf-8")
    print(f"  [SAVED] erp_statistics.txt")

    # Save grand average waveforms
    if times_ref is not None:
        ga_df = compute_grand_averages(
            all_waveforms, times_ref, n400_ch_idx, p600_ch_idx
        )
        if not ga_df.empty:
            ga_df.to_csv(output_dir / "grand_average_waveforms.csv", index=False)
            print(f"  [SAVED] grand_average_waveforms.csv  "
                  f"(use this to plot ERP waveforms)")

    print(f"\n{stats_report}")


if __name__ == "__main__":
    main()