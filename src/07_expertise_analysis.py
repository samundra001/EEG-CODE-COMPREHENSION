#!/usr/bin/env python3
"""
07_expertise_analysis.py

EXPERTISE STRATIFICATION ANALYSIS
====================================
Splits the 54 PASS subjects into Expert (n=31) and Novice (n=23)
based on participants.tsv, then runs three analyses:

  1. Averaged ERP comparison — Expert vs Novice
     Does the N400 appear in experts but not novices?

  2. LOSO classification — Expert group only
     Does accuracy improve when training/testing within experts?

  3. LOSO classification — Novice group only
     How weak is the signal for novices?

WHY THIS MATTERS:
  The full-group averaged ERP showed semantic N400 = −0.048μV
  (paper reported −1.71μV). The most likely explanation is that
  novices don't detect semantic violations reliably — they don't
  know Python well enough to find `for fruit in pets` wrong.
  Their flat ERP cancels out the expert N400 when averaged together.

  If we split by expertise:
    Expert N400 → should be more negative (closer to paper's effect)
    Novice N400 → should be near zero
    Expert classification → should be higher than 36.14%
    Novice classification → likely at or near chance

INPUT:
  participants.tsv                                  expertise labels
  outputs/features_extended/X_features.npy          (6454, 10) float32
  outputs/features_extended/y_labels.npy            (6454,)    int32
  outputs/features_extended/trial_metadata.csv      subject per trial
  data/<subject>/eeg/*.set + outputs/labeled/       for ERP analysis

OUTPUT:
  outputs/expertise_analysis/
    expertise_erp_comparison.txt    statistical results by group
    expertise_classification.txt    LOSO accuracy by group
    expertise_summary.txt           combined summary for report

USAGE:
  python 07_expertise_analysis.py

  # if participants.tsv is not in default location
  python 07_expertise_analysis.py --participants-tsv data/participants.tsv

REQUIREMENTS:
  pip install numpy pandas scipy scikit-learn mne
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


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
EXP_DIR       = OUTPUT_BASE / "expertise_analysis"

PARTICIPANTS_TSV = BASE_DIR / "data" / "participants.tsv"

# ERP windows and channels (same as earlier scripts)
TMIN     = -0.1
TMAX     =  0.8
BASELINE = (-0.1, 0.0)

N400_CHANNELS = ["Fz", "FC1", "FC2", "Cz"]
P600_CHANNELS = ["Cz", "CP1", "CP2", "Pz"]
N400_TMIN, N400_TMAX = 0.300, 0.500
P600_TMIN, P600_TMAX = 0.500, 0.800

KEEP_CONDITIONS = ["well_formed", "semantically_implausible", "syntactically_invalid"]
LABEL_MAP = {"well_formed": 0, "semantically_implausible": 1, "syntactically_invalid": 2}

# Hardcoded expertise from participants.tsv (fallback if file missing)
EXPERTISE_MAP = {
    "sub-001":"Novice","sub-002":"Novice","sub-003":"Novice","sub-004":"Novice",
    "sub-005":"Novice","sub-006":"Novice","sub-007":"Novice","sub-008":"Expert",
    "sub-009":"Novice","sub-010":"Novice","sub-011":"Expert","sub-012":"Expert",
    "sub-013":"Expert","sub-014":"Novice","sub-015":"Expert","sub-016":"Expert",
    "sub-017":"Expert","sub-018":"Novice","sub-019":"Novice","sub-020":"Novice",
    "sub-021":"Expert","sub-022":"Novice","sub-023":"Expert","sub-024":"Expert",
    "sub-025":"Expert","sub-026":"Expert","sub-027":"Expert","sub-028":"Expert",
    "sub-029":"Expert","sub-030":"Expert","sub-031":"Expert","sub-032":"Expert",
    "sub-033":"Expert","sub-034":"Expert","sub-035":"Expert","sub-036":"Novice",
    "sub-037":"Novice","sub-038":"Novice","sub-039":"Expert","sub-040":"Expert",
    "sub-041":"Expert","sub-042":"Expert","sub-043":"Novice","sub-044":"Novice",
    "sub-045":"Expert","sub-046":"Expert","sub-047":"Expert","sub-048":"Expert",
    "sub-049":"Novice","sub-050":"Expert","sub-051":"Expert","sub-052":"Novice",
    "sub-053":"Expert","sub-054":"Novice","sub-055":"Expert","sub-056":"Novice",
    "sub-057":"Expert","sub-058":"Expert","sub-059":"Novice","sub-060":"Novice",
    "sub-061":"Expert",
}

LR_KWARGS = dict(max_iter=2000, class_weight="balanced",
                 solver="lbfgs", random_state=42)


# ==============================================================================
# BLOCK 2 — LOAD EXPERTISE LABELS
# ==============================================================================

def load_expertise(tsv_path: Path) -> dict[str, str]:
    """
    Load subject expertise from participants.tsv.
    Falls back to hardcoded map if file not found.
    Returns dict: subject_id → 'Expert' or 'Novice'
    """
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
        # handle different possible column names
        id_col  = next((c for c in df.columns if "participant" in c.lower() or c == "subject_id"), df.columns[0])
        exp_col = next((c for c in df.columns if "expert" in c.lower() or "python" in c.lower()), None)
        if exp_col is None:
            print("  WARNING: no expertise column found in participants.tsv — using hardcoded map")
            return EXPERTISE_MAP
        mapping = dict(zip(df[id_col].str.strip(), df[exp_col].str.strip()))
        print(f"  Loaded expertise for {len(mapping)} subjects from {tsv_path.name}")
        return mapping
    else:
        print(f"  participants.tsv not found at {tsv_path} — using hardcoded expertise map")
        return EXPERTISE_MAP


# ==============================================================================
# BLOCK 3 — SPLIT PASS SUBJECTS BY EXPERTISE
# ==============================================================================

def split_by_expertise(
    pass_subjects: list[str],
    expertise_map: dict[str, str],
) -> tuple[list[str], list[str]]:
    """
    Split pass_subjects into Expert and Novice lists.
    Returns (expert_subjects, novice_subjects).
    """
    experts = [s for s in pass_subjects if expertise_map.get(s, "") == "Expert"]
    novices = [s for s in pass_subjects if expertise_map.get(s, "") == "Novice"]
    unknown = [s for s in pass_subjects if expertise_map.get(s, "") not in ("Expert","Novice")]

    print(f"\n  Expertise split from {len(pass_subjects)} PASS subjects:")
    print(f"    Expert : {len(experts)}")
    print(f"    Novice : {len(novices)}")
    if unknown:
        print(f"    Unknown: {len(unknown)} — {unknown}")

    return experts, novices


# ==============================================================================
# BLOCK 4 — AVERAGED ERP BY EXPERTISE GROUP
# ==============================================================================

def time_to_idx(times, tmin, tmax):
    return (int(np.searchsorted(times, tmin, "left")),
            int(np.searchsorted(times, tmax, "right")))


def resolve_channels(available, targets):
    avail_set   = set(available)
    avail_upper = {c.upper(): c for c in available}
    return [ch if ch in avail_set else avail_upper.get(ch.upper(), ch)
            for ch in targets if ch in avail_set or ch.upper() in avail_upper]


def erp_amplitudes_for_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
    n400_ch_idx: list[int],
    p600_ch_idx: list[int],
) -> dict | None:
    """Average 40 trials per condition and return N400/P600 amplitudes."""
    try:
        import mne
        mne.set_log_level("ERROR")

        eeg_dir   = data_dir / subject / "eeg"
        set_files = list(eeg_dir.glob("*.set"))
        if not set_files:
            return None
        csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
        if not csv_path.exists():
            return None

        epochs = mne.read_epochs_eeglab(str(set_path), verbose=False)

        # set standard electrode positions so MNE knows where each electrode sits
        epochs.set_montage("standard_1020", on_missing="ignore")

        # interpolate the two missing midline electrodes from their neighbours
        # FCz estimated from Fz, FC1, FC2, Cz
        # CPz estimated from Cz, CP1, CP2, Pz
        epochs.info["bads"] = ["FCz", "CPz"]   # mark as bad so interpolation fills them
        epochs = epochs.interpolate_bads(reset_bads=True)

        # now apply average reference
        epochs.set_eeg_reference("average", projection=False, verbose=False)

        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
        eeg_all = epochs.get_data() * 1e6
        times   = epochs.times

        t_n0, t_n1 = time_to_idx(times, N400_TMIN, N400_TMAX)
        t_p0, t_p1 = time_to_idx(times, P600_TMIN, P600_TMAX)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(KEEP_CONDITIONS)].reset_index(drop=True)

        result = {}
        for cond in KEEP_CONDITIONS:
            idx = df[df["condition"] == cond]["epoch2_id"].values.astype(int)
            idx = idx[idx < eeg_all.shape[0]]
            if len(idx) == 0:
                continue
            erp   = eeg_all[idx].mean(axis=0)   # average across trials
            n400  = erp[n400_ch_idx, t_n0:t_n1].mean()
            p600  = erp[p600_ch_idx, t_p0:t_p1].mean()
            result[cond] = {"n400_uv": float(n400), "p600_uv": float(p600),
                            "n_trials": len(idx)}
        return result
    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


def run_erp_by_group(
    group_subjects: list[str],
    group_name: str,
    data_dir: Path,
    labeled_dir: Path,
) -> pd.DataFrame:
    """
    Run averaged ERP analysis for one expertise group.
    Returns a DataFrame with one row per subject per condition.
    """
    import mne
    mne.set_log_level("ERROR")

    # Resolve channel indices from first available subject
    first_set = None
    for s in group_subjects:
        eeg_dir = data_dir / s / "eeg"
        sets = list(eeg_dir.glob("*.set"))
        if sets:
            first_set = sets[0]
            break
    if first_set is None:
        print(f"  ERROR: no .set file found for {group_name} group")
        return pd.DataFrame()

    ep_tmp      = mne.read_epochs_eeglab(str(first_set), verbose=False)
    ch_names    = ep_tmp.ch_names
    n400_names  = resolve_channels(ch_names, N400_CHANNELS)
    p600_names  = resolve_channels(ch_names, P600_CHANNELS)
    n400_ch_idx = [ch_names.index(c) for c in n400_names]
    p600_ch_idx = [ch_names.index(c) for c in p600_names]

    rows = []
    for s in group_subjects:
        result = erp_amplitudes_for_subject(
            s, data_dir, labeled_dir, n400_ch_idx, p600_ch_idx
        )
        if result is None:
            continue
        for cond, vals in result.items():
            rows.append({"subject": s, "group": group_name,
                         "condition": cond, **vals})

    return pd.DataFrame(rows)


# ==============================================================================
# BLOCK 5 — STATISTICS FOR ONE GROUP
# ==============================================================================

def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1)


def run_erp_stats(df: pd.DataFrame, group_name: str) -> list[str]:
    """
    Run paired t-tests for one group.
    Returns list of result strings.
    """
    lines = []
    n = df["subject"].nunique()
    lines.append(f"  Group: {group_name}  (n={n} subjects)")
    lines.append(f"  {'─'*60}")

    def get_vals(cond, window):
        col = "n400_uv" if window == "n400" else "p600_uv"
        return df[df["condition"] == cond].sort_values("subject")[col].values

    # Descriptive stats
    for cond in KEEP_CONDITIONS:
        n4 = get_vals(cond, "n400")
        p6 = get_vals(cond, "p600")
        short = cond.replace("semantically_implausible","sem").replace(
                "syntactically_invalid","syn").replace("well_formed","wf")
        lines.append(
            f"  {short:<8}  N400={n4.mean():+.3f}±{n4.std(ddof=1)/np.sqrt(len(n4)):.3f}  "
            f"P600={p6.mean():+.3f}±{p6.std(ddof=1)/np.sqrt(len(p6)):.3f}  μV (mean±SE)"
        )
    lines.append("")

    # N400 semantic effect
    wf_n4  = get_vals("well_formed",              "n400")
    sem_n4 = get_vals("semantically_implausible", "n400")
    syn_n4 = get_vals("syntactically_invalid",    "n400")
    wf_p6  = get_vals("well_formed",              "p600")
    sem_p6 = get_vals("semantically_implausible", "p600")
    syn_p6 = get_vals("syntactically_invalid",    "p600")

    n = min(len(wf_n4), len(sem_n4), len(syn_n4))
    wf_n4, sem_n4, syn_n4 = wf_n4[:n], sem_n4[:n], syn_n4[:n]
    wf_p6, sem_p6, syn_p6 = wf_p6[:n], sem_p6[:n], syn_p6[:n]

    comparisons = [
        ("N400: semantic − wf",     sem_n4,  wf_n4, "n400", "negative = N400 effect"),
        ("P600: syntactic − wf",    syn_p6,  wf_p6, "p600", "positive = P600 effect"),
        ("N400 win: syntactic − wf",syn_n4,  wf_n4, "n400", "should be near zero"),
        ("P600 win: semantic − wf", sem_p6,  wf_p6, "p600", "should be near zero"),
    ]

    for label, a, b, win, note in comparisons:
        diff = a - b
        t, p = stats.ttest_rel(a, b)
        d    = cohens_d(a, b)
        sig  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        direction = "✓" if (win=="n400" and diff.mean()<0) or (win=="p600" and diff.mean()>0) else "✗ REVERSED"
        lines.append(
            f"  {label:<30}  diff={diff.mean():+.3f}μV  "
            f"t({n-1})={t:+.2f}  p={p:.4f} {sig}  d={d:+.3f}  {direction}"
        )
        lines.append(f"    note: {note}")

    lines.append("")
    return lines


# ==============================================================================
# BLOCK 6 — LOSO CLASSIFICATION BY GROUP
# ==============================================================================

def run_loso_for_group(
    group_subjects: list[str],
    group_name: str,
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
) -> tuple[float, float, list[str]]:
    """
    Run LOSO classification on one expertise group.
    Returns (mean_bal_acc, std_bal_acc, result_lines).
    """
    # Filter to this group's trials
    mask   = meta["subject"].isin(group_subjects)
    X_grp  = X[mask]
    y_grp  = y[mask]
    grp_meta = meta[mask].reset_index(drop=True)
    groups = grp_meta["subject"].values

    n_subjects = len(np.unique(groups))
    n_trials   = len(X_grp)

    lines = []
    lines.append(f"  Group: {group_name}  ({n_subjects} subjects, {n_trials} trials)")
    lines.append(f"  Chance level: {1/3:.4f}  (33.33%)")
    lines.append("")

    if n_subjects < 5:
        lines.append("  SKIP — too few subjects for LOSO")
        return 0.0, 0.0, lines

    fold_accs = []
    for subject in sorted(np.unique(groups)):
        test_mask  = groups == subject
        train_mask = ~test_mask

        scaler  = StandardScaler()
        X_tr    = scaler.fit_transform(X_grp[train_mask])
        X_te    = scaler.transform(X_grp[test_mask])

        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(X_tr, y_grp[train_mask])
        acc = balanced_accuracy_score(y_grp[test_mask], clf.predict(X_te))
        fold_accs.append(acc)

    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)
    n_above  = sum(a > 1/3 for a in fold_accs)

    lines.append(f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)")
    lines.append(f"  Std across subjects    : {std_acc:.4f}")
    lines.append(f"  Above chance by        : {(mean_acc - 1/3)*100:+.2f} pp")
    lines.append(f"  Subjects above chance  : {n_above}/{n_subjects}")
    lines.append(f"  Best fold              : {max(fold_accs):.4f}")
    lines.append(f"  Worst fold             : {min(fold_accs):.4f}")
    lines.append("")

    return mean_acc, std_acc, lines


# ==============================================================================
# BLOCK 7 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(description="Expertise stratification analysis")
    p.add_argument("--participants-tsv", default=str(PARTICIPANTS_TSV))
    p.add_argument("--features-dir",    default=str(FEATURES_DIR))
    p.add_argument("--pass-list",       default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--data-dir",        default=str(DATA_DIR))
    p.add_argument("--labeled-dir",     default=str(LABELED_DIR))
    p.add_argument("--output-dir",      default=str(EXP_DIR))
    p.add_argument("--skip-erp",        action="store_true",
                   help="Skip averaged ERP analysis (faster, if .set files unavailable)")
    return p.parse_args()


def main():
    args       = build_args()
    out_dir    = Path(args.output_dir)
    feat_dir   = Path(args.features_dir)
    data_dir   = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  EXPERTISE STRATIFICATION ANALYSIS")
    print(f"{'='*70}")

    # ── Load expertise ────────────────────────────────────────────────────
    expertise_map = load_expertise(Path(args.participants_tsv))

    # ── Load pass subjects ────────────────────────────────────────────────
    pass_path = Path(args.pass_list)
    if pass_path.exists():
        pass_subjects = [l.strip() for l in pass_path.read_text().splitlines()
                        if l.strip() and not l.startswith("#")]
    else:
        print(f"  pass_subjects.txt not found — using all subjects in expertise map")
        pass_subjects = list(expertise_map.keys())

    experts, novices = split_by_expertise(pass_subjects, expertise_map)

    # ── Load feature matrix ───────────────────────────────────────────────
    x_path   = feat_dir / "X_features.npy"
    y_path   = feat_dir / "y_labels.npy"
    meta_path = feat_dir / "trial_metadata.csv"

    for p in [x_path, y_path, meta_path]:
        if not p.exists():
            print(f"\n  ERROR: {p} not found. Run 04_feature_extraction_extended.py first.")
            sys.exit(1)

    X    = np.load(x_path)
    y    = np.load(y_path)
    meta = pd.read_csv(meta_path)
    print(f"\n  Loaded X {X.shape}, y {y.shape}")

    all_lines = []
    sep  = "=" * 70
    dash = "-" * 70

    # ══════════════════════════════════════════════════════════════════════
    # PART 1 — AVERAGED ERP BY EXPERTISE GROUP
    # ══════════════════════════════════════════════════════════════════════
    if not args.skip_erp:
        print(f"\n{'─'*70}")
        print(f"  PART 1: Averaged ERP by expertise group")
        print(f"{'─'*70}")

        erp_lines = [sep,
                     "EXPERTISE-STRATIFIED AVERAGED ERP ANALYSIS",
                     "Does the N400 appear in experts but not novices?",
                     sep, ""]

        for group_name, group_subjects in [("Expert", experts), ("Novice", novices)]:
            print(f"\n  Processing {group_name} group ({len(group_subjects)} subjects)...")
            df_grp = run_erp_by_group(
                group_subjects, group_name, data_dir, labeled_dir
            )
            if df_grp.empty:
                erp_lines.append(f"  {group_name}: no data available")
                continue

            erp_lines += run_erp_stats(df_grp, group_name)
            erp_lines.append(dash)

        # Print and save
        erp_report = "\n".join(erp_lines)
        print(f"\n{erp_report}")
        (out_dir / "expertise_erp_comparison.txt").write_text(erp_report, encoding="utf-8")
        print(f"\n  [SAVED] expertise_erp_comparison.txt")
        all_lines += erp_lines
    else:
        print("\n  Skipping averaged ERP analysis (--skip-erp)")

    # ══════════════════════════════════════════════════════════════════════
    # PART 2 — LOSO CLASSIFICATION BY EXPERTISE GROUP
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*70}")
    print(f"  PART 2: LOSO classification by expertise group")
    print(f"{'─'*70}")

    clf_lines = [sep,
                 "EXPERTISE-STRATIFIED LOSO CLASSIFICATION",
                 "Does accuracy improve within expert group?",
                 sep, "",
                 f"  Full group (all 54)  : 36.14%  (from 05_classify_loso_extended.py)",
                 f"  Chance (3-class)     : 33.33%",
                 ""]

    results = {}
    for group_name, group_subjects in [
        ("Expert", experts), ("Novice", novices)
    ]:
        print(f"\n  Running LOSO for {group_name} group "
              f"({len(group_subjects)} subjects)...")
        mean_acc, std_acc, lines = run_loso_for_group(
            group_subjects, group_name, X, y, meta
        )
        results[group_name] = mean_acc
        clf_lines += lines
        clf_lines.append(dash)

    # Comparison summary
    clf_lines += [
        "",
        "SUMMARY COMPARISON",
        dash,
        f"  {'Group':<12}  {'N_subjects':>12}  {'Bal_Acc':>10}  {'vs_chance':>12}  {'vs_full':>10}",
        f"  {'─'*12}  {'─'*12}  {'─'*10}  {'─'*12}  {'─'*10}",
        f"  {'All subjects':<12}  {54:>12}  {0.3614:>10.4f}  {(0.3614-1/3)*100:>+11.2f}pp  {'baseline':>10}",
    ]
    for grp, subjs in [("Expert", experts), ("Novice", novices)]:
        acc = results.get(grp, 0)
        clf_lines.append(
            f"  {grp:<12}  {len(subjs):>12}  {acc:>10.4f}  "
            f"{(acc-1/3)*100:>+11.2f}pp  {(acc-0.3614)*100:>+9.2f}pp"
        )

    clf_lines += [
        "",
        "INTERPRETATION",
        dash,
        "  If Expert > All > Novice:",
        "    Expertise modulates ERP signal quality. Experts have stronger,",
        "    more consistent brain responses → easier to classify.",
        "",
        "  If Expert ≈ Novice ≈ All:",
        "    Expertise does not substantially affect single-trial decoding.",
        "    The weak signal is intrinsic to the single-trial problem.",
        "",
        "  If Novice > Expert (unlikely):",
        "    Novices show more variable/exaggerated responses to anomalies.",
        sep,
    ]

    clf_report = "\n".join(clf_lines)
    print(f"\n{clf_report}")
    (out_dir / "expertise_classification.txt").write_text(clf_report, encoding="utf-8")
    print(f"  [SAVED] expertise_classification.txt")

    # ══════════════════════════════════════════════════════════════════════
    # PART 3 — COMBINED SUMMARY FOR REPORT
    # ══════════════════════════════════════════════════════════════════════
    summary = [
        sep,
        "EXPERTISE ANALYSIS — COMBINED SUMMARY FOR REPORT",
        sep, "",
        f"  Expert subjects (PASS): {len(experts)}",
        f"  Novice subjects (PASS): {len(novices)}",
        "",
        "  Expert subjects:",
        "    " + "  ".join(experts),
        "",
        "  Novice subjects:",
        "    " + "  ".join(novices),
        "",
        dash,
        "  USE THIS IN THE REPORT / PRESENTATION:",
        dash,
        "  1. ERP — Does expertise rescue the N400?",
        "     → Compare Expert N400 difference (sem-wf) vs Novice N400 difference",
        "     → If Expert shows more negative N400: expertise modulates code comprehension",
        "",
        "  2. Classification — Does expertise improve decoding?",
        f"    Expert accuracy  = {results.get('Expert', 0)*100:.2f}%",
        f"    Novice accuracy  = {results.get('Novice', 0)*100:.2f}%",
        f"    Full group       = 36.14%",
        "",
        "  3. One-line finding for the paper:",
        "     'Programming expertise significantly modulated ERP responses",
        "      to code anomalies: expert participants showed [X] while novices",
        "      showed [Y], consistent with expertise-dependent semantic processing",
        "      of Python code.'",
        sep,
    ]

    summary_report = "\n".join(summary)
    (out_dir / "expertise_summary.txt").write_text(summary_report, encoding="utf-8")
    print(f"  [SAVED] expertise_summary.txt")
    print(f"\n{summary_report}")


if __name__ == "__main__":
    main()