#!/usr/bin/env python3
"""
10_classify_subject_dependent.py

SUBJECT-DEPENDENT CLASSIFICATION
===================================
Trains and tests a classifier WITHIN each subject using their own
trials — no cross-subject generalization required.

WHAT THIS MEANS:
  Subject-dependent = the classifier trains on some trials from
  sub-001 and tests on OTHER trials from sub-001. It has seen
  that person's brain patterns before. This is fundamentally
  different from LOSO (cross-subject) where the test subject
  was completely unseen during training.

WHY THIS IS EASIER AND EXPECTED TO BE HIGHER:
  Every person's EEG is different — different electrode positions
  relative to their brain, different response amplitudes, different
  timing. A classifier trained on YOUR brain data knows your
  specific patterns. LOSO has to learn patterns that generalize
  across all brains, which is much harder.

  Typical accuracy comparison:
    Subject-dependent   : 55–80%  (knows the person)
    Cross-subject LOSO  : 35–55%  (never seen the person)
    Chance (3-class)    : 33.33%

CROSS-VALIDATION METHOD:
  For each subject: K-Fold cross-validation (k=5) on their own
  120 trials. Each fold trains on 96 trials, tests on 24 trials,
  all from the same subject. StandardScaler fit on train fold only.

  We run this for ALL 54 subjects and average — giving one
  mean within-subject accuracy per subject, then a grand mean.

INPUT:
  outputs/features_extended/X_features.npy    (6454, 10) float32
  outputs/features_extended/y_labels.npy      (6454,)    int32
  outputs/features_extended/trial_metadata.csv subject per trial

OUTPUT:
  outputs/classification_subject_dependent/
    subject_dependent_results.txt     full report
    subject_dependent_per_subject.csv one row per subject
    comparison_table.txt              subject-dep vs LOSO vs chance

USAGE:
  python 10_classify_subject_dependent.py

REQUIRES:
  pip install numpy pandas scikit-learn
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
SCRIPTS_DIR   = Path(__file__).parent
BASE_DIR      = SCRIPTS_DIR.parent
OUTPUT_BASE   = BASE_DIR / "outputs"
FEATURES_DIR  = OUTPUT_BASE / "features_extended"
OUT_DIR       = OUTPUT_BASE / "classification_subject_dependent"

FEATURE_NAMES = [
    "early_mean", "n400_mean", "n400_peak_amp", "n400_peak_lat_ms",
    "broad_n400_mean", "p600_mean", "p600_peak_amp", "p600_peak_lat_ms",
    "lan_mean", "right_frontal_mean",
]

LABEL_NAMES = {0: "well_formed", 1: "semantically_implausible", 2: "syntactically_invalid"}
N_CLASSES   = 3
CHANCE      = 1 / N_CLASSES   # 0.3333

# Reference results from previous scripts
LOSO_ACC    = 0.3614   # from 05_classify_loso_extended.py

LR_KWARGS = dict(
    max_iter     = 2000,
    class_weight = "balanced",
    solver       = "lbfgs",
    random_state = 42,
)

N_FOLDS = 5   # K-fold within each subject


# ==============================================================================
# BLOCK 1 — DATA LOADER
# ==============================================================================

def load_features(features_dir: Path):
    """Load X, y, and per-trial subject labels."""
    for p in ["X_features.npy", "y_labels.npy", "trial_metadata.csv"]:
        if not (features_dir / p).exists():
            print(f"\n  ERROR: {features_dir / p} not found.")
            print(f"  Run 04_feature_extraction_extended.py first.")
            sys.exit(1)

    X      = np.load(features_dir / "X_features.npy")
    y      = np.load(features_dir / "y_labels.npy")
    meta   = pd.read_csv(features_dir / "trial_metadata.csv")
    groups = meta["subject"].values

    print(f"\n  X shape  : {X.shape}  (trials × features)")
    print(f"  y shape  : {y.shape}")
    print(f"  Subjects : {len(np.unique(groups))}")
    print(f"  Labels   : {dict(zip(*np.unique(y, return_counts=True)))}")

    return X, y, groups


# ==============================================================================
# BLOCK 2 — WITHIN-SUBJECT K-FOLD
# ==============================================================================

def run_within_subject(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    subject: str,
    n_folds: int = 5,
) -> dict:
    """
    Run K-fold cross-validation within one subject.

    Train on k-1 folds of that subject's trials.
    Test on the remaining fold — same subject, unseen trials.
    StandardScaler fit on training fold only.

    Returns dict with per-fold and summary metrics.
    """
    skf        = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_accs  = []
    all_true   = []
    all_pred   = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_sub, y_sub)):
        X_train, y_train = X_sub[train_idx], y_sub[train_idx]
        X_test,  y_test  = X_sub[test_idx],  y_sub[test_idx]

        # Scale — fit on training fold only
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        # Train and predict
        clf    = LogisticRegression(**LR_KWARGS)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = balanced_accuracy_score(y_test, y_pred)
        fold_accs.append(acc)
        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))

    # Per-class recall from aggregated predictions
    cm       = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    row_sums = cm.sum(axis=1)
    recall   = np.where(row_sums > 0, cm.diagonal() / row_sums, 0.0)

    return {
        "subject":    subject,
        "n_trials":   len(X_sub),
        "n_folds":    n_folds,
        "mean_acc":   mean_acc,
        "std_acc":    std_acc,
        "recall_wf":  float(recall[0]),
        "recall_sem": float(recall[1]),
        "recall_syn": float(recall[2]),
        "fold_accs":  fold_accs,
    }


# ==============================================================================
# BLOCK 3 — REPORT BUILDER
# ==============================================================================

def build_report(
    results: list[dict],
    all_true: list,
    all_pred: list,
    out_dir: Path,
) -> str:

    scores    = np.array([r["mean_acc"] for r in results])
    mean_acc  = scores.mean()
    std_acc   = scores.std()
    n_subj    = len(results)
    n_above   = sum(1 for r in results if r["mean_acc"] > CHANCE)

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    cr = classification_report(
        all_true, all_pred,
        labels=[0, 1, 2],
        target_names=[LABEL_NAMES[i] for i in range(3)],
        output_dict=True,
    )

    sep  = "=" * 70
    dash = "-" * 70
    lines = []

    lines += [
        sep,
        "SUBJECT-DEPENDENT CLASSIFICATION RESULTS",
        sep, "",
        f"Method           : {N_FOLDS}-fold cross-validation WITHIN each subject",
        f"Classifier       : Logistic Regression (softmax)",
        f"Features         : {len(FEATURE_NAMES)}  {FEATURE_NAMES}",
        f"Subjects         : {n_subj}",
        f"Total trials     : {len(all_true)}",
        f"Chance level     : {CHANCE:.4f}  (33.33%)",
        "",
        "KEY DIFFERENCE FROM LOSO:",
        "  Subject-dependent = train on sub-001's trials, test on sub-001's trials",
        "  LOSO (cross-subject) = train on 53 subjects, test on unseen 54th subject",
        "  Subject-dependent is easier because the classifier knows the person.",
        "",
    ]

    # ── Primary result ─────────────────────────────────────────────────────
    lines += [
        sep,
        "PRIMARY RESULT",
        sep,
        f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)",
        f"  Std across subjects    : {std_acc:.4f}  ({std_acc*100:.2f}%)",
        f"  Above chance by        : {(mean_acc-CHANCE)*100:+.2f} percentage points",
        f"  Subjects above chance  : {n_above}/{n_subj}  ({n_above/n_subj*100:.1f}%)",
        "",
    ]

    # ── Comparison table ────────────────────────────────────────────────────
    lines += [
        dash,
        "COMPARISON: SUBJECT-DEPENDENT vs CROSS-SUBJECT (LOSO) vs CHANCE",
        dash,
        f"  {'Method':<30}  {'Accuracy':>10}  {'vs Chance':>12}  {'Notes'}",
        f"  {'─'*30}  {'─'*10}  {'─'*12}  {'─'*20}",
        f"  {'Chance baseline':<30}  {CHANCE*100:>9.2f}%  {'0.00 pp':>12}  random guessing",
        f"  {'Cross-subject LOSO (script 05)':<30}  {LOSO_ACC*100:>9.2f}%  "
        f"{(LOSO_ACC-CHANCE)*100:>+11.2f}pp  unseen test subject",
        f"  {'Subject-dependent (this)':<30}  {mean_acc*100:>9.2f}%  "
        f"{(mean_acc-CHANCE)*100:>+11.2f}pp  same subject, new trials",
        "",
        f"  Improvement from LOSO to subject-dependent:",
        f"    {(mean_acc - LOSO_ACC)*100:+.2f} percentage points",
        f"    This gap shows how much individual brain variability",
        f"    limited the cross-subject classifier.",
        "",
    ]

    # Interpretation
    if mean_acc > 0.55:
        interp = (
            "HIGH WITHIN-SUBJECT ACCURACY: The classifier learns each person's\n"
            "  specific ERP pattern well. The large gap vs LOSO confirms that\n"
            "  individual brain differences are the main limiting factor for\n"
            "  cross-subject generalization."
        )
    elif mean_acc > 0.45:
        interp = (
            "MODERATE WITHIN-SUBJECT ACCURACY: The classifier benefits from\n"
            "  knowing the subject's brain, but the ERP signal is still weak\n"
            "  even at the single-trial level for the same person."
        )
    elif mean_acc > 0.38:
        interp = (
            "MODEST WITHIN-SUBJECT ACCURACY: Only marginal improvement over\n"
            "  LOSO. The signal is weak at the single-trial level regardless\n"
            "  of whether the classifier knows the subject."
        )
    else:
        interp = (
            "LOW WITHIN-SUBJECT ACCURACY: Even with the subject's own data,\n"
            "  the classifier struggles. Single-trial ERP features do not\n"
            "  contain enough condition information for reliable decoding."
        )

    lines += [dash, "INTERPRETATION", dash, f"  {interp}", ""]

    # ── Per-condition accuracy ──────────────────────────────────────────────
    lines += [
        dash,
        "PER-CONDITION ACCURACY (aggregated across all subjects and folds)",
        dash,
        f"  {'Condition':<30}  {'Precision':>9}  {'Recall':>9}  "
        f"{'F1':>9}  {'Support':>9}",
        f"  {'-'*30}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*9}",
    ]
    for i in range(3):
        name = LABEL_NAMES[i]
        rec  = cr[name]
        lines.append(
            f"  {name:<30}  {rec['precision']:>9.4f}  {rec['recall']:>9.4f}  "
            f"{rec['f1-score']:>9.4f}  {int(rec['support']):>9}"
        )
    lines.append("")

    # ── Confusion matrix ────────────────────────────────────────────────────
    lines += [
        dash,
        "CONFUSION MATRIX (aggregated across all subjects and folds)",
        dash,
        f"  {'':30}  {'pred_wf':>8}  {'pred_sem':>9}  {'pred_syn':>9}",
    ]
    labels_d = ["true_wf       ", "true_sem      ", "true_syn      "]
    for i in range(3):
        total = cm[i].sum()
        lines.append(
            f"  {labels_d[i]:<30}  {cm[i,0]:>8}  {cm[i,1]:>9}  {cm[i,2]:>9}"
            f"    ({cm[i,i]/total*100:.1f}% correct)"
        )
    lines.append("")

    # ── Per-subject scores ──────────────────────────────────────────────────
    lines += [
        dash,
        "PER-SUBJECT BALANCED ACCURACY",
        dash,
        f"  {'Subject':<12}  {'N_trials':>8}  {'Acc':>8}  "
        f"{'vs_chance':>10}  {'WF_rec':>7}  {'SEM_rec':>8}  {'SYN_rec':>8}",
        f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*10}  {'-'*7}  {'-'*8}  {'-'*8}",
    ]
    for r in results:
        diff = r["mean_acc"] - CHANCE
        lines.append(
            f"  {r['subject']:<12}  {r['n_trials']:>8}  "
            f"{r['mean_acc']:>8.4f}  {diff:>+10.4f}  "
            f"{r['recall_wf']:>7.4f}  {r['recall_sem']:>8.4f}  {r['recall_syn']:>8.4f}"
        )
    lines += [
        "",
        f"  Best subject  : {max(results, key=lambda x: x['mean_acc'])['subject']}  "
        f"({max(r['mean_acc'] for r in results):.4f})",
        f"  Worst subject : {min(results, key=lambda x: x['mean_acc'])['subject']}  "
        f"({min(r['mean_acc'] for r in results):.4f})",
        "",
    ]

    # ── Recall comparison LOSO vs subject-dependent ─────────────────────────
    # LOSO recall from earlier results
    loso_recall = {"well_formed": 0.415, "semantically_implausible": 0.296,
                   "syntactically_invalid": 0.373}
    sd_recall   = {LABEL_NAMES[i]: cr[LABEL_NAMES[i]]["recall"] for i in range(3)}

    lines += [
        dash,
        "RECALL COMPARISON: SUBJECT-DEPENDENT vs LOSO",
        "Does knowing the subject help each condition equally?",
        dash,
        f"  {'Condition':<30}  {'LOSO recall':>12}  {'SD recall':>10}  {'Improvement':>13}",
        f"  {'-'*30}  {'-'*12}  {'-'*10}  {'-'*13}",
    ]
    for name in [LABEL_NAMES[i] for i in range(3)]:
        loso_r = loso_recall[name]
        sd_r   = sd_recall[name]
        diff   = sd_r - loso_r
        lines.append(
            f"  {name:<30}  {loso_r*100:>11.1f}%  {sd_r*100:>9.1f}%  {diff*100:>+12.1f}pp"
        )
    lines += [
        "",
        "  If subject-dependent improves semantic recall more than syntactic:",
        "    → the semantic signal exists per-person but doesn't generalize",
        "  If improvement is similar across conditions:",
        "    → the gap is due to general brain variability, not signal specificity",
        "",
        sep,
    ]

    report = "\n".join(lines)
    (out_dir / "subject_dependent_results.txt").write_text(report, encoding="utf-8")
    return report


# ==============================================================================
# BLOCK 4 — ARGUMENT PARSER AND MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(
        description="Subject-dependent classification — within-subject K-fold"
    )
    p.add_argument("--features-dir", default=str(FEATURES_DIR))
    p.add_argument("--output-dir",   default=str(OUT_DIR))
    p.add_argument("--n-folds",      default=N_FOLDS, type=int,
                   help="Number of folds for within-subject CV (default: 5)")
    return p.parse_args()


def main():
    args         = build_args()
    features_dir = Path(args.features_dir)
    out_dir      = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  SUBJECT-DEPENDENT CLASSIFICATION")
    print(f"{'='*70}")
    print(f"  Method       : {args.n_folds}-fold CV within each subject")
    print(f"  Classifier   : Logistic Regression (softmax)")
    print(f"  Features     : 10 extended ERP features")
    print(f"  Chance       : {CHANCE:.4f}  (33.33%)")
    print(f"  LOSO result  : {LOSO_ACC:.4f}  (36.14%)  ← for comparison")
    print(f"{'='*70}")

    # Load data
    X, y, groups = load_features(features_dir)

    # Run within-subject CV for each subject
    subjects = sorted(np.unique(groups))
    results  = []
    all_true = []
    all_pred = []

    print(f"\n  {'SUBJECT':<12}  {'N_TRIALS':>8}  {'MEAN_ACC':>9}  "
          f"{'vs_CHANCE':>10}  {'WF':>6}  {'SEM':>6}  {'SYN':>6}")
    print(f"  {'─'*12}  {'─'*8}  {'─'*9}  {'─'*10}  {'─'*6}  {'─'*6}  {'─'*6}")

    for subject in subjects:
        mask  = groups == subject
        X_sub = X[mask]
        y_sub = y[mask]

        if len(X_sub) < args.n_folds * N_CLASSES:
            print(f"  {subject:<12}  SKIP — too few trials ({len(X_sub)})")
            continue

        r = run_within_subject(X_sub, y_sub, subject, n_folds=args.n_folds)
        results.append(r)

        # Accumulate for overall confusion matrix
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
        for train_idx, test_idx in skf.split(X_sub, y_sub):
            scaler  = StandardScaler()
            X_tr    = scaler.fit_transform(X_sub[train_idx])
            X_te    = scaler.transform(X_sub[test_idx])
            clf     = LogisticRegression(**LR_KWARGS)
            clf.fit(X_tr, y_sub[train_idx])
            preds   = clf.predict(X_te)
            all_true.extend(y_sub[test_idx].tolist())
            all_pred.extend(preds.tolist())

        diff = r["mean_acc"] - CHANCE
        print(
            f"  {subject:<12}  {r['n_trials']:>8}  {r['mean_acc']:>9.4f}  "
            f"{diff:>+10.4f}  {r['recall_wf']:>6.3f}  "
            f"{r['recall_sem']:>6.3f}  {r['recall_syn']:>6.3f}"
        )

    # Summary
    scores   = np.array([r["mean_acc"] for r in results])
    mean_acc = scores.mean()
    std_acc  = scores.std()
    n_above  = sum(1 for r in results if r["mean_acc"] > CHANCE)

    print(f"\n{'='*70}")
    print(f"  SUBJECT-DEPENDENT COMPLETE")
    print(f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)")
    print(f"  Std across subjects    : {std_acc:.4f}")
    print(f"  Above chance by        : {(mean_acc-CHANCE)*100:+.2f} pp")
    print(f"  Subjects above chance  : {n_above}/{len(results)}")
    print(f"")
    print(f"  COMPARISON:")
    print(f"    Chance              : {CHANCE*100:.2f}%")
    print(f"    Cross-subject LOSO  : {LOSO_ACC*100:.2f}%  (+{(LOSO_ACC-CHANCE)*100:.2f} pp)")
    print(f"    Subject-dependent   : {mean_acc*100:.2f}%  ({(mean_acc-CHANCE)*100:+.2f} pp)")
    print(f"    Gap (SD - LOSO)     : {(mean_acc-LOSO_ACC)*100:+.2f} pp")
    print(f"{'='*70}")

    # Build and save report
    print(f"\n  Building report...")
    report = build_report(results, all_true, all_pred, out_dir)

    # Save per-subject CSV
    df_results = pd.DataFrame([
        {k: v for k, v in r.items() if k != "fold_accs"}
        for r in results
    ])
    df_results.to_csv(out_dir / "subject_dependent_per_subject.csv", index=False)

    print(f"  [SAVED] subject_dependent_results.txt")
    print(f"  [SAVED] subject_dependent_per_subject.csv")
    print(f"\n{report}")


if __name__ == "__main__":
    main()