#!/usr/bin/env python3
"""
05_classify_loso_extended.py

LEAVE-ONE-SUBJECT-OUT CLASSIFICATION — EXTENDED FEATURES
==========================================================
Trains a Logistic Regression classifier on the 10 extended ERP features
from 04_feature_extraction_extended.py using Leave-One-Subject-Out (LOSO)
cross-validation.

THE 10 FEATURES (in order):
  0  early_mean          mean amplitude at N400 cluster, 100–300ms
  1  n400_mean           mean amplitude at N400 cluster, 300–500ms
  2  n400_peak_amp       peak (most negative) amplitude, 300–500ms
  3  n400_peak_lat_ms    latency of N400 peak (ms)
  4  broad_n400_mean     mean amplitude at N400 cluster, 200–600ms
  5  p600_mean           mean amplitude at P600 cluster, 500–800ms
  6  p600_peak_amp       peak (most positive) amplitude, 500–800ms
  7  p600_peak_lat_ms    latency of P600 peak (ms)
  8  lan_mean            mean amplitude at [F3,FC1], 300–500ms
  9  right_frontal_mean  mean amplitude at [F4,FC2], 300–500ms

LABEL MAPPING:
  0 = well_formed
  1 = semantically_implausible
  2 = syntactically_invalid

KEY OUTPUTS:
  - Mean balanced accuracy ± std across 54 folds
  - Per-condition precision, recall, F1
  - Aggregated confusion matrix
  - Feature coefficients (which features drive the classification)
  - Permutation test p-value
  - Per-subject scores

INPUT:
  outputs/features_extended/X_features.npy
  outputs/features_extended/y_labels.npy
  outputs/features_extended/trial_metadata.csv

OUTPUT:
  outputs/classification_extended/loso_results.txt
  outputs/classification_extended/loso_per_subject.csv
  outputs/classification_extended/confusion_matrix.csv
  outputs/classification_extended/feature_coefficients.csv
  outputs/classification_extended/permutation_scores.npy

USAGE:
  python 05_classify_loso_extended.py

  # skip permutation test for speed
  python 05_classify_loso_extended.py --no-permutation

  # point at different feature directory
  python 05_classify_loso_extended.py --features-dir outputs/features_extended

REQUIREMENTS:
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
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================================================================
# BLOCK 1 — CONFIGURATION
# ==============================================================================

SCRIPTS_DIR        = Path(__file__).parent
BASE_DIR           = SCRIPTS_DIR.parent
OUTPUT_BASE        = BASE_DIR / "outputs"
FEATURES_DIR       = OUTPUT_BASE / "features_extended"
CLASSIFICATION_DIR = OUTPUT_BASE / "classification_extended"

FEATURE_NAMES = [
    "early_mean",
    "n400_mean",
    "n400_peak_amp",
    "n400_peak_lat_ms",
    "broad_n400_mean",
    "p600_mean",
    "p600_peak_amp",
    "p600_peak_lat_ms",
    "lan_mean",
    "right_frontal_mean",
]

LABEL_NAMES = {
    0: "well_formed",
    1: "semantically_implausible",
    2: "syntactically_invalid",
}

N_CLASSES      = 3
CHANCE_LEVEL   = 1 / N_CLASSES          # 0.333
N_PERMUTATIONS = 1000
RANDOM_SEED    = 42

# Logistic regression — no multi_class arg (deprecated in sklearn >=1.5)
LR_KWARGS = dict(
    max_iter     = 2000,
    class_weight = "balanced",
    solver       = "lbfgs",
    random_state = RANDOM_SEED,
)


# ==============================================================================
# BLOCK 2 — DATA LOADER
# ==============================================================================

def load_features(features_dir: Path):
    """Load X, y, and subject group labels."""
    x_path    = features_dir / "X_features.npy"
    y_path    = features_dir / "y_labels.npy"
    meta_path = features_dir / "trial_metadata.csv"

    for p in [x_path, y_path, meta_path]:
        if not p.exists():
            print(f"\n  ERROR: {p} not found.")
            print(f"  Run 04_feature_extraction_extended.py first.")
            sys.exit(1)

    X      = np.load(x_path)
    y      = np.load(y_path)
    meta   = pd.read_csv(meta_path)
    groups = meta["subject"].values

    print(f"\n  X shape   : {X.shape}  (trials × features)")
    print(f"  y shape   : {y.shape}")
    print(f"  Subjects  : {len(np.unique(groups))}")
    print(f"  Labels    : {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"  Features  : {FEATURE_NAMES}")

    # Sanity check — feature count matches expected
    if X.shape[1] != len(FEATURE_NAMES):
        print(f"\n  WARNING: X has {X.shape[1]} columns but "
              f"FEATURE_NAMES has {len(FEATURE_NAMES)} entries.")
        print(f"  Check that you ran 04_feature_extraction_extended.py.")

    return X, y, groups


# ==============================================================================
# BLOCK 3 — LOSO CROSS-VALIDATION
# ------------------------------------------------------------------------------
# For each subject (fold):
#   - train on all OTHER subjects
#   - fit StandardScaler on training data only → transform both sets
#   - fit LogisticRegression on scaled training data
#   - predict on held-out subject
#   - record balanced accuracy, per-class recall, raw predictions
#
# Also accumulates logistic regression coefficients across folds.
# The mean coefficient per feature tells you which features the
# classifier relied on most — positive = predicts higher-numbered class,
# negative = predicts lower-numbered class.
# ==============================================================================

def run_loso(X, y, groups):
    """
    Run LOSO cross-validation.

    Returns:
        fold_results      list of dicts, one per subject/fold
        all_true          concatenated true labels
        all_pred          concatenated predictions
        coef_accumulator  array (n_folds, n_classes, n_features) of LR coefficients
    """
    subjects   = sorted(np.unique(groups))
    n_subjects = len(subjects)
    n_features = X.shape[1]

    fold_results     = []
    all_true         = []
    all_pred         = []
    coef_accumulator = np.zeros((n_subjects, N_CLASSES, n_features))

    print(f"\n{'='*70}")
    print(f"  LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION")
    print(f"{'='*70}")
    print(f"  Folds       : {n_subjects}")
    print(f"  Classifier  : Logistic Regression (softmax)")
    print(f"  Features    : {n_features}")
    print(f"  Metric      : Balanced accuracy")
    print(f"  Chance      : {CHANCE_LEVEL:.4f}  ({CHANCE_LEVEL*100:.1f}%)")
    print(f"{'='*70}")
    print(
        f"\n  {'SUBJECT':<12} {'N_TEST':>6}  {'BAL_ACC':>8}  "
        f"{'WF_REC':>8}  {'SEM_REC':>8}  {'SYN_REC':>8}"
    )
    print(f"  {'-'*12} {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")

    for fold_idx, subject in enumerate(subjects):
        test_mask  = groups == subject
        train_mask = ~test_mask

        X_train, y_train = X[train_mask], y[train_mask]
        X_test,  y_test  = X[test_mask],  y[test_mask]

        # Scale: fit on train only — prevents leakage from test subject
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        # Train
        clf = LogisticRegression(**LR_KWARGS)
        clf.fit(X_train, y_train)

        # Store coefficients for this fold
        # coef_ shape: (n_classes, n_features)
        coef_accumulator[fold_idx] = clf.coef_

        # Predict
        y_pred  = clf.predict(X_test)
        bal_acc = balanced_accuracy_score(y_test, y_pred)

        # Per-class recall
        cm_fold  = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        row_sums = cm_fold.sum(axis=1)
        recall   = np.where(row_sums > 0, cm_fold.diagonal() / row_sums, 0.0)

        fold_results.append({
            "subject":    subject,
            "n_train":    int(train_mask.sum()),
            "n_test":     int(test_mask.sum()),
            "bal_acc":    float(bal_acc),
            "recall_wf":  float(recall[0]),
            "recall_sem": float(recall[1]),
            "recall_syn": float(recall[2]),
        })

        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

        print(
            f"  {subject:<12} {int(test_mask.sum()):>6}  "
            f"{bal_acc:>8.4f}  "
            f"{recall[0]:>8.4f}  "
            f"{recall[1]:>8.4f}  "
            f"{recall[2]:>8.4f}"
        )

    return (
        fold_results,
        np.array(all_true),
        np.array(all_pred),
        coef_accumulator,
    )


# ==============================================================================
# BLOCK 4 — FEATURE COEFFICIENT ANALYSIS
# ------------------------------------------------------------------------------
# Logistic regression coefficients tell us which features drove classification.
# We have one coefficient per feature per class per fold.
# We average across folds to get stable estimates.
#
# For a 3-class softmax classifier, each class has its own coefficient vector.
# A large positive coefficient for class k on feature j means that high values
# of feature j push the classifier toward predicting class k.
#
# We also compute the absolute mean across classes — this gives a single
# "feature importance" number per feature regardless of direction.
# High absolute coefficient = feature was consistently used.
# Near-zero coefficient = feature contributed little.
#
# NOTE: Coefficients are from StandardScaler-normalized data, so they are
# directly comparable across features (no scale differences).
# ==============================================================================

def analyze_coefficients(coef_accumulator: np.ndarray) -> pd.DataFrame:
    """
    Compute mean and std of LR coefficients across LOSO folds.

    coef_accumulator shape: (n_folds, n_classes, n_features)

    Returns DataFrame with one row per feature showing mean coefficient
    per class and overall importance.
    """
    # Mean across folds: shape (n_classes, n_features)
    mean_coef = coef_accumulator.mean(axis=0)
    std_coef  = coef_accumulator.std(axis=0)

    rows = []
    for feat_idx, feat_name in enumerate(FEATURE_NAMES):
        row = {"feature": feat_name}
        for class_idx, class_name in LABEL_NAMES.items():
            short = class_name[:3].upper()
            row[f"coef_{short}"]     = round(float(mean_coef[class_idx, feat_idx]), 4)
            row[f"coef_{short}_std"] = round(float(std_coef[class_idx, feat_idx]),  4)
        # Overall importance = mean absolute coefficient across classes
        row["importance"] = round(float(np.abs(mean_coef[:, feat_idx]).mean()), 4)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("importance", ascending=False)
    return df


# ==============================================================================
# BLOCK 5 — PERMUTATION TEST
# ==============================================================================

def run_permutation_test(X, y, groups, real_score, n_permutations, random_seed):
    """
    Shuffle labels n_permutations times and run full LOSO each time.
    Returns (p_value, perm_scores array).
    """
    rng      = np.random.default_rng(random_seed)
    subjects = sorted(np.unique(groups))
    scores   = np.zeros(n_permutations)

    print(f"\n  Running permutation test ({n_permutations} iterations)...")

    for i in range(n_permutations):
        y_shuf = rng.permutation(y)
        fold_accs = []

        for subject in subjects:
            test_mask  = groups == subject
            train_mask = ~test_mask

            scaler  = StandardScaler()
            X_tr    = scaler.fit_transform(X[train_mask])
            X_te    = scaler.transform(X[test_mask])

            clf = LogisticRegression(**LR_KWARGS)
            clf.fit(X_tr, y_shuf[train_mask])
            fold_accs.append(
                balanced_accuracy_score(y_shuf[test_mask], clf.predict(X_te))
            )

        scores[i] = np.mean(fold_accs)

        if (i + 1) % 200 == 0:
            print(f"    {i+1}/{n_permutations}  "
                  f"null mean so far: {scores[:i+1].mean():.4f}")

    p_value = float((scores >= real_score).sum()) / n_permutations
    return p_value, scores


# ==============================================================================
# BLOCK 6 — REPORT BUILDER
# ==============================================================================

def build_report(
    fold_results, all_true, all_pred,
    coef_df, p_value, perm_scores,
    output_dir,
):
    scores   = np.array([f["bal_acc"] for f in fold_results])
    mean_acc = scores.mean()
    std_acc  = scores.std()
    n_folds  = len(fold_results)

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
        "LOSO CLASSIFICATION RESULTS — EXTENDED FEATURES (10 features)",
        sep, "",
        f"Classifier       : Logistic Regression (softmax, sklearn)",
        f"Features ({len(FEATURE_NAMES):>2})     : {', '.join(FEATURE_NAMES)}",
        f"Cross-validation : Leave-One-Subject-Out (LOSO)",
        f"Subjects (folds) : {n_folds}",
        f"Total trials     : {len(all_true)}",
        f"Chance level     : {CHANCE_LEVEL:.4f}  ({CHANCE_LEVEL*100:.1f}%)",
        "",
    ]

    # ── Primary result ───────────────────────────────────────────────────────
    lines += [
        sep,
        "PRIMARY RESULT",
        sep,
        f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)",
        f"  Std across subjects    : {std_acc:.4f}  ({std_acc*100:.2f}%)",
        f"  95% CI (approx)        : [{(mean_acc - 2*std_acc/np.sqrt(n_folds))*100:.2f}%, "
        f"{(mean_acc + 2*std_acc/np.sqrt(n_folds))*100:.2f}%]",
        f"  Above chance by        : {(mean_acc - CHANCE_LEVEL)*100:+.2f} percentage points",
        f"  Permutation p-value    : {p_value:.4f}",
        f"  Significant (p<0.05)   : {'YES' if p_value < 0.05 else 'NO'}",
        "",
    ]

    # Interpretation
    delta = mean_acc - CHANCE_LEVEL
    if delta > 0.05 and p_value < 0.05:
        interp = (
            "ABOVE CHANCE: Classifier successfully decoded condition type "
            "from single-trial ERP features. The 10-feature set captures "
            "condition-discriminating information beyond the 2-feature baseline."
        )
    elif delta > 0 and p_value < 0.05:
        interp = (
            "MARGINALLY ABOVE CHANCE: Small but statistically significant "
            "decoding. Consistent with single-trial ERP noise levels. "
            "The extended features may have added marginal discriminability "
            "over the 2-feature version (35.63%)."
        )
    elif delta > 0 and p_value >= 0.05:
        interp = (
            "TREND BUT NOT SIGNIFICANT: Numerically above chance but "
            "permutation test does not confirm. Extended features did not "
            "reliably improve over the 2-feature baseline."
        )
    else:
        interp = (
            "AT OR BELOW CHANCE: Extended features did not help. "
            "The ERP signal is too noisy at the single-trial level for "
            "this feature set to discriminate conditions."
        )

    lines += [dash, "INTERPRETATION", dash, f"  {interp}", ""]

    # ── Comparison to 2-feature result ──────────────────────────────────────
    lines += [
        dash,
        "COMPARISON TO 2-FEATURE BASELINE",
        dash,
        f"  2-feature result  (n400_mean, p600_mean)     : 35.63%  p=0.001",
        f"  10-feature result (this run)                 : {mean_acc*100:.2f}%  p={p_value:.3f}",
        f"  Difference                                   : {(mean_acc - 0.3563)*100:+.2f} pp",
        "",
        f"  If 10-feature > 2-feature: extra features added signal.",
        f"  If similar: N400 mean and P600 mean already captured most information.",
        f"  If worse:   extra features added noise (overfitting to 10 dimensions).",
        "",
    ]

    # ── Per-condition accuracy ───────────────────────────────────────────────
    lines += [
        dash,
        "PER-CONDITION ACCURACY (aggregated across all folds)",
        dash,
        f"  {'Condition':<30}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}  {'Support':>9}",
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

    # ── Confusion matrix ─────────────────────────────────────────────────────
    lines += [
        dash,
        "CONFUSION MATRIX (rows=true, cols=predicted, aggregated across folds)",
        dash,
        f"  {'':30}  {'pred_wf':>8}  {'pred_sem':>9}  {'pred_syn':>9}",
    ]
    labels_disp = ["true_wf       ", "true_sem      ", "true_syn      "]
    for i in range(3):
        lines.append(
            f"  {labels_disp[i]:<30}  {cm[i,0]:>8}  {cm[i,1]:>9}  {cm[i,2]:>9}"
        )
    lines.append("")

    total = [cm[i].sum() for i in range(3)]
    lines += [
        dash,
        "CONFUSION MATRIX INTERPRETATION",
        dash,
        f"  well_formed    : {cm[0,0]}/{total[0]} correct ({cm[0,0]/total[0]*100:.1f}%)  "
        f"→ sem={cm[0,1]}  syn={cm[0,2]}",
        f"  semantic_impl  : {cm[1,1]}/{total[1]} correct ({cm[1,1]/total[1]*100:.1f}%)  "
        f"→ wf={cm[1,0]}   syn={cm[1,2]}",
        f"  syntactic_inv  : {cm[2,2]}/{total[2]} correct ({cm[2,2]/total[2]*100:.1f}%)  "
        f"→ wf={cm[2,0]}   sem={cm[2,1]}",
        "",
    ]

    # ── Feature coefficients ─────────────────────────────────────────────────
    lines += [
        dash,
        "FEATURE IMPORTANCE (mean |coefficient| across folds, StandardScaler-normalized)",
        "Higher = classifier relied on this feature more.",
        "Coefficients are from scaled data so features are directly comparable.",
        dash,
        f"  {'Feature':<22}  {'Importance':>10}  {'Coef_WF':>8}  "
        f"{'Coef_SEM':>9}  {'Coef_SYN':>9}",
        f"  {'-'*22}  {'-'*10}  {'-'*8}  {'-'*9}  {'-'*9}",
    ]
    for _, row in coef_df.iterrows():
        lines.append(
            f"  {row['feature']:<22}  {row['importance']:>10.4f}  "
            f"{row['coef_WEL']:>8.4f}  "
            f"{row['coef_SEM']:>9.4f}  "
            f"{row['coef_SYN']:>9.4f}"
        )
    lines.append("")

    # ── Permutation test ─────────────────────────────────────────────────────
    lines += [
        dash,
        "PERMUTATION TEST",
        dash,
        f"  Null distribution (n={len(perm_scores)} permutations):",
        f"    mean = {perm_scores.mean():.4f}",
        f"    std  = {perm_scores.std():.4f}",
        f"    max  = {perm_scores.max():.4f}",
        f"  Real score : {mean_acc:.4f}",
        f"  p-value    : {p_value:.4f}",
        "",
    ]

    # ── Per-subject scores ───────────────────────────────────────────────────
    lines += [
        dash,
        "PER-SUBJECT BALANCED ACCURACY",
        dash,
        f"  {'Subject':<12}  {'N_test':>6}  {'Bal_Acc':>8}  {'vs_chance':>10}",
        f"  {'-'*12}  {'-'*6}  {'-'*8}  {'-'*10}",
    ]
    for f in fold_results:
        diff = f["bal_acc"] - CHANCE_LEVEL
        lines.append(
            f"  {f['subject']:<12}  {f['n_test']:>6}  "
            f"{f['bal_acc']:>8.4f}  {diff:>+10.4f}"
        )
    n_above = sum(1 for f in fold_results if f["bal_acc"] > CHANCE_LEVEL)
    best    = max(fold_results, key=lambda x: x["bal_acc"])
    worst   = min(fold_results, key=lambda x: x["bal_acc"])
    lines += [
        "",
        f"  Subjects above chance : {n_above}/{n_folds}",
        f"  Best subject          : {best['subject']}  ({best['bal_acc']:.4f})",
        f"  Worst subject         : {worst['subject']}  ({worst['bal_acc']:.4f})",
        "",
    ]

    # ── Literature context ───────────────────────────────────────────────────
    lines += [
        sep,
        "LITERATURE CONTEXT",
        sep,
        "  Tanaka et al. (2019)  2-class MLP, single-trial language ERP:",
        "    semantic: 59.5%   syntactic: 57.7%",
        "  Gao (2021)  ICA features + gradient boosting:",
        "    semantic: 74.5%   syntactic: 71.6%",
        "",
        "  Your results (3-class, single-trial, LOSO):",
        f"    2-feature (n400_mean, p600_mean)  : 35.63%",
        f"    10-feature extended               : {mean_acc*100:.2f}%",
        f"    Chance                            : 33.33%",
        "",
        "  Note: 3-class task is harder than 2-class (lower chance baseline).",
        "  Adjusted for chance: (score - chance) / (1 - chance)",
        f"    2-feature adjusted  : {(0.3563 - CHANCE_LEVEL)/(1-CHANCE_LEVEL):.3f}",
        f"    10-feature adjusted : {(mean_acc - CHANCE_LEVEL)/(1-CHANCE_LEVEL):.3f}",
        sep,
    ]

    report = "\n".join(lines)
    (output_dir / "loso_results.txt").write_text(report, encoding="utf-8")
    return report


# ==============================================================================
# BLOCK 7 — SAVE OUTPUTS
# ==============================================================================

def save_outputs(fold_results, all_true, all_pred, coef_df, perm_scores, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(fold_results).to_csv(
        output_dir / "loso_per_subject.csv", index=False
    )
    print(f"  [SAVED] loso_per_subject.csv")

    cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])
    pd.DataFrame(
        cm,
        index=["true_well_formed", "true_sem_impl", "true_syn_inv"],
        columns=["pred_well_formed", "pred_sem_impl", "pred_syn_inv"],
    ).to_csv(output_dir / "confusion_matrix.csv")
    print(f"  [SAVED] confusion_matrix.csv")

    coef_df.to_csv(output_dir / "feature_coefficients.csv", index=False)
    print(f"  [SAVED] feature_coefficients.csv")

    np.save(output_dir / "permutation_scores.npy", perm_scores)
    print(f"  [SAVED] permutation_scores.npy")

    print(f"  [SAVED] loso_results.txt")


# ==============================================================================
# BLOCK 8 — ARGUMENT PARSER AND MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(
        description="LOSO classification — extended ERP features"
    )
    p.add_argument("--features-dir",   default=str(FEATURES_DIR))
    p.add_argument("--output-dir",     default=str(CLASSIFICATION_DIR))
    p.add_argument("--n-permutations", default=N_PERMUTATIONS, type=int)
    p.add_argument("--no-permutation", action="store_true",
                   help="Skip permutation test (faster, for debugging)")
    p.add_argument("--random-seed",    default=RANDOM_SEED, type=int)
    return p.parse_args()


def main():
    args         = build_args()
    features_dir = Path(args.features_dir)
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  LOSO CLASSIFICATION — EXTENDED ERP FEATURES")
    print(f"{'='*70}")
    print(f"  Features dir    : {features_dir}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Permutations    : {'SKIP' if args.no_permutation else args.n_permutations}")
    print(f"  Chance level    : {CHANCE_LEVEL:.4f}  ({CHANCE_LEVEL*100:.1f}%)")
    print(f"{'='*70}")

    # Load
    X, y, groups = load_features(features_dir)

    # LOSO
    fold_results, all_true, all_pred, coef_accumulator = run_loso(X, y, groups)

    scores   = np.array([f["bal_acc"] for f in fold_results])
    mean_acc = scores.mean()
    std_acc  = scores.std()

    print(f"\n{'='*70}")
    print(f"  LOSO COMPLETE")
    print(f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)")
    print(f"  Std across subjects    : {std_acc:.4f}")
    print(f"  Above chance by        : {(mean_acc-CHANCE_LEVEL)*100:+.2f} pp")
    print(f"{'='*70}")

    # Feature coefficients
    # Fix column names to match what build_report expects
    coef_df = analyze_coefficients(coef_accumulator)
    # rename columns to 3-letter uppercase matching LABEL_NAMES[:3]
    rename = {}
    for i, name in LABEL_NAMES.items():
        short = name[:3].upper()
        rename[f"coef_{short}"]     = f"coef_{name[:3].upper()}"
        rename[f"coef_{short}_std"] = f"coef_{name[:3].upper()}_std"
    # already correct — just ensure WEL not WEL
    # coef_WEL = well_formed[:3] = "wel" → "WEL"
    print(f"\n  Top features by importance:")
    for _, row in coef_df.head(5).iterrows():
        print(f"    {row['feature']:<22}  importance={row['importance']:.4f}")

    # Permutation test
    if args.no_permutation:
        print(f"\n  Permutation test skipped.")
        p_value     = float("nan")
        perm_scores = np.full(10, CHANCE_LEVEL)
    else:
        p_value, perm_scores = run_permutation_test(
            X, y, groups,
            real_score     = mean_acc,
            n_permutations = args.n_permutations,
            random_seed    = args.random_seed,
        )
        print(f"\n  Permutation p-value  : {p_value:.4f}")
        print(f"  Significant (p<0.05) : {'YES' if p_value < 0.05 else 'NO'}")

    # Build and save report
    print(f"\n  Building report...")
    report = build_report(
        fold_results, all_true, all_pred,
        coef_df, p_value, perm_scores,
        output_dir,
    )
    save_outputs(
        fold_results, all_true, all_pred,
        coef_df, perm_scores, output_dir,
    )

    print(f"\n{report}")


if __name__ == "__main__":
    main()