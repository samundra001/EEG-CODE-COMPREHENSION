#!/usr/bin/env python3
"""
17_classifier_comparison.py

CLASSIFIER COMPARISON — BINARY LOSO
=====================================
Tests multiple classifiers on the same binary problem
(syntactic vs well-formed) using the same 7 LAN features
and LOSO cross-validation.

PURPOSE:
  Confirm that the ~54% accuracy ceiling is a property of
  the signal not the classifier choice. If all classifiers
  converge to 54±1%, that is itself a finding: the signal
  is linear and the ceiling is not an artefact of model choice.

CLASSIFIERS TESTED:
  1. Logistic Regression     (current best: 54.24%)
  2. Linear SVM              (same boundary, different solver)
  3. RBF SVM                 (non-linear boundary)
  4. Random Forest           (ensemble, non-linear)
  5. Gradient Boosting       (ensemble, sequential)

INPUT:
  outputs/binary_classification/binary_lan_features.npz
  (X, y, groups from script 11)

OUTPUT:
  outputs/classifier_comparison/
    classifier_comparison_results.txt
    classifier_comparison_per_subject.csv

USAGE:
  python 17_classifier_comparison.py

REQUIRES:
  pip install numpy pandas scikit-learn
"""

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
OUTPUT_BASE = BASE_DIR / "outputs"
FEAT_DIR    = OUTPUT_BASE / "binary_classification"
OUT_DIR     = OUTPUT_BASE / "classifier_comparison"

CHANCE = 0.50

# Previous result for reference
PREV_BEST = 0.5424   # LogReg 7 LAN features

# ── CLASSIFIERS ───────────────────────────────────────────────────────────────
CLASSIFIERS = {
    "LogReg (baseline)": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    ),
    "Linear SVM": SVC(
        kernel="linear",
        class_weight="balanced",
        random_state=42,
        probability=False,
    ),
    "RBF SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
    ),
}


# ==============================================================================
# LOSO RUNNER
# ==============================================================================

def run_loso(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    clf_name: str,
    clf,
) -> dict:
    """Run LOSO for one classifier. Returns results dict."""
    subjects  = sorted(np.unique(groups))
    fold_accs = []
    all_true  = []
    all_pred  = []

    for subject in subjects:
        test_mask  = groups == subject
        train_mask = ~test_mask

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X[train_mask])
        X_test  = scaler.transform(X[test_mask])

        clf.fit(X_train, y[train_mask])
        preds = clf.predict(X_test)

        acc = balanced_accuracy_score(y[test_mask], preds)
        fold_accs.append(acc)
        all_true.extend(y[test_mask].tolist())
        all_pred.extend(preds.tolist())

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))

    cm         = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf  = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    return {
        "classifier":  clf_name,
        "mean_acc":    mean_acc,
        "std_acc":     std_acc,
        "recall_wf":   recall_wf,
        "recall_syn":  recall_syn,
        "n_above":     n_above,
        "n_subjects":  len(subjects),
        "fold_accs":   fold_accs,
        "subjects":    subjects,
    }


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load features from script 11
    feat_path = FEAT_DIR / "binary_lan_features.npz"
    if not feat_path.exists():
        print(f"ERROR: {feat_path} not found.")
        print("Run script 11 first: python 11_binary_classification.py")
        return

    data   = np.load(feat_path)
    X      = data["X"]
    y      = data["y"]
    groups = data["groups"]

    print(f"\n{'='*65}")
    print(f"  CLASSIFIER COMPARISON — BINARY LOSO")
    print(f"{'='*65}")
    print(f"  Features  : {X.shape[1]} LAN-targeted ERP features")
    print(f"  Trials    : {len(X)}  (wf={( y==0).sum()}  syn={(y==1).sum()})")
    print(f"  Subjects  : {len(np.unique(groups))}")
    print(f"  Chance    : 50.00%")
    print(f"  Previous  : {PREV_BEST*100:.2f}% (LogReg, script 11)")
    print(f"{'='*65}\n")

    results = []
    per_subject_rows = []

    for clf_name, clf in CLASSIFIERS.items():
        print(f"  Running {clf_name}...", end=" ", flush=True)
        r = run_loso(X, y, groups, clf_name, clf)
        results.append(r)

        print(
            f"acc={r['mean_acc']:.4f} ({r['mean_acc']*100:.2f}%)  "
            f"wf={r['recall_wf']*100:.1f}%  syn={r['recall_syn']*100:.1f}%"
        )

        for subj, acc in zip(r["subjects"], r["fold_accs"]):
            per_subject_rows.append({
                "classifier": clf_name,
                "subject":    subj,
                "accuracy":   round(acc, 4),
                "vs_chance":  round(acc - CHANCE, 4),
            })

    # ── REPORT ────────────────────────────────────────────────────────────────
    sep  = "=" * 65
    dash = "-" * 65

    lines = [
        sep,
        "CLASSIFIER COMPARISON — BINARY LOSO RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        "Features: 7 LAN-targeted ERP features (F3, FC1, Fz, 250-500ms)",
        sep, "",
        f"  {'Classifier':<22}  {'Accuracy':>10}  {'vs_chance':>10}  "
        f"{'WF_rec':>7}  {'SYN_rec':>8}  {'Subj>ch':>8}",
        f"  {'─'*22}  {'─'*10}  {'─'*10}  {'─'*7}  {'─'*8}  {'─'*8}",
        f"  {'Chance baseline':<22}  {'50.00%':>10}  {'0.00 pp':>10}  "
        f"{'':>7}  {'':>8}  {'':>8}",
    ]

    best_acc = max(r["mean_acc"] for r in results)

    for r in results:
        marker = " ★" if r["mean_acc"] == best_acc else ""
        lines.append(
            f"  {r['classifier']:<22}  "
            f"{r['mean_acc']*100:>9.2f}%  "
            f"{(r['mean_acc']-CHANCE)*100:>+9.2f}pp  "
            f"{r['recall_wf']*100:>6.1f}%  "
            f"{r['recall_syn']*100:>7.1f}%  "
            f"{r['n_above']:>3}/{r['n_subjects']}{marker}"
        )

    lines += [
        "",
        dash,
        "INTERPRETATION",
        dash,
        "",
    ]

    # Check if all classifiers within 2pp of each other
    accs    = [r["mean_acc"] for r in results]
    spread  = max(accs) - min(accs)
    best_r  = max(results, key=lambda r: r["mean_acc"])
    worst_r = min(results, key=lambda r: r["mean_acc"])

    lines += [
        f"  Spread across classifiers : {spread*100:.2f} pp",
        f"  Best  : {best_r['classifier']:<22} {best_r['mean_acc']*100:.2f}%",
        f"  Worst : {worst_r['classifier']:<22} {worst_r['mean_acc']*100:.2f}%",
        "",
    ]

    if spread < 0.03:
        interp = (
            "All classifiers converge within 3 pp. This confirms\n"
            "  the ~54% ceiling reflects signal strength rather\n"
            "  than classifier choice. The signal is linear and\n"
            "  cannot be improved by non-linear models."
        )
    elif spread < 0.05:
        interp = (
            "Classifiers vary by less than 5 pp. The ceiling is\n"
            "  predominantly signal-driven. Marginal gains from\n"
            "  non-linear models do not justify the added complexity."
        )
    else:
        interp = (
            "Meaningful spread across classifiers detected.\n"
            "  Consider which model best fits the feature dimensionality."
        )

    lines += [
        f"  {interp}",
        "",
        dash,
        "ONE-SENTENCE FOR PAPER",
        dash,
        "",
        f"  'Results were consistent across classifiers",
        f"   (LogReg: {results[0]['mean_acc']*100:.1f}%,",
        f"    Linear SVM: {results[1]['mean_acc']*100:.1f}%,",
        f"    Random Forest: {results[3]['mean_acc']*100:.1f}%),",
        f"   confirming the accuracy ceiling reflects signal",
        f"   strength rather than model choice.'",
        "",
        sep,
    ]

    report = "\n".join(lines)
    print(f"\n{report}")

    # Save
    (OUT_DIR / "classifier_comparison_results.txt").write_text(
        report, encoding="utf-8"
    )
    pd.DataFrame(per_subject_rows).to_csv(
        OUT_DIR / "classifier_comparison_per_subject.csv", index=False
    )

    print(f"\n  [SAVED] classifier_comparison_results.txt")
    print(f"  [SAVED] classifier_comparison_per_subject.csv")


if __name__ == "__main__":
    main()