#!/usr/bin/env python3
"""
12_eegnet_lstm_binary.py

EEGNET AND LSTM — BINARY CLASSIFICATION ON LAN ELECTRODES
===========================================================
Uses raw EEG timeseries from only the meaningful electrodes:
  F3, FC1, Fz  — where the LAN signal lives (confirmed p=0.0004)

WHY THESE MODELS:
  Logistic regression on hand-crafted features got 54.24%.
  EEGNet and LSTM learn their own temporal filters from raw signal
  and can capture patterns that mean amplitude windows miss.

  EEGNet — compact CNN designed specifically for EEG
    learns spatial filters (which channels matter) and
    temporal filters (which timepoints matter) automatically

  LSTM — recurrent network that reads the EEG timeseries
    sequentially, capturing how the signal evolves over time.
    SAE/LSTM paper got 61.3% on natural language with this approach.

ELECTRODES USED:
  F3, FC1, Fz — LAN channels only (3 electrodes)
  Raw signal from -100ms to +800ms (230 timepoints at 256Hz)
  Input shape per trial: (3 channels, 230 timepoints)

BINARY PROBLEM:
  well_formed (0) vs syntactically_invalid (1)
  Chance = 50%
  Previous best (logistic regression) = 54.24%

METHOD:
  Leave-One-Subject-Out — same as all previous runs
  Each fold: train on 53 subjects, test on 1 unseen subject
  StandardScaler on training data only (per channel per timepoint)

OUTPUT:
  outputs/deep_binary/
    deep_binary_results.txt
    deep_binary_per_subject.csv

USAGE:
  python 12_eegnet_lstm_binary.py

  # EEGNet only
  python 12_eegnet_lstm_binary.py --model eegnet

  # LSTM only
  python 12_eegnet_lstm_binary.py --model lstm

  # fewer epochs for quick test
  python 12_eegnet_lstm_binary.py --epochs 20 --model eegnet

REQUIRES:
  pip install torch numpy pandas scikit-learn mne
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
SCRIPTS_DIR  = Path(__file__).parent
BASE_DIR     = SCRIPTS_DIR.parent
DATA_DIR     = BASE_DIR / "data"
OUTPUT_BASE  = BASE_DIR / "outputs"
LABELED_DIR  = OUTPUT_BASE / "labeled"
BATCH_DIR    = OUTPUT_BASE / "batch"
OUT_DIR      = OUTPUT_BASE / "deep_binary"

# ── EEG SETTINGS ──────────────────────────────────────────────────────────────
TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)

# Only LAN electrodes — where signal lives
LAN_ELECTRODES = ["F3", "FC1", "Fz"]

BINARY_CONDITIONS = ["well_formed", "syntactically_invalid"]
BINARY_LABEL_MAP  = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE = 0.50

# Training settings
N_EPOCHS   = 50
BATCH_SIZE = 32
LR         = 1e-3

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


# ==============================================================================
# BLOCK 1 — RAW EEG LOADER (LAN ELECTRODES ONLY)
# ==============================================================================

def load_raw_eeg_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load raw EEG timeseries for LAN electrodes only.
    Returns (X, y) where X shape = (n_trials, n_channels, n_times)
    """
    import mne
    mne.set_log_level("ERROR")

    eeg_dir   = data_dir / subject / "eeg"
    set_files = list(eeg_dir.glob("*.set"))
    if not set_files:
        return None

    csv_path = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not csv_path.exists():
        return None

    try:
        epochs = mne.read_epochs_eeglab(str(set_files[0]), verbose=False)
        epochs = epochs.crop(tmin=TMIN, tmax=TMAX)
        epochs = epochs.apply_baseline(baseline=BASELINE, verbose=False)
        eeg    = epochs.get_data() * 1e6
        ch     = epochs.ch_names

        # Get indices of LAN electrodes only
        lan_idx = [ch.index(c) for c in LAN_ELECTRODES if c in ch]
        if len(lan_idx) == 0:
            print(f"    {subject}: no LAN channels found")
            return None

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(BINARY_CONDITIONS)].reset_index(drop=True)

        X_rows, y_rows = [], []
        for _, row in df.iterrows():
            idx = int(row["epoch2_id"])
            if idx >= eeg.shape[0]:
                continue
            # shape: (n_lan_channels, n_times)
            X_rows.append(eeg[idx][lan_idx, :])
            y_rows.append(BINARY_LABEL_MAP[row["condition"]])

        if len(X_rows) == 0:
            return None

        return (np.array(X_rows, dtype=np.float32),
                np.array(y_rows, dtype=np.int64))

    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


# ==============================================================================
# BLOCK 2 — EEGNET MODEL
# ==============================================================================

def build_eegnet(n_channels: int, n_times: int, n_classes: int = 2):
    """
    EEGNet: compact CNN for EEG (Lawhern et al., 2018)
    Adapted for small channel count (3 LAN electrodes).

    Architecture:
      Block 1: Temporal conv → Depthwise spatial conv → BN → ELU → Pool → Drop
      Block 2: Separable conv → BN → ELU → Pool → Drop
      Classifier: Flatten → Linear
    """
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1       = 8    # temporal filters
            D        = 2    # depth multiplier
            F2       = F1 * D
            kern_len = n_times // 2  # temporal kernel length

            # Block 1 — temporal + depthwise spatial
            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, kern_len),
                          padding=(0, kern_len // 2), bias=False),
                nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (n_channels, 1),
                          groups=F1, bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(0.5),
            )

            # Block 2 — separable convolution
            self.block2 = nn.Sequential(
                nn.Conv2d(F2, F2, (1, 16),
                          padding=(0, 8), groups=F2, bias=False),
                nn.Conv2d(F2, F2, (1, 1), bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 8)),
                nn.Dropout(0.5),
            )

            # compute flattened size
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out   = self.block2(self.block1(dummy))
            flat  = int(np.prod(out.shape[1:]))

            self.classifier = nn.Linear(flat, n_classes)

        def forward(self, x):
            # x: (batch, n_channels, n_times)
            x = x.unsqueeze(1)          # → (batch, 1, n_channels, n_times)
            x = self.block1(x)
            x = self.block2(x)
            x = x.view(x.size(0), -1)  # flatten
            return self.classifier(x)

    return EEGNet()


# ==============================================================================
# BLOCK 3 — LSTM MODEL
# ==============================================================================

def build_lstm(n_channels: int, n_times: int, n_classes: int = 2):
    """
    LSTM for EEG timeseries.
    Input: (batch, n_times, n_channels) — sequence of spatial vectors
    """
    import torch.nn as nn

    class EEG_LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = 64
            self.lstm = nn.LSTM(
                input_size  = n_channels,
                hidden_size = hidden,
                num_layers  = 2,
                batch_first = True,
                dropout     = 0.3,
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden, 32),
                nn.ELU(),
                nn.Dropout(0.3),
                nn.Linear(32, n_classes),
            )

        def forward(self, x):
            # x: (batch, n_channels, n_times)
            x = x.permute(0, 2, 1)          # → (batch, n_times, n_channels)
            out, _ = self.lstm(x)
            out = out[:, -1, :]             # last timestep
            return self.classifier(out)

    return EEG_LSTM()


# ==============================================================================
# BLOCK 4 — TRAINING LOOP
# ==============================================================================

def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_epochs: int = N_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    device: str = "cpu",
):
    """
    Train model on one LOSO fold and return predictions on test set.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    crit  = nn.CrossEntropyLoss()

    # Normalize per channel per timepoint using training data stats
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8
    X_train_n = (X_train - mean) / std
    X_test_n  = (X_test  - mean) / std

    X_t = torch.tensor(X_train_n, dtype=torch.float32)
    y_t = torch.tensor(y_train,   dtype=torch.long)
    ds  = TensorDataset(X_t, y_t)
    dl  = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(n_epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    # Predict
    model.eval()
    with torch.no_grad():
        X_te = torch.tensor(X_test_n, dtype=torch.float32).to(device)
        logits = model(X_te)
        preds  = logits.argmax(dim=1).cpu().numpy()

    return preds


# ==============================================================================
# BLOCK 5 — LOSO RUNNER
# ==============================================================================

def run_loso_deep(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: str,
    n_epochs: int,
    device: str,
    label: str = "",
) -> dict:
    """
    Run LOSO with EEGNet or LSTM.
    X shape: (n_trials, n_channels, n_times)
    """
    import torch

    subjects  = sorted(np.unique(groups))
    n_channels = X.shape[1]
    n_times    = X.shape[2]

    fold_accs = []
    all_true  = []
    all_pred  = []

    print(f"\n  Running LOSO {model_type.upper()} ({len(subjects)} subjects, "
          f"{n_epochs} epochs each)...")

    for i, subject in enumerate(subjects, 1):
        test_mask  = groups == subject
        train_mask = ~test_mask

        X_train = X[train_mask]
        y_train = y[train_mask]
        X_test  = X[test_mask]
        y_test  = y[test_mask]

        # Build fresh model each fold
        torch.manual_seed(42)
        if model_type == "eegnet":
            model = build_eegnet(n_channels, n_times)
        else:
            model = build_lstm(n_channels, n_times)

        preds = train_model(
            model, X_train, y_train, X_test,
            n_epochs=n_epochs, device=device
        )

        acc = balanced_accuracy_score(y_test, preds)
        fold_accs.append(acc)
        all_true.extend(y_test.tolist())
        all_pred.extend(preds.tolist())

        if i % 5 == 0 or i == len(subjects):
            print(f"    [{i:>2}/{len(subjects)}] running mean: "
                  f"{np.mean(fold_accs):.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))

    cm         = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf  = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    return {
        "model":      model_type,
        "label":      label or model_type,
        "n_subjects": len(subjects),
        "n_trials":   len(X),
        "mean_acc":   mean_acc,
        "std_acc":    std_acc,
        "n_above":    n_above,
        "recall_wf":  recall_wf,
        "recall_syn": recall_syn,
        "fold_accs":  fold_accs,
    }


# ==============================================================================
# BLOCK 6 — REPORT
# ==============================================================================

def build_report(results: list[dict]) -> str:
    sep  = "=" * 70
    dash = "-" * 70
    lines = [
        sep,
        "DEEP LEARNING BINARY CLASSIFICATION RESULTS",
        "syntactically_invalid vs well_formed  |  chance = 50.00%",
        f"Electrodes: {LAN_ELECTRODES}  (LAN — where signal lives)",
        sep, "",
        dash,
        "RESULTS COMPARISON",
        dash,
        f"  {'Model':<30}  {'N_subj':>6}  {'Accuracy':>10}  "
        f"{'vs_chance':>10}  {'WF_rec':>7}  {'SYN_rec':>8}",
        f"  {'-'*30}  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*7}  {'-'*8}",
        f"  {'Chance baseline':<30}  {'':>6}  {'50.00%':>10}  "
        f"{'0.00 pp':>10}  {'':>7}  {'':>8}",
        f"  {'LogReg LAN features (prev)':<30}  {'54':>6}  "
        f"{'54.24%':>10}  {'+4.24 pp':>10}  {'52.7%':>7}  {'55.7%':>8}",
    ]

    for r in results:
        lines.append(
            f"  {(r['model'].upper() + ' LAN electrodes'):<30}  "
            f"{r['n_subjects']:>6}  "
            f"{r['mean_acc']*100:>9.2f}%  "
            f"{(r['mean_acc']-CHANCE)*100:>+9.2f}pp  "
            f"{r['recall_wf']*100:>6.1f}%  "
            f"{r['recall_syn']*100:>7.1f}%"
        )

    lines += ["", dash, "LITERATURE COMPARISON", dash,
              f"  {'Study':<28}  {'Accuracy':>10}  {'Adjusted':>10}",
              f"  {'-'*28}  {'-'*10}  {'-'*10}",
              f"  {'Tanaka (2019) MLP':<28}  {'57.7%':>10}  {'0.154':>10}",
              f"  {'SAE/LSTM paper':<28}  {'61.3%':>10}  {'0.226':>10}",
              f"  {'LogReg LAN (this study)':<28}  {'54.24%':>10}  {'0.085':>10}",
              ]

    for r in results:
        adj = (r["mean_acc"] - CHANCE) / (1 - CHANCE)
        lines.append(
            f"  {(r['model'].upper() + ' LAN (this study)'):<28}  "
            f"{r['mean_acc']*100:>9.2f}%  {adj:>10.3f}"
        )

    lines += ["", sep]
    return "\n".join(lines)


# ==============================================================================
# BLOCK 7 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(
        description="EEGNet/LSTM binary classification on LAN electrodes"
    )
    p.add_argument("--model",   default="both",
                   choices=["eegnet", "lstm", "both"])
    p.add_argument("--epochs",  default=N_EPOCHS, type=int)
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",   default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(OUT_DIR))
    return p.parse_args()


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check PyTorch
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  PyTorch device: {device}")
    except ImportError:
        print("\n  ERROR: PyTorch not installed.")
        print("  Run: pip install torch")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  DEEP LEARNING BINARY CLASSIFICATION")
    print(f"{'='*70}")
    print(f"  Electrodes : {LAN_ELECTRODES}")
    print(f"  Problem    : syntactic vs well-formed  (chance=50%)")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Model(s)   : {args.model}")

    # Load pass subjects
    pass_path = Path(args.pass_list)
    if not pass_path.exists():
        print(f"  ERROR: {pass_path} not found")
        sys.exit(1)
    subjects = [l.strip() for l in pass_path.read_text().splitlines()
                if l.strip() and not l.startswith("#")]

    # Load raw EEG
    print(f"\n  Loading raw EEG for LAN electrodes...")
    X_list, y_list, g_list = [], [], []
    for i, subject in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subject}...", end=" ", flush=True)
        result = load_raw_eeg_subject(subject, data_dir, labeled_dir)
        if result is None:
            print("SKIP")
            continue
        X_sub, y_sub = result
        X_list.append(X_sub)
        y_list.append(y_sub)
        g_list.extend([subject] * len(X_sub))
        print(f"OK  {X_sub.shape}")

    if not X_list:
        print("ERROR: no subjects loaded")
        sys.exit(1)

    X      = np.vstack(X_list)
    y      = np.concatenate(y_list)
    groups = np.array(g_list)

    n_channels = X.shape[1]
    n_times    = X.shape[2]

    print(f"\n  Loaded: X{X.shape}  "
          f"wf={(y==0).sum()}  syn={(y==1).sum()}")
    print(f"  Channels: {n_channels}  Timepoints: {n_times}")

    # Run models
    results = []
    models_to_run = (["eegnet", "lstm"] if args.model == "both"
                     else [args.model])

    for model_type in models_to_run:
        print(f"\n{'─'*70}")
        print(f"  MODEL: {model_type.upper()}")
        print(f"{'─'*70}")

        r = run_loso_deep(
            X, y, groups,
            model_type = model_type,
            n_epochs   = args.epochs,
            device     = device,
            label      = model_type,
        )
        results.append(r)

        print(f"\n  {model_type.upper()} RESULT:")
        print(f"    Mean balanced accuracy : {r['mean_acc']:.4f}  "
              f"({r['mean_acc']*100:.2f}%)")
        print(f"    Std across subjects    : {r['std_acc']:.4f}")
        print(f"    Above chance by        : "
              f"{(r['mean_acc']-CHANCE)*100:+.2f} pp")
        print(f"    Subjects > chance      : "
              f"{r['n_above']}/{r['n_subjects']}")
        print(f"    Recall wf / syn        : "
              f"{r['recall_wf']*100:.1f}% / {r['recall_syn']*100:.1f}%")
        print(f"    vs LogReg (54.24%)     : "
              f"{(r['mean_acc']-0.5424)*100:+.2f} pp")

    # Save
    report = build_report(results)
    print(f"\n{report}")
    (out_dir / "deep_binary_results.txt").write_text(report, encoding="utf-8")

    rows = []
    for r in results:
        for subject, acc in zip(sorted(np.unique(groups)), r["fold_accs"]):
            rows.append({
                "model":    r["model"],
                "subject":  subject,
                "accuracy": round(acc, 4),
                "vs_chance":round(acc - CHANCE, 4),
                "expertise":EXPERTISE_MAP.get(subject, "unknown"),
            })
    pd.DataFrame(rows).to_csv(
        out_dir / "deep_binary_per_subject.csv", index=False
    )

    print(f"  [SAVED] deep_binary_results.txt")
    print(f"  [SAVED] deep_binary_per_subject.csv")


if __name__ == "__main__":
    main()