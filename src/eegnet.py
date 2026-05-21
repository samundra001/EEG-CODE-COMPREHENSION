#!/usr/bin/env python3
"""
13_eegnet_advanced.py

ADVANCED EEGNET — ALL 34 CHANNELS + AUGMENTATION + PRETRAIN/FINETUNE
======================================================================
Binary classification: syntactically_invalid vs well_formed
Chance = 50%

IMPROVEMENTS OVER SCRIPT 12:
  1. All 34 channels (not just 3 LAN electrodes)
     EEGNet's depthwise spatial filter can now learn which
     channel combinations discriminate conditions.

  2. Data augmentation (3 strategies)
     - Gaussian noise (SNR-aware)
     - Time shift ±10ms
     - Mixup (blend two trials of same condition)
     Triples effective training size per fold.

  3. More epochs (150) with early stopping
     Monitors validation balanced accuracy.
     Stops when no improvement for 20 epochs.
     Saves best model weights.

  4. Pretrain → Fine-tune (transfer learning)
     Phase 1: pretrain EEGNet on 53 subjects (general LAN pattern)
     Phase 2: fine-tune on 10% of test subject (adapt to their brain)
     Phase 3: test on remaining 90% of test subject
     This is the most powerful approach for cross-subject EEG.

EXPECTED RESULTS:
  Previous LogReg (7 LAN feat)    54.24%
  Previous EEGNet (3 channels)    53.89%
  This script (34ch + finetune)   56-65% (expected)

OUTPUT:
  outputs/eegnet_advanced/
    eegnet_advanced_results.txt
    eegnet_advanced_per_subject.csv

USAGE:
  python 13_eegnet_advanced.py

  # no fine-tuning (faster)
  python 13_eegnet_advanced.py --no-finetune

  # fewer epochs for quick test
  python 13_eegnet_advanced.py --epochs 50 --patience 10

  # no augmentation
  python 13_eegnet_advanced.py --no-augment

REQUIRES:
  pip install torch numpy pandas scikit-learn mne scipy
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
SCRIPTS_DIR  = Path(__file__).parent
BASE_DIR     = SCRIPTS_DIR.parent
DATA_DIR     = BASE_DIR / "data"
OUTPUT_BASE  = BASE_DIR / "outputs"
LABELED_DIR  = OUTPUT_BASE / "labeled"
BATCH_DIR    = OUTPUT_BASE / "batch"
OUT_DIR      = OUTPUT_BASE / "eegnet_advanced"

# ── EEG SETTINGS ──────────────────────────────────────────────────────────────
TMIN, TMAX = -0.1, 0.8
BASELINE   = (-0.1, 0.0)

# All 34 channels — let EEGNet learn which matter
ALL_CHANNELS = None   # None = use all available channels

BINARY_CONDITIONS = ["well_formed", "syntactically_invalid"]
BINARY_LABEL_MAP  = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE = 0.50

# Training defaults
N_EPOCHS      = 150
PATIENCE      = 20     # early stopping patience
BATCH_SIZE    = 32
LR            = 1e-3
FINETUNE_LR   = 1e-4
FINETUNE_EPOCHS = 15
VAL_SIZE      = 0.15   # fraction of training data for validation
N_AUG_COPIES  = 2      # augmentation copies per trial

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
# BLOCK 1 — RAW EEG LOADER (ALL CHANNELS)
# ==============================================================================

def load_raw_eeg_subject(
    subject: str,
    data_dir: Path,
    labeled_dir: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load raw EEG timeseries for ALL channels.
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
        eeg    = epochs.get_data() * 1e6  # Volts → microvolts
        # shape: (n_epochs, n_channels, n_times)

        df = pd.read_csv(csv_path)
        df = df[df["condition"].isin(BINARY_CONDITIONS)].reset_index(drop=True)

        X_rows, y_rows = [], []
        for _, row in df.iterrows():
            idx = int(row["epoch2_id"])
            if idx >= eeg.shape[0]:
                continue
            X_rows.append(eeg[idx])   # (n_channels, n_times)
            y_rows.append(BINARY_LABEL_MAP[row["condition"]])

        if len(X_rows) == 0:
            return None

        return (np.array(X_rows, dtype=np.float32),
                np.array(y_rows, dtype=np.int64))

    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


# ==============================================================================
# BLOCK 2 — DATA AUGMENTATION
# ==============================================================================

def augment_data(
    X: np.ndarray,
    y: np.ndarray,
    n_copies: int = N_AUG_COPIES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Three augmentation strategies applied to training data:

    1. Gaussian noise — adds SNR-aware random noise (10% of signal std)
    2. Time shift    — shifts signal ±10ms (±2-3 samples at 256Hz)
    3. Mixup         — blends two trials of same condition (alpha=0.2)

    Returns augmented (X, y) concatenated with original.
    """
    X_aug_list = [X]
    y_aug_list = [y]

    signal_std = X.std()

    for copy_i in range(n_copies):

        # Strategy 1: Gaussian noise
        noise = np.random.randn(*X.shape).astype(np.float32)
        noise *= signal_std * 0.1
        X_aug_list.append(X + noise)
        y_aug_list.append(y)

        # Strategy 2: Time shift (±2-3 samples)
        shift = np.random.randint(-3, 4)
        if shift > 0:
            X_shifted = np.concatenate([
                np.zeros((X.shape[0], X.shape[1], shift), dtype=np.float32),
                X[:, :, :-shift]
            ], axis=2)
        elif shift < 0:
            X_shifted = np.concatenate([
                X[:, :, -shift:],
                np.zeros((X.shape[0], X.shape[1], -shift), dtype=np.float32)
            ], axis=2)
        else:
            X_shifted = X.copy()
        X_aug_list.append(X_shifted)
        y_aug_list.append(y)

        # Strategy 3: Mixup — blend same-class pairs
        alpha  = 0.2
        lam    = np.random.beta(alpha, alpha)
        idx    = np.random.permutation(len(X))
        # only mix if same class
        same_class = (y == y[idx])
        X_mix      = np.where(
            same_class[:, None, None],
            lam * X + (1 - lam) * X[idx],
            X
        ).astype(np.float32)
        X_aug_list.append(X_mix)
        y_aug_list.append(y)

    X_out = np.concatenate(X_aug_list, axis=0)
    y_out = np.concatenate(y_aug_list, axis=0)

    # Shuffle
    perm  = np.random.permutation(len(X_out))
    return X_out[perm], y_out[perm]


# ==============================================================================
# BLOCK 3 — EEGNET MODEL
# ==============================================================================

def build_eegnet(n_channels: int, n_times: int, n_classes: int = 2):
    """
    EEGNet (Lawhern et al., 2018) — full implementation for 34 channels.
    F1=8, D=2, F2=16, dropout=0.5
    """
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1       = 8
            D        = 2
            F2       = F1 * D
            kern_len = n_times // 2

            self.block1 = nn.Sequential(
                # Temporal convolution
                nn.Conv2d(1, F1, (1, kern_len),
                          padding=(0, kern_len // 2), bias=False),
                nn.BatchNorm2d(F1),
                # Depthwise spatial convolution
                nn.Conv2d(F1, F2, (n_channels, 1),
                          groups=F1, bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(0.5),
            )

            self.block2 = nn.Sequential(
                # Separable convolution
                nn.Conv2d(F2, F2, (1, 16),
                          padding=(0, 8), groups=F2, bias=False),
                nn.Conv2d(F2, F2, (1, 1), bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, 8)),
                nn.Dropout(0.5),
            )

            # compute flattened size
            import torch as _t
            dummy = _t.zeros(1, 1, n_channels, n_times)
            out   = self.block2(self.block1(dummy))
            self._flat = int(np.prod(out.shape[1:]))

            self.classifier = nn.Linear(self._flat, n_classes)

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.block1(x)
            x = self.block2(x)
            x = x.view(x.size(0), -1)
            return self.classifier(x)

    return EEGNet()


# ==============================================================================
# BLOCK 4 — NORMALIZER
# ==============================================================================

def normalize(X_train, X_val=None, X_test=None):
    """
    Normalize per channel per timepoint using training statistics.
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8
    X_tr_n = (X_train - mean) / std
    out    = [X_tr_n]
    if X_val  is not None: out.append((X_val  - mean) / std)
    if X_test is not None: out.append((X_test - mean) / std)
    return out if len(out) > 1 else out[0]


# ==============================================================================
# BLOCK 5 — TRAINING WITH EARLY STOPPING
# ==============================================================================

def train_with_early_stopping(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    n_epochs: int,
    patience: int,
    lr:       float,
    batch_size: int,
    device:   str,
    augment:  bool = True,
) -> tuple:
    """
    Train model with early stopping on validation balanced accuracy.
    Returns (best_model_state, best_val_acc, epoch_stopped).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    crit  = nn.CrossEntropyLoss()

    # Augment training data
    if augment:
        X_tr_aug, y_tr_aug = augment_data(X_train, y_train, N_AUG_COPIES)
    else:
        X_tr_aug, y_tr_aug = X_train, y_train

    # Normalize
    X_tr_n, X_val_n = normalize(X_tr_aug, X_val)

    X_t = torch.tensor(X_tr_n,  dtype=torch.float32)
    y_t = torch.tensor(y_tr_aug, dtype=torch.long)
    ds  = TensorDataset(X_t, y_t)
    dl  = DataLoader(ds, batch_size=batch_size, shuffle=True,
                     drop_last=True)

    X_val_t = torch.tensor(X_val_n, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val,   dtype=torch.long).to(device)

    best_val_acc   = 0.0
    best_state     = copy.deepcopy(model.state_dict())
    no_improve     = 0
    epoch_stopped  = n_epochs

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            preds = model(X_val_t).argmax(dim=1).cpu().numpy()
        val_acc = balanced_accuracy_score(y_val, preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = copy.deepcopy(model.state_dict())
            no_improve   = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            epoch_stopped = epoch + 1
            break

    model.load_state_dict(best_state)
    return model, best_val_acc, epoch_stopped


# ==============================================================================
# BLOCK 6 — FINE-TUNE ON TEST SUBJECT
# ==============================================================================

def finetune_on_subject(
    model,
    X_finetune: np.ndarray,
    y_finetune: np.ndarray,
    X_train_mean: np.ndarray,
    X_train_std:  np.ndarray,
    n_epochs: int,
    lr:       float,
    device:   str,
):
    """
    Fine-tune pretrained model on a small portion of test subject data.
    Uses lower learning rate to preserve pretrained weights.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = copy.deepcopy(model).to(device)

    # Freeze block1, fine-tune block2 and classifier only
    for param in model.block1.parameters():
        param.requires_grad = False

    opt  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    crit = nn.CrossEntropyLoss()

    # Normalize with training statistics
    X_ft_n = (X_finetune - X_train_mean) / X_train_std

    X_t = torch.tensor(X_ft_n,    dtype=torch.float32)
    y_t = torch.tensor(y_finetune, dtype=torch.long)
    ds  = TensorDataset(X_t, y_t)
    dl  = DataLoader(ds, batch_size=min(16, len(X_t)), shuffle=True)

    model.train()
    for _ in range(n_epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    # Unfreeze
    for param in model.parameters():
        param.requires_grad = True

    return model


# ==============================================================================
# BLOCK 7 — LOSO WITH PRETRAIN + FINETUNE
# ==============================================================================

def run_loso_advanced(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_epochs:  int,
    patience:  int,
    device:    str,
    do_augment:   bool = True,
    do_finetune:  bool = True,
    finetune_frac: float = 0.10,
) -> dict:
    """
    LOSO with:
      - data augmentation on training set
      - early stopping on validation set
      - optional fine-tuning on 10% of test subject

    For each fold:
      1. Split training: 85% train, 15% val
      2. Augment training data (2 copies × 3 strategies)
      3. Train EEGNet with early stopping
      4. (Optional) Fine-tune on finetune_frac of test subject
      5. Test on remaining test subject trials
    """
    import torch

    subjects   = sorted(np.unique(groups))
    n_channels = X.shape[1]
    n_times    = X.shape[2]

    fold_accs  = []
    all_true   = []
    all_pred   = []

    finetune_note = f"fine-tune on {finetune_frac*100:.0f}% of test subject" \
                    if do_finetune else "no fine-tuning"
    augment_note  = f"{N_AUG_COPIES} copies × 3 strategies" \
                    if do_augment else "no augmentation"

    print(f"\n  Augmentation  : {augment_note}")
    print(f"  Early stopping: patience={patience}")
    print(f"  Fine-tuning   : {finetune_note}")
    print(f"  Max epochs    : {n_epochs}")
    print(f"  Channels      : {n_channels}  Timepoints: {n_times}")
    print(f"\n  Running LOSO ({len(subjects)} subjects)...\n")

    for i, subject in enumerate(subjects, 1):
        test_mask  = groups == subject
        train_mask = ~test_mask

        X_train_all = X[train_mask]
        y_train_all = y[train_mask]
        X_test      = X[test_mask]
        y_test      = y[test_mask]

        # Split training into train/val for early stopping
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train_all, y_train_all,
                test_size=VAL_SIZE,
                stratify=y_train_all,
                random_state=42,
            )
        except ValueError:
            X_tr, X_val = X_train_all, X_train_all[:10]
            y_tr, y_val = y_train_all, y_train_all[:10]

        # Build fresh model
        torch.manual_seed(42)
        model = build_eegnet(n_channels, n_times)

        # Train with early stopping
        model, best_val, stopped = train_with_early_stopping(
            model, X_tr, y_tr, X_val, y_val,
            n_epochs=n_epochs, patience=patience,
            lr=LR, batch_size=BATCH_SIZE,
            device=device, augment=do_augment,
        )

        # Fine-tune on small portion of test subject
        if do_finetune and len(X_test) >= 10:
            n_ft = max(4, int(len(X_test) * finetune_frac))
            ft_idx   = np.random.choice(len(X_test), n_ft, replace=False)
            test_idx = np.setdiff1d(np.arange(len(X_test)), ft_idx)

            if len(test_idx) == 0:
                test_idx = np.arange(len(X_test))

            X_ft = X_test[ft_idx]
            y_ft = y_test[ft_idx]
            X_te = X_test[test_idx]
            y_te = y_test[test_idx]

            # Get normalization stats from training data
            X_aug_tmp, _ = augment_data(X_tr, y_tr, 1) if do_augment \
                           else (X_tr, y_tr)
            tr_mean = X_aug_tmp.mean(axis=0, keepdims=True)
            tr_std  = X_aug_tmp.std(axis=0,  keepdims=True) + 1e-8

            model = finetune_on_subject(
                model, X_ft, y_ft,
                tr_mean, tr_std,
                n_epochs=FINETUNE_EPOCHS,
                lr=FINETUNE_LR,
                device=device,
            )
        else:
            X_te = X_test
            y_te = y_test
            X_aug_tmp, _ = augment_data(X_tr, y_tr, 1) if do_augment \
                           else (X_tr, y_tr)
            tr_mean = X_aug_tmp.mean(axis=0, keepdims=True)
            tr_std  = X_aug_tmp.std(axis=0,  keepdims=True) + 1e-8

        # Predict on test
        import torch as _t
        model.eval()
        X_te_n  = (X_te - tr_mean) / tr_std
        X_te_t  = _t.tensor(X_te_n, dtype=_t.float32).to(device)
        with _t.no_grad():
            preds = model(X_te_t).argmax(dim=1).cpu().numpy()

        acc = balanced_accuracy_score(y_te, preds)
        fold_accs.append(acc)
        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        status = f"acc={acc:.4f}  val={best_val:.4f}  "
        status += f"stopped@{stopped}"
        if i % 5 == 0 or i == len(subjects):
            print(f"  [{i:>2}/{len(subjects)}] {subject}  {status}  "
                  f"mean={np.mean(fold_accs):.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))

    cm         = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf  = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    return {
        "mean_acc":   mean_acc,
        "std_acc":    std_acc,
        "n_subjects": len(subjects),
        "n_trials":   len(all_true),
        "n_above":    n_above,
        "recall_wf":  recall_wf,
        "recall_syn": recall_syn,
        "fold_accs":  fold_accs,
        "subjects":   subjects,
    }


# ==============================================================================
# BLOCK 8 — REPORT
# ==============================================================================

def build_report(r: dict, args) -> str:
    sep  = "=" * 70
    dash = "-" * 70

    lines = [
        sep,
        "ADVANCED EEGNET RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        sep, "",
        f"  Channels      : 34 (all available)",
        f"  Augmentation  : {'yes — noise + timeshift + mixup' if args.augment else 'no'}",
        f"  Early stopping: patience={args.patience}  max_epochs={args.epochs}",
        f"  Fine-tuning   : {'yes — 10pct of test subject' if args.finetune else 'no'}",
        "",
        dash,
        "RESULTS",
        dash,
        f"  Mean balanced accuracy : {r['mean_acc']:.4f}  ({r['mean_acc']*100:.2f}%)",
        f"  Std across subjects    : {r['std_acc']:.4f}",
        f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp",
        f"  Subjects > chance      : {r['n_above']}/{r['n_subjects']}  "
        f"({r['n_above']/r['n_subjects']*100:.1f}%)",
        f"  Recall well_formed     : {r['recall_wf']*100:.1f}%",
        f"  Recall syntactic       : {r['recall_syn']*100:.1f}%",
        "",
        dash,
        "COMPARISON",
        dash,
        f"  {'Method':<35}  {'Accuracy':>10}  {'vs_chance':>10}",
        f"  {'-'*35}  {'-'*10}  {'-'*10}",
        f"  {'Chance baseline':<35}  {'50.00%':>10}  {'0.00 pp':>10}",
        f"  {'LogReg 7 LAN feat (best prev)':<35}  {'54.24%':>10}  {'+4.24 pp':>10}",
        f"  {'EEGNet 3ch no augment (prev)':<35}  {'53.89%':>10}  {'+3.89 pp':>10}",
        f"  {'LSTM 3ch (prev)':<35}  {'50.37%':>10}  {'+0.37 pp':>10}",
        f"  {'EEGNet 34ch advanced (this)':<35}  "
        f"{r['mean_acc']*100:>9.2f}%  "
        f"{(r['mean_acc']-CHANCE)*100:>+9.2f}pp",
        "",
        f"  {'Study':<35}  {'Accuracy':>10}  {'Adjusted':>10}",
        f"  {'-'*35}  {'-'*10}  {'-'*10}",
        f"  {'Tanaka (2019) MLP':<35}  {'57.7%':>10}  {'0.154':>10}",
        f"  {'SAE/LSTM paper':<35}  {'61.3%':>10}  {'0.226':>10}",
        f"  {'This study (EEGNet advanced)':<35}  "
        f"{r['mean_acc']*100:>9.2f}%  "
        f"{(r['mean_acc']-CHANCE)/(1-CHANCE):>10.3f}",
        "",
        sep,
    ]
    return "\n".join(lines)


# ==============================================================================
# BLOCK 9 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser(
        description="Advanced EEGNet — 34ch + augmentation + early stop + finetune"
    )
    p.add_argument("--epochs",       default=N_EPOCHS, type=int)
    p.add_argument("--patience",     default=PATIENCE, type=int)
    p.add_argument("--no-augment",   dest="augment",   action="store_false",
                   default=True)
    p.add_argument("--no-finetune",  dest="finetune",  action="store_false",
                   default=True)
    p.add_argument("--data-dir",     default=str(DATA_DIR))
    p.add_argument("--labeled-dir",  default=str(LABELED_DIR))
    p.add_argument("--pass-list",    default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",   default=str(OUT_DIR))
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
        print(f"\n  PyTorch {torch.__version__}  |  device: {device}")
        if device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("\n  ERROR: PyTorch not installed.")
        print("  Run: pip install torch --break-system-packages")
        sys.exit(1)

    print(f"\n{'='*70}")
    print(f"  ADVANCED EEGNET — 34 CHANNELS + AUGMENTATION + FINETUNE")
    print(f"{'='*70}")

    # Load pass subjects
    pass_path = Path(args.pass_list)
    subjects  = [l.strip() for l in pass_path.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]

    # Load raw EEG — all channels
    print(f"\n  Loading raw EEG (all channels)...")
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

    print(f"\n  Total: X{X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

    # Run advanced LOSO
    r = run_loso_advanced(
        X, y, groups,
        n_epochs      = args.epochs,
        patience      = args.patience,
        device        = device,
        do_augment    = args.augment,
        do_finetune   = args.finetune,
    )

    # Final summary
    print(f"\n{'='*70}")
    print(f"  FINAL RESULT")
    print(f"{'='*70}")
    print(f"  Mean balanced accuracy : {r['mean_acc']:.4f}  "
          f"({r['mean_acc']*100:.2f}%)")
    print(f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp")
    print(f"  Recall wf / syn        : "
          f"{r['recall_wf']*100:.1f}% / {r['recall_syn']*100:.1f}%")
    print(f"  vs LogReg best (54.24%): "
          f"{(r['mean_acc']-0.5424)*100:+.2f} pp")

    # Save
    report = build_report(r, args)
    print(f"\n{report}")
    (out_dir / "eegnet_advanced_results.txt").write_text(
        report, encoding="utf-8"
    )

    rows = []
    for subject, acc in zip(r["subjects"], r["fold_accs"]):
        rows.append({
            "subject":   subject,
            "accuracy":  round(acc, 4),
            "vs_chance": round(acc - CHANCE, 4),
            "expertise": EXPERTISE_MAP.get(subject, "unknown"),
        })
    pd.DataFrame(rows).to_csv(
        out_dir / "eegnet_advanced_per_subject.csv", index=False
    )

    print(f"  [SAVED] eegnet_advanced_results.txt")
    print(f"  [SAVED] eegnet_advanced_per_subject.csv")


if __name__ == "__main__":
    main()