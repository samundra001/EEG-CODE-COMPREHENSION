#!/usr/bin/env python3
"""
18_shallowconv_temporal_crop.py

SHALLOWCONVNET + TEMPORAL CROP COMPARISON
==========================================
Two quick experiments to try before the meeting:

  1. ShallowConvNet — simpler alternative to EEGNet
     Single temporal conv + spatial conv + squaring nonlinearity
     Fewer parameters = potentially better generalisation with small data

  2. EEGNet with 0-450ms temporal crop
     Cut signal to LAN window only (250-450ms is the core signal)
     Removes post-LAN noise from 450-800ms
     Previous: 0-600ms crop on experts gave 54.19%
     This: 0-450ms crop on ALL 54 subjects

Both use:
  - All 34 channels
  - Binary: syntactic vs well-formed (chance=50%)
  - LOSO cross-validation
  - Same augmentation + early stopping + finetune as script 13

PREVIOUS RESULTS FOR COMPARISON:
  LogReg 7 LAN feat (all 54)      54.24%
  EEGNet 34ch advanced (all 54)   54.85%   ← current best
  Expert EEGNet 0-600ms           54.19%

USAGE:
  python 18_shallowconv_temporal_crop.py

  # run only ShallowConvNet
  python 18_shallowconv_temporal_crop.py --model shallow

  # run only temporal crop EEGNet
  python 18_shallowconv_temporal_crop.py --model crop

REQUIRES:
  pip install torch numpy pandas scikit-learn mne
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
BASE_DIR    = Path(__file__).parent.parent
DATA_DIR    = BASE_DIR / "data"
LABELED_DIR = BASE_DIR / "outputs" / "labeled"
BATCH_DIR   = BASE_DIR / "outputs" / "batch"
OUT_DIR     = BASE_DIR / "outputs" / "shallowconv_crop"

# ── SETTINGS ──────────────────────────────────────────────────────────────────
TMIN         = -0.1
BASELINE     = (-0.1, 0.0)
BINARY_CONDS = ["well_formed", "syntactically_invalid"]
LABEL_MAP    = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE       = 0.50

N_EPOCHS     = 150
PATIENCE     = 20
BATCH_SIZE   = 32
LR           = 1e-3
FINETUNE_LR  = 1e-4
FINETUNE_EP  = 15
VAL_SIZE     = 0.15
N_AUG        = 2

# Temporal crop settings
TMAX_FULL    = 0.800   # original full window
TMAX_LAN     = 0.450   # LAN window only — core signal is 250-450ms

# Previous best for comparison
PREV_BEST    = {"EEGNet 34ch advanced": 0.5485,
                "LogReg 7 LAN feat":    0.5424}


# ==============================================================================
# BLOCK 1 — DATA LOADER
# ==============================================================================

def load_subject(subject, data_dir, labeled_dir, tmax):
    import mne
    mne.set_log_level("ERROR")

    sets = list((data_dir / subject / "eeg").glob("*.set"))
    csv  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not sets or not csv.exists():
        return None
    try:
        ep  = mne.read_epochs_eeglab(str(sets[0]), verbose=False)
        ep  = ep.crop(TMIN, tmax).apply_baseline(BASELINE, verbose=False)
        eeg = ep.get_data() * 1e6

        df  = pd.read_csv(csv)
        df  = df[df["condition"].isin(BINARY_CONDS)].reset_index(drop=True)

        X_rows, y_rows = [], []
        for _, row in df.iterrows():
            idx = int(row["epoch2_id"])
            if idx >= eeg.shape[0]:
                continue
            X_rows.append(eeg[idx])
            y_rows.append(LABEL_MAP[row["condition"]])

        if not X_rows:
            return None

        return (np.array(X_rows, dtype=np.float32),
                np.array(y_rows, dtype=np.int64))

    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None


def load_all_subjects(subjects, data_dir, labeled_dir, tmax):
    X_list, y_list, g_list = [], [], []
    for i, subj in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subj}...", end=" ", flush=True)
        res = load_subject(subj, data_dir, labeled_dir, tmax)
        if res is None:
            print("SKIP"); continue
        X_sub, y_sub = res
        X_list.append(X_sub)
        y_list.append(y_sub)
        g_list.extend([subj] * len(y_sub))
        print(f"OK  {X_sub.shape}")

    X      = np.vstack(X_list)
    y      = np.concatenate(y_list)
    groups = np.array(g_list)
    return X, y, groups


# ==============================================================================
# BLOCK 2 — AUGMENTATION (same as script 13)
# ==============================================================================

def augment_data(X, y, n_copies=N_AUG):
    X_out, y_out = [X], [y]
    std = X.std()
    for _ in range(n_copies):
        X_out.append(X + np.random.randn(*X.shape).astype(np.float32) * std * 0.1)
        y_out.append(y)
        shift = np.random.randint(-3, 4)
        if shift > 0:
            Xs = np.concatenate([
                np.zeros((X.shape[0], X.shape[1], shift), dtype=np.float32),
                X[:, :, :-shift]], axis=2)
        elif shift < 0:
            Xs = np.concatenate([
                X[:, :, -shift:],
                np.zeros((X.shape[0], X.shape[1], -shift), dtype=np.float32)
            ], axis=2)
        else:
            Xs = X.copy()
        X_out.append(Xs); y_out.append(y)
        lam  = np.random.beta(0.2, 0.2)
        idx  = np.random.permutation(len(X))
        same = (y == y[idx])
        Xm   = np.where(same[:, None, None],
                        lam * X + (1 - lam) * X[idx], X).astype(np.float32)
        X_out.append(Xm); y_out.append(y)
    X_cat = np.concatenate(X_out)
    y_cat = np.concatenate(y_out)
    perm  = np.random.permutation(len(X_cat))
    return X_cat[perm], y_cat[perm]


# ==============================================================================
# BLOCK 3 — EEGNET (same as script 13)
# ==============================================================================

def build_eegnet(n_ch, n_times):
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1, D = 8, 2
            F2    = F1 * D
            kl    = n_times // 2
            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, kl), padding=(0, kl//2), bias=False),
                nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F2, (n_ch, 1), groups=F1, bias=False),
                nn.BatchNorm2d(F2), nn.ELU(),
                nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(F2, F2, (1, 16), padding=(0, 8),
                          groups=F2, bias=False),
                nn.Conv2d(F2, F2, (1, 1), bias=False),
                nn.BatchNorm2d(F2), nn.ELU(),
                nn.AvgPool2d((1, 8)), nn.Dropout(0.5),
            )
            dummy = torch.zeros(1, 1, n_ch, n_times)
            self._flat = int(np.prod(self.block2(self.block1(dummy)).shape[1:]))
            self.classifier = nn.Linear(self._flat, 2)

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.block2(self.block1(x))
            return self.classifier(x.view(x.size(0), -1))

    return EEGNet()


# ==============================================================================
# BLOCK 4 — SHALLOWCONVNET
# ==============================================================================

def build_shallowconvnet(n_ch, n_times):
    """
    ShallowConvNet (Schirrmeister et al., 2017)
    Simpler than EEGNet — fewer layers, squaring nonlinearity.

    Architecture:
      1. Temporal convolution (40 filters, kernel=25)
         learns temporal patterns in the signal
      2. Spatial (depthwise) convolution across channels
         learns which electrode combinations matter
      3. Squaring nonlinearity + average pooling + log
         compresses temporal features
      4. Dropout + linear classifier

    Why potentially better than EEGNet for small datasets:
      Fewer parameters to learn → less overfitting risk
      Squaring nonlinearity is particularly good for ERP
      amplitude features (ERP = squared amplitude pattern)
    """
    import torch
    import torch.nn as nn

    class ShallowConvNet(nn.Module):
        def __init__(self):
            super().__init__()

            n_filters_time    = 40
            filter_time_size  = 25
            n_filters_spat    = 40

            # temporal convolution
            self.conv_time = nn.Conv2d(
                1, n_filters_time,
                (1, filter_time_size), bias=False
            )
            # spatial convolution
            self.conv_spat = nn.Conv2d(
                n_filters_time, n_filters_spat,
                (n_ch, 1), bias=False
            )
            self.bn = nn.BatchNorm2d(n_filters_spat, eps=1e-5, momentum=0.1)
            self.pool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
            self.drop = nn.Dropout(0.5)

            # compute flattened size
            dummy = torch.zeros(1, 1, n_ch, n_times)
            dummy = self.conv_time(dummy)
            dummy = self.conv_spat(dummy)
            dummy = dummy ** 2          # squaring
            dummy = self.pool(dummy)
            dummy = torch.log(torch.clamp(dummy, min=1e-6))  # log
            self._flat = int(np.prod(dummy.shape[1:]))

            self.classifier = nn.Linear(self._flat, 2)

        def forward(self, x):
            x = x.unsqueeze(1)         # (batch, 1, n_ch, n_times)
            x = self.conv_time(x)      # temporal filtering
            x = self.conv_spat(x)      # spatial filtering
            x = self.bn(x)
            x = x ** 2                 # squaring nonlinearity
            x = self.pool(x)           # pooling
            x = torch.log(torch.clamp(x, min=1e-6))  # log
            x = self.drop(x)
            return self.classifier(x.view(x.size(0), -1))

    return ShallowConvNet()


# ==============================================================================
# BLOCK 5 — TRAINING WITH EARLY STOPPING (same as script 13)
# ==============================================================================

def train_model(model, X_tr, y_tr, X_vl, y_vl, device, augment=True):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    crit  = nn.CrossEntropyLoss()

    if augment:
        Xa, ya = augment_data(X_tr, y_tr)
    else:
        Xa, ya = X_tr, y_tr

    mean  = Xa.mean(axis=0, keepdims=True)
    std   = Xa.std(axis=0,  keepdims=True) + 1e-8
    Xa_n  = (Xa  - mean) / std
    Xv_n  = (X_vl - mean) / std

    ds  = TensorDataset(torch.tensor(Xa_n), torch.tensor(ya))
    dl  = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    Xv_t = torch.tensor(Xv_n).to(device)

    best_acc, best_state, no_imp = 0.0, copy.deepcopy(model.state_dict()), 0

    for epoch in range(N_EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = model(Xv_t).argmax(1).cpu().numpy()
        acc = balanced_accuracy_score(y_vl, preds)

        if acc > best_acc:
            best_acc   = acc
            best_state = copy.deepcopy(model.state_dict())
            no_imp     = 0
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, mean, std, best_acc


# ==============================================================================
# BLOCK 6 — FINETUNE (same as script 13)
# ==============================================================================

def finetune(model, X_ft, y_ft, mean, std, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = copy.deepcopy(model).to(device)

    # freeze first conv layers, finetune classifier only
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False

    opt  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FINETUNE_LR)
    crit = nn.CrossEntropyLoss()

    Xft_n = (X_ft - mean) / std
    ds    = TensorDataset(torch.tensor(Xft_n), torch.tensor(y_ft))
    dl    = DataLoader(ds, batch_size=min(16, len(X_ft)), shuffle=True)

    model.train()
    for _ in range(FINETUNE_EP):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    for p in model.parameters():
        p.requires_grad = True

    return model


# ==============================================================================
# BLOCK 7 — LOSO RUNNER
# ==============================================================================

def run_loso(X, y, groups, model_fn, label, device):
    import torch

    subjects  = sorted(np.unique(groups))
    n_ch      = X.shape[1]
    n_times   = X.shape[2]
    fold_accs = []
    all_true, all_pred = [], []

    print(f"\n  [{label}] {len(subjects)} subjects  "
          f"{n_ch}ch × {n_times}t")

    for i, subj in enumerate(subjects, 1):
        test  = groups == subj
        train = ~test

        X_tr_all = X[train]
        y_tr_all = y[train]
        X_te     = X[test]
        y_te     = y[test]

        try:
            X_tr, X_vl, y_tr, y_vl = train_test_split(
                X_tr_all, y_tr_all,
                test_size=VAL_SIZE,
                stratify=y_tr_all,
                random_state=42)
        except Exception:
            X_tr, X_vl = X_tr_all, X_tr_all[:8]
            y_tr, y_vl = y_tr_all, y_tr_all[:8]

        torch.manual_seed(42)
        model = model_fn(n_ch, n_times)
        model, mean, std, best_val = train_model(
            model, X_tr, y_tr, X_vl, y_vl, device)

        # finetune on 10% of test subject
        n_ft   = max(4, int(len(X_te) * 0.10))
        ft_idx = np.random.choice(len(X_te), n_ft, replace=False)
        te_idx = np.setdiff1d(np.arange(len(X_te)), ft_idx)
        if len(te_idx) == 0:
            te_idx = np.arange(len(X_te))

        model = finetune(model, X_te[ft_idx], y_te[ft_idx], mean, std, device)

        model.eval()
        X_te_n = (X_te[te_idx] - mean) / std
        X_te_t = torch.tensor(X_te_n).to(device)
        with torch.no_grad():
            preds = model(X_te_t).argmax(1).cpu().numpy()

        acc = balanced_accuracy_score(y_te[te_idx], preds)
        fold_accs.append(acc)
        all_true.extend(y_te[te_idx].tolist())
        all_pred.extend(preds.tolist())

        if i % 5 == 0 or i == len(subjects):
            print(f"    [{i:>2}/{len(subjects)}]  "
                  f"acc={acc:.4f}  val={best_val:.4f}  "
                  f"mean={np.mean(fold_accs):.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))
    cm       = confusion_matrix(all_true, all_pred, labels=[0, 1])
    recall_wf  = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    return dict(
        label      = label,
        mean_acc   = mean_acc,
        std_acc    = std_acc,
        recall_wf  = recall_wf,
        recall_syn = recall_syn,
        n_above    = n_above,
        n_subjects = len(subjects),
        fold_accs  = fold_accs,
        subjects   = subjects,
    )


# ==============================================================================
# BLOCK 8 — REPORT
# ==============================================================================

def build_report(results):
    sep  = "=" * 65
    dash = "-" * 65
    lines = [
        sep,
        "SHALLOWCONVNET + TEMPORAL CROP — RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        sep, "",
        f"  {'Method':<38}  {'Accuracy':>10}  {'vs_chance':>10}",
        f"  {'─'*38}  {'─'*10}  {'─'*10}",
        f"  {'Chance baseline':<38}  {'50.00%':>10}  {'0.00 pp':>10}",
    ]

    for name, acc in PREV_BEST.items():
        lines.append(
            f"  {name:<38}  {acc*100:>9.2f}%  "
            f"{(acc-CHANCE)*100:>+9.2f}pp  (previous)"
        )
    lines.append(dash)

    best_acc = max(r["mean_acc"] for r in results)
    for r in results:
        marker = " ★" if r["mean_acc"] == best_acc else ""
        lines.append(
            f"  {r['label']:<38}  {r['mean_acc']*100:>9.2f}%  "
            f"{(r['mean_acc']-CHANCE)*100:>+9.2f}pp{marker}"
        )
        lines.append(
            f"    recall wf={r['recall_wf']*100:.1f}%  "
            f"syn={r['recall_syn']*100:.1f}%  "
            f"subj>{CHANCE:.0%}: {r['n_above']}/{r['n_subjects']}"
        )

    best_r = max(results, key=lambda r: r["mean_acc"])
    lines += [
        "",
        dash,
        f"  Best result  : {best_r['label']}  {best_r['mean_acc']*100:.2f}%",
        f"  vs EEGNet 34ch advanced (54.85%): "
        f"{(best_r['mean_acc']-0.5485)*100:+.2f} pp",
        sep,
    ]
    return "\n".join(lines)


# ==============================================================================
# BLOCK 9 — MAIN
# ==============================================================================

def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="both",
                   choices=["shallow", "crop", "both"])
    p.add_argument("--epochs",   default=N_EPOCHS, type=int)
    p.add_argument("--patience", default=PATIENCE, type=int)
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",
                   default=str(BATCH_DIR / "pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(OUT_DIR))
    return p.parse_args()


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  PyTorch {torch.__version__}  |  device: {device}")
        if device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("ERROR: pip install torch"); sys.exit(1)

    pass_path = Path(args.pass_list)
    subjects  = [l.strip() for l in pass_path.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]

    results = []

    # ── EXPERIMENT 1: ShallowConvNet (full 0-800ms) ───────────────────────────
    if args.model in ("shallow", "both"):
        print(f"\n{'='*65}")
        print(f"  EXPERIMENT 1: ShallowConvNet  (0-800ms, 34 channels)")
        print(f"{'='*65}")
        print(f"  Loading data (tmax=0.800)...")
        X, y, groups = load_all_subjects(
            subjects, data_dir, labeled_dir, tmax=TMAX_FULL)
        print(f"\n  X{X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

        r = run_loso(X, y, groups, build_shallowconvnet,
                     "ShallowConvNet 34ch 0-800ms", device)
        results.append(r)
        print(f"\n  ShallowConvNet result: {r['mean_acc']*100:.2f}%  "
              f"wf={r['recall_wf']*100:.1f}%  syn={r['recall_syn']*100:.1f}%")

    # ── EXPERIMENT 2: EEGNet with 0-450ms LAN crop ───────────────────────────
    if args.model in ("crop", "both"):
        print(f"\n{'='*65}")
        print(f"  EXPERIMENT 2: EEGNet  (0-450ms LAN crop, 34 channels)")
        print(f"  Rationale: LAN peaks 250-450ms — removing 450-800ms noise")
        print(f"{'='*65}")
        print(f"  Loading data (tmax=0.450)...")
        X2, y2, groups2 = load_all_subjects(
            subjects, data_dir, labeled_dir, tmax=TMAX_LAN)
        print(f"\n  X{X2.shape}  wf={(y2==0).sum()}  syn={(y2==1).sum()}")

        r2 = run_loso(X2, y2, groups2, build_eegnet,
                      "EEGNet 34ch 0-450ms crop", device)
        results.append(r2)
        print(f"\n  EEGNet crop result: {r2['mean_acc']*100:.2f}%  "
              f"wf={r2['recall_wf']*100:.1f}%  syn={r2['recall_syn']*100:.1f}%")

    # ── FINAL REPORT ──────────────────────────────────────────────────────────
    report = build_report(results)
    print(f"\n{report}")

    (out_dir / "shallowconv_crop_results.txt").write_text(
        report, encoding="utf-8")

    rows = []
    for r in results:
        for subj, acc in zip(r["subjects"], r["fold_accs"]):
            rows.append({"model": r["label"], "subject": subj,
                         "accuracy": round(acc, 4),
                         "vs_chance": round(acc - CHANCE, 4)})
    pd.DataFrame(rows).to_csv(
        out_dir / "shallowconv_crop_per_subject.csv", index=False)

    print(f"\n  [SAVED] shallowconv_crop_results.txt")
    print(f"\n  SUMMARY FOR MEETING:")
    print(f"  {'─'*50}")
    for r in results:
        diff = (r['mean_acc'] - 0.5485) * 100
        print(f"  {r['label']:<38}  {r['mean_acc']*100:.2f}%  "
              f"({diff:+.2f}pp vs EEGNet best)")
    print(f"  {'─'*50}")


if __name__ == "__main__":
    main()