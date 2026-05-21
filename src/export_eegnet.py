#!/usr/bin/env python3
"""
16_expert_only_eegnet.py

EXPERT-ONLY EEGNET — BEST MODEL FROM SCRIPT 13
================================================
Runs the single best-performing model (EEGNet 34ch + augmentation
+ early stopping + finetune) on expert subjects only.

WHY EXPERT ONLY:
  Expert LAN effect: d=0.645  (stronger signal)
  Full group LAN:    d=0.515  (weaker signal)
  25% stronger signal may push accuracy above 54.85%

MODELS INCLUDED:
  ✓ EEGNet 34ch + augmentation + early stopping + finetune  ← script 13 best
  ✗ LSTM          excluded — got 50.37% (near chance)
  ✗ EEGNet+attention excluded — got 54.26% (worse than base EEGNet)
  ✗ 3ch EEGNet    excluded — got 53.89% (worse than 34ch)

ALSO RUNS:
  Temporal crop version — input cropped to 0-600ms instead of 800ms
  LAN signal peaks at 250-450ms so removing 600-800ms reduces noise

EXPERT SUBJECTS (31 of 54 PASS):
  sub-008 sub-011 sub-012 sub-013 sub-015 sub-016 sub-017 sub-021
  sub-023 sub-024 sub-030 sub-031 sub-032 sub-033 sub-034 sub-035
  sub-039 sub-040 sub-041 sub-042 sub-045 sub-046 sub-047 sub-048
  sub-050 sub-051 sub-053 sub-055 sub-057 sub-058 sub-061

BINARY PROBLEM:
  well_formed vs syntactically_invalid  |  chance=50%

USAGE:
  python 16_expert_only_eegnet.py

  # skip temporal crop version (faster)
  python 16_expert_only_eegnet.py --no-crop

  # fewer epochs for quick test
  python 16_expert_only_eegnet.py --epochs 30 --patience 10

REQUIRES:
  pip install torch numpy pandas scikit-learn mne
"""

from __future__ import annotations
import copy, sys, warnings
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
OUT_DIR     = BASE_DIR / "outputs" / "expert_only_eegnet"

# ── SETTINGS ──────────────────────────────────────────────────────────────────
TMIN, TMAX      = -0.1, 0.8
TMAX_CROP       = 0.6          # temporal crop version
BASELINE        = (-0.1, 0.0)
BINARY_CONDS    = ["well_formed", "syntactically_invalid"]
LABEL_MAP       = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE          = 0.50

# Training — same as script 13 which gave best result 54.85%
N_EPOCHS        = 150
PATIENCE        = 20
BATCH_SIZE      = 32
LR              = 1e-3
FINETUNE_LR     = 1e-4
FINETUNE_EPOCHS = 15
VAL_SIZE        = 0.15
N_AUG_COPIES    = 2

# Expert subjects confirmed from participants.tsv
EXPERT_SUBJECTS = {
    "sub-008","sub-011","sub-012","sub-013","sub-015","sub-016",
    "sub-017","sub-021","sub-023","sub-024","sub-030","sub-031",
    "sub-032","sub-033","sub-034","sub-035","sub-039","sub-040",
    "sub-041","sub-042","sub-045","sub-046","sub-047","sub-048",
    "sub-050","sub-051","sub-053","sub-055","sub-057","sub-058",
    "sub-061",
}

# Previous results for comparison
PREV_RESULTS = {
    "Chance (binary)":           0.5000,
    "LogReg 7 LAN feat (all)":   0.5424,
    "EEGNet 34ch adv (all 54)":  0.5485,
    "Binary expert LogReg":      0.5476,
}


# ==============================================================================
# BLOCK 1 — DATA LOADER
# ==============================================================================

def load_subject(subject, data_dir, labeled_dir, tmax=0.8):
    import mne
    mne.set_log_level("ERROR")

    sets = list((data_dir / subject / "eeg").glob("*.set"))
    csv  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not sets or not csv.exists():
        return None

    try:
        ep  = mne.read_epochs_eeglab(str(sets[0]), verbose=False)
        ep  = ep.crop(TMIN, tmax).apply_baseline(BASELINE, verbose=False)
        eeg = ep.get_data() * 1e6  # (n_epochs, 34, n_times)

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


# ==============================================================================
# BLOCK 2 — DATA AUGMENTATION (same as script 13)
# ==============================================================================

def augment_data(X, y, n_copies=N_AUG_COPIES):
    """
    Three augmentation strategies:
    1. Gaussian noise (10% of signal std)
    2. Time shift (±3 samples)
    3. Mixup (blend same-class pairs, alpha=0.2)
    """
    X_out, y_out = [X], [y]
    std = X.std()

    for _ in range(n_copies):
        # 1. Gaussian noise
        X_out.append(X + np.random.randn(*X.shape).astype(np.float32) * std * 0.1)
        y_out.append(y)

        # 2. Time shift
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
        X_out.append(Xs)
        y_out.append(y)

        # 3. Mixup
        lam  = np.random.beta(0.2, 0.2)
        idx  = np.random.permutation(len(X))
        same = (y == y[idx])
        Xm   = np.where(same[:, None, None],
                        lam * X + (1 - lam) * X[idx], X).astype(np.float32)
        X_out.append(Xm)
        y_out.append(y)

    X_cat = np.concatenate(X_out)
    y_cat = np.concatenate(y_out)
    perm  = np.random.permutation(len(X_cat))
    return X_cat[perm], y_cat[perm]


# ==============================================================================
# BLOCK 3 — EEGNET (same architecture as script 13)
# ==============================================================================

def build_eegnet(n_ch, n_times):
    import torch
    import torch.nn as nn

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            F1, D  = 8, 2
            F2     = F1 * D
            kl     = n_times // 2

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
# BLOCK 4 — TRAIN WITH EARLY STOPPING (same as script 13)
# ==============================================================================

def train_with_early_stopping(model, X_tr, y_tr, X_vl, y_vl,
                               device, augment=True):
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

    mean = Xa.mean(axis=0, keepdims=True)
    std  = Xa.std(axis=0,  keepdims=True) + 1e-8
    Xa_n = (Xa  - mean) / std
    Xv_n = (X_vl - mean) / std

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
# BLOCK 5 — FINETUNE ON TEST SUBJECT (same as script 13)
# ==============================================================================

def finetune(model, X_ft, y_ft, mean, std, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model = copy.deepcopy(model).to(device)

    # freeze block1, finetune block2 + classifier
    for p in model.block1.parameters():
        p.requires_grad = False

    opt  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FINETUNE_LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    Xft_n = (X_ft - mean) / std
    ds    = TensorDataset(torch.tensor(Xft_n), torch.tensor(y_ft))
    dl    = DataLoader(ds, batch_size=min(16, len(X_ft)), shuffle=True)

    model.train()
    for _ in range(FINETUNE_EPOCHS):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    for p in model.parameters():
        p.requires_grad = True

    return model


# ==============================================================================
# BLOCK 6 — LOSO RUNNER
# ==============================================================================

def run_loso(X, y, groups, label, device):
    import torch

    subjects   = sorted(np.unique(groups))
    n_ch       = X.shape[1]
    n_times    = X.shape[2]
    fold_accs  = []
    all_true, all_pred = [], []

    print(f"\n  [{label}] LOSO ({len(subjects)} subjects, "
          f"{n_ch}ch × {n_times}t)...")

    for i, subj in enumerate(subjects, 1):
        test  = groups == subj
        train = ~test

        X_tr_all = X[train]
        y_tr_all = y[train]
        X_te     = X[test]
        y_te     = y[test]

        # train/val split
        try:
            X_tr, X_vl, y_tr, y_vl = train_test_split(
                X_tr_all, y_tr_all,
                test_size=VAL_SIZE,
                stratify=y_tr_all,
                random_state=42)
        except Exception:
            X_tr, X_vl = X_tr_all, X_tr_all[:8]
            y_tr, y_vl = y_tr_all, y_tr_all[:8]

        # build and train
        torch.manual_seed(42)
        model = build_eegnet(n_ch, n_times)
        model, mean, std, best_val = train_with_early_stopping(
            model, X_tr, y_tr, X_vl, y_vl, device, augment=True)

        # finetune on 10% of test subject
        n_ft  = max(4, int(len(X_te) * 0.10))
        ft_idx  = np.random.choice(len(X_te), n_ft, replace=False)
        te_idx  = np.setdiff1d(np.arange(len(X_te)), ft_idx)
        if len(te_idx) == 0:
            te_idx = np.arange(len(X_te))

        model = finetune(model, X_te[ft_idx], y_te[ft_idx], mean, std, device)

        # predict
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
    recall_wf  = cm[0,0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1,1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    return dict(
        label      = label,
        mean_acc   = mean_acc,
        std_acc    = std_acc,
        recall_wf  = recall_wf,
        recall_syn = recall_syn,
        n_above    = n_above,
        n_subjects = len(subjects),
        n_trials   = len(all_true),
        fold_accs  = fold_accs,
        subjects   = subjects,
    )


# ==============================================================================
# BLOCK 7 — REPORT
# ==============================================================================

def print_result(r):
    print(f"\n  {'─'*55}")
    print(f"  {r['label']}")
    print(f"  {'─'*55}")
    print(f"  Mean balanced accuracy : {r['mean_acc']:.4f}  "
          f"({r['mean_acc']*100:.2f}%)")
    print(f"  Std across subjects    : {r['std_acc']:.4f}")
    print(f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp")
    print(f"  Subjects > chance      : {r['n_above']}/{r['n_subjects']}")
    print(f"  Recall wf / syn        : "
          f"{r['recall_wf']*100:.1f}% / {r['recall_syn']*100:.1f}%")


def build_report(results):
    sep  = "=" * 65
    dash = "-" * 65
    lines = [
        sep,
        "EXPERT-ONLY EEGNET — FINAL RESULTS",
        "Binary: syntactically_invalid vs well_formed  |  chance=50%",
        "Model: EEGNet 34ch + augmentation + early stopping + finetune",
        "Expert subjects: 31 of 54 PASS  (LAN d=0.645 vs d=0.515 full)",
        sep, "",
        dash,
        f"  {'Method':<38}  {'Accuracy':>10}  {'vs_chance':>10}",
        f"  {'-'*38}  {'-'*10}  {'-'*10}",
        f"  {'Chance baseline':<38}  {'50.00%':>10}  {'0.00 pp':>10}",
    ]

    # previous results
    for name, acc in PREV_RESULTS.items():
        lines.append(
            f"  {name:<38}  {acc*100:>9.2f}%  "
            f"{(acc-CHANCE)*100:>+9.2f}pp"
        )

    lines.append(dash)

    # new results
    for r in results:
        adj = (r["mean_acc"] - CHANCE) / (1 - CHANCE)
        lines.append(
            f"  {r['label']:<38}  {r['mean_acc']*100:>9.2f}%  "
            f"{(r['mean_acc']-CHANCE)*100:>+9.2f}pp"
        )
        lines.append(
            f"    recall wf={r['recall_wf']*100:.1f}%  "
            f"syn={r['recall_syn']*100:.1f}%  "
            f"adjusted={adj:.3f}  "
            f"subj>{CHANCE:.0%}: {r['n_above']}/{r['n_subjects']}"
        )

    lines += [
        "",
        dash,
        "LITERATURE COMPARISON",
        dash,
        f"  {'Tanaka (2019) MLP':<38}  {'57.7%':>10}  {'0.154':>10}",
        f"  {'SAE/LSTM paper':<38}  {'61.3%':>10}  {'0.226':>10}",
        sep,
    ]

    return "\n".join(lines)


# ==============================================================================
# BLOCK 8 — MAIN
# ==============================================================================

def build_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Expert-only EEGNet — best model from script 13"
    )
    p.add_argument("--no-crop",  dest="crop",
                   action="store_false", default=True,
                   help="Skip temporal crop version (0-600ms)")
    p.add_argument("--epochs",   default=N_EPOCHS,  type=int)
    p.add_argument("--patience", default=PATIENCE,  type=int)
    p.add_argument("--data-dir",    default=str(DATA_DIR))
    p.add_argument("--labeled-dir", default=str(LABELED_DIR))
    p.add_argument("--pass-list",   default=str(BATCH_DIR/"pass_subjects.txt"))
    p.add_argument("--output-dir",  default=str(OUT_DIR))
    return p.parse_args()


def main():
    args        = build_args()
    data_dir    = Path(args.data_dir)
    labeled_dir = Path(args.labeled_dir)
    out_dir     = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # check pytorch
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  PyTorch {torch.__version__}  |  device: {device}")
        if device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("ERROR: pip install torch"); sys.exit(1)

    print(f"\n{'='*65}")
    print(f"  EXPERT-ONLY EEGNET ADVANCED")
    print(f"{'='*65}")
    print(f"  Expert subjects : {len(EXPERT_SUBJECTS)}")
    print(f"  Model           : EEGNet 34ch + aug + early stop + finetune")
    print(f"  Epochs          : {args.epochs}  Patience: {args.patience}")
    print(f"  Temporal crop   : {'yes (0-600ms) + full (0-800ms)' if args.crop else 'no (0-800ms only)'}")

    # load pass subjects — filter to experts
    pass_path = Path(args.pass_list)
    all_subjects = [l.strip() for l in pass_path.read_text().splitlines()
                    if l.strip() and not l.startswith("#")]
    expert_subjects = [s for s in all_subjects if s in EXPERT_SUBJECTS]

    print(f"\n  Expert PASS subjects: {len(expert_subjects)}")
    print(f"  {expert_subjects}")

    results = []

    # ── RUN 1: full epoch 0-800ms ─────────────────────────────────────────────
    print(f"\n  Loading expert EEG (0-800ms)...")
    X_list, y_list, g_list = [], [], []
    for i, subj in enumerate(expert_subjects, 1):
        print(f"  [{i:>2}/{len(expert_subjects)}] {subj}...", end=" ", flush=True)
        res = load_subject(subj, data_dir, labeled_dir, tmax=0.8)
        if res is None:
            print("SKIP"); continue
        X_sub, y_sub = res
        X_list.append(X_sub); y_list.append(y_sub)
        g_list.extend([subj] * len(y_sub))
        print(f"OK  {X_sub.shape}")

    X      = np.vstack(X_list)
    y      = np.concatenate(y_list)
    groups = np.array(g_list)
    print(f"\n  Expert data: X{X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

    r1 = run_loso(X, y, groups, "Expert EEGNet 34ch 0-800ms", device)
    print_result(r1)
    results.append(r1)

    # ── RUN 2: temporal crop 0-600ms ─────────────────────────────────────────
    if args.crop:
        print(f"\n  Loading expert EEG (0-600ms temporal crop)...")
        X_list2, y_list2, g_list2 = [], [], []
        for i, subj in enumerate(expert_subjects, 1):
            print(f"  [{i:>2}/{len(expert_subjects)}] {subj}...",
                  end=" ", flush=True)
            res = load_subject(subj, data_dir, labeled_dir, tmax=TMAX_CROP)
            if res is None:
                print("SKIP"); continue
            X_sub, y_sub = res
            X_list2.append(X_sub); y_list2.append(y_sub)
            g_list2.extend([subj] * len(y_sub))
            print(f"OK  {X_sub.shape}")

        X2      = np.vstack(X_list2)
        y2      = np.concatenate(y_list2)
        groups2 = np.array(g_list2)
        print(f"\n  Expert data (cropped): X{X2.shape}")

        r2 = run_loso(X2, y2, groups2,
                      "Expert EEGNet 34ch 0-600ms crop", device)
        print_result(r2)
        results.append(r2)

    # ── FINAL REPORT ──────────────────────────────────────────────────────────
    report = build_report(results)
    print(f"\n{report}")

    # save
    (out_dir / "expert_results.txt").write_text(report, encoding="utf-8")

    rows = []
    for r in results:
        for subj, acc in zip(r["subjects"], r["fold_accs"]):
            rows.append({
                "model":    r["label"],
                "subject":  subj,
                "accuracy": round(acc, 4),
                "vs_chance":round(acc - CHANCE, 4),
            })
    pd.DataFrame(rows).to_csv(out_dir / "expert_per_subject.csv", index=False)

    print(f"\n  [SAVED] expert_results.txt")
    print(f"  [SAVED] expert_per_subject.csv")

    # final verdict
    best = max(results, key=lambda r: r["mean_acc"])
    print(f"\n  BEST RESULT: {best['label']}")
    print(f"  {best['mean_acc']*100:.2f}% vs previous best 54.85%")
    print(f"  Improvement: {(best['mean_acc']-0.5485)*100:+.2f} pp")


if __name__ == "__main__":
    main()