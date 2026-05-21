#!/usr/bin/env python3
"""
15_eegnet_channel_attention.py

EEGNET WITH CHANNEL ATTENTION
==============================
Adds a learned channel attention layer to EEGNet so the model
can weight electrodes differently. After training, we inspect
which channels got the highest attention weights.

If the model attends most to F3, FC1, Fz — this independently
confirms the LAN finding from our ERP analysis.

Binary: syntactically_invalid vs well_formed  |  chance=50%

USAGE:
  python 15_eegnet_channel_attention.py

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
OUT_DIR     = BASE_DIR / "outputs" / "eegnet_attention"

# ── SETTINGS ──────────────────────────────────────────────────────────────────
TMIN, TMAX   = -0.1, 0.8
BASELINE     = (-0.1, 0.0)
BINARY_CONDS = ["well_formed", "syntactically_invalid"]
LABEL_MAP    = {"well_formed": 0, "syntactically_invalid": 1}
CHANCE       = 0.50
N_EPOCHS     = 100
PATIENCE     = 20
BATCH_SIZE   = 32
LR           = 1e-3

# LAN electrodes — we expect attention to be highest here
LAN_ELECTRODES = ["F3", "FC1", "Fz"]


# ==============================================================================
# DATA LOADER
# ==============================================================================
def load_subject(subject, data_dir, labeled_dir):
    import mne
    mne.set_log_level("ERROR")
    sets = list((data_dir / subject / "eeg").glob("*.set"))
    csv  = labeled_dir / f"{subject}_labeled_trial_table.csv"
    if not sets or not csv.exists():
        return None, None
    try:
        ep  = mne.read_epochs_eeglab(str(sets[0]), verbose=False)
        ep  = ep.crop(TMIN, TMAX).apply_baseline(BASELINE, verbose=False)
        eeg = ep.get_data() * 1e6
        ch  = ep.ch_names

        df = pd.read_csv(csv)
        df = df[df["condition"].isin(BINARY_CONDS)].reset_index(drop=True)

        X_rows, y_rows = [], []
        for _, row in df.iterrows():
            idx = int(row["epoch2_id"])
            if idx >= eeg.shape[0]:
                continue
            X_rows.append(eeg[idx])
            y_rows.append(LABEL_MAP[row["condition"]])

        if not X_rows:
            return None, None

        return (np.array(X_rows, dtype=np.float32),
                np.array(y_rows, dtype=np.int64)), ch

    except Exception as e:
        print(f"    ERROR {subject}: {e}")
        return None, None


# ==============================================================================
# EEGNET WITH CHANNEL ATTENTION
# ==============================================================================
def build_eegnet_attention(n_ch, n_times):
    """
    EEGNet with a channel attention layer inserted before block1.

    Channel attention:
      - learns one scalar weight per electrode (n_ch weights)
      - applies softmax so weights sum to 1
      - multiplies each channel by its weight before spatial filtering
      - after training: inspect weights to see which channels mattered

    Everything else is standard EEGNet.
    """
    import torch
    import torch.nn as nn

    class ChannelAttention(nn.Module):
        def __init__(self, n_channels):
            super().__init__()
            # one learnable weight per channel
            self.weights = nn.Parameter(torch.ones(n_channels))

        def forward(self, x):
            # x: (batch, n_channels, n_times)
            # apply softmax so weights sum to 1 across channels
            w = torch.softmax(self.weights, dim=0)
            # multiply each channel by its weight
            return x * w.unsqueeze(0).unsqueeze(-1)

        def get_attention_weights(self):
            import torch
            w = torch.softmax(self.weights, dim=0)
            return w.detach().cpu().numpy()

    class EEGNetAttention(nn.Module):
        def __init__(self):
            super().__init__()
            F1, D  = 8, 2
            F2     = F1 * D
            kl     = n_times // 2

            # channel attention layer — learns which electrodes matter
            self.channel_attention = ChannelAttention(n_ch)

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
            # x: (batch, n_channels, n_times)
            x = self.channel_attention(x)   # weight channels
            x = x.unsqueeze(1)             # → (batch, 1, n_ch, n_times)
            x = self.block2(self.block1(x))
            return self.classifier(x.view(x.size(0), -1))

    return EEGNetAttention()


# ==============================================================================
# TRAIN WITH EARLY STOPPING
# ==============================================================================
def train_model(model, X_train, y_train, X_val, y_val, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    model  = model.to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    crit   = nn.CrossEntropyLoss()

    # normalize
    mean  = X_train.mean(axis=0, keepdims=True)
    std   = X_train.std(axis=0,  keepdims=True) + 1e-8
    Xtr_n = (X_train - mean) / std
    Xvl_n = (X_val   - mean) / std

    # augment — gaussian noise
    noise = np.random.randn(*Xtr_n.shape).astype(np.float32)
    noise *= Xtr_n.std() * 0.1
    Xtr_a = np.concatenate([Xtr_n, Xtr_n + noise])
    ytr_a = np.concatenate([y_train, y_train])

    ds = TensorDataset(torch.tensor(Xtr_a), torch.tensor(ytr_a))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    Xvl_t = torch.tensor(Xvl_n).to(device)

    best_acc   = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_imp     = 0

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
            preds = model(Xvl_t).argmax(1).cpu().numpy()
        acc = balanced_accuracy_score(y_val, preds)

        if acc > best_acc:
            best_acc   = acc
            best_state = copy.deepcopy(model.state_dict())
            no_imp     = 0
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, mean, std


# ==============================================================================
# LOSO WITH ATTENTION TRACKING
# ==============================================================================
def run_loso_attention(X, y, groups, ch_names, device):
    """
    LOSO classification with EEGNet+attention.
    Also collects attention weights from each fold to show
    which channels the model attended to most.
    """
    subjects    = sorted(np.unique(groups))
    n_ch        = X.shape[1]
    n_times     = X.shape[2]

    fold_accs   = []
    all_true    = []
    all_pred    = []
    # accumulate attention weights across folds
    attention_matrix = np.zeros((len(subjects), n_ch))

    print(f"\n  LOSO with channel attention ({len(subjects)} subjects)...")

    for i, subj in enumerate(subjects, 1):
        import torch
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
                test_size=0.15, stratify=y_tr_all, random_state=42)
        except Exception:
            X_tr, X_vl = X_tr_all, X_tr_all[:8]
            y_tr, y_vl = y_tr_all, y_tr_all[:8]

        # build and train model
        torch.manual_seed(42)
        model = build_eegnet_attention(n_ch, n_times)
        model, mean, std = train_model(
            model, X_tr, y_tr, X_vl, y_vl, device
        )

        # predict
        model.eval()
        X_te_n = (X_te - mean) / std
        X_te_t = torch.tensor(X_te_n).to(device)
        with torch.no_grad():
            preds = model(X_te_t).argmax(1).cpu().numpy()

        acc = balanced_accuracy_score(y_te, preds)
        fold_accs.append(acc)
        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        # save attention weights for this fold
        attn = model.channel_attention.get_attention_weights()
        attention_matrix[i-1] = attn

        if i % 5 == 0 or i == len(subjects):
            print(f"  [{i:>2}/{len(subjects)}]  acc={acc:.4f}  "
                  f"mean={np.mean(fold_accs):.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))

    cm         = confusion_matrix(all_true, all_pred, labels=[0,1])
    recall_wf  = cm[0,0] / cm[0].sum() if cm[0].sum() > 0 else 0
    recall_syn = cm[1,1] / cm[1].sum() if cm[1].sum() > 0 else 0
    n_above    = sum(a > CHANCE for a in fold_accs)

    # average attention weights across all folds
    mean_attention = attention_matrix.mean(axis=0)

    # rank channels by attention
    ranked_idx = np.argsort(mean_attention)[::-1]
    ranked_channels = [(ch_names[i], float(mean_attention[i]))
                       for i in ranked_idx]

    return dict(
        mean_acc       = mean_acc,
        std_acc        = std_acc,
        recall_wf      = recall_wf,
        recall_syn     = recall_syn,
        n_above        = n_above,
        n_subjects     = len(subjects),
        fold_accs      = fold_accs,
        mean_attention = mean_attention,
        ranked_channels= ranked_channels,
        subjects       = subjects,
    )


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n  PyTorch {torch.__version__}  |  device: {device}")
    except ImportError:
        print("ERROR: pip install torch")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pass_path = BATCH_DIR / "pass_subjects.txt"
    subjects  = [l.strip() for l in pass_path.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]

    print(f"\n  Loading data for {len(subjects)} subjects...")
    X_list, y_list, g_list = [], [], []
    ch_names_global = None

    for i, subj in enumerate(subjects, 1):
        print(f"  [{i:>2}/{len(subjects)}] {subj}...", end=" ", flush=True)
        result, ch = load_subject(subj, DATA_DIR, LABELED_DIR)
        if result is None:
            print("SKIP"); continue
        X_sub, y_sub = result
        if ch_names_global is None:
            ch_names_global = ch
        X_list.append(X_sub)
        y_list.append(y_sub)
        g_list.extend([subj] * len(y_sub))
        print(f"OK  {X_sub.shape}")

    X      = np.vstack(X_list)
    y      = np.concatenate(y_list)
    groups = np.array(g_list)

    print(f"\n  Total: X{X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

    # run LOSO with attention
    r = run_loso_attention(X, y, groups, ch_names_global, device)

    # ── RESULTS ───────────────────────────────────────────────────────────────
    sep  = "=" * 65
    dash = "-" * 65

    print(f"\n{sep}")
    print(f"  EEGNET WITH CHANNEL ATTENTION — RESULTS")
    print(f"{sep}")
    print(f"  Mean balanced accuracy : {r['mean_acc']:.4f}  "
          f"({r['mean_acc']*100:.2f}%)")
    print(f"  Std across subjects    : {r['std_acc']:.4f}")
    print(f"  Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp")
    print(f"  Subjects > chance      : {r['n_above']}/{r['n_subjects']}")
    print(f"  Recall wf / syn        : "
          f"{r['recall_wf']*100:.1f}% / {r['recall_syn']*100:.1f}%")

    print(f"\n  COMPARISON:")
    print(f"    LogReg 7 LAN feat    : 54.24%")
    print(f"    EEGNet 34ch advanced : 54.85%")
    print(f"    EEGNet + attention   : {r['mean_acc']*100:.2f}%")

    # ── CHANNEL ATTENTION RANKING ──────────────────────────────────────────────
    print(f"\n{dash}")
    print(f"  CHANNEL ATTENTION WEIGHTS (averaged across 54 folds)")
    print(f"  Higher weight = model relied on this electrode more")
    print(f"{dash}")
    print(f"  Rank  Channel    Weight    LAN?")
    print(f"  {'─'*40}")

    lan_set = set(LAN_ELECTRODES)
    for rank, (ch, w) in enumerate(r["ranked_channels"][:15], 1):
        lan_flag = " ← LAN ★" if ch in lan_set else ""
        print(f"  {rank:>4}  {ch:<10} {w:.5f} {lan_flag}")

    print(f"\n  LAN electrode attention weights:")
    for ch in LAN_ELECTRODES:
        w = dict(r["ranked_channels"]).get(ch, 0.0)
        rank = next((i+1 for i, (c, _) in enumerate(r["ranked_channels"])
                     if c == ch), "?")
        print(f"    {ch:<6}  weight={w:.5f}  rank={rank}/{r['n_subjects']}")

    # ── SAVE ──────────────────────────────────────────────────────────────────
    lines = [
        "EEGNET WITH CHANNEL ATTENTION RESULTS",
        sep,
        f"Mean balanced accuracy : {r['mean_acc']:.4f} ({r['mean_acc']*100:.2f}%)",
        f"Std across subjects    : {r['std_acc']:.4f}",
        f"Above chance by        : {(r['mean_acc']-CHANCE)*100:+.2f} pp",
        f"Subjects > chance      : {r['n_above']}/{r['n_subjects']}",
        f"Recall well_formed     : {r['recall_wf']*100:.1f}%",
        f"Recall syntactic       : {r['recall_syn']*100:.1f}%",
        "",
        "COMPARISON:",
        f"  LogReg 7 LAN feat    : 54.24%",
        f"  EEGNet 34ch advanced : 54.85%",
        f"  EEGNet + attention   : {r['mean_acc']*100:.2f}%",
        "",
        "CHANNEL ATTENTION RANKING (top 15):",
        "Rank  Channel    Weight",
    ]
    for rank, (ch, w) in enumerate(r["ranked_channels"][:15], 1):
        lan_flag = " LAN" if ch in lan_set else ""
        lines.append(f"{rank:>4}  {ch:<10} {w:.5f}{lan_flag}")

    (OUT_DIR / "attention_results.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    # save attention weights CSV
    attn_df = pd.DataFrame({
        "channel": ch_names_global,
        "attention_weight": r["mean_attention"],
        "is_lan": [c in lan_set for c in ch_names_global],
    }).sort_values("attention_weight", ascending=False)
    attn_df.to_csv(OUT_DIR / "channel_attention_weights.csv", index=False)

    # save per-subject accuracy
    pd.DataFrame([
        {"subject": s, "accuracy": round(a, 4),
         "vs_chance": round(a - CHANCE, 4)}
        for s, a in zip(r["subjects"], r["fold_accs"])
    ]).to_csv(OUT_DIR / "attention_per_subject.csv", index=False)

    print(f"\n  [SAVED] attention_results.txt")
    print(f"  [SAVED] channel_attention_weights.csv")
    print(f"  [SAVED] attention_per_subject.csv")
    print(f"\n  KEY QUESTION: did F3, FC1, Fz appear in top 5 channels?")
    top5 = [ch for ch, _ in r["ranked_channels"][:5]]
    lan_in_top5 = [c for c in LAN_ELECTRODES if c in top5]
    if lan_in_top5:
        print(f"  YES → {lan_in_top5} in top 5 — LAN confirmed by attention ★")
    else:
        print(f"  NO  → LAN electrodes not in top 5")
        print(f"  This means EEGNet found signal elsewhere too")


if __name__ == "__main__":
    main()