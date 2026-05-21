import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

BASE_DIR     = Path("/project/srnepal/eeg-code-reading-difficulty")
FEATURES_DIR = BASE_DIR / "outputs" / "features_extended"

# load existing 10-feature matrix
X    = np.load(FEATURES_DIR / "X_features.npy")
y    = np.load(FEATURES_DIR / "y_labels.npy")
meta = pd.read_csv(FEATURES_DIR / "trial_metadata.csv")

# filter to binary only — drop semantic (label=1)
mask   = (y == 0) | (y == 2)
X      = X[mask]
y      = y[mask]
meta   = meta[mask].reset_index(drop=True)
groups = meta["subject"].values

# remap: 0=well_formed stays 0, 2=syntactic becomes 1
y = np.where(y == 2, 1, 0).astype(np.int32)

print(f"X shape: {X.shape}  wf={(y==0).sum()}  syn={(y==1).sum()}")

# LOSO
fold_accs = []
all_true, all_pred = [], []
for subj in sorted(np.unique(groups)):
    test  = groups == subj
    train = ~test
    sc    = StandardScaler()
    Xtr   = sc.fit_transform(X[train])
    Xte   = sc.transform(X[test])
    clf   = LogisticRegression(max_iter=2000, class_weight="balanced",
                               solver="lbfgs", random_state=42)
    clf.fit(Xtr, y[train])
    preds = clf.predict(Xte)
    fold_accs.append(balanced_accuracy_score(y[test], preds))
    all_true.extend(y[test].tolist())
    all_pred.extend(preds.tolist())

mean_acc = np.mean(fold_accs)
cm = confusion_matrix(all_true, all_pred, labels=[0,1])

print(f"\nBinary LOSO — 10 original features:")
print(f"  Mean balanced accuracy : {mean_acc:.4f}  ({mean_acc*100:.2f}%)")
print(f"  Above chance by        : {(mean_acc-0.5)*100:+.2f} pp")
print(f"  Recall well_formed     : {cm[0,0]/cm[0].sum()*100:.1f}%")
print(f"  Recall syntactic       : {cm[1,1]/cm[1].sum()*100:.1f}%")
print(f"\n  Comparison:")
print(f"    10-feature 3-class   : 36.14%  chance=33.33%")
print(f"    7-feature binary     : 54.24%  chance=50.00%")
print(f"    10-feature binary    : {mean_acc*100:.2f}%  chance=50.00%")