import mne, pandas as pd, numpy as np
from pathlib import Path

mne.set_log_level("ERROR")

# use absolute paths — same ones your other scripts use
BASE_DIR    = Path("/project/srnepal/eeg-code-reading-difficulty")
data_dir    = BASE_DIR / "data"
labeled_dir = BASE_DIR / "outputs" / "labeled"

ep = mne.read_epochs_eeglab(
    str(next((data_dir / "sub-001" / "eeg").glob("*.set"))), verbose=False)
ep = ep.crop(-0.1, 0.8).apply_baseline((-0.1, 0.0), verbose=False)
eeg   = ep.get_data() * 1e6
times = ep.times

df = pd.read_csv(labeled_dir / "sub-001_labeled_trial_table.csv")
df = df[df["condition"].isin(
    ["well_formed","semantically_implausible","syntactically_invalid"])]

fz = ep.ch_names.index("Fz")
cz = ep.ch_names.index("Cz")
pz = ep.ch_names.index("Pz")

t_n0 = int(np.searchsorted(times, 0.300))
t_n1 = int(np.searchsorted(times, 0.500))
t_p0 = int(np.searchsorted(times, 0.500))
t_p1 = int(np.searchsorted(times, 0.800))

print("── Midline only (Fz+Cz for N400, Cz+Pz for P600) ──")
for cond in ["well_formed","semantically_implausible","syntactically_invalid"]:
    idx  = df[df["condition"]==cond]["epoch2_id"].values.astype(int)
    erp  = eeg[idx].mean(axis=0)
    n400 = erp[[fz,cz], t_n0:t_n1].mean()
    p600 = erp[[cz,pz], t_p0:t_p1].mean()
    print(f"  {cond:<30}  N400={n400:+.3f}μV  P600={p600:+.3f}μV")

print()
print("── Pz alone (most posterior, cleanest P600 test) ──")
for cond in ["well_formed","semantically_implausible","syntactically_invalid"]:
    idx  = df[df["condition"]==cond]["epoch2_id"].values.astype(int)
    erp  = eeg[idx].mean(axis=0)
    n400 = erp[fz, t_n0:t_n1].mean()
    p600 = erp[pz, t_p0:t_p1].mean()
    print(f"  {cond:<30}  Fz_only={n400:+.3f}μV  Pz_only={p600:+.3f}μV")