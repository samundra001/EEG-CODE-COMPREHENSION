"""
  Translate two incompatible file formats (EEGLAB .set + BIDS events.tsv)
  into a single aligned table where every epoch has its trigger code,
  its raw marker string, its matched events.tsv row, and its timing.


"""
from __future__ import annotations


import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
 
import numpy as np
import pandas as pd
 
import matplotlib
matplotlib.use("Agg")
 
import mne
 
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

# BIOSEMI TRIGGER STRING PARSERS
#   Example input:  "B2,4,8,16(240)/B18,20(241)"
#   first_code  ->  240   (the code that just ended)
#   last_code   ->  241   (the code that just started)
#   all_codes   ->  [240, 241]

def parse_all_codes(value: object) -> List[int]:
    """Extract all numeric codes from parentheses in a BioSemi marker string. 
        parse_all_codes("B2,4(10)/B8(8)") → [10, 8]"""
    return [int(m) for m in re.findall(r"\((\d+)\)", str(value))]
 
 
def parse_first_code(value: object) -> Optional[int]:
    codes = parse_all_codes(value)
    return codes[0] if codes else None
 
 
def parse_last_code(value: object) -> Optional[int]:
    codes = parse_all_codes(value)
    return codes[-1] if codes else None
 
 
def classify_event_string(codes: List[int]) -> str:
    """
    Classify a marker string by how many codes it contains.
    
    single_1code       -> C-epoch (the critical epoch for ML decoding)
    transition_2codes  -> A/B or B/C boundary epoch (context, not decoded)
    other_Ncodes       -> unexpected; flag for investigation
    """
    n = len(codes)
    if n == 1:
        return "single_1code"
    if n == 2:
        return "transition_2codes"
    return f"other_{n}codes"
 
 
def bits8(x: object) -> Optional[str]:
    """Return 8-bit binary string representation of a trigger code."""
    try:
        return format(int(x), "08b")
    except (TypeError, ValueError):
        return None
 
 
def last2_bits(x: object) -> Optional[int]:
    """
    Extract the lower 2 bits of a trigger code.
    
    In this dataset's encoding scheme, the lower 2 bits of the C_code
    are the condition bits:
        00 -> well_formed
        01 -> semantically_implausible
        10 -> syntactically_invalid
        11 -> doubly_anomalous
    
    This is the most important derived field in the entire pipeline.
    """
    try:
        return int(x) & 0b11
    except (TypeError, ValueError):
        return None
 
 
def upper6_bits_item_id(x: object) -> Optional[int]:
    """
    Extract the upper 6 bits of a trigger code as the item (snippet) ID.
    
    In this dataset's encoding: C_code >> 2 gives the item number (1-63).
    Knowing which snippet corresponds to which trial lets you join the
    actual stimulus text later — useful for qualitative error analysis.
    """
    try:
        return int(x) >> 2
    except (TypeError, ValueError):
        return None

#File finders and i/o helper - utility function 

def find_single_file(folder: Path, pattern: str, required: bool = True) -> Optional[Path]:
    """
    Find one file matching a glob pattern in a folder.
    
    If multiple files match, prefer files containing '_task-PY_' in the name
    (the task label used in this dataset). If still ambiguous, take the first
    alphabetically. Raises FileNotFoundError if required=True and nothing found.
    """
    files = sorted(folder.glob(pattern))
    if not files:
        if required:
            raise FileNotFoundError(f"No file matching '{pattern}' in {folder}")
        return None
    if len(files) > 1:
        for f in files:
            if "_task-PY_" in f.name:
                return f
    return files[0]
 
 
def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  [SAVED] {path.name}  ({len(df)} rows)")
 
 
def save_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  [SAVED] {path.name}")
 
 
def section(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ARGUMENT PARSER AND PATH SETUP - make this script run for every subjcts
def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Script 1: EEG data audit for one BIDS subject")
    p.add_argument("--subject", default="sub-001",
                   help="Subject folder name, e.g. sub-001")
    p.add_argument("--data-dir", default="../../data",
                   help="Root data directory containing subject folders")
    p.add_argument("--output-dir", default="../../outputs/audit",
                   help="Directory where all output files will be written")
    p.add_argument("--offset-search-range", type=int, default=3,
                   help="Sample offset search window for epoch<->events.tsv matching (default ±3)")
    p.add_argument("--strict-match", action="store_true",
                   help="Raise an error if any epoch cannot be matched to events.tsv")
    p.add_argument("--verbose", action="store_true",
                   help="Print full tables to console instead of previews")
    return p.parse_args()

# EVENTS.TSV LOADER AND PARSER 
"""
full transformation of your raw events.tsv file into a structured,
analysis-ready table.
Think of it as turning a messy event log into a decoded “event database”
 that your EEG pipeline can safely use for alignment and machine learning.
"""
def load_events_tsv(path: Path) -> pd.DataFrame:
    """
    Load events.tsv and parse all useful derived fields from the value column.
    Returns an enriched DataFrame with one row per raw trigger event.
    """
    df = pd.read_csv(path, sep="\t")
 
    required = {"value", "sample"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"events.tsv is missing required columns: {missing}")
 
    df = df.copy().reset_index(drop=True)
    df["event_row_id"] = df.index.astype(int)
 
    # Parse the BioSemi trigger string
    df["all_codes"]   = df["value"].apply(parse_all_codes)
    df["n_codes"]     = df["all_codes"].apply(len)
    df["first_code"]  = df["all_codes"].apply(lambda x: x[0]  if x else np.nan)
    df["last_code"]   = df["all_codes"].apply(lambda x: x[-1] if x else np.nan)
    df["has_slash"]   = df["value"].astype(str).str.contains("/", regex=False)
    df["event_type"]  = df["all_codes"].apply(classify_event_string)
 
    # Binary representations of the last code (the "real" trigger code)
    df["last_code_binary8"]   = df["last_code"].apply(bits8)
    df["last_code_last2bits"] = df["last_code"].apply(last2_bits)
    df["last_code_item_id"]   = df["last_code"].apply(upper6_bits_item_id)
 
    # Timing gap from previous event (useful for spotting dropped triggers)
    if "onset" in df.columns:
        df["dt_from_prev_onset_sec"] = df["onset"].diff()
 
    return df


#MNE LOADER: 

"""
loads the EEG .set file using MNE and extracts only the event structure
 + metadata, without touching the raw EEG signal.
"""
def load_eeg_set(path: Path) -> Tuple[np.ndarray, Dict[str, int], dict]:
    """
    Load an EEGLAB .set file with MNE and extract only the metadata we need.
 
    Returns:
        events_array  — shape (N, 3): [sample, 0, mne_internal_id] per epoch
        event_id_dict — {raw_string: mne_internal_id}
        meta          — dict of scalar recording metadata (sfreq, tmin, etc.)
    """
    epochs = mne.io.read_epochs_eeglab(str(path), verbose=False)
 
    meta = {
        "sfreq":      float(epochs.info["sfreq"]),
        "tmin":       float(epochs.tmin),
        "tmax":       float(epochs.tmax),
        "n_channels": int(len(epochs.ch_names)),
        "n_times":    int(len(epochs.times)),
        "n_epochs":   int(len(epochs)),
        "ch_names":   list(epochs.ch_names),
    }
 
    events_array  = epochs.events.copy()   # shape (N, 3)
    event_id_dict = dict(epochs.event_id)  # {string: mne_id}
 
    return events_array, event_id_dict, meta

#MNE EVENT_ID MAPPING TABLE

"""
converts MNE’s meaningless internal event IDs into a structured 
lookup table that maps each EEG event to its real experimental 
meaning (trigger codes, item IDs, and condition labels), enabling 
later alignment with your events.tsv and stimulus data.
"""

def build_mne_mapping_table(event_id_dict: Dict[str, int]) -> pd.DataFrame:
    """
    Build a lookup table from MNE internal IDs to decoded trigger information.
    One row per unique MNE event ID.
    """
    rows = []
    for raw_string, mne_id in event_id_dict.items():
        codes = parse_all_codes(raw_string)
        rows.append({
            "mne_id":           int(mne_id),
            "raw_string":       raw_string,
            "event_string_type": classify_event_string(codes),
            "n_codes":          len(codes),
            "all_codes":        codes,
            "first_code":       codes[0]  if codes else np.nan,
            "last_code":        codes[-1] if codes else np.nan,
            "has_slash":        "/" in str(raw_string),
            "last_code_binary8":   bits8(codes[-1])  if codes else None,
            "last_code_last2bits": last2_bits(codes[-1]) if codes else None,
            "last_code_item_id":   upper6_bits_item_id(codes[-1]) if codes else None,
        })
 
    df = pd.DataFrame(rows).sort_values("mne_id").reset_index(drop=True)
    return df


#EPOCH <-> EVENTS.TSV MATCHING
"""
function aligns each EEG epoch with the correct events.tsv row by 
combining sample-based proximity search with trigger-code matching, 
producing a fully annotated dataset that links brain activity to 
experimental stimuli.
"""

def match_epochs_to_events(
    events_array: np.ndarray,
    mne_mapping: pd.DataFrame,
    df_events: pd.DataFrame,
    sfreq: float,
    offset_search_range: int = 3,
) -> pd.DataFrame:
    """
    Match each epoch to its corresponding row in events.tsv.
 
    For each epoch:
      1. Look up its decoded info from the MNE mapping table
      2. Try sample offsets from -(range) to +(range) relative to mne_sample - 1
      3. Among candidate rows at that sample, check anchor code agreement
      4. Record match result (or NaN if no match found)
 
    Returns a DataFrame with one row per epoch containing all audit fields.
    """
    # Build a fast lookup: sample -> list of events.tsv row indices
    sample_to_rows: Dict[int, List[int]] = {}
    for idx, row in df_events.iterrows():
        s = int(row["sample"])
        sample_to_rows.setdefault(s, []).append(idx)
 
    # Build fast lookup: mne_id -> mapping row (as dict for speed)
    mne_id_to_info: Dict[int, dict] = {
        int(r["mne_id"]): r.to_dict()
        for _, r in mne_mapping.iterrows()
    }
 
    # Track how many times each (sample, anchor_code) key has been consumed
    # so that duplicate events at the same sample are matched in order
    consumed: Dict[Tuple[int, int], int] = {}
 
    epoch_rows = []
 
    for epoch_idx in range(len(events_array)):
        mne_sample = int(events_array[epoch_idx, 0])
        mne_id     = int(events_array[epoch_idx, 2])
 
        info = mne_id_to_info.get(mne_id, {})
        raw_string  = info.get("raw_string", "")
        event_type  = info.get("event_string_type", "unknown")
        all_codes   = info.get("all_codes", [])
        first_code  = info.get("first_code", np.nan)
        last_code   = info.get("last_code", np.nan)
 
        # The anchor code is first_code from the MNE string.
        # It corresponds to the code that was ENDING at this boundary —
        # which is the last_code in the events.tsv row for that moment.
        anchor_code = int(first_code) if not pd.isna(first_code) else None
 
        # Search for a matching events.tsv row within ±offset_search_range samples
        matched_row_idx = None
        best_offset     = None
 
        for offset in range(-(offset_search_range), offset_search_range + 1):
            candidate_sample = mne_sample - 1 + offset  # -1 is the primary expected offset
            candidates = sample_to_rows.get(candidate_sample, [])
 
            for c_idx in candidates:
                c_row = df_events.loc[c_idx]
                c_last = c_row.get("last_code", np.nan)
 
                # Dual-criterion match: sample proximity + anchor code agreement
                if anchor_code is not None and not pd.isna(c_last):
                    if int(c_last) == anchor_code:
                        key = (candidate_sample, anchor_code)
                        n_used = consumed.get(key, 0)
                        # Collect all matching rows for this key to handle duplicates
                        all_matching = [
                            i for i in candidates
                            if not pd.isna(df_events.loc[i, "last_code"])
                            and int(df_events.loc[i, "last_code"]) == anchor_code
                        ]
                        if n_used < len(all_matching):
                            matched_row_idx = all_matching[n_used]
                            consumed[key] = n_used + 1
                            best_offset = offset
                            break
            if matched_row_idx is not None:
                break
 
        # Populate matched fields (or NaN if no match)
        if matched_row_idx is not None:
            m = df_events.loc[matched_row_idx]
            matched_fields = {
                "match_status":          "matched",
                "match_sample_offset":   best_offset,
                "matched_event_row_id":  int(m["event_row_id"]),
                "matched_sample":        int(m["sample"]),
                "matched_onset_sec":     float(m["onset"]) if "onset" in m else np.nan,
                "matched_value_string":  str(m["value"]),
                "matched_last_code":     int(m["last_code"]) if not pd.isna(m["last_code"]) else np.nan,
            }
        else:
            matched_fields = {
                "match_status":          "failed",
                "match_sample_offset":   np.nan,
                "matched_event_row_id":  np.nan,
                "matched_sample":        np.nan,
                "matched_onset_sec":     np.nan,
                "matched_value_string":  None,
                "matched_last_code":     np.nan,
            }
 
        epoch_rows.append({
            # Identity
            "epoch_id":              epoch_idx,
            "triplet_id_guess":      epoch_idx // 3,
            "triplet_pos_guess":     (epoch_idx % 3) + 1,   # 1-based position within triplet
 
            # From MNE
            "mne_sample":            mne_sample,
            "mne_id":                mne_id,
            "mne_raw_string":        raw_string,
            "event_string_type":     event_type,
            "n_codes_in_string":     len(all_codes),
            "all_codes_in_string":   all_codes,
            "first_code_in_string":  int(first_code) if not pd.isna(first_code) else np.nan,
            "last_code_in_string":   int(last_code)  if not pd.isna(last_code)  else np.nan,
            "last_code_binary8":     bits8(last_code),
            "last_code_last2bits":   last2_bits(last_code),
            "last_code_item_id":     upper6_bits_item_id(last_code),
 
            # Estimated onset from MNE sample number (before matching)
            "epoch_onset_sec_mne_estimate": (mne_sample - 1) / sfreq,
 
            **matched_fields,
        })
 
    return pd.DataFrame(epoch_rows)


# BLOCK 9 — MATCH QUALITY REPORTER
# How well the matching worked quality-control 
# module that checks whether EEG epochs were correctly aligned to 
# events.tsv, quantifies success rate, identifies mismatches, and 
# diagnoses whether errors are systematic or random.

def report_match_quality(
    epoch_audit_df: pd.DataFrame,
    subject: str,
    output_dir: Path,
) -> dict:
    """
    Compute and print match quality statistics.
    Save a separate match_failures.csv for failed epochs.
    Return a summary dict for inclusion in audit_summary.json.
    """
    n_total    = len(epoch_audit_df)
    n_matched  = int((epoch_audit_df["match_status"] == "matched").sum())
    n_failed   = int((epoch_audit_df["match_status"] == "failed").sum())
    match_rate = n_matched / n_total if n_total > 0 else 0.0
 
    print(f"\n  Match results: {n_matched}/{n_total} matched ({match_rate:.1%})")
 
    if n_failed > 0:
        print(f"  WARNING: {n_failed} epochs could not be matched to events.tsv")
        fail_df = epoch_audit_df[epoch_audit_df["match_status"] == "failed"].copy()
        save_csv(fail_df, output_dir / f"{subject}_match_failures.csv")
    else:
        print("  All epochs matched successfully.")
 
    # Show offset distribution (should be dominated by offset=-1 or 0)
    offset_counts = (
        epoch_audit_df["match_sample_offset"]
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
    )
    if len(offset_counts) > 0:
        print("\n  Sample offset distribution (MNE sample - 1 + offset == events_sample):")
        for offset, count in offset_counts.items():
            bar = "█" * min(count, 40)
            print(f"    offset {offset:+3d}: {count:5d} epochs  {bar}")
 
    return {
        "n_epochs_total":    n_total,
        "n_epochs_matched":  n_matched,
        "n_epochs_failed":   n_failed,
        "match_rate":        round(match_rate, 6),
        "offset_distribution": offset_counts.to_dict(),
    }
  
# RAW VALUE STRING LOOKUP TABLE
"""
human-readable reference table of all unique event value strings
 and their decoded trigger information to help debug, validate, and
 understand the dataset structure.
"""
def build_raw_lookup(df_events: pd.DataFrame) -> pd.DataFrame:
    """
    Build a deduplicated reference table of unique raw value strings -> codes.
    Includes frequency counts so you can see which strings are common vs rare.
    """
    rows = []
    for val, group in df_events.groupby("value", sort=False):
        codes = parse_all_codes(val)
        rows.append({
            "raw_value_string":    val,
            "count_in_events_tsv": len(group),
            "event_string_type":   classify_event_string(codes),
            "n_codes":             len(codes),
            "all_codes":           codes,
            "first_code":          codes[0]  if codes else np.nan,
            "last_code":           codes[-1] if codes else np.nan,
            "last_code_binary8":   bits8(codes[-1])  if codes else None,
            "last_code_last2bits": last2_bits(codes[-1]) if codes else None,
            "last_code_item_id":   upper6_bits_item_id(codes[-1]) if codes else None,
        })
    df = pd.DataFrame(rows).sort_values(["event_string_type", "last_code"]).reset_index(drop=True)
    return df

# AUDIT SUMMARY JSON

def build_audit_summary(
    subject: str,
    eeg_set_path: Path,
    events_tsv_path: Path,
    meta: dict,
    df_events: pd.DataFrame,
    mne_mapping: pd.DataFrame,
    match_quality: dict,
    output_dir: Path,
) -> dict:
    """Build and return the audit summary dictionary (also saved as JSON)."""
    n_epochs    = meta["n_epochs"]
    n_triplets  = n_epochs // 3
    remainder   = n_epochs % 3
 
    summary = {
        "subject": subject,
        "input_files": {
            "eeg_set":    str(eeg_set_path),
            "events_tsv": str(events_tsv_path),
        },
        "recording": {
            "sfreq":         meta["sfreq"],
            "tmin":          meta["tmin"],
            "tmax":          meta["tmax"],
            "n_channels":    meta["n_channels"],
            "n_times":       meta["n_times"],
            "n_epochs":      n_epochs,
            "n_triplets_guessed": n_triplets,
            "remainder_epochs":   remainder,
        },
        "events_tsv": {
            "n_rows":         int(len(df_events)),
            "unique_values":  int(df_events["value"].nunique()),
        },
        "mne_event_ids": {
            "n_unique":            int(len(mne_mapping)),
            "type_counts": mne_mapping["event_string_type"].value_counts().to_dict(),
        },
        "matching": match_quality,
        "outputs_dir": str(output_dir),
    }
 
    return summary

def main() -> None:
    args = build_args()
 
    subject    = args.subject
    data_dir   = Path(args.data_dir)
    output_dir = Path(args.output_dir) / subject
    output_dir.mkdir(parents=True, exist_ok=True)
 
    eeg_dir    = data_dir / subject / "eeg"
    if not eeg_dir.exists():
        raise FileNotFoundError(f"EEG directory not found: {eeg_dir}")
 
    eeg_set_path    = find_single_file(eeg_dir, "*.set",         required=True)
    events_tsv_path = find_single_file(eeg_dir, "*_events.tsv",  required=True)
 
    # ------------------------------------------------------------------
    print(f"\nSubject   : {subject}")
    print(f"EEG dir   : {eeg_dir}")
    print(f".set file : {eeg_set_path.name}")
    print(f"events    : {events_tsv_path.name}")
    print(f"Output    : {output_dir}")
 
    # ------------------------------------------------------------------
    section("STEP 1 — Parse events.tsv")
    df_events = load_events_tsv(events_tsv_path)
    print(f"  Loaded {len(df_events)} trigger rows")
    print(f"  Unique value strings: {df_events['value'].nunique()}")
    print(f"  Event type breakdown:\n{df_events['event_type'].value_counts().to_string()}")
    if args.verbose:
        print(df_events.head(20).to_string(index=False))
 
    # ------------------------------------------------------------------
    section("STEP 2 — Load .set file with MNE (metadata only)")
    events_array, event_id_dict, meta = load_eeg_set(eeg_set_path)
    print(f"  Epochs     : {meta['n_epochs']}")
    print(f"  Channels   : {meta['n_channels']}")
    print(f"  Sfreq      : {meta['sfreq']} Hz")
    print(f"  Time window: {meta['tmin']:.3f}s to {meta['tmax']:.3f}s")
    print(f"  MNE event_id entries: {len(event_id_dict)}")
 
    # ------------------------------------------------------------------
    section("STEP 3 — Build MNE event_id mapping table")
    mne_mapping = build_mne_mapping_table(event_id_dict)
    print(f"  {len(mne_mapping)} unique MNE event IDs")
    print(f"  Event string type counts:\n{mne_mapping['event_string_type'].value_counts().to_string()}")
    save_csv(mne_mapping, output_dir / f"{subject}_mne_eventid_mapping.csv")
 
    # ------------------------------------------------------------------
    section("STEP 4 — Build raw value lookup table")
    raw_lookup = build_raw_lookup(df_events)
    save_csv(raw_lookup, output_dir / f"{subject}_raw_value_lookup.csv")
    if args.verbose:
        print(raw_lookup.to_string(index=False))
 
    # ------------------------------------------------------------------
    section("STEP 5 — Match epochs to events.tsv rows")
    epoch_audit_df = match_epochs_to_events(
        events_array        = events_array,
        mne_mapping         = mne_mapping,
        df_events           = df_events,
        sfreq               = meta["sfreq"],
        offset_search_range = args.offset_search_range,
    )
 
    match_quality = report_match_quality(epoch_audit_df, subject, output_dir)
 
    if args.strict_match and match_quality["n_epochs_failed"] > 0:
        raise RuntimeError(
            f"[STRICT] {match_quality['n_epochs_failed']} epochs failed to match. "
            f"See {subject}_match_failures.csv"
        )
 
    save_csv(epoch_audit_df, output_dir / f"{subject}_epoch_audit_table.csv")
 
    # Console preview
    preview_cols = [
        "epoch_id", "triplet_id_guess", "triplet_pos_guess",
        "event_string_type", "first_code_in_string", "last_code_in_string",
        "last_code_last2bits", "last_code_item_id",
        "match_status", "matched_onset_sec", "matched_value_string",
    ]
    n_preview = len(epoch_audit_df) if args.verbose else 15
    print(f"\n  Epoch audit table preview (first {n_preview} rows):")
    print(epoch_audit_df[preview_cols].head(n_preview).to_string(index=False))
 
    # ------------------------------------------------------------------
    section("STEP 6 — Save events audit and audit summary")
    save_csv(df_events, output_dir / f"{subject}_events_audit.csv")
 
    summary = build_audit_summary(
        subject          = subject,
        eeg_set_path     = eeg_set_path,
        events_tsv_path  = events_tsv_path,
        meta             = meta,
        df_events        = df_events,
        mne_mapping      = mne_mapping,
        match_quality    = match_quality,
        output_dir       = output_dir,
    )
    save_json(summary, output_dir / f"{subject}_audit_summary.json")
 
    # ------------------------------------------------------------------
    section("DONE")
    print(f"\n  Outputs written to: {output_dir}")
    print(f"\n  Files produced:")
    print(f"    1. {subject}_epoch_audit_table.csv     <- PRIMARY output for Script 2")
    print(f"    2. {subject}_audit_summary.json        <- sfreq + scalar metadata for Script 2")
    print(f"    3. {subject}_mne_eventid_mapping.csv   <- MNE ID -> decoded trigger info")
    print(f"    4. {subject}_raw_value_lookup.csv      <- unique raw strings -> codes (diagnostic)")
    print(f"    5. {subject}_events_audit.csv          <- enriched events.tsv (diagnostic)")
    if match_quality["n_epochs_failed"] > 0:
        print(f"    6. {subject}_match_failures.csv        <- epochs that failed to match")
 
    print(f"\n  Match rate : {match_quality['match_rate']:.1%}")
    print(f"  N epochs   : {match_quality['n_epochs_total']}")
    print(f"  N triplets : {summary['recording']['n_triplets_guessed']}")
    remainder = summary["recording"]["remainder_epochs"]
    if remainder != 0:
        print(f"  WARNING: epoch count not divisible by 3 (remainder={remainder})")
    else:
        print(f"  Epoch count divisible by 3: OK")
 
    print(f"\n  Next step: run 02_triplet_builder.py --subject {subject}")
 
 
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        raise
 