#!/usr/bin/env python3
"""
00_verify_stimulus_trigger_mapping.py

STANDALONE VERIFICATION SCRIPT — COMPLETE REWRITE
===================================================
No MNE. No EEG signal. Pure pandas + terminal output.

PURPOSE:
  For one or two subjects, show exactly which C_code appeared at which
  timepoint, what full Python snippet it maps to, and what condition it
  claims to be. Saves a readable text file for manual inspection.

KEY FIX FROM PREVIOUS VERSION:
  Previous version parsed only one stimulus list file and got 49 snippets,
  missing item_ids 28-61. This version loads ALL FOUR list files, combines
  them into one ordered index, and looks up snippets by item_id correctly.

USAGE:
  python 00_verify_stimulus_trigger_mapping.py --subjects sub-001
  python 00_verify_stimulus_trigger_mapping.py --subjects sub-001 sub-002
  python 00_verify_stimulus_trigger_mapping.py --subjects sub-001 --c-code 132
  python 00_verify_stimulus_trigger_mapping.py --subjects sub-001 --first-n 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np


# ==============================================================================
# BLOCK 1 — TERMINAL COLOR HELPERS
# ==============================================================================

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

CONDITION_COLORS = {
    "well_formed":              "\033[92m",
    "semantically_implausible": "\033[93m",
    "syntactically_invalid":    "\033[94m",
    "structurally_invalid":     "\033[94m",
    "doubly_anomalous":         "\033[91m",
    "unknown":                  "\033[95m",
}

MANIP_COLORS = {
    "variable": "\033[36m",
    "keyword":  "\033[35m",
    "unknown":  "\033[37m",
}

def colored(text: str, color: str) -> str:
    return f"{color}{text}{RESET}"

def cond_colored(condition: str) -> str:
    color = CONDITION_COLORS.get(str(condition), CONDITION_COLORS["unknown"])
    return colored(str(condition), color)

def manip_colored(manip: str) -> str:
    color = MANIP_COLORS.get(str(manip), MANIP_COLORS["unknown"])
    return colored(str(manip), color)

def header(title: str, width: int = 80) -> None:
    print(f"\n{BOLD}{'='*width}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'='*width}{RESET}")

def subheader(title: str, width: int = 80) -> None:
    print(f"\n{DIM}{'-'*width}{RESET}")
    print(f"  {BOLD}{title}{RESET}")
    print(f"{DIM}{'-'*width}{RESET}")


# ==============================================================================
# BLOCK 2 — STIMULUS FILE PARSER (ALL FOUR LISTS COMBINED)
# ------------------------------------------------------------------------------
# The item_id from the C_code upper-6-bits (28, 29, 33, 55, 56, 60, 61)
# indexes into the COMBINED snippet set across all four list files.
# Loading only one list gives ~49 snippets which does not cover item_ids up
# to 61. This version loads all four list files sequentially and builds one
# combined ordered list where position N corresponds to item_id N.
#
# Each parsed snippet block has this structure in the text file:
#   <complexity>        <- integer 5, 7, or 9 (ignore)
#   <n_lines>           <- integer 2, 3, or 4
#   <code line 1>       <- first chunk shown to participant (A epoch)
#   <code line 2>       <- second chunk (B epoch)
#   <code line 3/4>     <- optional extra lines
#   <internal_code>     <- 3-digit integer like 101, 110, 130, 240 etc.
#
# The LAST code line is the critical line shown during the C epoch.
# ==============================================================================

def parse_one_list_file(path: Path) -> List[dict]:
    """
    Parse one Stimuli_v4_ListN.txt file.
    Returns a list of snippet dicts in file order.
    """
    if not path.exists():
        return []

    raw      = path.read_text(encoding="utf-8", errors="replace").splitlines()
    snippets = []
    i        = 0

    while i < len(raw):
        line = raw[i].strip()

        if not line:
            i += 1
            continue

        # Complexity line must be 5, 7, or 9
        if line not in ("5", "7", "9"):
            i += 1
            continue

        complexity = int(line)
        i += 1
        if i >= len(raw):
            break

        # n_lines must be 2, 3, or 4
        nlines_str = raw[i].strip()
        if nlines_str not in ("2", "3", "4"):
            i += 1
            continue

        n_lines = int(nlines_str)
        i += 1

        # Read exactly n_lines of code
        code_lines = []
        for _ in range(n_lines):
            if i >= len(raw):
                break
            code_lines.append(raw[i].rstrip())
            i += 1

        if len(code_lines) < n_lines:
            continue

        # Internal condition code — 3-digit integer
        if i >= len(raw):
            break
        cond_str = raw[i].strip()
        if not (cond_str.isdigit() and len(cond_str) >= 3):
            i += 1
            continue
        internal_code = int(cond_str)
        i += 1

        snippets.append({
            "complexity":    complexity,
            "n_lines":       n_lines,
            "all_lines":     code_lines,
            "first_line":    code_lines[0]  if code_lines else "",
            "critical_line": code_lines[-1] if code_lines else "",
            "full_snippet":  "\n".join(code_lines),
            "internal_code": internal_code,
        })

    return snippets


def build_combined_snippet_index(stimuli_dir: Path) -> Dict[int, dict]:
    """
    Load all four stimulus list files and combine into one 1-indexed dict.
    List1 gets positions 1..N1, List2 gets N1+1..N2, etc.
    item_id from C_code upper-6-bits indexes into this combined list.
    """
    all_snippets = []

    for list_num in [1, 2, 3, 4]:
        for name_pattern in [f"Stimuli_v4_List{list_num}.txt",
                              f"stimuli_v4_list{list_num}.txt"]:
            path = stimuli_dir / name_pattern
            if path.exists():
                snippets = parse_one_list_file(path)
                all_snippets.extend(snippets)
                print(f"  List {list_num}: {name_pattern}  ({len(snippets)} snippets)")
                break

    print(f"  Combined: {len(all_snippets)} snippets total (positions 1..{len(all_snippets)})")
    return {i + 1: s for i, s in enumerate(all_snippets)}


# ==============================================================================
# BLOCK 3 — LOAD VERIFIED CODEBOOK
# ==============================================================================

def load_codebook(path: Path) -> Dict[int, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Verified codebook not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    condition_to_binary = {
        "well_formed": 0, "semantically_implausible": 1,
        "syntactically_invalid": 1, "structurally_invalid": 1, "doubly_anomalous": 1,
    }
    condition_to_multiclass = {
        "well_formed": 0, "semantically_implausible": 1,
        "syntactically_invalid": 2, "structurally_invalid": 2, "doubly_anomalous": 3,
    }

    codebook: Dict[int, dict] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            codebook[int(k)] = {
                "condition":        v,
                "manipulation":     "unknown",
                "binary_label":     condition_to_binary.get(v, -1),
                "multiclass_label": condition_to_multiclass.get(v, -1),
            }
        elif isinstance(v, dict):
            codebook[int(k)] = v

    return codebook


# ==============================================================================
# BLOCK 4 — LOAD AND LABEL TRIAL FLOW TABLE
# ==============================================================================

def load_and_label_trials(
    triplets_dir: Path,
    subject: str,
    codebook: Dict[int, dict],
) -> pd.DataFrame:

    path = triplets_dir / subject / f"{subject}_trial_flow_table.csv"
    if not path.exists():
        raise FileNotFoundError(f"Trial flow table not found: {path}")

    df = pd.read_csv(path)

    condition_to_binary = {
        "well_formed": 0, "semantically_implausible": 1,
        "syntactically_invalid": 1, "structurally_invalid": 1, "doubly_anomalous": 1,
    }
    condition_to_multiclass = {
        "well_formed": 0, "semantically_implausible": 1,
        "syntactically_invalid": 2, "structurally_invalid": 2, "doubly_anomalous": 3,
    }

    conditions = []
    manipulations = []
    binary_labels = []
    multiclass_labels = []

    for c_code in df["C_code"]:
        if pd.isna(c_code):
            conditions.append("unknown")
            manipulations.append("unknown")
            binary_labels.append(np.nan)
            multiclass_labels.append(np.nan)
            continue

        entry = codebook.get(int(c_code))

        if entry is None:
            conditions.append("unknown")
            manipulations.append("unknown")
            binary_labels.append(np.nan)
            multiclass_labels.append(np.nan)
        else:
            cond = entry.get("condition", "unknown")
            conditions.append(cond)
            manipulations.append(entry.get("manipulation", "unknown"))
            binary_labels.append(
                entry.get("binary_label", condition_to_binary.get(cond, np.nan))
            )
            multiclass_labels.append(
                entry.get("multiclass_label", condition_to_multiclass.get(cond, np.nan))
            )

    df["condition"]        = conditions
    df["manipulation"]     = manipulations
    df["binary_label"]     = binary_labels
    df["multiclass_label"] = multiclass_labels

    return df


# ==============================================================================
# BLOCK 5 — SAVE FULL TRIAL TEXT REPORT
# ------------------------------------------------------------------------------
# Saves a structured text file showing for every trial:
#   - Trial ID, onset time, C_code, condition, manipulation, item_id, epoch2_id
#   - The FULL Python snippet with each line labeled [A], [B], [C  critical]
#   - The trigger chain A -> B -> C for traceability
#
# The [C critical] line is what was on screen when the EEG trigger fired.
# That is what the participant's brain responded to.
#
# When two subjects are provided, a cross-subject comparison section is
# appended showing the same C_codes appearing at different onset times,
# confirming randomization worked and condition mapping is consistent.
# ==============================================================================

def save_full_trial_report(
    dfs: Dict[str, pd.DataFrame],
    subjects: List[str],
    snippet_index: Dict[int, dict],
    output_dir: Path,
    output_filename: str,
) -> Path:

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / output_filename

    lines = []
    sep   = "=" * 100
    dash  = "-" * 100

    lines.append(sep)
    lines.append("TRIAL TRIGGER FULL REPORT")
    lines.append(f"Subjects        : {', '.join(subjects)}")
    lines.append(f"Snippet index   : {len(snippet_index)} entries (positions 1..{max(snippet_index.keys()) if snippet_index else 0})")
    lines.append(sep)
    lines.append("")
    lines.append("HOW TO READ THIS FILE")
    lines.append(dash)
    lines.append("Each trial block shows the full Python snippet shown on screen.")
    lines.append("Lines labeled [A] and [B] are context chunks shown before the critical moment.")
    lines.append("The line labeled [C  CRITICAL] is what was on screen when the EEG trigger fired.")
    lines.append("The participant's brain response is time-locked to exactly that line.")
    lines.append("The epoch2_id is the MNE epoch index to use for EEG signal extraction.")
    lines.append("")

    for subj in subjects:
        df = dfs[subj]

        lines.append(sep)
        lines.append(f"SUBJECT: {subj}   ({len(df)} trials)")
        lines.append(sep)
        lines.append("")

        # --- Summary table ---
        lines.append("SUMMARY TABLE")
        lines.append(dash)
        col_header = (f"{'TRIAL':<8} {'ONSET_SEC':<14} {'C_CODE':<8} "
                      f"{'CONDITION':<30} {'MANIP':<12} {'ITEM_ID':<9} {'EPOCH2_ID'}")
        lines.append(col_header)
        lines.append("-" * len(col_header))

        for _, row in df.iterrows():
            trial_id  = int(row["trial_id"])
            onset     = f"{row['C_onset_sec']:.6f}" if pd.notna(row.get("C_onset_sec")) else "N/A"
            c_code    = int(row["C_code"])    if pd.notna(row["C_code"])    else "?"
            item_id   = int(row["item_id"])   if pd.notna(row.get("item_id")) else "?"
            epoch2_id = int(row["epoch2_id"]) if pd.notna(row.get("epoch2_id")) else "?"
            condition = str(row["condition"])
            manip     = str(row["manipulation"])

            lines.append(
                f"{trial_id:<8} {onset:<14} {str(c_code):<8} "
                f"{condition:<30} {manip:<12} {str(item_id):<9} {epoch2_id}"
            )

        lines.append("")

        # --- Full snippet per trial ---
        lines.append("FULL SNIPPET DETAIL PER TRIAL")
        lines.append(dash)
        lines.append("")

        for _, row in df.iterrows():
            trial_id  = int(row["trial_id"])
            onset     = f"{row['C_onset_sec']:.6f}" if pd.notna(row.get("C_onset_sec")) else "N/A"
            c_code    = int(row["C_code"])    if pd.notna(row["C_code"])    else "?"
            item_id   = int(row.get("item_id", 0)) if pd.notna(row.get("item_id")) else 0
            epoch2_id = int(row["epoch2_id"]) if pd.notna(row.get("epoch2_id")) else "?"
            condition = str(row["condition"])
            manip     = str(row["manipulation"])
            a_code    = int(row["A_code"]) if pd.notna(row.get("A_code")) else "?"
            b_code    = int(row["B_code"]) if pd.notna(row.get("B_code")) else "?"

            lines.append(f"TRIAL {trial_id:>4}  |  onset={onset}s  |  C_code={c_code}"
                         f"  |  condition={condition}  |  manipulation={manip}"
                         f"  |  item_id={item_id}  |  epoch2_id={epoch2_id}")
            lines.append(f"  Trigger chain : A={a_code} -> B={b_code} -> C={c_code}")

            snippet = snippet_index.get(int(item_id)) if item_id else None

            if snippet:
                code_lines = snippet["all_lines"]
                n          = len(code_lines)

                # Label each line by which EEG epoch it corresponds to
                if n == 2:
                    labels = ["[A context  ]", "[C CRITICAL ]"]
                elif n == 3:
                    labels = ["[A          ]", "[B          ]", "[C CRITICAL ]"]
                elif n == 4:
                    labels = ["[A          ]", "[A/B context]", "[B/C context]", "[C CRITICAL ]"]
                else:
                    labels = [f"[line {j+1:>2}    ]" for j in range(n)]

                lines.append(f"  Full snippet (item_id={item_id}, "
                             f"internal_code={snippet['internal_code']}):")
                for label, code_line in zip(labels, code_lines):
                    is_critical = "CRITICAL" in label
                    marker = ">>>" if is_critical else "   "
                    lines.append(f"    {marker} {label}  {code_line}")

            else:
                lines.append(f"  [item_id {item_id} not found in combined snippet index "
                             f"of {len(snippet_index)} entries]")
                lines.append(f"  Check that all 4 stimulus list files are in --stimuli-dir")

            lines.append("")

    # --- Cross-subject comparison ---
    if len(subjects) == 2:
        s1, s2 = subjects
        df1, df2 = dfs[s1], dfs[s2]

        lines.append(sep)
        lines.append(f"CROSS-SUBJECT COMPARISON  —  {s1}  vs  {s2}")
        lines.append(sep)
        lines.append("")
        lines.append("WHAT TO CHECK:")
        lines.append("  1. Same C_code maps to same condition in both subjects  -> CONSISTENT")
        lines.append("  2. Onset times are completely different                 -> RANDOMIZED")
        lines.append("  3. No C_code is missing from either subject             -> COMPLETE")
        lines.append("")

        all_c_codes = sorted(set(
            int(c) for subj in subjects
            for c in dfs[subj]["C_code"].dropna().unique()
        ))

        for c_code in all_c_codes:
            g1   = df1[df1["C_code"] == c_code]
            g2   = df2[df2["C_code"] == c_code]
            cond1 = g1.iloc[0]["condition"] if len(g1) > 0 else "MISSING"
            cond2 = g2.iloc[0]["condition"] if len(g2) > 0 else "MISSING"
            check = "CONSISTENT" if cond1 == cond2 else "*** MISMATCH ***"

            lines.append(f"C_code {c_code:<6}  condition={cond1:<30}  [{check}]")
            lines.append(f"  {s1} ({len(g1):>3} trials):  " +
                         "  ".join([f"trial {int(r['trial_id']):>3} @ {r['C_onset_sec']:.3f}s"
                                    for _, r in g1.head(5).iterrows()]) +
                         (f"  ... +{len(g1)-5} more" if len(g1) > 5 else ""))
            lines.append(f"  {s2} ({len(g2):>3} trials):  " +
                         "  ".join([f"trial {int(r['trial_id']):>3} @ {r['C_onset_sec']:.3f}s"
                                    for _, r in g2.head(5).iterrows()]) +
                         (f"  ... +{len(g2)-5} more" if len(g2) > 5 else ""))
            lines.append("")

        # Consistency verdict
        all_consistent = all(
            (df1[df1["C_code"] == c].iloc[0]["condition"] ==
             df2[df2["C_code"] == c].iloc[0]["condition"])
            if (len(df1[df1["C_code"] == c]) > 0 and len(df2[df2["C_code"] == c]) > 0)
            else True
            for c in all_c_codes
        )
        verdict = "ALL CONSISTENT — codebook is valid across both subjects." \
                  if all_consistent else \
                  "*** INCONSISTENCY DETECTED — check codebook before Script 3 ***"
        lines.append(dash)
        lines.append(f"VERDICT: {verdict}")
        lines.append(dash)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ==============================================================================
# BLOCK 6 — TERMINAL CONDITION SUMMARY
# ==============================================================================

def print_condition_summary(df: pd.DataFrame, subject: str) -> None:
    subheader(f"CONDITION BALANCE  —  {subject}")

    for cond in ["well_formed", "semantically_implausible",
                 "syntactically_invalid", "structurally_invalid",
                 "doubly_anomalous", "unknown"]:
        cdf = df[df["condition"] == cond]
        if len(cdf) == 0:
            continue
        total = len(cdf)
        var   = int((cdf["manipulation"] == "variable").sum())
        kw    = int((cdf["manipulation"] == "keyword").sum())
        bar   = "█" * min(total, 50)
        color = CONDITION_COLORS.get(cond, "")
        print(f"  {cond_colored(f'{cond:<30}')}  "
              f"total={BOLD}{total:>3}{RESET}  var={var:>2}  kw={kw:>2}  "
              f"{color}{bar}{RESET}")

    print()
    print(f"  {'C_CODE':<8} {'CONDITION':<32} {'MANIP':<12} {'COUNT':<8} {'ITEM_ID'}")
    print(f"  {'-'*8} {'-'*32} {'-'*12} {'-'*8} {'-'*8}")

    summary = (df.groupby(["C_code", "condition", "manipulation", "item_id"])
               .size().reset_index(name="count").sort_values("C_code"))

    for _, row in summary.iterrows():
        c_code  = int(row["C_code"])  if pd.notna(row["C_code"])  else "?"
        item_id = int(row["item_id"]) if pd.notna(row["item_id"]) else "?"
        
        cond_str  = cond_colored(f"{row['condition']:<32}")
        manip_str = manip_colored(f"{row['manipulation']:<12}")

        
        print(
            f"  {str(c_code):<8} "
            f"{cond_colored(cond_str)} "
            f"{manip_colored(manip_str)} "
            f"{int(row['count']):<8} {str(item_id)}"
        )


# ==============================================================================
# BLOCK 7 — ARGUMENT PARSER AND MAIN
# ==============================================================================

def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--subjects",     nargs="+", default=["sub-001"])
    p.add_argument("--triplets-dir", default="../../outputs/triplets")
    p.add_argument("--codebook",     default="../../configs/c_code_to_condition_verified.json")
    p.add_argument("--stimuli-dir",  default="../../data/stimuli")
    p.add_argument("--output-dir",   default="../../outputs/verification")
    p.add_argument("--first-n",  type=int, default=None,
                   help="Limit terminal preview to first N trials")
    p.add_argument("--c-code",   type=int, default=None,
                   help="Filter terminal preview to one C_code only")
    return p.parse_args()


def main() -> None:
    args         = build_args()
    triplets_dir = Path(args.triplets_dir)
    codebook_path = Path(args.codebook)
    stimuli_dir   = Path(args.stimuli_dir)
    output_dir    = Path(args.output_dir)
    subjects      = args.subjects[:2]

    codebook = load_codebook(codebook_path)
    print(f"\n  Codebook: {len(codebook)} C_codes from {codebook_path.name}")

    header("Parsing all stimulus list files")
    snippet_index = build_combined_snippet_index(stimuli_dir)

    dfs: Dict[str, pd.DataFrame] = {}
    for subj in subjects:
        try:
            df = load_and_label_trials(triplets_dir, subj, codebook)
            dfs[subj] = df
            print(f"  Loaded {len(df)} trials for {subj}")
        except FileNotFoundError as e:
            print(f"  ERROR: {e}")
            sys.exit(1)

    # Terminal output per subject
    for subj in subjects:
        df = dfs[subj]

        # Unknown code check
        unknown_df = df[df["condition"] == "unknown"]
        if len(unknown_df) == 0:
            print(f"\n  {CONDITION_COLORS['well_formed']}"
                  f"[OK] All C_codes in {subj} are in codebook{RESET}")
        else:
            print(f"\n  {CONDITION_COLORS['doubly_anomalous']}"
                  f"[WARN] {len(unknown_df)} unknown trials in {subj}{RESET}")

        print_condition_summary(df, subj)

        # Terminal preview
        display_df = df.copy()
        if args.c_code is not None:
            display_df = display_df[display_df["C_code"] == args.c_code]
        if args.first_n is not None:
            display_df = display_df.head(args.first_n)

        header(f"TERMINAL PREVIEW  —  {subj}  ({len(display_df)} trials)")
        print(f"  {'TRIAL':<7} {'ONSET(s)':<11} {'C_CODE':<8} "
              f"{'CONDITION':<30} {'MANIP':<10} {'ITEM':<6} CRITICAL LINE")
        print(f"  {'-'*7} {'-'*11} {'-'*8} {'-'*30} {'-'*10} {'-'*6} {'-'*48}")

        for _, row in display_df.iterrows():
            trial_id = int(row["trial_id"])
            onset    = f"{row['C_onset_sec']:.3f}" if pd.notna(row.get("C_onset_sec")) else "N/A"
            c_code   = int(row["C_code"])   if pd.notna(row["C_code"])   else "?"
            item_id  = int(row.get("item_id", 0)) if pd.notna(row.get("item_id")) else 0
            condition = str(row["condition"])
            manip     = str(row["manipulation"])

            snippet   = snippet_index.get(item_id)
            crit_line = snippet["critical_line"].strip()[:48] if snippet \
                        else f"[item {item_id} not in index of {len(snippet_index)}]"

            print(f"  {trial_id:<7} {onset:<11} {str(c_code):<8} "
                  f"{cond_colored(f'{condition:<30}')} "
                  f"{manip_colored(f'{manip:<10}')} "
                  f"{str(item_id):<6} {DIM}{crit_line}{RESET}")

    # Save full text report
    fname    = f"{'_vs_'.join(subjects)}_full_trial_report.txt"
    out_path = save_full_trial_report(dfs, subjects, snippet_index, output_dir, fname)

    print(f"\n  {BOLD}[SAVED]{RESET} {out_path}")
    print(f"  Open this file to see the full Python snippet for every trial.")
    print(f"  Lines marked >>> [C CRITICAL] are exactly what was on screen")
    print(f"  when the EEG trigger fired.\n")


if __name__ == "__main__":
    main()