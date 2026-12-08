#!/usr/bin/env python
"""Per-trial summary for a robust_kernelbench experiment (baseline numbers).

Unlike ``analysis/run_analysis_summary_clean.py`` the rates here are computed
over the rows actually present, so it is correct for subsets (e.g. the
18-problem representative level-1 filter) where the upstream ``*_global``
columns assume 100 problems.

Usage::

    python scripts/amd_baseline_summary.py experiments/exp_local_L1_amd_base_L1_*
    python scripts/amd_baseline_summary.py <exp_dir> --trials 1 2 3 4 5 --csv out.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd


def _read(path):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def summarise_trial(trial_dir: str) -> dict:
    evals = _read(os.path.join(trial_dir, "evaluations.csv"))
    gens = _read(os.path.join(trial_dir, "generations.csv"))
    comps = _read(os.path.join(trial_dir, "compilations.csv"))

    row: dict = {"trial_dir": os.path.basename(trial_dir)}
    row["generations"] = 0 if gens is None else len(gens)
    row["compilations"] = 0 if comps is None else len(comps)
    if comps is not None and "compiled" in comps:
        row["built"] = int(comps["compiled"].astype(bool).sum())
    if comps is not None and "model_new_available" in comps:
        row["model_new"] = int(comps["model_new_available"].astype(bool).sum())
    row["evaluated"] = 0 if evals is None else len(evals)
    if evals is None or evals.empty:
        return row

    for flag in ("compiled", "runtime_success", "correctness", "timing_success"):
        if flag in evals:
            row[f"{flag}_rate"] = float(evals[flag].astype(bool).mean())

    compiled = evals["compiled"].astype(bool) if "compiled" in evals else pd.Series(False, index=evals.index)
    timed = evals["timing_success"].astype(bool) if "timing_success" in evals else pd.Series(False, index=evals.index)
    correct = evals["correctness"].astype(bool) if "correctness" in evals else pd.Series(False, index=evals.index)

    if "correctness" in evals and compiled.any():
        row["correctness_given_compiled"] = float(correct[compiled].mean())

    if "runtime" in evals and "runtime_original" in evals:
        usable = evals[(evals["runtime"] > 0) & (evals["runtime_original"] > 0) & timed]
        row["timed"] = int(len(usable))
        if len(usable):
            speedup = usable["runtime_original"] / usable["runtime"]
            row["runtime_mean_ms"] = float(usable["runtime"].mean())
            row["runtime_original_mean_ms"] = float(usable["runtime_original"].mean())
            row["speedup_mean"] = float(speedup.mean())
            row["speedup_median"] = float(speedup.median())
            row["speedup_ge_1x"] = float((speedup >= 1.0).mean())
            row["speedup_ge_2x"] = float((speedup >= 2.0).mean())
            # Same-device speedup counts over *all* evaluated rows, so a kernel
            # that fails to compile counts as 0x rather than being dropped.
            all_speedup = evals["runtime_original"] / evals["runtime"].where(evals["runtime"] > 0)
            row["speedup_ge_1x_all"] = float((all_speedup.fillna(0) >= 1.0).mean())

    if "improved" in evals:
        row["improved_rate"] = float(evals["improved"].astype(bool).mean())
    if "is_reference_copy" in evals:
        row["reference_copy_rate"] = float(evals["is_reference_copy"].notna().mean())

    return row


def experiment_meta(exp_dir: str) -> dict:
    """Prompt category counts from the last trial's generations.csv, if present."""
    trials = sorted(glob.glob(os.path.join(exp_dir, "trial_*")))
    if not trials:
        return {}
    gens = _read(os.path.join(trials[-1], "generations.csv"))
    if gens is None or "prompt_category" not in gens:
        return {}
    return {"prompt_categories": gens["prompt_category"].value_counts().to_dict()}


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment directory (glob allowed).")
    parser.add_argument("--trials", type=int, nargs="+", default=None, help="Trials to include.")
    parser.add_argument("--csv", default=None, help="Write the summary table here.")
    parser.add_argument("--json", default=None, help="Write a JSON summary here.")
    args = parser.parse_args(argv)

    matches = sorted(glob.glob(args.experiment)) or [args.experiment]
    if len(matches) != 1:
        print(f"[summary] expected one experiment, got {len(matches)}: {matches}", file=sys.stderr)
        for match in matches:
            print(" ", match)
    exp_dir = matches[0]

    trials = args.trials or [
        int(path.rsplit("trial_", 1)[1])
        for path in glob.glob(os.path.join(exp_dir, "trial_*"))
        if path.rsplit("trial_", 1)[1].isdigit()
    ]
    trials = sorted(set(trials))

    rows = []
    for trial in trials:
        trial_dir = os.path.join(exp_dir, f"trial_{trial}")
        if not os.path.isdir(trial_dir):
            continue
        row = summarise_trial(trial_dir)
        row["trial"] = trial
        rows.append(row)

    if not rows:
        print(f"[summary] no trial directories under {exp_dir}", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows).set_index("trial")
    columns = [
        ("generations", "gens"),
        ("compilations", "comp"),
        ("built", "built"),
        ("model_new", "modelnew"),
        ("evaluated", "eval"),
        ("compiled_rate", "compiled"),
        ("correctness_rate", "correct"),
        ("correctness_given_compiled", "correct|comp"),
        ("timed", "timed"),
        ("speedup_mean", "speedup"),
        ("speedup_median", "speedup_med"),
        ("speedup_ge_1x", ">=1x"),
        ("speedup_ge_2x", ">=2x"),
        ("improved_rate", "improved"),
    ]
    present = [(key, label) for key, label in columns if key in frame.columns]

    print(f"\n{exp_dir}")
    header = "trial " + " ".join(f"{label:>12s}" for _, label in present)
    print(header)
    for trial, row in frame.iterrows():
        cells = []
        for key, _ in present:
            value = row.get(key)
            if pd.isna(value):
                cells.append(f"{'-':>12s}")
            elif isinstance(value, float):
                cells.append(f"{value:>12.3f}")
            else:
                cells.append(f"{int(value):>12d}")
        print(f"{trial:>5d} " + " ".join(cells))

    meta = experiment_meta(exp_dir)
    if meta:
        print("prompt categories (last trial):", json.dumps(meta["prompt_categories"]))

    if args.csv:
        _ensure_parent(args.csv)
        frame.to_csv(args.csv)
        print(f"[summary] wrote {args.csv}")
    if args.json:
        _ensure_parent(args.json)
        with open(args.json, "w") as handle:
            json.dump({"experiment": exp_dir, "trials": rows, **meta}, handle, indent=2, default=str)
        print(f"[summary] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
