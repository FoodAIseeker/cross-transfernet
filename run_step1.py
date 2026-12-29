#!/usr/bin/env python3
"""Step 1 driver: culture-medium pretraining followed by food-matrix adaptation.

This script runs the frozen protocol behind the Step-1 row of Table 1 in two
calls:

1. ``microtransnet.py`` with the locked 0.85+ arguments (a nominal
   20% real-label budget on non-test food curves, with 266 of 1,297 labeled
   curves in the archived split and in-fold teacher pseudo-labeling).
2. ``scripts/export_fixed_085plus_repro.py``, which re-applies two transparent
   post-hoc physiology guards (trajectory and tail physiology) on top of the
   baseline predictions. Guard parameter selection uses labeled non-test
   food out-of-fold predictions. The guards use recorded study type at
   prediction time, and food test outcomes are reserved for scoring.

Archive values of the resulting run (seed 42, 5 curve-level folds):

    food test  R2 = 0.850, RMSE = 0.834, MAE = 0.603 log CFU/g,
               Af (Bf) = 1.14 (1.00), pAPZ = 80.6%

Usage:
    python run_step1.py
    python run_step1.py --seed 42 --data data/listeria-data.xlsx
    python run_step1.py --skip-export          # baseline only
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_SCRIPT = PROJECT_ROOT / "microtransnet.py"
EXPORT_SCRIPT = PROJECT_ROOT / "scripts" / "export_fixed_085plus_repro.py"
RESULT_ROOT = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA = DATA_DIR / "listeria-data.xlsx"
DEFAULT_SPLIT = DATA_DIR / "listeria_seed42_locked_split_record_ids.json"


# ---------------------------------------------------------------------------
# Frozen Step-1 protocol (mirrors the archived seed-42 manuscript run)
# ---------------------------------------------------------------------------
PROTOCOL = {
    # data and partition
    "train-seed-offset": "100",
    "ctm-profile": "listeria",
    "time-replicate-aggregation": "none",
    "food-test-split": "ks",
    "pre-split-qc": None,
    # metric scope: known initial concentrations (t = 0) are excluded
    "metric-scope": "noninitial",
    "selection-metric-scope": "noninitial",
    # few-shot label budget
    "labeled-food-ratio": "0.20",
    "label-selection": "stratified_random",
    # semi-supervised pseudo-labelling
    "use-pseudo-labels": None,
    "pseudo-weight": "0.18",
    "pseudo-min-confidence": "0.42",
    "pseudo-max-std": "1.20",
    "pseudo-top-fraction": "0.65",
    "target-pseudo-min-confidence": "0.32",
    "target-pseudo-max-std": "1.65",
    "target-pseudo-top-fraction": "0.90",
    "target-pseudo-max-weight": "2.20",
    "cold-pseudo-multiplier": "1.20",
    "moderate-pseudo-multiplier": "1.45",
    "long-time-pseudo-multiplier": "1.10",
    # transparent physiology guards active during the baseline fit
    "trajectory-guard": None,
    "trajectory-guard-mode": "known_mechanism",
    "thermal-inactivation-guard": None,
    "moderate-mechanism-guard": False,
    "zone-specialists": False,
    "physics-guard": False,
}


def build_model_command(args: argparse.Namespace, suffix: str) -> list[str]:
    """Render the frozen protocol as a command line for microtransnet.py."""
    cmd = [
        sys.executable,
        str(MODEL_SCRIPT),
        "--output-suffix",
        suffix,
        "--seed",
        str(args.seed),
        "--data",
        str(args.data),
        "--reuse-split-record-ids",
        str(args.split),
    ]
    for name, value in PROTOCOL.items():
        flag = f"--{name}"
        if value is None:
            cmd.append(flag)
        elif value is False:
            cmd.append(f"--no-{name}")
        else:
            cmd.extend([flag, value])
    return cmd


def configure_cpu_environment(seed: int) -> None:
    """Single-threaded deterministic CPU execution, matching the archived run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ENABLE_MPS"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["OMP_WAIT_POLICY"] = "passive"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Preprocessed Listeria workbook.")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT, help="Locked curve-level split record IDs.")
    parser.add_argument("--skip-export", action="store_true", help="Stop after the baseline fit.")
    args = parser.parse_args()

    args.data = args.data.resolve()
    args.split = args.split.resolve()
    if not args.data.exists():
        raise SystemExit(
            f"data file not found: {args.data}\n"
            "Run preprocess_listeria.py with --locked-split, or pass --data with your preprocessed workbook."
        )
    if not args.split.exists():
        raise SystemExit(f"split file not found: {args.split}")

    configure_cpu_environment(args.seed)

    baseline_suffix = f"seed{args.seed}/step1_baseline"
    baseline_dir = RESULT_ROOT / baseline_suffix
    final_dir = RESULT_ROOT / f"seed{args.seed}" / "step1"

    print("=" * 78)
    print(f"MicroTransNet Step 1 | seed={args.seed} | nominal 20% food-label budget | {args.data.name}")
    print(f"  baseline -> {baseline_dir}")
    print(f"  exported -> {final_dir}")
    print("=" * 78)

    subprocess.run(build_model_command(args, baseline_suffix), cwd=PROJECT_ROOT, check=True)

    if args.skip_export:
        print("[step1] baseline finished; export skipped")
        return

    subprocess.run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--result-dir",
            str(baseline_dir),
            "--out-dir",
            str(final_dir),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    print(f"[step1] locked result written to {final_dir}")


if __name__ == "__main__":
    main()
