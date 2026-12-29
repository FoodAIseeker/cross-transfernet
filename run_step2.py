#!/usr/bin/env python3
"""Step 2 driver: adaptive cross-bacterial transfer over the screened taxa.

For each target species the two pre-fit routing signals are read from
``configs/step2_species_signals.json``:

* ``n_labeled_points`` -- how much real labeled food data the target has
* ``teacher_quality``  -- how well the Step-1 teacher already fits this target

``adaptive_transfer_policy.resolve_adaptive_config`` maps the pair onto one of
four regimes (label-abundant / label-moderate / teacher-reliant / conservative)
and returns the regularization strength, pseudo-label weight, number of
restarts, refit epochs, label budget and teacher-weight temperature for that
species. The resolved configuration is persisted next to the run and then
handed to ``run_step2_adaptation.py``, which performs the actual
teacher-student target adaptation.

Usage:
    python build_species_inputs.py --seed 42      # once, from combase-data.xlsx
    python run_step2.py --seed 42
    python run_step2.py --species salmonella_spp staphylococcus_aureus
    python run_step2.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from adaptive_transfer_policy import resolve_adaptive_config  # noqa: E402

# Base flags shared by every adaptive run: seed, fixed-length selection, and
# the recorded Step-1 teacher. Kept here so the driver is self-contained.
BASE_FLAGS = [
    "--seed", "42",
    "--epoch-selection", "fixed",
    "--teacher-source", "recorded",
    "--teacher-record-dir", "step2",
    "--no-postprocess-with-step1-guards",
    "--pseudo-teacher-weighting", "labeled_calibrated_distribution",
    "--teacher-distribution-alpha", "1.0",
    "--teacher-quality-confidence-floor", "0.55",
]

DEFAULT_SIGNALS = PROJECT_ROOT / "configs" / "step2_species_signals.json"
PROBE_SCRIPT = PROJECT_ROOT / "run_step2_adaptation.py"


def configure_cpu_environment(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ENABLE_MPS"] = "0"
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


def base_flags(teacher_source: str | None) -> list[str]:
    """Shared Step-2 flags; ``--teacher-source`` can be overridden from the CLI."""
    flags = list(BASE_FLAGS)
    # the driver supplies --seed itself, so drop the archived copy
    if "--seed" in flags and flags.index("--seed") + 1 < len(flags):
        index = flags.index("--seed")
        del flags[index:index + 2]
    if teacher_source is None:
        return flags
    if "--teacher-source" in flags:
        flags[flags.index("--teacher-source") + 1] = teacher_source
        return flags
    return flags + ["--teacher-source", teacher_source]


def run_species(
    species: str,
    meta: dict,
    *,
    seed: int,
    output_root: Path,
    teacher_source: str | None,
    dry_run: bool,
) -> int:
    n_labeled = int(meta["n_labeled_points"])
    quality = meta.get("teacher_quality")
    cfg = resolve_adaptive_config(n_labeled, quality)

    print("=" * 78)
    print(f"[{species}] N={n_labeled} teacher_quality={quality}")
    print(f"  regime={cfg.regime} | budget={cfg.label_budget_ratio} dropout={cfg.dropout} "
          f"wd={cfg.weight_decay} pseudo_weight={cfg.pseudo_weight}")
    print(f"  restarts={cfg.final_restarts} epochs={cfg.final_epochs} "
          f"teacher_temp={cfg.teacher_weight_temperature}")

    cmd = [
        sys.executable,
        str(PROBE_SCRIPT),
        *base_flags(teacher_source),
        "--seed",
        str(seed),
        "--target-key",
        species,
        "--output-root",
        str(output_root),
        *cfg.as_cli(),
    ]
    if dry_run:
        print("  [dry-run] " + " ".join(cmd))
        return 0

    species_dir = output_root / species
    species_dir.mkdir(parents=True, exist_ok=True)
    (species_dir / "adaptive_policy.json").write_text(
        json.dumps(
            {
                "species": species,
                "n_labeled_points": n_labeled,
                "teacher_quality": quality,
                "config": cfg.to_dict(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log_dir = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{species}.log"
    print(f"  running -> {log_path}")
    with open(log_path, "w", encoding="utf-8") as log:
        code = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"  exit={code}")
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--species", nargs="+", default=None, help="Target keys to run (default: all in signals).")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Defaults to results/seed{seed}/step2_adaptive.",
    )
    parser.add_argument(
        "--teacher-source",
        choices=["recorded", "admitted_previous", "listeria_only"],
        default=None,
        help="Teacher picker passed to the probe. Defaults to the archived 'recorded' setting.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print commands without training.")
    args = parser.parse_args()

    signals = json.loads(args.signals.read_text(encoding="utf-8"))["species"]
    keys = args.species or list(signals)
    unknown = [key for key in keys if key not in signals]
    if unknown:
        raise SystemExit(f"unknown species keys: {unknown}")

    output_root = args.output_root or (PROJECT_ROOT / "results" / f"seed{args.seed}" / "step2_adaptive")

    configure_cpu_environment(args.seed)
    failures = []
    for key in keys:
        code = run_species(
            key,
            signals[key],
            seed=args.seed,
            output_root=output_root,
            teacher_source=args.teacher_source,
            dry_run=args.dry_run,
        )
        if code != 0:
            failures.append((key, code))

    if failures:
        print(f"\n{len(failures)} species failed: {failures}")
        raise SystemExit(1)
    print(f"\nStep 2 finished. Predictions under {output_root}")


if __name__ == "__main__":
    main()
