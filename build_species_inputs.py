#!/usr/bin/env python3
"""Split the combined ComBase workbook into per-species Step-2 input files.

``run_step2_adaptation.py`` expects one workbook per target species at::

    results/seed{seed}/step2/_species_inputs/<species_key>.xlsx

This helper derives those files from ``data/combase-data.xlsx`` (the output of
``preprocess_combase.py``) and the organism keys listed in
``configs/step2_species_signals.json``.

Usage:
    python build_species_inputs.py --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_COMBASE = PROJECT_ROOT / "data" / "combase-data.xlsx"
DEFAULT_SIGNALS = PROJECT_ROOT / "configs" / "step2_species_signals.json"


def normalize_organism_name(value: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace for tolerant matching."""
    keep = [ch if ch.isalnum() else " " for ch in str(value or "").strip().lower()]
    return " ".join("".join(keep).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combase", type=Path, default=DEFAULT_COMBASE)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    args = parser.parse_args()

    if not args.combase.exists():
        raise SystemExit(
            f"combined ComBase workbook not found: {args.combase}\n"
            "Run preprocess_combase.py first, or pass --combase with your own workbook."
        )

    signals = json.loads(args.signals.read_text(encoding="utf-8"))["species"]
    frame = pd.read_excel(args.combase)
    frame.columns = [str(col).strip() for col in frame.columns]
    org_cols = [col for col in frame.columns if str(col).strip().lower() == "organism"]
    if not org_cols:
        raise SystemExit("the combined workbook has no 'organism' column")
    org_col = org_cols[0]

    out_dir = PROJECT_ROOT / "results" / f"seed{args.seed}" / "step2" / "_species_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    normalized = frame[org_col].astype(str).map(normalize_organism_name)
    for key, meta in signals.items():
        target = normalize_organism_name(meta["organism"])
        species_frame = frame.loc[normalized == target].copy()
        if species_frame.empty:
            print(f"[missing] {key}: no rows matched organism={meta['organism']!r}")
            continue
        path = out_dir / f"{key}.xlsx"
        species_frame.to_excel(path, index=False)
        curves = species_frame["record_id"].nunique() if "record_id" in species_frame else "n/a"
        print(f"[ok] {key}: {len(species_frame)} points / {curves} curves -> {path}")

    print(f"\nSpecies inputs written to {out_dir}")


if __name__ == "__main__":
    main()
