#!/usr/bin/env python3
"""
Data Preprocessing Module for Cross-Species Transfer Learning.

This module performs basic data cleaning on raw ComBase data for cross-species
transfer learning, WITHOUT feature engineering (features are computed in the model).

Operations include:
- Basic record validation (environment, duration, points)
- Time replicate aggregation
- Food category normalization
- Curve classification (growth/inactivation based on trajectory)

The output is a clean dataset (combase-data.xlsx) that can be directly
used by the MicroTransNet model.

Usage:
    python preprocess_combase.py                        # Default: generate combase-data.xlsx
    python preprocess_combase.py --input path/to/dataset.xlsx --output output.xlsx
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_ROOT / "raw-data"

# Default paths
DEFAULT_STRICT_COMBASE_DIR = DATA_ROOT / "generated_strict_combase"
DEFAULT_RAW_COMBASE = RAW_DATA_DIR / "Combase.xlsx"
DEFAULT_OUTPUT = DATA_ROOT / "combase-data.xlsx"


# =============================================================================
# Utility Functions
# =============================================================================

def safe_float(value) -> float:
    """Convert value to float, returning NaN for invalid values."""
    try:
        result = float(value)
        return result if math.isfinite(result) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def write_json(path: Path, payload) -> None:
    """Write JSON file with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_markdown(path: Path, text: str) -> None:
    """Write Markdown report with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt_int(value) -> str:
    """Format integer-like values for reports."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "NA"


def md_escape(value) -> str:
    """Escape table cell text for Markdown."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    """Render a compact Markdown table."""
    if not rows:
        return "_None._"
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(md_escape(row.get(key, "")) for key, _ in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def parse_logcs(value) -> list[tuple[float, float]] | None:
    """Parse Logcs column into list of (time, log_count) pairs."""
    try:
        parts = [x.strip() for x in str(value).split(";") if x.strip()]
        pairs = [
            (float(parts[i]), float(parts[i + 1]))
            for i in range(0, len(parts) - 1, 2)
        ]
        return pairs if len(pairs) >= 2 else None
    except (TypeError, ValueError, IndexError):
        return None


def unique_time_means(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Aggregate replicate measurements at same time point by taking mean."""
    frame = pd.DataFrame(pairs, columns=["time_h", "log_count"])
    frame = frame.groupby("time_h", as_index=False, sort=True)["log_count"].mean()
    return [(float(row.time_h), float(row.log_count)) for row in frame.itertuples(index=False)]


def raw_input_summary(raw: pd.DataFrame) -> dict:
    """Summarize the raw records read before preprocessing filters."""
    parseable_records = 0
    raw_logcs_points = 0
    for value in raw.get("Logcs", pd.Series([], dtype=object)):
        pairs = parse_logcs(value)
        if pairs is None:
            continue
        parseable_records += 1
        raw_logcs_points += len(pairs)
    return {
        "raw_records": int(len(raw)),
        "raw_curves": int(raw["Record_ID"].astype(str).nunique()) if "Record_ID" in raw else int(len(raw)),
        "raw_parseable_logcs_records": int(parseable_records),
        "raw_logcs_points": int(raw_logcs_points),
    }


# =============================================================================
# Food Category Normalization
# =============================================================================

def normalize_food_category(value: str) -> str:
    """Normalize food category names to standard categories."""
    mapping = {
        "Egg or egg product": "Other",
        "Bread": "Other",
        "Poultry": "Other",
        "Vegetable or fruit and their products": "Vegetable/fruit",
    }
    value = str(value).strip()
    return mapping.get(value, value or "Unknown")


# =============================================================================
# Culture Medium Detection
# =============================================================================

def is_culture_medium(food_category: str, food_name: str) -> bool:
    """Determine if a record is from culture medium (source domain)."""
    category_lower = str(food_category).lower()
    name_lower = str(food_name).lower()
    return (
        category_lower in {"culture medium", "culture media"}
        or "culture medium" in name_lower
    )


# =============================================================================
# Condition Parsing
# =============================================================================

def parse_conditions(conditions_str: str) -> dict:
    """Parse Conditions column into structured features."""
    conditions_str = str(conditions_str).strip()
    if not conditions_str or conditions_str.lower() in {"nan", "none", "-", ""}:
        return {"condition_missing": 1.0}

    result = {
        "condition_missing": 0.0,
        "is_vacuum": 0.0,
        "is_anaerobic": 0.0,
        "is_modified_atmosphere": 0.0,
        "is_smoked": 0.0,
        "is_raw": 0.0,
        "is_cut": 0.0,
        "is_sterilised": 0.0,
        "has_indigenous_flora": 0.0,
        "has_deliberate_competitor": 0.0,
        "is_mixed_strain": 0.0,
        "is_mixed_species": 0.0,
        "is_antibiotic_resistant": 0.0,
        "is_injured": 0.0,
        "inoc_exp_phase": 0.0,
    }

    conditions_lower = conditions_str.lower()
    if "vacuum" in conditions_lower:
        result["is_vacuum"] = 1.0
    if "anaerobic" in conditions_lower or "anaerob" in conditions_lower:
        result["is_anaerobic"] = 1.0
    if "modified atmosphere" in conditions_lower or "map" in conditions_lower:
        result["is_modified_atmosphere"] = 1.0
    if "smoked" in conditions_lower:
        result["is_smoked"] = 1.0
    if "raw" in conditions_lower:
        result["is_raw"] = 1.0
    if "cut" in conditions_lower or "sliced" in conditions_lower:
        result["is_cut"] = 1.0
    if "steril" in conditions_lower or "autoclave" in conditions_lower:
        result["is_sterilised"] = 1.0
    if "indigenous" in conditions_lower or "background" in conditions_lower:
        result["has_indigenous_flora"] = 1.0
    if "competitor" in conditions_lower:
        result["has_deliberate_competitor"] = 1.0
    if "mixed strain" in conditions_lower:
        result["is_mixed_strain"] = 1.0
    if "mixed species" in conditions_lower:
        result["is_mixed_species"] = 1.0
    if "antibiotic" in conditions_lower or "resistant" in conditions_lower:
        result["is_antibiotic_resistant"] = 1.0
    if "injured" in conditions_lower or "stress" in conditions_lower:
        result["is_injured"] = 1.0
    if "exponential" in conditions_lower or "exp" in conditions_lower:
        result["inoc_exp_phase"] = 1.0

    return result


# =============================================================================
# Property Parsing
# =============================================================================

def parse_properties(properties_str: str, temperature: float) -> dict:
    """Parse Properties column into structured features."""
    properties_str = str(properties_str).strip()
    if not properties_str or properties_str.lower() in {"nan", "none", "-", ""}:
        return _empty_properties()

    result = _empty_properties()

    def extract_float(pattern: str, default: float = float("nan")) -> float:
        """Extract float value after a pattern."""
        idx = properties_str.lower().find(pattern.lower())
        if idx == -1:
            return default
        rest = properties_str[idx + len(pattern):]
        match = rest.split(";")[0].split(",")[0].split("%")[0].strip()
        try:
            return float(match)
        except ValueError:
            return default

    # Salt
    salt_val = extract_float("salt", 0.0)
    if salt_val < 1.0:
        salt_val *= 100.0
    result["salt_pct"] = salt_val

    # Other properties
    result["nitrite_ppm"] = extract_float("nitrite", 0.0)
    result["lactate_ppm"] = extract_float("lactate", 0.0)
    result["acetate_ppm"] = extract_float("acetate", 0.0)
    result["citrate_ppm"] = extract_float("citrate", 0.0)
    result["malate_ppm"] = extract_float("malate", 0.0)
    result["sorbate_ppm"] = extract_float("sorbate", 0.0)

    acidulant_val = extract_float("acidulant", 0.0)
    if acidulant_val > 0 and acidulant_val < 1:
        acidulant_val *= 100.0
    result["acidulant_pct"] = acidulant_val
    result["alta_pct"] = extract_float("alta", 0.0)

    # Acid presence flags
    props_lower = properties_str.lower()
    result["has_acetic_acid"] = 1.0 if "acetic" in props_lower else 0.0
    result["has_lactic_acid"] = 1.0 if "lactic" in props_lower else 0.0
    result["has_citric_acid"] = 1.0 if "citric" in props_lower else 0.0
    result["has_malic_acid"] = 1.0 if "malic" in props_lower else 0.0
    result["has_propionic_acid"] = 1.0 if "propionic" in props_lower else 0.0
    result["has_sorbate"] = 1.0 if "sorbate" in props_lower else 0.0
    result["has_alta"] = 1.0 if "alta" in props_lower else 0.0

    organic_acids = [
        result["has_acetic_acid"],
        result["has_lactic_acid"],
        result["has_citric_acid"],
        result["has_malic_acid"],
        result["has_propionic_acid"],
    ]
    result["organic_acid_count"] = sum(organic_acids)

    result["preservative_pct_total"] = (
        result["acidulant_pct"]
        + result["alta_pct"]
        + (result["sorbate_ppm"] / 1000.0)
    )

    # Pre-temperature handling
    if "pre-temp" in props_lower or "pre_temp" in props_lower:
        result["pre_temp_c"] = extract_float("pre_temp", 0.0)
        if math.isfinite(result["pre_temp_c"]) and math.isfinite(temperature):
            result["pre_temp_diff"] = result["pre_temp_c"] - temperature
        else:
            result["pre_temp_diff"] = 0.0
    else:
        result["pre_temp_c"] = 0.0
        result["pre_temp_diff"] = 0.0

    return result


def _empty_properties() -> dict:
    """Return dict with all property fields set to 0.0."""
    return {
        "salt_pct": 0.0,
        "nitrite_ppm": 0.0,
        "lactate_ppm": 0.0,
        "acetate_ppm": 0.0,
        "citrate_ppm": 0.0,
        "malate_ppm": 0.0,
        "sorbate_ppm": 0.0,
        "acidulant_pct": 0.0,
        "alta_pct": 0.0,
        "acidulant_ppm": 0.0,
        "preservative_pct_total": 0.0,
        "has_acetic_acid": 0.0,
        "has_lactic_acid": 0.0,
        "has_citric_acid": 0.0,
        "has_malic_acid": 0.0,
        "has_propionic_acid": 0.0,
        "has_sorbate": 0.0,
        "has_alta": 0.0,
        "organic_acid_count": 0.0,
        "pre_temp_c": 0.0,
        "pre_temp_diff": 0.0,
    }


# =============================================================================
# Time Replicate Aggregation
# =============================================================================

def aggregate_time_replicates(
    pairs: list[tuple[float, float]],
    method: str = "mean",
    is_growth: float = 0.0,
) -> tuple[list[tuple[float, float]], list[dict]]:
    """
    Aggregate replicate measurements at the same time point.

    For growth curves: uses the maximum value at each time point.
    For inactivation curves: uses the minimum value at each time point.
    For unknown: uses mean.
    """
    if len(pairs) == 0:
        return [], []

    time_groups = {}
    for t, y in pairs:
        if t not in time_groups:
            time_groups[t] = []
        time_groups[t].append(y)

    sorted_times = sorted(time_groups.keys())
    aggregated = []
    duplicate_groups = []

    direction = 1 if is_growth >= 0.5 else (-1 if is_growth < 0.5 else 0)

    for t in sorted_times:
        values = time_groups[t]
        if len(values) > 1:
            duplicate_groups.append({
                "time_h": t,
                "replicate_count": len(values),
                "min_value": min(values),
                "max_value": max(values),
            })

        if method == "mean":
            agg_value = sum(values) / len(values)
        elif method == "max":
            agg_value = max(values)
        elif method == "min":
            agg_value = min(values)
        elif method == "growth_direction_aware":
            if direction > 0:
                agg_value = max(values)
            elif direction < 0:
                agg_value = min(values)
            else:
                agg_value = sum(values) / len(values)
        else:
            agg_value = sum(values) / len(values)

        aggregated.append((t, agg_value))

    return aggregated, duplicate_groups


# =============================================================================
# Main Load Function
# =============================================================================

def load_and_preprocess_single(
    path: Path,
    time_replicate_aggregation: str = "mean",
) -> tuple[pd.DataFrame, dict]:
    """
    Load and preprocess a single species Excel file.

    Args:
        path: Path to Excel file
        time_replicate_aggregation: Method for aggregating time replicates

    Returns:
        Tuple of (processed_dataframe, audit_dict)
    """
    raw = pd.read_excel(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw_summary = raw_input_summary(raw)
    organism = str(raw.get("Organism", pd.Series(["Unknown"]*len(raw))).iloc[0]) if len(raw) > 0 else "Unknown"

    rows = []
    skipped = {
        "parse": 0,
        "environment": 0,
        "points": 0,
        "duration": 0,
    }
    per_organism_raw: dict[str, dict] = {}
    per_organism_skipped: dict[str, dict[str, int]] = {}

    def record_organism(record) -> str:
        value = record.get("Organism", organism)
        return str(value) if pd.notna(value) else organism

    for _, record in raw.iterrows():
        org = record_organism(record)
        bucket = per_organism_raw.setdefault(
            org,
            {
                "raw_records": 0,
                "raw_record_ids": set(),
                "raw_parseable_logcs_records": 0,
                "raw_logcs_points": 0,
            },
        )
        bucket["raw_records"] += 1
        bucket["raw_record_ids"].add(str(record.get("Record_ID")))
        pairs = parse_logcs(record.get("Logcs"))
        if pairs is not None:
            bucket["raw_parseable_logcs_records"] += 1
            bucket["raw_logcs_points"] += len(pairs)
        per_organism_skipped.setdefault(org, {key: 0 for key in skipped})

    def add_skip(org: str, reason: str) -> None:
        skipped[reason] += 1
        per_organism_skipped.setdefault(org, {key: 0 for key in skipped})
        per_organism_skipped[org][reason] += 1

    replicate_audit_rows = []

    for _, record in raw.iterrows():
        per_record_organism = record_organism(record)
        pairs = parse_logcs(record.get("Logcs"))
        if pairs is None:
            add_skip(per_record_organism, "parse")
            continue

        temp = safe_float(record.get("Temperature_(C)"))
        ph = safe_float(record.get("pH"))
        aw = safe_float(record.get("Aw"))
        if not all(math.isfinite(v) for v in (temp, ph, aw)) or temp < 0:
            add_skip(per_record_organism, "environment")
            continue

        # Filter negative log counts (with tolerance)
        valid = [(float(t), float(y)) for t, y in pairs if float(y) >= -0.05]

        record_id = str(record.get("Record_ID"))
        # Use strict classification if available, otherwise fallback to Data_Type
        strict_type = str(record.get("Data_Type", "")).strip()
        if strict_type.lower() in {"growth", "inactivation"}:
            is_growth = 1.0 if strict_type.lower() == "growth" else 0.0
        else:
            is_growth = float(str(record.get("is_growth", 0.5)).strip().lower() == "true")

        valid, duplicate_groups = aggregate_time_replicates(
            valid,
            method=time_replicate_aggregation,
            is_growth=is_growth,
        )
        for duplicate_group in duplicate_groups:
            replicate_audit_rows.append({
                "record_id": record_id,
                "time_replicate_aggregation": time_replicate_aggregation,
                **duplicate_group,
            })

        if len(valid) < 3:
            add_skip(per_record_organism, "points")
            continue

        if valid[-1][0] - valid[0][0] > 800:
            add_skip(per_record_organism, "duration")
            continue

        food_category = normalize_food_category(record.get("Food_category", "Unknown"))
        food_name = str(record.get("Food_Name", "Unknown"))
        is_cm = float(is_culture_medium(food_category, food_name))
        y0 = float(valid[0][1])

        common = {
            "record_id": record_id,
            "organism": per_record_organism,
            "food_category": food_category,
            "food_name": food_name,
            "is_culture_medium": is_cm,
            "temperature": temp,
            "ph": ph,
            "aw": aw,
            "y_start": y0,
            "is_growth": is_growth,
            "Data_Type": strict_type if strict_type.lower() in {"growth", "inactivation"} else ("Growth" if is_growth >= 0.5 else "Inactivation"),
            "Source": str(record.get("Source", "Unknown")),
            **parse_conditions(record.get("Conditions", "")),
            **parse_properties(record.get("Properties", ""), temp),
        }

        for point_idx, (t, y) in enumerate(valid):
            rows.append({**common, "point_idx": point_idx, "t": t, "y": y})

    df = pd.DataFrame(rows).reset_index(drop=True)
    per_organism_audits = []
    organisms_seen = sorted(set(per_organism_raw) | set(df["organism"].astype(str).unique() if len(df) > 0 else []))
    for org in organisms_seen:
        part = df[df["organism"].astype(str) == org] if len(df) > 0 else pd.DataFrame()
        raw_bucket = per_organism_raw.get(org, {})
        per_organism_audits.append(
            {
                "organism": org,
                "source_file": str(path),
                "raw_input": {
                    "raw_records": int(raw_bucket.get("raw_records", 0)),
                    "raw_curves": int(len(raw_bucket.get("raw_record_ids", set()))),
                    "raw_parseable_logcs_records": int(raw_bucket.get("raw_parseable_logcs_records", 0)),
                    "raw_logcs_points": int(raw_bucket.get("raw_logcs_points", 0)),
                },
                "skipped": {
                    key: int(per_organism_skipped.get(org, {}).get(key, 0))
                    for key in skipped
                },
                "kept": {
                    "total_points": int(len(part)),
                    "total_curves": int(part["record_id"].nunique()) if len(part) > 0 else 0,
                    "cm_curves": int(part.loc[part["is_culture_medium"] == 1, "record_id"].nunique()) if len(part) > 0 else 0,
                    "food_curves": int(part.loc[part["is_culture_medium"] == 0, "record_id"].nunique()) if len(part) > 0 else 0,
                },
            }
        )

    return df, {
        "organism": organism,
        "source_file": str(path),
        "preprocessing_time": datetime.now().isoformat(),
        "raw_input": raw_summary,
        "options": {
            "time_replicate_aggregation": time_replicate_aggregation,
        },
        "skipped": skipped,
        "kept": {
            "total_points": int(len(df)),
            "total_curves": int(df["record_id"].nunique()) if len(df) > 0 else 0,
            "cm_curves": int(df.loc[df["is_culture_medium"] == 1, "record_id"].nunique()) if len(df) > 0 else 0,
            "food_curves": int(df.loc[df["is_culture_medium"] == 0, "record_id"].nunique()) if len(df) > 0 else 0,
        },
        "per_organism": per_organism_audits,
    }


def load_and_preprocess_all(
    input_dir: Path,
    time_replicate_aggregation: str = "mean",
    organisms: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Load and preprocess all species datasets from a directory.

    Args:
        input_dir: Directory containing strict-standard-dataset.xlsx files
        time_replicate_aggregation: Method for aggregating time replicates
        organisms: Optional list of organism keys to include

    Returns:
        Tuple of (combined_dataframe, audit_dict)
    """
    all_dfs = []
    all_audits = []
    total_skipped = {
        "parse": 0,
        "environment": 0,
        "points": 0,
        "duration": 0,
    }

    # Find all xlsx files
    xlsx_files = sorted(input_dir.glob("*-strict-standard-dataset.xlsx"))

    if organisms:
        organisms_set = set(organisms)
        xlsx_files = [f for f in xlsx_files if any(org.replace("_", " ").lower() in f.name.lower() for org in organisms_set)]

    print(f"[Preprocess] Found {len(xlsx_files)} dataset files", flush=True)

    for xlsx_file in xlsx_files:
        print(f"  Processing: {xlsx_file.name}", flush=True)
        df, audit = load_and_preprocess_single(xlsx_file, time_replicate_aggregation)
        all_dfs.append(df)
        all_audits.append(audit)

        for key in total_skipped:
            total_skipped[key] += audit["skipped"].get(key, 0)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    raw_input = {
        "raw_files": int(len(xlsx_files)),
        "raw_records": int(sum(item.get("raw_input", {}).get("raw_records", 0) for item in all_audits)),
        "raw_curves": int(sum(item.get("raw_input", {}).get("raw_curves", 0) for item in all_audits)),
        "raw_parseable_logcs_records": int(
            sum(item.get("raw_input", {}).get("raw_parseable_logcs_records", 0) for item in all_audits)
        ),
        "raw_logcs_points": int(sum(item.get("raw_input", {}).get("raw_logcs_points", 0) for item in all_audits)),
    }

    per_organism_summary: dict[str, dict] = {}
    for item in all_audits:
        source_rows = item.get("per_organism") or [item]
        for row in source_rows:
            org = str(row.get("organism", "Unknown"))
            bucket = per_organism_summary.setdefault(
                org,
                {
                    "organism": org,
                    "source_files": [],
                    "raw_input": {
                        "raw_records": 0,
                        "raw_curves": 0,
                        "raw_parseable_logcs_records": 0,
                        "raw_logcs_points": 0,
                    },
                    "skipped": {key: 0 for key in total_skipped},
                    "kept": {
                        "total_points": 0,
                        "total_curves": 0,
                        "cm_curves": 0,
                        "food_curves": 0,
                    },
                },
            )
            source_file = row.get("source_file")
            if source_file:
                bucket["source_files"].append(str(source_file))
            for key, value in row.get("raw_input", {}).items():
                if key in bucket["raw_input"]:
                    bucket["raw_input"][key] += int(value)
            for key, value in row.get("skipped", {}).items():
                bucket["skipped"][key] = bucket["skipped"].get(key, 0) + int(value)
            for key, value in row.get("kept", {}).items():
                if key in bucket["kept"]:
                    bucket["kept"][key] += int(value)

    combined_audit = {
        "preprocessing_time": datetime.now().isoformat(),
        "input_dir": str(input_dir),
        "input_files": [str(path) for path in xlsx_files],
        "selected_organisms": organisms,
        "raw_input": raw_input,
        "options": {
            "time_replicate_aggregation": time_replicate_aggregation,
        },
        "skipped": total_skipped,
        "kept": {
            "total_points": int(len(combined)),
            "total_curves": int(combined["record_id"].nunique()) if len(combined) > 0 else 0,
            "total_organisms": int(combined["organism"].nunique()) if len(combined) > 0 else 0,
            "cm_curves": int(combined.loc[combined["is_culture_medium"] == 1, "record_id"].nunique()) if len(combined) > 0 else 0,
            "food_curves": int(combined.loc[combined["is_culture_medium"] == 0, "record_id"].nunique()) if len(combined) > 0 else 0,
        },
        "per_organism": list(per_organism_summary.values()),
        "per_file": all_audits,
    }

    print(
        f"[Preprocess] Combined: points={len(combined):,}, curves={combined['record_id'].nunique() if len(combined) > 0 else 0:,}, "
        f"organisms={combined['organism'].nunique() if len(combined) > 0 else 0:,}",
        flush=True,
    )

    return combined, combined_audit


def build_preprocess_report(
    df: pd.DataFrame,
    audit: dict,
    output_path: Path,
    audit_path: Path,
) -> str:
    """Build a Markdown report describing raw input and final model data."""
    raw = audit.get("raw_input", {})
    kept = audit.get("kept", {})
    skipped = audit.get("skipped", {})
    options = audit.get("options", {})
    per_organism = audit.get("per_organism", [])

    domain_rows = []
    if len(df) > 0:
        for label, mask in [
            ("Culture medium / source", df["is_culture_medium"] == 1),
            ("Food / target", df["is_culture_medium"] == 0),
        ]:
            part = df.loc[mask]
            domain_rows.append({
                "domain": label,
                "points": fmt_int(len(part)),
                "curves": fmt_int(part["record_id"].nunique()),
                "organisms": fmt_int(part["organism"].nunique()),
                "growth_curves": fmt_int(
                    part.loc[part["Data_Type"].astype(str).str.lower() == "growth", "record_id"].nunique()
                ),
                "inactivation_curves": fmt_int(
                    part.loc[part["Data_Type"].astype(str).str.lower() == "inactivation", "record_id"].nunique()
                ),
            })

    organism_rows = []
    if per_organism:
        for item in per_organism:
            item_raw = item.get("raw_input", {})
            item_kept = item.get("kept", {})
            item_skipped = item.get("skipped", {})
            organism_rows.append({
                "organism": item.get("organism", "Unknown"),
                "raw_records": fmt_int(item_raw.get("raw_records")),
                "raw_logcs_points": fmt_int(item_raw.get("raw_logcs_points")),
                "skipped_records": fmt_int(sum(int(v) for v in item_skipped.values())),
                "final_points": fmt_int(item_kept.get("total_points")),
                "final_curves": fmt_int(item_kept.get("total_curves")),
                "cm_curves": fmt_int(item_kept.get("cm_curves")),
                "food_curves": fmt_int(item_kept.get("food_curves")),
            })
    elif len(df) > 0:
        grouped = (
            df.groupby("organism", dropna=False, sort=False)
            .agg(points=("record_id", "size"), curves=("record_id", "nunique"))
            .reset_index()
            .sort_values(["curves", "points"], ascending=False)
        )
        for row in grouped.itertuples(index=False):
            organism_rows.append({
                "organism": row.organism,
                "raw_records": "NA",
                "raw_logcs_points": "NA",
                "skipped_records": fmt_int(sum(int(v) for v in skipped.values())),
                "final_points": fmt_int(row.points),
                "final_curves": fmt_int(row.curves),
                "cm_curves": "NA",
                "food_curves": "NA",
            })

    data_type_rows = []
    if len(df) > 0:
        for data_type, part in df.groupby("Data_Type", dropna=False, sort=False):
            data_type_rows.append({
                "data_type": data_type,
                "points": fmt_int(len(part)),
                "curves": fmt_int(part["record_id"].nunique()),
                "organisms": fmt_int(part["organism"].nunique()),
            })

    category_rows = []
    if len(df) > 0:
        grouped = (
            df.groupby("food_category", dropna=False, sort=False)
            .agg(points=("record_id", "size"), curves=("record_id", "nunique"))
            .reset_index()
            .sort_values(["curves", "points"], ascending=False)
        )
        for row in grouped.head(20).itertuples(index=False):
            category_rows.append({
                "food_category": row.food_category,
                "points": fmt_int(row.points),
                "curves": fmt_int(row.curves),
            })

    skip_rows = [
        {"reason": key, "records": fmt_int(value)}
        for key, value in skipped.items()
        if int(value) != 0
    ]

    source_line = audit.get("source_file") or audit.get("input_dir", "NA")
    fallback_policy = audit.get("fallback_input_policy")
    lines = [
        "# ComBase Preprocessing Report",
        "",
        f"- Generated: {audit.get('preprocessing_time', 'NA')}",
        f"- Source: `{source_line}`",
        f"- Model input file: `{output_path}`",
        f"- Audit JSON: `{audit_path}`",
        "",
        "## Raw Input",
        "",
        f"- Raw files read: {fmt_int(raw.get('raw_files', 1 if audit.get('source_file') else 0))}",
        f"- Raw records read: {fmt_int(raw.get('raw_records'))}",
        f"- Raw unique curves across files: {fmt_int(raw.get('raw_curves'))}",
        f"- Records with parseable Logcs: {fmt_int(raw.get('raw_parseable_logcs_records'))}",
        f"- Raw Logcs point pairs: {fmt_int(raw.get('raw_logcs_points'))}",
        "",
        "## Filtering And Cleaning",
        "",
        f"- Time replicate aggregation: `{options.get('time_replicate_aggregation', 'NA')}`",
        *([f"- Input fallback policy: {fallback_policy}"] if fallback_policy else []),
        "",
        markdown_table(skip_rows, [("reason", "Skipped reason"), ("records", "Records")]),
        "",
        "## Final Model Input",
        "",
        f"- Final rows / points written: {fmt_int(kept.get('total_points'))}",
        f"- Final unique curves: {fmt_int(kept.get('total_curves'))}",
        f"- Final organisms: {fmt_int(kept.get('total_organisms', df['organism'].nunique() if len(df) > 0 and 'organism' in df else 0))}",
        f"- Final CM/source curves: {fmt_int(kept.get('cm_curves'))}",
        f"- Final Food/target curves: {fmt_int(kept.get('food_curves'))}",
        f"- Final columns available to model pipeline: {fmt_int(len(df.columns))}",
        "",
        "## Per-Organism Summary",
        "",
        markdown_table(
            organism_rows,
            [
                ("organism", "Organism"),
                ("raw_records", "Raw records"),
                ("raw_logcs_points", "Raw Logcs points"),
                ("skipped_records", "Skipped records"),
                ("final_points", "Final points"),
                ("final_curves", "Final curves"),
                ("cm_curves", "CM curves"),
                ("food_curves", "Food curves"),
            ],
        ),
        "",
        "## Domain Summary",
        "",
        markdown_table(
            domain_rows,
            [
                ("domain", "Domain"),
                ("points", "Points"),
                ("curves", "Curves"),
                ("organisms", "Organisms"),
                ("growth_curves", "Growth curves"),
                ("inactivation_curves", "Inactivation curves"),
            ],
        ),
        "",
        "## Data Type Summary",
        "",
        markdown_table(
            data_type_rows,
            [
                ("data_type", "Data type"),
                ("points", "Points"),
                ("curves", "Curves"),
                ("organisms", "Organisms"),
            ],
        ),
        "",
        "## Food Category Summary",
        "",
        markdown_table(
            category_rows,
            [("food_category", "Food category"), ("points", "Points"), ("curves", "Curves")],
        ),
        "",
    ]
    return "\n".join(lines)


# =============================================================================
# CLI Interface
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_STRICT_COMBASE_DIR,
        help=f"Directory containing strict-standard-dataset.xlsx files (default: {DEFAULT_STRICT_COMBASE_DIR})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single Excel file to process (overrides --input-dir)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to output Excel file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--organisms",
        nargs="+",
        default=None,
        help="List of organism keys to include (optional)",
    )
    parser.add_argument(
        "--time-replicate-aggregation",
        type=str,
        default="mean",
        choices=["mean", "max", "min", "growth_direction_aware"],
        help="Method for aggregating time replicates (default: mean)",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=None,
        help="Directory to save audit files",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    print(f"[Preprocess] Input directory: {args.input_dir}")
    print(f"[Preprocess] Output will be saved to: {args.output}")

    if args.input:
        # Process single file
        print(f"[Preprocess] Processing single file: {args.input}")
        df, audit = load_and_preprocess_single(args.input, args.time_replicate_aggregation)
    elif (
        args.input_dir == DEFAULT_STRICT_COMBASE_DIR
        and not any(args.input_dir.glob("*-strict-standard-dataset.xlsx"))
        and DEFAULT_RAW_COMBASE.exists()
    ):
        print(
            f"[Preprocess] No strict generated datasets found; falling back to: {DEFAULT_RAW_COMBASE}",
            flush=True,
        )
        df, audit = load_and_preprocess_single(DEFAULT_RAW_COMBASE, args.time_replicate_aggregation)
        audit["fallback_input_policy"] = (
            "Default strict generated ComBase directory was empty or missing, so "
            "the bundled raw Combase.xlsx file was preprocessed instead."
        )
    else:
        # Process all files in directory
        df, audit = load_and_preprocess_all(
            args.input_dir,
            args.time_replicate_aggregation,
            args.organisms,
        )

    # Save output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(args.output, index=False, sheet_name="Sheet1")
    print(f"[Preprocess] Saved processed data to: {args.output}")

    # Save audit
    audit_path = args.output.with_suffix(".audit.json")
    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = args.audit_dir / f"{args.output.stem}.audit.json"
    write_json(audit_path, audit)
    print(f"[Preprocess] Saved audit to: {audit_path}")

    report_path = args.output.with_suffix(".report.md")
    if args.audit_dir:
        report_path = args.audit_dir / f"{args.output.stem}.report.md"
    write_markdown(report_path, build_preprocess_report(df, audit, args.output, audit_path))
    print(f"[Preprocess] Saved Markdown report to: {report_path}")


if __name__ == "__main__":
    main()
