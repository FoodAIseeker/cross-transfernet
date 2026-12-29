#!/usr/bin/env python3
"""Load released MicroTransNet weights and predict bacterial growth.

This script supports the two released model families only:
  * step1: the food-adapted Listeria monocytogenes model (5 folds x snapshot ensemble)
  * step2: the 14 target organism groups (single-split restart ensembles or pooled
    five-fold OOF ensembles)

Weights are downloaded separately from the GitHub Release assets and extracted
into ``weights/`` beside this file.  Input is a CSV/XLSX table with raw conditions
and time points; engineered features are built with the same code used in training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import microtransnet as ptm


def model_kwargs_from_config(config: dict | None, *, hidden: int = 384, emb_dim: int = 48, dropout: float = 0.10) -> dict:
    config = dict(config or {})
    return {
        "hidden": int(config.get("hidden", hidden)),
        "emb_dim": int(config.get("emb_dim", emb_dim)),
        "drop": float(config.get("dropout", config.get("drop", dropout))),
        "use_moe": not bool(config.get("ablate_moe_router", False)),
        "ablate_cpm_residual": bool(config.get("ablate_cpm_residual", False)),
        "use_stress_interaction_extractor": bool(
            config.get("stress_interaction_extractor", config.get("use_stress_interaction_extractor", False))
        ),
        "stress_interaction_hidden": int(config.get("stress_interaction_hidden", 160)),
        "stress_interaction_strength": float(config.get("stress_interaction_strength", 0.22)),
        "stress_interaction_max_gate": float(config.get("stress_interaction_max_gate", 0.70)),
        "stress_interaction_scope": str(config.get("stress_interaction_scope", "cold_cool")),
        "stress_interaction_moderate_threshold": float(
            config.get("stress_interaction_moderate_threshold", 0.22)
        ),
        "use_cold_cool_bounded_expert": bool(
            config.get("cold_cool_bounded_expert", config.get("use_cold_cool_bounded_expert", False))
        ),
        "cold_cool_expert_hidden": int(config.get("cold_cool_expert_hidden", 128)),
        "cold_cool_correction_limit": float(config.get("cold_cool_correction_limit", 1.25)),
        "cold_cool_max_gate": float(config.get("cold_cool_max_gate", 0.85)),
        "teacher_feature_dim": int(config.get("teacher_feature_dim", 0)),
        "teacher_feature_proj_dim": int(config.get("teacher_feature_proj_dim", 32)),
        "teacher_feature_dropout": float(config.get("teacher_feature_dropout", 0.20)),
    }


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".csv", ".txt", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep)
    raise ValueError(f"Unsupported input format: {path.suffix}. Use .csv, .tsv or .xlsx.")


def prepare_raw_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate minimal input columns and fill optional raw columns with defaults."""
    out = df.copy()
    required = ["temperature", "ph", "aw", "y_start", "t"]
    missing_required = [c for c in required if c not in out.columns]
    if missing_required:
        raise ValueError(
            "Input table is missing required columns: " + ", ".join(missing_required)
            + ". Required columns are temperature, ph, aw, y_start and t."
        )
    if "record_id" not in out.columns:
        out["record_id"] = [f"sample_{i + 1}" for i in range(len(out))]
    else:
        out["record_id"] = out["record_id"].fillna("").astype(str)
        blank = out["record_id"].str.strip() == ""
        out.loc[blank, "record_id"] = [f"sample_{i + 1}" for i in np.flatnonzero(blank)]
    for col in ["food_category", "food_name"]:
        if col not in out.columns:
            out[col] = "<UNK>"
        out[col] = out[col].fillna("<UNK>").astype(str)
        out.loc[out[col].str.strip() == "", col] = "<UNK>"
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any():
            raise ValueError(f"Column {col!r} contains missing or non-numeric values.")
    # Original measured endpoint is not needed for prediction; keep it optional.
    if "y" not in out.columns:
        out["y"] = out["y_start"]
    out["y"] = pd.to_numeric(out["y"], errors="coerce").fillna(out["y_start"])
    if "is_growth" not in out.columns:
        out["is_growth"] = 0.0
    out["is_growth"] = pd.to_numeric(out["is_growth"], errors="coerce").fillna(0.0)
    if "point_idx" not in out.columns:
        out["point_idx"] = out.groupby("record_id", sort=False).cumcount().astype(float)
    else:
        out["point_idx"] = pd.to_numeric(out["point_idx"], errors="coerce")
        out["point_idx"] = out["point_idx"].fillna(out.groupby("record_id", sort=False).cumcount())
    # Fill any optional raw feature columns with neutral defaults.
    for col in ptm.BASE_NUMERIC_COLS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    # If organic_acid_count was omitted, derive it from the acid flags.
    flag_cols = ["has_acetic_acid", "has_lactic_acid", "has_citric_acid", "has_malic_acid",
                 "has_propionic_acid", "has_sorbate", "has_alta"]
    if all(c in df.columns for c in flag_cols) and "organic_acid_count" not in df.columns:
        out["organic_acid_count"] = out[flag_cols].sum(axis=1)
    return out


def build_inference_arrays(df: pd.DataFrame, bundle: dict) -> dict:
    """Standardize raw rows using the released checkpoint's scaler and category maps."""
    numeric_cols = list(bundle["numeric_cols"])
    cat_cols = list(bundle["cat_cols"])
    maps = bundle["cat_maps"]
    mean = pd.Series(bundle["scaler"]["mean"], dtype="float64").reindex(numeric_cols).fillna(0.0)
    std = pd.Series(bundle["scaler"]["std"], dtype="float64").reindex(numeric_cols).fillna(1.0)
    std = std.where(std.abs() > 1e-6, 1.0)
    x = (
        df.reindex(columns=numeric_cols)
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype("float64")
    )
    numeric = ((x - mean) / std).to_numpy(np.float32)
    cats = []
    for col in cat_cols:
        mapping = {str(k): int(v) for k, v in maps.get(col, {"<UNK>": 0}).items()}
        unk = mapping.get("<UNK>", 0)
        vals = df[col].fillna("<UNK>").astype(str).map(mapping).fillna(unk).astype(np.int64)
        cats.append(vals.to_numpy())
    cats = np.stack(cats, axis=1) if cats else np.zeros((len(df), 0), dtype=np.int64)
    # Curve-level fields matching ptm.build_arrays.
    t = df["t"].to_numpy(np.float32)
    point_idx = df["point_idx"].to_numpy(np.float32)
    record_id = df["record_id"].astype(str)
    curve_code = record_id.astype("category").cat.codes.to_numpy(np.int64)
    tmin = df.groupby("record_id", sort=False)["t"].transform("min").to_numpy(np.float32)
    tmax = df.groupby("record_id", sort=False)["t"].transform("max").to_numpy(np.float32)
    span = np.maximum(tmax - tmin, 1e-6).astype(np.float32)
    pmax = df.groupby("record_id", sort=False)["point_idx"].transform("max").to_numpy(np.float32)
    return {
        "numeric": numeric,
        "cats": cats,
        "y": df["y"].to_numpy(np.float32),
        "delta_y": (df["y"] - df["y_start"]).to_numpy(np.float32),
        "is_growth": df["is_growth"].to_numpy(np.float32),
        "zone": df["zone"].to_numpy(np.int64),
        "y0": df["y_start"].to_numpy(np.float32),
        "t": t,
        "point_idx": point_idx,
        "curve_code": curve_code,
        "curve_t_max": tmax,
        "curve_span": span,
        "curve_progress": np.clip((t - tmin) / span, 0.0, 1.0).astype(np.float32),
        "is_curve_endpoint": ((point_idx >= pmax - 0.5) | (t >= tmax - 1e-6)).astype(np.float32),
        "prior_growth": df["ctm_growth_delta_prior"].to_numpy(np.float32),
        "prior_inact": df["ctm_inact_delta_prior"].to_numpy(np.float32),
        "raw_ph": df["ph"].to_numpy(np.float32),
        "raw_aw": df["aw"].to_numpy(np.float32),
        "raw_temperature": df["temperature"].to_numpy(np.float32),
        "cardinal_combined": df["cardinal_combined"].to_numpy(np.float32),
        "pseudo_y": np.zeros(len(df), dtype=np.float32),
        "pseudo_weight": np.zeros(len(df), dtype=np.float32),
        "pseudo_confidence": np.zeros(len(df), dtype=np.float32),
        "supervised_weight": np.ones(len(df), dtype=np.float32),
        "record_id": record_id.to_numpy(),
        "cat_maps": maps,
        "scaler": bundle["scaler"],
    }


def load_model(ckpt: dict):
    kwargs = model_kwargs_from_config(ckpt.get("config"))
    cat_sizes = [len(ckpt["cat_maps"].get(col, {"<UNK>": 0})) for col in ckpt["cat_cols"]]
    model = ptm.MicroTransNet(num_dim=len(ckpt["numeric_cols"]), cat_sizes=cat_sizes, **kwargs)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(ptm.DEVICE)
    model.eval()
    return model


def predict_step1(frame: pd.DataFrame, weights_dir: Path, batch_size: int) -> tuple[pd.DataFrame, dict]:
    s1 = weights_dir / "step1"
    bundle_path = s1 / "bundle.pt"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing Step 1 bundle: {bundle_path}")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    profile = ptm.load_ctm_profile(bundle.get("ctm_profile", "listeria_monocytogenes"))
    raw = prepare_raw_frame(frame)
    featured = ptm.add_features(raw, ctm_profile=profile)
    arrays = build_inference_arrays(featured, bundle)
    idx = np.arange(len(featured), dtype=np.int64)
    evals = []
    n_states = 0
    for fold_path in bundle.get("fold_paths", []):
        ckpt = torch.load(s1 / fold_path, map_location="cpu", weights_only=False)
        for state in ckpt.get("snapshot_states", []):
            model = ptm.MicroTransNet(
                num_dim=len(ckpt["numeric_cols"]),
                cat_sizes=[len(ckpt["cat_maps"].get(c, {"<UNK>": 0})) for c in ckpt["cat_cols"]],
                **model_kwargs_from_config(ckpt.get("config")),
            )
            model.load_state_dict(state, strict=True)
            model.to(ptm.DEVICE)
            model.eval()
            evals.append(ptm.evaluate(model, arrays, idx, batch_size=batch_size))
            n_states += 1
    if not evals:
        raise RuntimeError("No Step 1 snapshot weights were found.")
    avg = ptm.average_evaluations(evals)
    info = {"model": "step1", "n_models": n_states, "ctm_profile": bundle.get("ctm_profile")}
    return avg, info


def _species_dirs(root: Path, species: str, fold: int | None) -> list[Path]:
    base = root / "step2" / species
    if not (base / "bundle.pt").exists() and not base.exists():
        available = sorted(p.name for p in (root / "step2").iterdir() if p.is_dir()) if (root / "step2").exists() else []
        raise FileNotFoundError(f"Unknown or unavailable Step 2 species {species!r}. Available: {available}")
    if (base / "bundle.pt").exists():
        return [base]
    dirs = sorted(p for p in base.iterdir() if p.is_dir() and (p / "bundle.pt").exists())
    if fold is not None:
        dirs = [p for p in dirs if p.name == f"fold_{fold}"]
        if not dirs:
            raise ValueError(f"Fold {fold} is not available for {species}; choose 0-4 for pooled OOF species.")
    return dirs


def predict_step2(frame: pd.DataFrame, root: Path, species: str, batch_size: int, fold: int | None) -> tuple[pd.DataFrame, dict]:
    dirs = _species_dirs(root, species, fold)
    all_eval = []
    info = {"model": "step2", "species": species, "n_models": 0, "folds": []}
    for sd in dirs:
        bundle = torch.load(sd / "bundle.pt", map_location="cpu", weights_only=False)
        profile = ptm.load_ctm_profile(bundle.get("ctm_profile", "listeria_monocytogenes"))
        raw = prepare_raw_frame(frame)
        featured = ptm.add_features(raw, ctm_profile=profile)
        arrays = build_inference_arrays(featured, bundle)
        idx = np.arange(len(featured), dtype=np.int64)
        for model_path in bundle.get("model_paths", []):
            ckpt = torch.load(sd / model_path, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            all_eval.append(ptm.evaluate(model, arrays, idx, batch_size=batch_size))
            info["n_models"] += 1
        info["folds"].append(bundle.get("fold"))
    if not all_eval:
        raise RuntimeError("No Step 2 model weights were found.")
    avg = ptm.average_evaluations(all_eval)
    return avg, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict with released MicroTransNet weights.")
    parser.add_argument("stage", choices=["step1", "step2"])
    parser.add_argument("--species", help="Step 2 species key (required for step2)")
    parser.add_argument("--input", required=True, help="CSV/TSV/XLSX input table")
    parser.add_argument("--output", help="Output CSV path (default: <input>.predictions.csv)")
    parser.add_argument("--weights", default=str(Path(__file__).resolve().parent / "weights"),
                        help="Path to extracted weights directory (default: ./weights)")
    parser.add_argument("--fold", type=int, default=None, help="Optional fold 0-4 for pooled OOF species")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    if args.stage == "step2" and not args.species:
        parser.error("--species is required for step2")
    in_path = Path(args.input)
    frame = read_table(in_path)
    weights = Path(args.weights)
    if args.stage == "step1":
        eval_result, info = predict_step1(frame, weights, args.batch_size)
    else:
        eval_result, info = predict_step2(frame, weights, args.species, args.batch_size, args.fold)
    out = frame.copy()
    out["pred"] = np.asarray(eval_result["pred"], dtype=float)
    out["delta"] = out["pred"] - pd.to_numeric(out["y_start"], errors="coerce").to_numpy(float)
    if "p_growth" in eval_result:
        out["p_growth"] = np.asarray(eval_result["p_growth"], dtype=float)
    out_path = Path(args.output) if args.output else in_path.with_suffix(".predictions.csv")
    out.to_csv(out_path, index=False)
    print(json.dumps({**info, "rows": len(out), "output": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
