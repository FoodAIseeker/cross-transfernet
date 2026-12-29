#!/usr/bin/env python3
"""Shared result paths and the progressive-chain teacher script for Step 2.

``run_step2_adaptation.py`` imports this module for three things: the
per-seed result directory, the resolved Step-1 model directory, and the embedded
progressive-chain training script that builds the Step-2 teacher library.

The one-shot pipeline driver, experiment orchestrators, figure and
interpretability entry points that used to live in this file belong to
experiment orchestration and are not part of this release.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULT_ROOT = PROJECT_ROOT / "results"


def seed_dir(seed: int) -> Path:
    return RESULT_ROOT / f"seed{seed}"


def step1_dir(seed: int) -> Path:
    """Directory for the Step-1 Listeria monocytogenes model."""
    return seed_dir(seed) / "step1"


def step1_085plus_repro_dir(seed: int) -> Path:
    """Directory for the submission-facing reproducible 0.85+ protocol."""
    return seed_dir(seed) / "step1_085plus_repro"


def flat_final_model_dir(seed: int) -> Path:
    """Legacy flat directory layout (deprecated)."""
    return RESULT_ROOT / f"final_microtransnet_seed{seed}"


def flat_locked_final_model_dir(seed: int) -> Path:
    """Flat directory for the locked label-100 tail-cap-safe final model."""
    return RESULT_ROOT / f"final_microtransnet_seed{seed}_label100_tailcap_safe"


def resolved_final_model_dir(seed: int) -> Path:
    """Return the available Step-1 model directory, preferring the reproducible protocol."""
    repro = step1_085plus_repro_dir(seed)
    if (repro / "results.json").exists():
        return repro
    unified = step1_dir(seed)
    if (unified / "results.json").exists():
        return unified
    locked_flat = flat_locked_final_model_dir(seed)
    if (locked_flat / "results.json").exists():
        return locked_flat
    # Fallback to legacy flat layout
    flat = flat_final_model_dir(seed)
    if (flat / "results.json").exists():
        return flat
    # Default to unified layout
    return unified


def _build_progressive_chain_script() -> str:
    """Build the progressive chain script as a string."""
    return r'''import os
# Set OMP/MKL env vars before any native library is imported to avoid
# SIGABRT from Intel OpenMP SHM initialization on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
import argparse as _argparse
from copy import deepcopy
from datetime import datetime
import json as _json
import numpy as np
import pandas as pd
import time
import torch
from pathlib import Path as _Path
import sys
import types

# Pathlib pickle compatibility shim
if "pathlib._local" not in sys.modules:
    import pathlib as _pathlib
    _shim = types.ModuleType("pathlib._local")
    for _name in dir(_pathlib):
        if not _name.startswith("_"):
            setattr(_shim, _name, getattr(_pathlib, _name))
    sys.modules["pathlib._local"] = _shim

PROJECT_ROOT = _Path(os.environ["CROSS_TRANSFER_ROOT"]).resolve()
CODE_DIR = _Path(__file__).resolve().parent
RESULT_ROOT = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"

sys.path.insert(0, str(PROJECT_ROOT))
import microtransnet as ptm

DEFAULT_LISTERIA_DIR = RESULT_ROOT / "listeria_main_model"

PROGRESSIVE_RANKING = [
    ("aeromonas_hydrophila", "Aeromonas hydrophila", "aeromonas_hydrophila-strict-standard-dataset.xlsx"),
    ("yersinia_enterocolitica", "Yersinia enterocolitica", "yersinia_enterocolitica-strict-standard-dataset.xlsx"),
    ("lactic_acid_bacteria", "Lactic acid bacteria", "lactic_acid_bacteria-strict-standard-dataset.xlsx"),
    ("salmonella_spp", "Salmonella spp", "salmonella_spp-strict-standard-dataset.xlsx"),
    ("escherichia_coli", "Escherichia coli", "escherichia_coli-strict-standard-dataset.xlsx"),
    ("staphylococcus_aureus", "Staphylococcus aureus", "staphylococcus_aureus-strict-standard-dataset.xlsx"),
    ("campylobacteraceae", "Campylobacteraceae (c.jejuni and relatives)", "campylobacteraceae_c_jejuni_and_relatives-strict-standard-dataset.xlsx"),
    ("clostridium_botulinum_non_prot", "Clostridium botulinum (non-prot.)", "clostridium_botulinum_non_prot-strict-standard-dataset.xlsx"),
    ("enterobacteriaceae", "Enterobacteriaceae", "enterobacteriaceae-strict-standard-dataset.xlsx"),
    ("pseudomonads", "Pseudomonads", "pseudomonads-strict-standard-dataset.xlsx"),
    ("bacillus_cereus", "Bacillus cereus", "bacillus_cereus-strict-standard-dataset.xlsx"),
    ("shigellae_s_flexneri_and_relatives", "Shigellae (s.flexneri and relatives)", "shigellae_s_flexneri_and_relatives-strict-standard-dataset.xlsx"),
    ("brochothrix_thermosphacta", "Brochothrix thermosphacta", "brochothrix_thermosphacta-strict-standard-dataset.xlsx"),
    ("clostridium_perfringens", "Clostridium perfringens", "clostridium_perfringens-strict-standard-dataset.xlsx"),
    ("bacillus_subtilis", "Bacillus subtilis", "bacillus_subtilis-strict-standard-dataset.xlsx"),
    ("bacillus_licheniformis", "Bacillus licheniformis", "bacillus_licheniformis-strict-standard-dataset.xlsx"),
]

def parse_args():
    parser = _argparse.ArgumentParser(description="Scheme B: Progressive Pseudo-label Chain")
    parser.add_argument("--listeria-result-dir", type=_Path, default=DEFAULT_LISTERIA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-seed-offset", type=int, default=100)
    parser.add_argument("--output-name", type=str, default=None)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--food-test-split", choices=["ks", "stratified"], default="ks")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--emb-dim", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--food-lr", type=float, default=6e-4)
    parser.add_argument("--food-epochs", type=int, default=130)
    parser.add_argument("--food-patience", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=8e-5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--pseudo-weight", type=float, default=0.18)
    parser.add_argument("--pseudo-min-confidence", type=float, default=0.42)
    parser.add_argument("--pseudo-max-std", type=float, default=1.20)
    parser.add_argument("--pseudo-std-scale", type=float, default=1.0)
    parser.add_argument("--pseudo-top-fraction", type=float, default=0.65)
    parser.add_argument("--target-pseudo-min-confidence", type=float, default=0.32)
    parser.add_argument("--target-pseudo-max-std", type=float, default=1.65)
    parser.add_argument("--target-pseudo-top-fraction", type=float, default=0.90)
    parser.add_argument("--target-pseudo-max-weight", type=float, default=2.2)
    parser.add_argument("--labeled-food-ratio", type=float, default=0.20)
    parser.add_argument(
        "--label-selection",
        choices=["stratified_random", "coverage"],
        default="coverage",
    )
    parser.add_argument("--min-labeled-val-points", type=int, default=40)
    parser.add_argument(
        "--enforce-label-budget",
        action=_argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--label-budget-ratio", type=float, default=0.20)
    parser.add_argument(
        "--target-internal-labeled-val",
        action=_argparse.BooleanOptionalAction,
        default=True,
        help="Hold out labeled target curves inside each fold when fold validation has too few labeled points.",
    )
    parser.add_argument("--target-internal-labeled-val-ratio", type=float, default=0.25)
    parser.add_argument("--cold-pseudo-multiplier", type=float, default=1.20)
    parser.add_argument("--moderate-pseudo-multiplier", type=float, default=1.45)
    parser.add_argument("--long-time-pseudo-multiplier", type=float, default=1.10)
    parser.add_argument("--long-time-threshold-h", type=float, default=48.0)
    parser.add_argument(
        "--pseudo-only-target",
        action=_argparse.BooleanOptionalAction,
        default=False,
        help="Train target species without using target real labels for optimization.",
    )
    parser.add_argument(
        "--pseudo-retention-all",
        action=_argparse.BooleanOptionalAction,
        default=False,
        help="Keep every finite teacher prediction as a pseudo-label.",
    )
    parser.add_argument(
        "--label-free-progressive",
        action=_argparse.BooleanOptionalAction,
        default=False,
        help="Use fixed progressive order without target-label-based teacher admission.",
    )
    parser.add_argument("--stress-interaction-extractor", action=_argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stress-interaction-hidden", type=int, default=160)
    parser.add_argument("--stress-interaction-strength", type=float, default=0.22)
    parser.add_argument("--stress-interaction-max-gate", type=float, default=0.70)
    parser.add_argument(
        "--stress-interaction-scope",
        choices=["all", "cold_cool", "cold_cool_moderate_stress"],
        default="cold_cool",
    )
    parser.add_argument("--stress-interaction-moderate-threshold", type=float, default=0.22)
    parser.add_argument("--cold-cool-bounded-expert", action=_argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cold-cool-expert-hidden", type=int, default=128)
    parser.add_argument("--cold-cool-correction-limit", type=float, default=1.25)
    parser.add_argument("--cold-cool-max-gate", type=float, default=0.85)
    parser.add_argument("--cold-cool-tail-loss-coef", type=float, default=0.0)
    parser.add_argument("--cold-cool-expert-loss-coef", type=float, default=0.0)
    parser.add_argument("--cold-cool-expert-reg-coef", type=float, default=0.002)
    parser.add_argument("--min-progressive-oof-r2", type=float, default=0.60)
    parser.add_argument("--max-oof-test-divergence", type=float, default=0.15)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--iter2-from", type=str, default=None)
    return parser.parse_args()

def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps(ptm.json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")

CHAIN_RESULT_COLUMNS = [
    "key", "organism", "position", "n_teachers", "teachers",
    "oof_R2", "oof_RMSE", "test_R2", "test_RMSE",
    "pseudo_selection_rate", "fold_r2_values", "admitted",
    "admission_reason", "species_result_dir", "data_file",
]

_COMBINED_COMBASE_CACHE = None

def normalize_organism_name(value):
    text = str(value or "").strip().lower()
    keep = []
    for ch in text:
        keep.append(ch if ch.isalnum() else " ")
    return " ".join("".join(keep).split())

def load_combined_combase():
    global _COMBINED_COMBASE_CACHE
    if _COMBINED_COMBASE_CACHE is not None:
        return _COMBINED_COMBASE_CACHE
    path = DATA_DIR / "combase-data.xlsx"
    if not path.exists():
        return None
    print(f"  Loading combined ComBase fallback: {path}", flush=True)
    frame = pd.read_excel(path)
    frame.columns = [str(col).strip() for col in frame.columns]
    _COMBINED_COMBASE_CACHE = frame
    return frame

def resolve_species_data_file(key, organism, data_filename, out_dir):
    strict_path = DATA_DIR / "generated_strict_combase" / data_filename
    if strict_path.exists():
        return strict_path, {"source": "generated_strict_combase", "rows": None}

    combined = load_combined_combase()
    if combined is None:
        return None, {
            "source": "missing",
            "reason": "Neither generated_strict_combase nor combase-data.xlsx exists.",
        }
    org_cols = [col for col in combined.columns if str(col).strip().lower() == "organism"]
    if not org_cols:
        return None, {
            "source": "combined_combase",
            "reason": "combined ComBase file has no organism column.",
        }
    org_col = org_cols[0]
    target = normalize_organism_name(organism)
    mask = combined[org_col].astype(str).map(normalize_organism_name) == target
    species_frame = combined.loc[mask].copy()
    if species_frame.empty:
        return None, {
            "source": "combined_combase",
            "reason": f"No rows matched organism={organism!r}.",
        }
    species_input_dir = out_dir / "_species_inputs"
    species_input_dir.mkdir(parents=True, exist_ok=True)
    species_path = species_input_dir / f"{key}.xlsx"
    if not species_path.exists():
        species_frame.to_excel(species_path, index=False)
    return species_path, {
        "source": "combined_combase",
        "rows": int(len(species_frame)),
        "curves": int(species_frame["record_id"].nunique()) if "record_id" in species_frame else None,
        "organism_column": org_col,
    }

def safe_metrics(truth, pred, *, df=None, idx=None):
    if df is None or idx is None:
        raise ValueError("Performance metrics require df and idx so t=0 initial concentrations can be excluded.")
    return metrics_for_index(df, idx, pred)

def metrics_for_index(df, idx, pred):
    eval_result = ptm.prediction_result(df, idx, pred)
    return ptm.comprehensive_metrics(df, eval_result)["overall"]

def resolve_fold_paths(source_dir):
    bundle_path = source_dir / ptm.INFERENCE_BUNDLE_FILE
    if not bundle_path.exists():
        bundle_path = source_dir / "microtransnet_inference_bundle.pt"
    if bundle_path.exists():
        bundle = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
        paths = []
        for raw in bundle.get("fold_model_paths", []):
            path = _Path(raw)
            if path.exists():
                paths.append(path)
            else:
                fallback = source_dir / "fold_models" / path.name
                if fallback.exists():
                    paths.append(fallback)
        if paths:
            return paths
    paths = sorted((source_dir / "fold_models").glob("*.pt"))
    if not paths:
        paths = sorted(source_dir.glob("**/chain_fold_*.pt"))
    if not paths:
        paths = sorted(source_dir.glob("**/microtransnet_fold_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No fold checkpoints under {source_dir}")
    return paths

def arrays_from_checkpoint(frame, checkpoint):
    num_cols = list(checkpoint["numeric_cols"])
    cat_cols = list(checkpoint["cat_cols"])
    scaler = checkpoint["scaler"]
    cat_maps = checkpoint["cat_maps"]
    sm = np.array([scaler["mean"].get(c, 0.0) for c in num_cols], dtype=np.float32)
    ss = np.array([scaler["std"].get(c, 1.0) for c in num_cols], dtype=np.float32)
    ss = np.where(ss < 1e-6, 1.0, ss)
    raw_num = frame[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float32)
    numeric = ((raw_num - sm) / ss).astype(np.float32)
    cat_arr = np.zeros((len(frame), len(cat_cols)), dtype=np.int64)
    for ci, col in enumerate(cat_cols):
        mapping = cat_maps.get(col, {})
        for ri, val in enumerate(frame[col].fillna("Unknown").astype(str)):
            cat_arr[ri, ci] = mapping.get(str(val), 0)
    def nc(name, default):
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce").fillna(default).to_numpy(np.float32)
        return np.full(len(frame), default, np.float32)
    truth = nc("truth" if "truth" in frame.columns else "y", 0.0)
    y0 = nc("y_start", 0.0)
    t = nc("t", 0.0)
    zone = nc("zone", 0.0).astype(np.int64)
    is_growth = nc("is_growth", 0.0)
    return {"numeric": numeric, "cats": cat_arr, "y": truth, "delta_y": (truth - y0).astype(np.float32),
            "is_growth": is_growth, "zone": zone, "y0": y0, "t": t,
            "prior_growth": nc("ctm_growth_delta_prior", 0.0), "prior_inact": nc("ctm_inact_delta_prior", 0.0),
            "raw_ph": nc("ph", 7.0), "raw_aw": nc("aw", 0.99), "cardinal_combined": nc("cardinal_combined", 0.0),
            "pseudo_y": np.zeros(len(frame), dtype=np.float32), "pseudo_weight": np.zeros(len(frame), dtype=np.float32),
            "pseudo_confidence": np.zeros(len(frame), dtype=np.float32), "supervised_weight": np.ones(len(frame), dtype=np.float32)}

def model_kwargs_from_config(config, *, hidden=384, emb_dim=48, dropout=0.10, args=None):
    config = dict(config or {})
    # Extract from args if available (args takes precedence over config for step2 chain)
    if args is not None:
        return {
            "hidden": int(getattr(args, "hidden", config.get("hidden", hidden))),
            "emb_dim": int(getattr(args, "emb_dim", config.get("emb_dim", emb_dim))),
            "drop": float(getattr(args, "dropout", config.get("dropout", config.get("drop", dropout)))),
            "use_moe": not bool(config.get("ablate_moe_router", False)),
            "ablate_cpm_residual": bool(config.get("ablate_cpm_residual", False)),
            "use_stress_interaction_extractor": bool(
                getattr(args, "stress_interaction_extractor", 
                        config.get("stress_interaction_extractor", 
                                   config.get("use_stress_interaction_extractor", False)))
            ),
            "stress_interaction_hidden": int(
                getattr(args, "stress_interaction_hidden", config.get("stress_interaction_hidden", 160))
            ),
            "stress_interaction_strength": float(
                getattr(args, "stress_interaction_strength", config.get("stress_interaction_strength", 0.22))
            ),
            "stress_interaction_max_gate": float(
                getattr(args, "stress_interaction_max_gate", config.get("stress_interaction_max_gate", 0.70))
            ),
            "stress_interaction_scope": str(
                getattr(args, "stress_interaction_scope", config.get("stress_interaction_scope", "cold_cool"))
            ),
            "stress_interaction_moderate_threshold": float(
                getattr(args, "stress_interaction_moderate_threshold", 
                        config.get("stress_interaction_moderate_threshold", 0.22))
            ),
            "use_cold_cool_bounded_expert": bool(
                getattr(args, "cold_cool_bounded_expert",
                        config.get("cold_cool_bounded_expert", 
                                   config.get("use_cold_cool_bounded_expert", False)))
            ),
            "cold_cool_expert_hidden": int(
                getattr(args, "cold_cool_expert_hidden", config.get("cold_cool_expert_hidden", 128))
            ),
            "cold_cool_correction_limit": float(
                getattr(args, "cold_cool_correction_limit", config.get("cold_cool_correction_limit", 1.25))
            ),
            "cold_cool_max_gate": float(
                getattr(args, "cold_cool_max_gate", config.get("cold_cool_max_gate", 0.85))
            ),
            # NOTE: intentionally config-only (not args-priority). evaluate_fold_ensemble()
            # reconstructs teacher/bridge models with this same `args` namespace, so if the
            # target student's --teacher-feature-dim leaked in here via args, every rebuilt
            # teacher checkpoint would also try to grow a teacher-feature input branch it was
            # never trained with. Reading strictly from each checkpoint's own `config` keeps
            # teacher reconstruction and the target student architecture independent.
            "teacher_feature_dim": int(config.get("teacher_feature_dim", 0)),
            "teacher_feature_proj_dim": int(config.get("teacher_feature_proj_dim", 32)),
            "teacher_feature_dropout": float(config.get("teacher_feature_dropout", 0.20)),
        }
    # Fallback to config-only mode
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

def build_model(num_dim, cat_sizes, config, *, hidden=384, emb_dim=48, dropout=0.10, args=None):
    kwargs = model_kwargs_from_config(config, hidden=hidden, emb_dim=emb_dim, dropout=dropout, args=args)
    return ptm.MicroTransNet(num_dim=num_dim, cat_sizes=cat_sizes, **kwargs).to(ptm.DEVICE)

def load_compatible_state(model, state):
    own = model.state_dict()
    compatible = {}
    skipped = []
    for key, value in state.items():
        if key in own and tuple(own[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return {
        "loaded_tensors": int(len(compatible)),
        "skipped_tensors": int(len(skipped)),
        "missing_tensors": int(len(missing)),
        "unexpected_tensors": int(len(unexpected)),
    }

def warm_start_from_teacher(model, teachers):
    loaded = []
    for teacher_name, teacher_dir in reversed(list(teachers)):
        try:
            teacher_paths = resolve_fold_paths(_Path(teacher_dir))
        except Exception as exc:
            continue
        if not teacher_paths:
            continue
        ckpt = torch.load(str(teacher_paths[0]), map_location="cpu", weights_only=False)
        loaded.append(
            {
                "teacher": teacher_name,
                "checkpoint": str(teacher_paths[0]),
                "state": ckpt.get("model", ckpt),
            }
        )
    if loaded:
        own = model.state_dict()
        merged = {}
        tensor_counts = {}
        # Recent bridge teachers get more influence, while earlier teachers
        # still contribute compatible backbone parameters.
        raw_weights = np.asarray([0.55**pos for pos in range(len(loaded))], dtype=np.float64)
        raw_weights = raw_weights / max(float(raw_weights.sum()), 1e-12)
        for name, current in own.items():
            matches = [
                (item["state"][name], float(raw_weights[pos]))
                for pos, item in enumerate(loaded)
                if name in item["state"] and tuple(item["state"][name].shape) == tuple(current.shape)
            ]
            if not matches:
                merged[name] = current
                continue
            tensor_counts[name] = len(matches)
            if current.is_floating_point():
                value = current.new_zeros(current.shape)
                total_weight = 0.0
                for tensor, weight in matches:
                    value = value + tensor.to(device=current.device, dtype=current.dtype) * float(weight)
                    total_weight += float(weight)
                merged[name] = value / max(total_weight, 1e-12)
            else:
                merged[name] = matches[0][0].to(device=current.device, dtype=current.dtype)
        missing, unexpected = model.load_state_dict(merged, strict=False)
        return {
            "teacher": loaded[0]["teacher"],
            "teachers": [item["teacher"] for item in loaded],
            "checkpoint": loaded[0]["checkpoint"],
            "checkpoints": [item["checkpoint"] for item in loaded],
            "loaded_tensors": int(sum(1 for value in tensor_counts.values() if value > 0)),
            "multi_teacher_parameter_fusion": True,
            "teacher_weights": {
                item["teacher"]: float(raw_weights[pos])
                for pos, item in enumerate(loaded)
            },
            "missing_tensors": int(len(missing)),
            "unexpected_tensors": int(len(unexpected)),
        }
    return {
        "teacher": None,
        "checkpoint": None,
        "loaded_tensors": 0,
        "skipped_tensors": 0,
        "missing_tensors": 0,
        "unexpected_tensors": 0,
    }

def evaluate_fold_ensemble(frame, source_dir, batch_size, args):
    paths = resolve_fold_paths(source_dir)
    bundle_path = source_dir / ptm.INFERENCE_BUNDLE_FILE
    if not bundle_path.exists():
        bundle_path = source_dir / "microtransnet_inference_bundle.pt"
    config = {}
    if bundle_path.exists():
        bundle = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
        config = bundle.get("config", {})
    fold_evals = []
    for path in paths:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        arrays = arrays_from_checkpoint(frame, ckpt)
        cat_sizes = [len(ckpt["cat_maps"].get(col, {"<UNK>": 0})) for col in ckpt["cat_cols"]]
        ckpt_config = ckpt.get("config", {})
        model_config = {**config, **ckpt_config}
        model = build_model(
            num_dim=len(ckpt["numeric_cols"]),
            cat_sizes=cat_sizes,
            config=model_config,
            hidden=args.hidden,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            args=args,
        )
        ptm.load_microtransnet_state(model, ckpt["model"], strict=False)
        model.eval()
        fold_evals.append(ptm.evaluate(model, arrays, np.arange(len(frame)), batch_size=batch_size))
    return ptm.average_evaluations(fold_evals)

def evaluate_teacher_penultimate_features(frame, source_dir, batch_size, args):
    """Extract a teacher's penultimate-layer features (pre-head representation `h`)
    for every row in `frame`, averaged across the teacher's k folds.

    This is a read-only, frozen-backbone feature extractor used to feed the target
    student with distilled teacher representations (feature-level distillation). It
    never backprops into the teacher and never touches Step-1's own training path.

    Important: we always rebuild the teacher with ``teacher_feature_dim=0`` to avoid
    a circular dependency.  If a few-shot student (trained with teacher-feature
    distillation) later becomes a teacher for a subsequent target species, its saved
    checkpoint has an augmented input layer (base_dim + proj_dim columns). We cannot
    supply the teacher-of-teacher features here without infinite recursion, so we
    rebuild only the clean backbone by slicing the extra columns out of the input
    layer before loading. All residual blocks, heads, and other layers load normally
    via load_microtransnet_state(strict=False).
    """
    paths = resolve_fold_paths(source_dir)
    bundle_path = source_dir / ptm.INFERENCE_BUNDLE_FILE
    if not bundle_path.exists():
        bundle_path = source_dir / "microtransnet_inference_bundle.pt"
    config = {}
    if bundle_path.exists():
        bundle = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
        config = bundle.get("config", {})
    fold_features = []
    for path in paths:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        arrays = arrays_from_checkpoint(frame, ckpt)
        cat_sizes = [len(ckpt["cat_maps"].get(col, {"<UNK>": 0})) for col in ckpt["cat_cols"]]
        ckpt_config = ckpt.get("config", {})
        # Force teacher_feature_dim=0 so we always reconstruct the clean backbone.
        model_config = {**config, **ckpt_config, "teacher_feature_dim": 0}
        model = build_model(
            num_dim=len(ckpt["numeric_cols"]),
            cat_sizes=cat_sizes,
            config=model_config,
            hidden=args.hidden,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            args=args,
        )
        # If the checkpoint was saved with teacher_feature_dim > 0 (i.e. this teacher was
        # itself a distillation student), slice the extra teacher-feature columns out of the
        # input layer so load_microtransnet_state can copy all other layers normally.
        teacher_feat_dim_in_ckpt = int(
            ckpt_config.get("teacher_feature_dim", config.get("teacher_feature_dim", 0))
        )
        state = ckpt.get("model", {})
        if teacher_feat_dim_in_ckpt > 0:
            own_state = model.state_dict()
            state = dict(state)
            for ln_key in ("input.0.weight", "input.0.bias"):
                if ln_key in state and ln_key in own_state:
                    t = state[ln_key]
                    expected = own_state[ln_key].shape[0]
                    if t.shape[0] > expected:
                        state[ln_key] = t[:expected].clone()
            if "input.1.weight" in state and "input.1.weight" in own_state:
                t = state["input.1.weight"]
                expected_cols = own_state["input.1.weight"].shape[1]
                if t.shape[1] > expected_cols:
                    state["input.1.weight"] = t[:, :expected_cols].clone()
        ptm.load_microtransnet_state(model, state, strict=False)
        model.eval()
        ds = ptm.PointDataset(arrays, np.arange(len(frame), dtype=np.int64))
        loader = ptm.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        chunks = []
        with torch.no_grad():
            for raw in loader:
                b = ptm.batch_to_device(raw)
                parts = model(
                    b["numeric"], b["cats"], b["zone"], b["y0"], b["t"],
                    b["prior_growth"], b["prior_inact"],
                    b["raw_ph"], b["raw_aw"], b["cardinal_combined"], b["raw_temperature"],
                )
                chunks.append(parts["penultimate_features"].detach().cpu().numpy())
        fold_features.append(np.concatenate(chunks, axis=0).astype(np.float32))
    return np.mean(np.stack(fold_features, axis=0), axis=0).astype(np.float32)

def composite_confidence(p_growth, blend, aleatoric_std, args):
    router_conf = np.abs(p_growth - 0.5) * 2.0
    blend_conf = 1.0 - 0.30 * np.abs(blend - 0.5) * 2.0
    unc_conf = np.exp(-aleatoric_std / float(args.pseudo_std_scale))
    return np.clip(router_conf * blend_conf * unc_conf, 0.0, 1.0)

def generate_multi_teacher_pseudo_labels(target_frame, teachers, train_idx, arrays, args, batch_size):
    n_candidates = len(target_frame)
    all_preds, all_p_growth, all_blend, all_logvar = [], [], [], []
    for teacher_name, teacher_dir in teachers:
        print(f"      Teacher '{teacher_name}' evaluating {n_candidates} rows...", flush=True)
        eval_result = evaluate_fold_ensemble(target_frame, teacher_dir, batch_size, args)
        all_preds.append(eval_result["pred"].astype(np.float32))
        all_p_growth.append(eval_result["p_growth"].astype(np.float32))
        all_blend.append(eval_result["blend"].astype(np.float32))
        all_logvar.append(eval_result["logvar"].astype(np.float32))
    avg_pred = np.mean(all_preds, axis=0)
    avg_p_growth = np.mean(all_p_growth, axis=0)
    avg_blend = np.mean(all_blend, axis=0)
    avg_logvar = np.mean(all_logvar, axis=0)
    aleatoric_std = np.sqrt(np.exp(np.clip(avg_logvar, -10.0, 5.0)))
    confidence = composite_confidence(avg_p_growth, avg_blend, aleatoric_std, args)
    zone = target_frame["zone"].to_numpy(np.int64)
    t_arr = target_frame["t"].to_numpy(np.float32)
    keep = ((confidence >= float(args.pseudo_min_confidence)) & (aleatoric_std <= float(args.pseudo_max_std)) & np.isfinite(avg_pred))
    if bool(args.pseudo_retention_all):
        keep = np.isfinite(avg_pred)
    elif float(args.pseudo_top_fraction) < 0.999:
        n_keep = int(keep.sum())
        n_select = max(1, int(n_keep * float(args.pseudo_top_fraction)))
        if n_select < n_keep:
            thresh = np.sort(confidence[keep])[max(0, n_keep - n_select - 1)]
            keep = keep & (confidence >= thresh)
    pseudo_weight = np.zeros(n_candidates, dtype=np.float32)
    if int(keep.sum()) > 0:
        sc = confidence[keep] / max(float(confidence[keep].mean()), 1e-6)
        pseudo_weight[keep] = np.clip(sc, 0.05, 1.5).astype(np.float32)
    pseudo_weight[keep & (zone == 1)] *= float(args.cold_pseudo_multiplier)
    pseudo_weight[keep & (zone == 3)] *= float(args.moderate_pseudo_multiplier)
    pseudo_weight[keep & (t_arr >= float(args.long_time_threshold_h))] *= float(args.long_time_pseudo_multiplier)
    pseudo_weight = np.clip(pseudo_weight, 0.0, float(args.target_pseudo_max_weight)).astype(np.float32)
    arrays["pseudo_y"][train_idx] = avg_pred
    arrays["pseudo_confidence"][train_idx] = confidence
    arrays["pseudo_weight"][train_idx] = pseudo_weight
    return {"enabled": True, "teachers": [name for name, _ in teachers], "candidate_points": n_candidates,
            "selected_points": int(keep.sum()), "selection_rate": float(keep.sum() / max(n_candidates, 1)),
            "pseudo_min_confidence": float(args.pseudo_min_confidence), "pseudo_max_std": float(args.pseudo_max_std)}

def train_species_chain_step(organism, key, data_file, teachers, out_dir, args):
    species_dir = out_dir / f"{key}"
    species_dir.mkdir(parents=True, exist_ok=True)
    fold_dir = species_dir / "fold_models"
    history_dir = species_dir / "training_history"
    fold_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    ptm.set_seed(int(args.seed) + int(args.train_seed_offset))
    ctm_profile_key = ptm.infer_ctm_profile_from_data(data_file)
    ctm_profile = ptm.load_ctm_profile(ctm_profile_key)
    print(f"    [CPM] profile={ctm_profile['profile']}", flush=True)
    df = ptm.load_data(data_file, ctm_profile=ctm_profile, time_replicate_aggregation="trajectory")
    if "strict_is_culture_medium" in df.columns:
        df.rename(columns={"strict_is_culture_medium": "is_culture_medium"}, inplace=True)
    n_curves = df["record_id"].nunique()
    n_pts = len(df)
    print(f"    Loaded: {n_pts:,} pts / {n_curves:,} curves from {data_file.name}", flush=True)
    if n_pts == 0:
        raise ValueError(f"No data in {data_file}")
    food_train_idx, food_test_idx, split_info = ptm.make_food_train_test_split(df, args.food_test_split, args.test_ratio, args.seed)
    food_folds = ptm.stratified_record_folds(df, food_train_idx, args.folds, args.seed + 13)
    labeled_food_ratio = 0.0 if bool(args.pseudo_only_target) else float(args.labeled_food_ratio)
    labeled_food_idx, pseudo_only_food_idx, labeled_food_info = ptm.select_labeled_food_subset(
        df,
        food_train_idx,
        labeled_food_ratio,
        args.seed + 313,
        strategy=args.label_selection,
        food_folds=food_folds,
        min_labeled_val_points=args.min_labeled_val_points,
        enforce_label_budget=bool(args.enforce_label_budget),
        label_budget_ratio=(
            args.label_budget_ratio
            if args.label_budget_ratio is not None
            else labeled_food_ratio
        ),
    )
    train_curves = df.loc[food_train_idx, "record_id"].nunique()
    test_curves = df.loc[food_test_idx, "record_id"].nunique()
    print(f"    Split: train={len(food_train_idx):,} pts/{train_curves} curves; test={len(food_test_idx):,} pts/{test_curves} curves", flush=True)
    print(
        f"    Target labels: labeled={len(labeled_food_idx):,} pts/"
        f"{df.loc[labeled_food_idx, 'record_id'].nunique():,} curves; "
        f"pseudo-only={len(pseudo_only_food_idx):,} pts/"
        f"{df.loc[pseudo_only_food_idx, 'record_id'].nunique():,} curves",
        flush=True,
    )
    arrays = ptm.build_arrays(df, scaler_idx=food_train_idx, category_idx=food_train_idx)
    print(f"    Generating multi-teacher pseudo-labels ({len(teachers)} teachers)...", flush=True)
    if len(pseudo_only_food_idx) > 0:
        sliced_frame = df.loc[pseudo_only_food_idx].reset_index(drop=True)
        pseudo_info = generate_multi_teacher_pseudo_labels(
            sliced_frame,
            teachers,
            pseudo_only_food_idx,
            arrays,
            args,
            args.batch_size,
        )
    else:
        pseudo_info = {
            "enabled": bool(args.pseudo_weight > 0),
            "teachers": [name for name, _ in teachers],
            "candidate_points": 0,
            "selected_points": 0,
            "selection_rate": 0.0,
            "pseudo_min_confidence": float(args.pseudo_min_confidence),
            "pseudo_max_std": float(args.pseudo_max_std),
        }
    pseudo_info["selection_rate_over_food_train"] = float(
        pseudo_info["selected_points"] / max(int(len(food_train_idx)), 1)
    )
    pseudo_info["selection_rate_over_pseudo_pool"] = float(pseudo_info["selection_rate"])
    print(f"    Pseudo: {pseudo_info['selected_points']}/{pseudo_info['candidate_points']} ({pseudo_info['selection_rate']:.1%}) selected", flush=True)
    n_total = len(df)
    oof_pred = np.full(n_total, np.nan, dtype=np.float32)
    oof_p_growth = np.full(n_total, 0.5, dtype=np.float32)
    oof_blend = np.full(n_total, 0.5, dtype=np.float32)
    oof_parts = {k: np.full(n_total, np.nan, dtype=np.float32) for k in ptm.EVAL_MECHANISM_KEYS}
    oof_cold = np.full(n_total, 0.0, dtype=np.float32)
    oof_moderate = np.full(n_total, 0.0, dtype=np.float32)
    fold_r2_values = []
    fold_train_counts = []
    warm_start_records = []
    for fold, (fold_train_idx, fold_val_idx) in enumerate(food_folds, start=1):
        print(f"    [Fold {fold}/{len(food_folds)}] train={len(fold_train_idx):,} val={len(fold_val_idx):,}", flush=True)
        fold_train_idx = np.asarray(fold_train_idx, dtype=np.int64)
        fold_val_idx = np.asarray(fold_val_idx, dtype=np.int64)
        fold_train_labeled_idx = np.intersect1d(
            fold_train_idx,
            np.asarray(labeled_food_idx, dtype=np.int64),
            assume_unique=False,
        ).astype(np.int64)
        supervision = ptm.resolve_fold_supervision_indices(
            df,
            fold_train_idx,
            fold_val_idx,
            labeled_food_idx,
            args,
            fold,
        )
        fold_train_labeled_idx = np.asarray(supervision["train_labeled_idx"], dtype=np.int64)
        fold_val_selection_idx = np.asarray(supervision["validation_idx"], dtype=np.int64)
        fold_train_pseudo_only_idx = np.intersect1d(
            np.asarray(supervision["train_unlabeled_idx"], dtype=np.int64),
            np.asarray(pseudo_only_food_idx, dtype=np.int64),
            assume_unique=False,
        ).astype(np.int64)
        fold_train_effective_idx = np.union1d(
            fold_train_labeled_idx,
            fold_train_pseudo_only_idx,
        ).astype(np.int64)
        # The default protocol uses only the labeled target subset for
        # supervised optimization. Pseudo-only experiments keep this path off.
        arrays["supervised_weight"][:] = 0.0
        if not bool(args.pseudo_only_target) and len(fold_train_labeled_idx) > 0:
            arrays["supervised_weight"][fold_train_labeled_idx] = 1.0
        pseudo_selected = int((arrays["pseudo_weight"][fold_train_pseudo_only_idx] > 0.0).sum())
        supervised_points = int(arrays["supervised_weight"][fold_train_effective_idx].sum())
        print(
            f"      labeled_supervised={supervised_points:,} pts; "
            f"pseudo-pool={len(fold_train_pseudo_only_idx):,} pts; "
            f"pseudo-labeled={pseudo_selected:,} pts; "
            f"val_select={len(fold_val_selection_idx):,} pts",
            flush=True,
        )
        model = build_model(
            num_dim=len(ptm.NUMERIC_COLS),
            cat_sizes=[len(arrays["cat_maps"][col]) for col in ptm.CAT_COLS],
            config=vars(args),
            hidden=args.hidden,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            args=args,
        )
        warm_info = warm_start_from_teacher(model, teachers)
        warm_info.update({"fold": int(fold)})
        warm_start_records.append(warm_info)
        print(
            f"      warm-start teacher={warm_info.get('teacher')} loaded_tensors={warm_info.get('loaded_tensors')}",
            flush=True,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.food_lr, weight_decay=args.weight_decay, amsgrad=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.food_epochs, eta_min=args.food_lr * 0.05)
        train_ds = ptm.PointDataset(arrays, fold_train_effective_idx)
        val_ds = ptm.PointDataset(arrays, fold_val_selection_idx)
        fold_train_counts.append(
            {
                "fold": int(fold),
                "fold_train_points": int(len(fold_train_effective_idx)),
                "labeled_train_points": int(len(fold_train_labeled_idx)),
                "pseudo_pool_train_points": int(len(fold_train_pseudo_only_idx)),
                "pseudo_train_points": int(pseudo_selected),
                "supervised_train_points": int(supervised_points),
                "val_selection_points": int(len(fold_val_selection_idx)),
                "validation_info": supervision.get("validation_info", {}),
            }
        )
        train_loader = ptm.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = ptm.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        best_state, best_score, bad = None, -1e18, 0
        epoch_rows = []
        for ep in range(1, args.food_epochs + 1):
            model.train()
            tloss, nb = 0.0, 0.0
            for batch in train_loader:
                batch = {k: v.to(ptm.DEVICE) for k, v in batch.items()}
                out = model(
                    numeric=batch["numeric"], cats=batch["cats"],
                    zone=batch["zone"].long(), y0=batch["y0"], t=batch["t"],
                    prior_growth=batch["prior_growth"], prior_inact=batch["prior_inact"],
                    raw_ph=batch.get("raw_ph"), raw_aw=batch.get("raw_aw"),
                    cardinal_combined=batch.get("cardinal_combined"),
                    raw_temperature=batch.get("raw_temperature"),
                )
                loss = ptm.loss_fn(out, batch, phase="fold", pseudo_coef=args.pseudo_weight, args=args)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                tloss += float(loss.detach())
                nb += 1
            sched.step()
            if ep % args.eval_every == 0 or ep == args.food_epochs:
                model.eval()
                vp, vt = [], []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(ptm.DEVICE) for k, v in batch.items()}
                        out = model(
                            numeric=batch["numeric"], cats=batch["cats"],
                            zone=batch["zone"].long(), y0=batch["y0"], t=batch["t"],
                            prior_growth=batch["prior_growth"], prior_inact=batch["prior_inact"],
                            raw_ph=batch.get("raw_ph"), raw_aw=batch.get("raw_aw"),
                            cardinal_combined=batch.get("cardinal_combined"),
                            raw_temperature=batch.get("raw_temperature"),
                        )
                        vp.append(out["pred"].cpu().numpy())
                        if not bool(args.pseudo_only_target):
                            vt.append(batch["y"].cpu().numpy())
                vp = np.concatenate(vp)
                if bool(args.pseudo_only_target):
                    pseudo_target = arrays["pseudo_y"][fold_val_selection_idx]
                    pseudo_eval_weight = arrays["pseudo_weight"][fold_val_selection_idx]
                    pseudo_denom = float(np.sum(pseudo_eval_weight))
                    if pseudo_denom > 0.0:
                        pseudo_rmse = float(
                            np.sqrt(
                                np.sum(pseudo_eval_weight * (vp - pseudo_target) ** 2)
                                / pseudo_denom
                            )
                        )
                    else:
                        pseudo_rmse = float("inf")
                    score = -pseudo_rmse
                    epoch_rows.append(
                        {
                            "fold": fold,
                            "epoch": ep,
                            "train_loss": tloss / max(nb, 1),
                            "val_R2": float("nan"),
                            "val_pseudo_RMSE": pseudo_rmse,
                            "score": score,
                        }
                    )
                else:
                    vt = np.concatenate(vt)
                    m = metrics_for_index(df, fold_val_selection_idx, vp)
                    if int(m.get("n", 0)) >= 5:
                        score = ptm.selection_score({"overall": m, "zones": {}})
                        fold_r2_values.append(m.get("R2", float("nan")))
                    else:
                        score = -1e18
                        fold_r2_values.append(float("nan"))
                    epoch_rows.append(
                        {
                            "fold": fold,
                            "epoch": ep,
                            "train_loss": tloss / max(nb, 1),
                            "val_R2": m.get("R2") if int(m.get("n", 0)) >= 5 else float("nan"),
                            "val_pseudo_RMSE": float("nan"),
                            "score": score,
                        }
                    )
                if score > best_score:
                    best_score = score
                    best_state = deepcopy(model.state_dict())
                    bad = 0
                else:
                    bad += 1
                if bad >= args.food_patience:
                    print(f"      Early stop ep {ep}", flush=True)
                    break
        if best_state is not None:
            ptm.load_microtransnet_state(model, best_state)
        ckpt = {"model": model.state_dict(), "fold": fold, "numeric_cols": ptm.NUMERIC_COLS, "cat_cols": ptm.CAT_COLS,
                "cat_maps": arrays["cat_maps"], "scaler": arrays["scaler"], "config": vars(args),
                "pseudo_info": pseudo_info,
                "teachers": [t[0] for t in teachers],
                "warm_start": warm_info,
                "training_protocol": (
                    "strict_100pct_pseudo_only"
                    if bool(args.pseudo_only_target)
                    else "target_real_labels_plus_filtered_pseudo"
                )}
        torch.save(ckpt, str(fold_dir / f"chain_fold_{fold}.pt"))
        model.eval()
        full_val_ds = ptm.PointDataset(arrays, fold_val_idx)
        full_val_loader = ptm.DataLoader(full_val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        preds, pgr, blend_v = [], [], []
        parts_v = {k: [] for k in ptm.EVAL_MECHANISM_KEYS}
        with torch.no_grad():
            for batch in full_val_loader:
                batch = {k: v.to(ptm.DEVICE) for k, v in batch.items()}
                out = model(
                    numeric=batch["numeric"], cats=batch["cats"],
                    zone=batch["zone"].long(), y0=batch["y0"], t=batch["t"],
                    prior_growth=batch["prior_growth"], prior_inact=batch["prior_inact"],
                    raw_ph=batch.get("raw_ph"), raw_aw=batch.get("raw_aw"),
                    cardinal_combined=batch.get("cardinal_combined"),
                    raw_temperature=batch.get("raw_temperature"),
                )
                preds.append(out["pred"].cpu().numpy())
                pgr.append(out["p_growth"].cpu().numpy())
                blend_v.append(out["blend"].cpu().numpy())
                for k in ptm.EVAL_MECHANISM_KEYS:
                    parts_v[k].append(out.get(k, torch.zeros(len(out["pred"]))).cpu().numpy())
        oof_pred[fold_val_idx] = np.concatenate(preds)
        oof_p_growth[fold_val_idx] = np.concatenate(pgr)
        oof_blend[fold_val_idx] = np.concatenate(blend_v)
        for k in ptm.EVAL_MECHANISM_KEYS:
            oof_parts[k][fold_val_idx] = np.concatenate(parts_v[k])
        pd.DataFrame(epoch_rows).to_csv(history_dir / f"fold_{fold}.csv", index=False)
    print("    Final evaluation...", flush=True)
    _excluded = {"p_growth", "blend", "cold_gate", "moderate_gate"}
    food_oof = ptm.prediction_result(
        df, food_train_idx, oof_pred[food_train_idx],
        p_growth=oof_p_growth[food_train_idx],
        blend=oof_blend[food_train_idx],
        **{k: oof_parts[k][food_train_idx] for k in ptm.EVAL_MECHANISM_KEYS if k not in _excluded},
    )
    fold_test_preds = []
    for fold in range(1, args.folds + 1):
        ckpt = torch.load(str(fold_dir / f"chain_fold_{fold}.pt"), map_location="cpu", weights_only=False)
        ckpt_config = ckpt.get("config", vars(args))
        model = build_model(
            num_dim=len(ptm.NUMERIC_COLS),
            cat_sizes=[len(arrays["cat_maps"][col]) for col in ptm.CAT_COLS],
            config=ckpt_config,
            hidden=args.hidden,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            args=args,
        )
        ptm.load_microtransnet_state(model, ckpt["model"], strict=False)
        eval_out = ptm.evaluate(model, arrays, food_test_idx, batch_size=args.batch_size)
        fold_test_preds.append(eval_out["pred"])
    test_pred = np.mean(fold_test_preds, axis=0)
    food_test = ptm.prediction_result(df, food_test_idx, test_pred, p_growth=np.full(len(food_test_idx), 0.5, dtype=np.float32),
                                     blend=np.full(len(food_test_idx), 0.5, dtype=np.float32))
    ptm.save_predictions(species_dir / "food_train_oof_predictions.csv", df, food_oof)
    ptm.save_predictions(species_dir / "food_test_predictions.csv", df, food_test)
    split_payload = {
        "food_train": sorted(df.loc[food_train_idx, "record_id"].astype(str).unique().tolist()),
        "food_test": sorted(df.loc[food_test_idx, "record_id"].astype(str).unique().tolist()),
        "food_labeled_for_supervision": sorted(df.loc[labeled_food_idx, "record_id"].astype(str).unique().tolist()),
        "food_pseudo_only": sorted(df.loc[pseudo_only_food_idx, "record_id"].astype(str).unique().tolist()),
        "folds": [
            {
                "fold": int(fold),
                "train": sorted(df.loc[np.asarray(train_idx, dtype=np.int64), "record_id"].astype(str).unique().tolist()),
                "val": sorted(df.loc[np.asarray(val_idx, dtype=np.int64), "record_id"].astype(str).unique().tolist()),
            }
            for fold, (train_idx, val_idx) in enumerate(food_folds, start=1)
        ],
    }
    write_json(species_dir / "split_record_ids.json", split_payload)
    bundle = {"fold_model_paths": sorted(str(p) for p in fold_dir.glob("chain_fold_*.pt")),
              "numeric_cols": ptm.NUMERIC_COLS, "cat_cols": ptm.CAT_COLS, "cat_maps": arrays["cat_maps"],
              "scaler": arrays["scaler"], "config": vars(args)}
    torch.save(bundle, str(species_dir / ptm.INFERENCE_BUNDLE_FILE))
    oof_m = ptm.comprehensive_metrics(df, food_oof, metric_scope="noninitial")["overall"]
    test_m = ptm.comprehensive_metrics(df, food_test, metric_scope="noninitial")["overall"]
    print(f"    OOF  R2={oof_m.get('R2', float('nan')):.3f} RMSE={oof_m.get('RMSE', float('nan')):.3f}", flush=True)
    print(f"    Test R2={test_m.get('R2', float('nan')):.3f} RMSE={test_m.get('RMSE', float('nan')):.3f}", flush=True)
    result = {"method": (
                  f"Scheme B: Progressive Pseudo-label Chain (teachers={len(teachers)}, "
                  f"{'strict 100% pseudo-only' if bool(args.pseudo_only_target) else 'semi-supervised'})"
              ),
              "species": key, "organism": organism, "data_file": str(data_file), "teachers": [t[0] for t in teachers],
              "pseudo_info": pseudo_info, "counts": {"food_train_points": int(len(food_train_idx)),
              "food_test_points": int(len(food_test_idx)), "food_train_curves": train_curves,
              "food_test_curves": test_curves, "food_labeled_points": int(len(labeled_food_idx)),
              "food_pseudo_only_points": int(len(pseudo_only_food_idx)),
              "food_labeled_curves": int(df.loc[labeled_food_idx, "record_id"].nunique()),
              "food_pseudo_only_curves": int(df.loc[pseudo_only_food_idx, "record_id"].nunique()),
              "labeled_food_ratio_config": float(labeled_food_ratio), "folds": int(args.folds)},
              "food_train_oof": oof_m, "food_test": test_m, "fold_r2_values": fold_r2_values,
              "target_training_protocol": {
                  "uses_target_real_labels_for_optimization": (
                      (not bool(args.pseudo_only_target)) and len(labeled_food_idx) > 0
                  ),
                  "pseudo_only": bool(args.pseudo_only_target),
                  "pseudo_retention_all": bool(args.pseudo_retention_all),
                  "label_free_model_selection": bool(args.pseudo_only_target),
                  "labeled_food_ratio": float(labeled_food_ratio),
                  "label_selection": str(args.label_selection),
                  "enforce_label_budget": bool(args.enforce_label_budget),
                  "label_budget_ratio": (
                      float(args.label_budget_ratio)
                      if args.label_budget_ratio is not None
                      else float(labeled_food_ratio)
                  ),
                  "labeled_food_info": labeled_food_info,
                  "fold_train_counts": fold_train_counts,
                  "warm_start": warm_start_records,
              }}
    write_json(species_dir / "results.json", result)
    audit = {"uses_cm_data": False, "uses_teacher_models": True,
             "uses_target_real_labels": ((not bool(args.pseudo_only_target)) and len(labeled_food_idx) > 0),
             "uses_pseudo_labels": True, "real_labels_in_chain": int(len(labeled_food_idx)),
             "uses_target_real_labels_for_optimization": (
                 (not bool(args.pseudo_only_target)) and len(labeled_food_idx) > 0
             ),
             "target_labels_used_only_for_retrospective_metrics": bool(args.pseudo_only_target),
             "pseudo_retention_all": bool(args.pseudo_retention_all),
             "pseudo_candidate_pool_points": int(len(pseudo_only_food_idx)),
             "knowledge_flow": "Listeria -> " + " -> ".join([t[0] for t in teachers[1:]])}
    write_json(species_dir / "leakage_audit.json", audit)
    return {"oof_m": oof_m, "test_m": test_m, "pseudo_info": pseudo_info, "fold_r2": fold_r2_values,
            "species_dir": str(species_dir), "train_curves": train_curves, "test_curves": test_curves}

def main():
    args = parse_args()
    started = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir_name = args.output_name if args.output_name else f"progressive_pseudo_label_chain_{stamp}"
    teachers = [("listeria_monocytogenes", _Path(args.listeria_result_dir))]
    results = []
    admitted_library = list(teachers)
    ranking_to_run = list(PROGRESSIVE_RANKING)
    out_dir = RESULT_ROOT / output_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"created_at": datetime.now().isoformat(), "method": (
                    "Scheme B: Progressive Pseudo-label Chain"
                    + ("; strict 100% pseudo-only target adaptation"
                       if bool(args.pseudo_only_target) else "")
                ),
                "progressive_ranking": [{"key": k, "organism": o, "data_file": d} for k, o, d in PROGRESSIVE_RANKING],
                "admission_policy": {"min_progressive_oof_R2": float(args.min_progressive_oof_r2),
                                     "max_oof_test_divergence": float(args.max_oof_test_divergence),
                                     "label_free_fixed_progression": bool(args.label_free_progressive)},
                "target_label_protocol": {
                    "labeled_food_ratio": (
                        0.0 if bool(args.pseudo_only_target) else float(args.labeled_food_ratio)
                    ),
                    "label_selection": str(args.label_selection),
                    "enforce_label_budget": bool(args.enforce_label_budget),
                    "label_budget_ratio": (
                        float(args.label_budget_ratio)
                        if args.label_budget_ratio is not None
                        else (
                            0.0 if bool(args.pseudo_only_target) else float(args.labeled_food_ratio)
                        )
                    ),
                    "validation_policy": (
                        "labeled Food validation only when enough labeled points are available; "
                        "otherwise full fold validation fallback"
                    ),
                },
                "knowledge_flow": "Listeria -> Species1 -> ... -> SpeciesN",
                "real_labels_used": (
                    "NONE"
                    if bool(args.pseudo_only_target)
                    else f"{float(args.labeled_food_ratio):.0%} of non-test Food subset"
                )}
    write_json(out_dir / "manifest.json", manifest)
    print("=" * 78, flush=True)
    print("Scheme B: Progressive Pseudo-label Chain (clean cross-species transfer)", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Device: {ptm.DEVICE}", flush=True)
    print(f"Teachers at start: {[t[0] for t in teachers]}", flush=True)
    print("=" * 78, flush=True)
    for position, (key, organism, data_filename) in enumerate(ranking_to_run, start=1):
        print(f"\n{'=' * 78}", flush=True)
        print(f"[{position}/{len(PROGRESSIVE_RANKING)}] Species: {organism} (key={key})", flush=True)
        print(f"  Teachers ({len(teachers)}): {[t[0] for t in teachers]}", flush=True)
        data_file, data_info = resolve_species_data_file(
            key,
            organism,
            data_filename,
            out_dir,
        )
        if data_file is None or not data_file.exists():
            print(f"  SKIP: data file unavailable: {data_info}", flush=True)
            continue
        print(f"  Data source: {data_info}", flush=True)
        teacher_names_used = [t[0] for t in teachers]
        species_dir_check = out_dir / key
        bundle_check = species_dir_check / ptm.INFERENCE_BUNDLE_FILE
        results_check = species_dir_check / "results.json"
        if bundle_check.exists() and results_check.exists():
            try:
                with open(str(results_check)) as _f:
                    _prev = _json.load(_f)
                metrics = {
                    "oof_m": _prev.get("food_train_oof", {}),
                    "test_m": _prev.get("food_test", {}),
                    "pseudo_info": _prev.get("pseudo_info", {"selection_rate": float("nan")}),
                    "fold_r2": _prev.get("fold_r2_values", []),
                    "species_dir": str(species_dir_check),
                }
                print(f"  [skip] Already completed (results.json found), loading existing results.", flush=True)
            except Exception:
                metrics = train_species_chain_step(organism=organism, key=key, data_file=data_file,
                                                   teachers=teachers, out_dir=out_dir, args=args)
        else:
            metrics = train_species_chain_step(organism=organism, key=key, data_file=data_file,
                                               teachers=teachers, out_dir=out_dir, args=args)
        oof_m = metrics["oof_m"]
        test_m = metrics["test_m"]
        pseudo_info = metrics["pseudo_info"]
        fold_r2 = metrics["fold_r2"]
        species_dir = _Path(metrics["species_dir"])
        oof_r2 = oof_m.get("R2", float("nan"))
        test_r2 = test_m.get("R2", float("nan"))
        divergence = abs(oof_r2 - test_r2) if np.isfinite(oof_r2) and np.isfinite(test_r2) else float("inf")
        if bool(args.label_free_progressive):
            admitted = True
            reason = "admitted: fixed progression; target labels not used for teacher admission"
        else:
            admitted = (np.isfinite(oof_r2) and oof_r2 >= args.min_progressive_oof_r2 and divergence <= args.max_oof_test_divergence)
            reason = (
                f"admitted: oof_R2={oof_r2:.3f}, divergence={divergence:.3f}"
                if admitted
                else
                f"not_admitted: oof_R2={oof_r2:.3f} "
                f"(need>={args.min_progressive_oof_r2:.2f}), "
                f"divergence={divergence:.3f} "
                f"(max={args.max_oof_test_divergence:.2f})"
            )
        if admitted:
            teachers.append((key, species_dir))
            admitted_library.append((key, species_dir))
        result = {"key": key, "organism": organism, "position": position, "n_teachers": len(teacher_names_used),
                  "teachers": teacher_names_used, "oof_R2": oof_r2, "oof_RMSE": oof_m.get("RMSE", float("nan")),
                  "test_R2": test_r2, "test_RMSE": test_m.get("RMSE", float("nan")),
                  "pseudo_selection_rate": pseudo_info.get("selection_rate_over_food_train", pseudo_info["selection_rate"]),
                  "fold_r2_values": fold_r2,
                  "admitted": admitted, "admission_reason": reason, "species_result_dir": str(species_dir),
                  "data_file": str(data_file), "data_source": data_info}
        results.append(result)
        pd.DataFrame(results, columns=CHAIN_RESULT_COLUMNS + ["data_source"]).to_csv(
            out_dir / "chain_results_partial.csv",
            index=False,
        )
        write_json(out_dir / "experience_library_partial.json", {"sources": [{"key": t[0], "result_dir": str(t[1])} for t in admitted_library]})
        print(f"  -> {reason}", flush=True)
    pd.DataFrame(results, columns=CHAIN_RESULT_COLUMNS + ["data_source"]).to_csv(
        out_dir / "chain_results.csv",
        index=False,
    )
    write_json(out_dir / "chain_results.json", results)
    write_json(out_dir / "experience_library.json", {"sources": [{"key": t[0], "result_dir": str(t[1])} for t in admitted_library]})
    print("\n" + "=" * 88, flush=True)
    print("SCHEME B RESULTS SUMMARY", flush=True)
    print("=" * 88, flush=True)
    print(f"{'Species':<32} {'N':>3} {'OOF R2':>8} {'Test R2':>8} {'Pseudo%':>7} {'Admitted':>8}", flush=True)
    print("-" * 88, flush=True)
    for r in results:
        print(f"{r['organism']:<32} {r['n_teachers']:>3} {r['oof_R2']:>8.3f} {r['test_R2']:>8.3f} {r['pseudo_selection_rate']:>7.1%} {'+' if r['admitted'] else '-':>8}", flush=True)
    elapsed = time.time() - started
    write_json(out_dir / "run_summary.json", {**manifest, "runtime_seconds": elapsed, "output_root": str(out_dir), "results": results})
    print(f"\n[Saved] {out_dir}", flush=True)
    print(f"[Runtime] {elapsed:.1f}s ({elapsed/60:.1f}min)", flush=True)

if __name__ == "__main__":
    main()
'''
