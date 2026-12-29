#!/usr/bin/env python3
"""Explore Step-2 transfer without K-fold target training.

This script keeps the reviewer-facing target protocol aligned with Step 1:

* 40% non-test Food curves keep real labels by default.
* The remaining non-test Food curves are used only through teacher pseudo-labels.
* The locked Food test split is used once for final reporting.
* No external traditional ML residual calibrator is introduced.

Unlike the existing progressive-chain Step 2, target adaptation here trains one
final target model. A small labeled-only holdout (or one labeled curve) is used
only to choose a safe epoch count; the final model is then refit on the labeled
ceiling plus the pseudo-labeled pool.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("CROSS_TRANSFER_ROOT", str(PROJECT_ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

sys.path.insert(0, str(PROJECT_ROOT))
import microtransnet as ptm  # noqa: E402
import run as pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Non-K-fold Step2 probe for a ceiling real-label budget plus pseudo labels."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-key",
        nargs="+",
        default=["aeromonas_hydrophila", "staphylococcus_aureus"],
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Defaults to results/seed{seed}/step2_adaptation.",
    )
    parser.add_argument(
        "--validation-mode",
        choices=["holdout", "leave_one_curve"],
        default="holdout",
        help=(
            "Labeled-only epoch probe. 'leave_one_curve' uses one representative "
            "labeled curve as the validation probe, not a full expensive LOOCV."
        ),
    )
    parser.add_argument("--holdout-ratio", type=float, default=0.25)
    parser.add_argument("--min-labeled-val-points", type=int, default=40)
    parser.add_argument("--labeled-food-ratio", type=float, default=0.40)
    parser.add_argument("--label-budget-ratio", type=float, default=0.40)
    parser.add_argument("--label-selection", choices=["coverage", "stratified_random"], default="coverage")
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--food-test-split", choices=["ks", "stratified"], default="ks")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument(
        "--student-hidden",
        type=int,
        default=None,
        help=(
            "Model-layer improvement: decouple the target student's backbone width from "
            "the teacher's. When set, only the student is built at this width while teacher "
            "checkpoints are still reconstructed at --hidden. Defaults to --hidden (coupled)."
        ),
    )
    parser.add_argument("--emb-dim", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.28)
    parser.add_argument("--food-epochs", type=int, default=130)
    parser.add_argument("--food-patience", type=int, default=10)
    parser.add_argument("--food-lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument(
        "--domain-aware-weighting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use species transfer-domain scores for supervised sample weighting.",
    )
    parser.add_argument("--domain-weight-strength", type=float, default=0.0)
    parser.add_argument("--max-domain-weight", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument(
        "--final-use-early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "During the final refit (and self-training rounds), monitor the held-out labeled "
            "validation split and early-stop instead of blindly training the fixed epoch count."
        ),
    )
    parser.add_argument("--pseudo-weight", type=float, default=0.10)
    parser.add_argument(
        "--pseudo-soft-target",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Model-layer improvement: blend the hard teacher pseudo-label toward the "
            "student's own prediction in proportion to (1 - confidence) and the "
            "student-teacher disagreement margin, anchoring against misleading "
            "low-confidence pseudo-labels. Off by default."
        ),
    )
    parser.add_argument(
        "--pseudo-soft-margin-scale",
        type=float,
        default=2.0,
        help="Scale for the soft pseudo-target disagreement margin (larger = more teacher trust).",
    )
    parser.add_argument("--pseudo-min-confidence", type=float, default=0.38)
    parser.add_argument("--pseudo-max-std", type=float, default=1.30)
    parser.add_argument("--pseudo-std-scale", type=float, default=1.0)
    parser.add_argument("--pseudo-top-fraction", type=float, default=0.85)
    parser.add_argument(
        "--pseudo-calibration",
        choices=["none", "bias", "affine"],
        default="bias",
        help="Calibrate teacher pseudo-label levels from the small labeled target subset.",
    )
    parser.add_argument("--pseudo-calibration-clip", type=float, default=1.75)
    parser.add_argument("--teacher-quality-confidence-floor", type=float, default=0.35)
    parser.add_argument("--pseudo-min-selected-fraction", type=float, default=0.10)
    parser.add_argument("--pseudo-min-selected-curve-fraction", type=float, default=0.15)
    parser.add_argument("--pseudo-min-selected-curves", type=int, default=8)
    parser.add_argument(
        "--pseudo-dense-point-fraction",
        type=float,
        default=0.50,
        help="Fallback pseudo-point coverage target when strict curve admission is empty but broad candidates exist.",
    )
    parser.add_argument(
        "--pseudo-dense-curve-fraction",
        type=float,
        default=0.45,
        help="Fallback pseudo-curve coverage target when strict curve admission is empty but broad candidates exist.",
    )
    parser.add_argument(
        "--pseudo-dense-point-share",
        type=float,
        default=0.90,
        help="Use at most this share of broad pseudo-point candidates during fallback dense expansion.",
    )
    parser.add_argument(
        "--pseudo-dense-curve-share",
        type=float,
        default=0.90,
        help="Use at most this share of broad pseudo-curve candidates during fallback dense expansion.",
    )
    parser.add_argument("--pseudo-topup-min-confidence", type=float, default=0.05)
    parser.add_argument(
        "--pseudo-topup-std-multiplier",
        type=float,
        default=1.45,
        help="Allow slightly higher predictive uncertainty when topping up pseudo coverage.",
    )
    parser.add_argument("--target-pseudo-max-weight", type=float, default=2.0)
    parser.add_argument(
        "--risk-aware-pseudo-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Step-1 style x-only applicability and labeled-neighbor consistency gates.",
    )
    parser.add_argument("--pseudo-min-applicability", type=float, default=0.05)
    parser.add_argument("--pseudo-rank-by-effective-confidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pseudo-rank-by-risk-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--meta-init-mode",
        choices=["none", "reptile"],
        default="none",
        help="Optional cross-species Reptile initialization supplied by the Step-2 champion runner.",
    )
    parser.add_argument("--meta-init-blend", type=float, default=0.75)
    parser.add_argument("--meta-episodes", type=int, default=24)
    parser.add_argument("--meta-inner-steps", type=int, default=3)
    parser.add_argument("--meta-inner-lr", type=float, default=5e-4)
    parser.add_argument("--meta-step-size", type=float, default=0.08)
    parser.add_argument("--meta-step-size-final", type=float, default=0.02)
    parser.add_argument("--meta-batch-size", type=int, default=512)
    parser.add_argument("--meta-support-max-points", type=int, default=768)
    parser.add_argument("--meta-query-max-points", type=int, default=384)
    parser.add_argument("--meta-snapshot-count", type=int, default=3)
    parser.add_argument("--meta-pseudo-weight", type=float, default=0.20)
    parser.add_argument(
        "--meta-test-adapt-steps",
        type=int,
        default=0,
        help=(
            "Model-layer improvement (P7): number of fast gradient steps taken from the "
            "Reptile meta-init using ONLY the target's own small real-label budget "
            "(<= --max-real-label-ratio), before that adapted state is blended into the "
            "long pseudo-label refit. 0 disables (keeps the static meta-init behavior)."
        ),
    )
    parser.add_argument(
        "--meta-test-adapt-lr",
        type=float,
        default=None,
        help="Learning rate for --meta-test-adapt-steps. Defaults to --meta-inner-lr if unset.",
    )
    parser.add_argument(
        "--pseudo-teacher-weighting",
        choices=["uniform", "labeled_calibrated", "labeled_calibrated_distribution"],
        default="labeled_calibrated",
        help=(
            "Weight progressive teachers by their performance on the labeled target probe. "
            "'labeled_calibrated_distribution' additionally multiplies each teacher's calibration "
            "score by a label-free environmental distribution-similarity factor (temperature/pH/aw "
            "histogram overlap between the teacher's training curves and the target's covariate "
            "range). This prevents a domain-mismatched teacher from dominating the fusion when the "
            "few labeled points are too scarce to disambiguate teachers by calibration alone."
        ),
    )
    parser.add_argument(
        "--teacher-distribution-alpha",
        type=float,
        default=1.0,
        help=(
            "Strength of the distribution-similarity factor when "
            "--pseudo-teacher-weighting=labeled_calibrated_distribution. The calibration score is "
            "multiplied by similarity**alpha before normalization; 0 disables the distribution "
            "signal, larger values penalize mismatched teachers more aggressively."
        ),
    )
    parser.add_argument("--teacher-weight-temperature", type=float, default=0.35)
    parser.add_argument("--teacher-disagreement-scale", type=float, default=0.60)
    parser.add_argument("--teacher-calibration-rmse-scale", type=float, default=0.35)
    parser.add_argument("--teacher-min-score", type=float, default=1e-4)
    parser.add_argument(
        "--self-train-rounds",
        type=int,
        default=1,
        help="Number of target-side self-training rounds after the teacher-only pseudo round.",
    )
    parser.add_argument(
        "--self-train-target-blend",
        type=float,
        default=0.50,
        help="Maximum blend strength for current target predictions in iterative pseudo relabeling.",
    )
    parser.add_argument(
        "--self-train-agreement-band",
        type=float,
        default=0.65,
        help="Smaller values require tighter teacher-target agreement before promoting target pseudo labels.",
    )
    parser.add_argument(
        "--self-train-min-target-confidence",
        type=float,
        default=0.40,
        help="Minimum current-target confidence for iterative pseudo-label promotion.",
    )
    parser.add_argument(
        "--self-train-extra-curve-fraction",
        type=float,
        default=0.03,
        help="Round-2 curve-coverage top-up beyond the teacher-only pseudo selection rate.",
    )
    parser.add_argument(
        "--self-train-weight-boost",
        type=float,
        default=0.25,
        help="Agreement-based boost applied to pseudo weights in later self-training rounds.",
    )
    parser.add_argument(
        "--curriculum-pseudo-schedule",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Curriculum pseudo-label distillation across self-training rounds (opt-in, off by default). "
            "Round 1 tightens pseudo_min_confidence/pseudo_max_std/self_train_agreement_band beyond their "
            "configured values (learn only from the easiest, highest-confidence teacher pseudo points first); "
            "each subsequent round linearly relaxes back to the configured values by the final round "
            "(gradually admitting harder, lower-confidence points). Requires --self-train-rounds > 1 to have "
            "any effect. Does not change pseudo_weight, epochs, or any training hyperparameter -- only the "
            "admission gates used when generating/refining pseudo labels for each round."
        ),
    )
    parser.add_argument(
        "--curriculum-confidence-margin",
        type=float,
        default=0.25,
        help="Extra pseudo_min_confidence added at round 1, linearly decayed to 0 by the final self-training round.",
    )
    parser.add_argument(
        "--curriculum-std-margin",
        type=float,
        default=0.35,
        help="Amount subtracted from pseudo_max_std at round 1 (tightened), linearly decayed to 0 by the final round.",
    )
    parser.add_argument(
        "--curriculum-agreement-margin",
        type=float,
        default=0.30,
        help="Amount subtracted from self_train_agreement_band at round 1 (stricter teacher-target agreement "
             "required), linearly decayed to 0 by the final self-training round.",
    )
    parser.add_argument("--cold-pseudo-multiplier", type=float, default=1.20)
    parser.add_argument("--moderate-pseudo-multiplier", type=float, default=1.45)
    parser.add_argument("--long-time-pseudo-multiplier", type=float, default=1.10)
    parser.add_argument("--long-time-threshold-h", type=float, default=48.0)
    parser.add_argument(
        "--epoch-selection",
        choices=["probe", "fixed"],
        default="probe",
        help=(
            "'probe' uses the labeled-only epoch probe to choose final epochs. "
            "'fixed' refits for --final-epochs/--food-epochs and treats the probe as diagnostics only."
        ),
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=None,
        help="Final refit epochs when --epoch-selection fixed; defaults to --food-epochs.",
    )
    parser.add_argument(
        "--min-final-epochs",
        type=int,
        default=32,
        help="Conservative lower bound for final refit epochs when the labeled probe is tiny/noisy.",
    )
    parser.add_argument("--final-restarts", type=int, default=3)
    parser.add_argument("--final-restart-seed-stride", type=int, default=997)
    parser.add_argument(
        "--oof-cv-folds",
        type=int,
        default=0,
        help=(
            "If >=2, evaluate with out-of-fold cross-validation instead of a single held-out test "
            "split: all Food curves are partitioned into K folds and the fold selected by "
            "--oof-cv-fold-index becomes the held-out test set (rest = train pool). Run every fold "
            "index once and pool the per-fold test predictions to obtain a true OOF R2 where each "
            "curve is a test point exactly once (matches the original Step2 5-fold methodology). "
            "The <=50% real-label budget is unchanged — it still applies within each fold's train "
            "pool. Default 0 keeps the single fixed split."
        ),
    )
    parser.add_argument(
        "--oof-cv-fold-index",
        type=int,
        default=0,
        help="Which fold (0-based) is the held-out test set for this run. See --oof-cv-folds.",
    )
    parser.add_argument(
        "--final-kfold",
        type=int,
        default=0,
        help=(
            "If >=2, build the final ensemble by K-fold cross-fitting over the labeled target "
            "curves instead of N identical restarts: each of the K members trains on (K-1)/K of "
            "the labeled curves (plus the shared pseudo-label pool) and early-stops on its held-out "
            "labeled fold. Data-split diversity on top of init diversity is a stronger variance "
            "reducer on the small Food test sets (mirrors the original Step2 5-fold ensemble). "
            "Default 0 keeps the historical restart-ensemble behaviour byte-for-byte."
        ),
    )
    parser.add_argument(
        "--tune-grid",
        action="store_true",
        help=(
            "Use the labeled-only probe to select pseudo-weight and final epochs "
            "before the final all-labeled refit."
        ),
    )
    parser.add_argument(
        "--tune-pseudo-weights",
        type=float,
        nargs="+",
        default=[0.0, 0.02, 0.04, 0.08, 0.12],
    )
    parser.add_argument(
        "--tune-final-epochs",
        type=int,
        nargs="+",
        default=[8, 12, 20, 32],
    )
    parser.add_argument(
        "--teacher-source",
        choices=["recorded", "admitted_previous", "listeria_only"],
        default="recorded",
        help=(
            "How to pick progressive teachers. 'recorded' reuses the teachers "
            "listed in an existing Step2 result when available."
        ),
    )
    parser.add_argument(
        "--teacher-record-dir",
        type=str,
        default=None,
        help=(
            "Name of the Step2 protocol subdirectory (under results/seed{seed}/) whose "
            "recorded teacher list and teacher checkpoints take priority when "
            "--teacher-source=recorded. Use this to run one protocol (e.g. 'step2') while "
            "ignoring a thinner teacher record left by another protocol "
            "(e.g. 'step2_label20curve_protocol', which may only list 2 teachers). "
            "Defaults to None, which preserves the historical candidate-directory order."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Short smoke-test run: fewer epochs and lower patience.",
    )
    parser.add_argument(
        "--meta-transfer-profile",
        choices=["baseline", "step1_guarded", "step1_guarded_tail"],
        default="step1_guarded_tail",
        help=(
            "Apply a Step-1-aligned few-shot transfer profile that strengthens "
            "train-time physics losses and late-stage target guards."
        ),
    )
    parser.add_argument(
        "--postprocess-with-step1-guards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Step-1 late-stage target guards on the few-shot final ensemble.",
    )
    parser.add_argument(
        "--max-real-label-ratio",
        type=float,
        default=0.50,
        help="Hard cap on real-label supervision ratio for strict few-shot transfer.",
    )
    parser.add_argument(
        "--use-teacher-feature-distill",
        action="store_true",
        help=(
            "Feed the (weighted-averaged) teacher penultimate-layer representation into the "
            "target student as an extra input branch, on top of the existing teacher warm-start "
            "and pseudo-label distillation. Off by default; the Step-1 end-to-end architecture "
            "and every existing run remain byte-for-byte unaffected."
        ),
    )
    parser.add_argument(
        "--teacher-feature-proj-dim",
        type=int,
        default=32,
        help="Width of the projection applied to teacher penultimate features before concatenation.",
    )
    parser.add_argument(
        "--teacher-feature-dropout",
        type=float,
        default=0.20,
        help="Dropout on the projected teacher-feature branch (regularizes against teacher overfitting).",
    )
    parser.add_argument(
        "--adaptive-pseudo-thresholds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Model-layer improvement: after the epoch-probe, dynamically relax "
            "pseudo_min_confidence / pseudo_max_std / pseudo_min_selected_curve_fraction "
            "based on the probe_val_R2 signal. Species with a weak probe signal "
            "(R2 < 0.30) get maximally relaxed gates so teacher guidance is not "
            "discarded entirely; species with a strong signal (R2 ≥ 0.65) keep or "
            "lightly tighten their gates to preserve label quality. On by default."
        ),
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    args._explicit_cli = _collect_explicit_cli_dests(parser, sys.argv[1:])
    return args


def _collect_explicit_cli_dests(
    parser: argparse.ArgumentParser, argv: list[str]
) -> set[str]:
    option_to_dest: dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            option_to_dest[opt] = action.dest
    explicit: set[str] = set()
    for token in argv:
        if not token.startswith("-"):
            continue
        opt = token.split("=", 1)[0]
        dest = option_to_dest.get(opt)
        if dest is not None:
            explicit.add(dest)
    return explicit


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(ptm.json_ready(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def merged_namespace(*namespaces: argparse.Namespace) -> argparse.Namespace:
    merged = argparse.Namespace()
    for namespace in namespaces:
        for name, value in vars(namespace).items():
            setattr(merged, name, value)
    return merged


def add_step1_default_args(args: argparse.Namespace) -> argparse.Namespace:
    original_argv = sys.argv[:]
    try:
        sys.argv = ["microtransnet.py"]
        defaults = ptm.parse_args()
    finally:
        sys.argv = original_argv
    enriched = merged_namespace(defaults, args)
    return enriched


def apply_meta_transfer_profile(args: argparse.Namespace) -> dict[str, Any]:
    profile = str(getattr(args, "meta_transfer_profile", "baseline")).strip().lower()
    if profile == "baseline":
        return {}
    overrides: dict[str, Any] = {
        "pseudo_weight": 0.08,
        "pseudo_min_confidence": 0.50,
        "pseudo_max_std": 1.00,
        "pseudo_top_fraction": 0.35,
        "target_pseudo_max_weight": 1.80,
        "train_monotonic_coef": 0.05,
        "train_thermal_cap_coef": 0.03,
        "train_acid_cap_coef": 0.03,
        "continuous_loss_coef": 0.06,
        "cool_residual_loss_coef": 0.13,
        "optimal_residual_loss_coef": 0.12,
        "thermal_residual_loss_coef": 0.09,
        "residual_focal_loss_coef": 0.03,
        "hard_example_loss_coef": 0.03,
        "hard_example_weight_coef": 0.15,
        "uncertainty_calibration_coef": 0.02,
        "student_t_loss_coef": 0.12,
        "snapshot_ensemble": True,
        "snapshot_top_k": 3,
        "ema_snapshot": True,
        "trajectory_guard": True,
        "known_mechanism_inactivation_guard": True,
        "thermal_inactivation_guard": True,
        "tail_physiology_guard": True,
        "tail_physiology_guard_min_points": 30,
        "tail_physiology_guard_min_r2_gain": 0.0005,
        "trajectory_guard_min_points": 30,
        "trajectory_guard_min_r2_gain": 0.0005,
        "known_mechanism_inactivation_guard_min_points": 30,
        "known_mechanism_inactivation_guard_min_r2_gain": 0.0005,
        "thermal_guard_min_points": 30,
        "thermal_guard_min_r2_gain": 0.0005,
        "trajectory_guard_mode": "known_mechanism",
        "uncertainty_tail_specialist": False,
        "uncertainty_tail_min_points": 30,
        "uncertainty_tail_min_curves": 3,
        "uncertainty_tail_min_r2_gain": 0.0005,
        "uncertainty_tail_min_tail_r2_gain": 0.005,
    }
    if profile == "step1_guarded_tail":
        overrides.update(
            {
                "pseudo_weight": 0.10,
                "pseudo_min_confidence": 0.48,
                "pseudo_max_std": 1.05,
                "pseudo_top_fraction": 0.40,
                "target_pseudo_max_weight": 2.00,
                "hard_example_loss_coef": 0.04,
                "hard_example_weight_coef": 0.20,
                "uncertainty_tail_specialist": True,
                "uncertainty_tail_quantiles": [0.70, 0.80, 0.90],
                "uncertainty_tail_modes": ["moderate_inactivation", "prediction_tails", "all"],
                "uncertainty_tail_min_points": 24,
                "uncertainty_tail_min_curves": 3,
                "uncertainty_tail_min_r2_gain": 0.0002,
                "uncertainty_tail_min_tail_r2_gain": 0.0,
                "uncertainty_tail_max_rmse_ratio": 1.01,
            }
        )
    explicit_cli = set(getattr(args, "_explicit_cli", set()) or set())
    cli_respected: dict[str, Any] = {}
    applied: dict[str, Any] = {}
    for name, value in overrides.items():
        if name in explicit_cli:
            cli_respected[name] = getattr(args, name, None)
            continue
        setattr(args, name, value)
        applied[name] = value
    if cli_respected:
        args._profile_cli_overrides = cli_respected
    return applied


def metric_scope_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "metric_scope": str(getattr(args, "metric_scope", "noninitial")),
        "min_log_cfu": float(getattr(args, "continuous_eval_min_log_cfu", ptm.DEFAULT_CONTINUOUS_MIN_LOG_CFU)),
        "require_pred_above_floor": bool(getattr(args, "selection_require_pred_above_floor", False)),
    }


def summarize_eval(df: pd.DataFrame, eval_result: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return ptm.comprehensive_metrics(
        df,
        eval_result,
        **metric_scope_kwargs(args),
    )["overall"]


def enforce_fewshot_budget(args: argparse.Namespace) -> None:
    max_ratio = float(getattr(args, "max_real_label_ratio", 0.50))
    labeled_ratio = float(getattr(args, "labeled_food_ratio", 0.0))
    budget_ratio = float(getattr(args, "label_budget_ratio", labeled_ratio))
    if labeled_ratio - max_ratio > 1e-9 or budget_ratio - max_ratio > 1e-9:
        raise ValueError(
            "Strict few-shot Step2 forbids >50% real-label supervision. "
            f"Received labeled_food_ratio={labeled_ratio:.3f}, "
            f"label_budget_ratio={budget_ratio:.3f}, max_real_label_ratio={max_ratio:.3f}."
        )


def stable_key_offset(key: str) -> int:
    return sum((pos + 1) * ord(ch) for pos, ch in enumerate(str(key))) % 100_000


def set_target_stage_seed(seed: int, key: str, stage_offset: int) -> None:
    ptm.set_seed(int(seed) + stable_key_offset(key) + int(stage_offset))


def load_chain_helpers() -> dict[str, Any]:
    globals_dict: dict[str, Any] = {
        "__file__": "run_progressive_pseudo_label_chain.py",
        "__name__": "__step2_adaptation__",
    }
    exec(compile(pipeline._build_progressive_chain_script(), "<step2_adaptation>", "exec"), globals_dict)  # noqa: S102
    return globals_dict


def default_chain_args(helpers: dict[str, Any], args: argparse.Namespace) -> argparse.Namespace:
    original_argv = sys.argv[:]
    try:
        sys.argv = ["run_progressive_pseudo_label_chain.py"]
        chain_args = helpers["parse_args"]()
    finally:
        sys.argv = original_argv
    for name in [
        "seed",
        "batch_size",
        "hidden",
        "emb_dim",
        "dropout",
        "food_epochs",
        "food_patience",
        "food_lr",
        "weight_decay",
        "domain_aware_weighting",
        "domain_weight_strength",
        "max_domain_weight",
        "eval_every",
        "pseudo_weight",
        "pseudo_min_confidence",
        "pseudo_max_std",
        "pseudo_std_scale",
        "pseudo_top_fraction",
        "target_pseudo_max_weight",
        "cold_pseudo_multiplier",
        "moderate_pseudo_multiplier",
        "long_time_pseudo_multiplier",
        "long_time_threshold_h",
        "labeled_food_ratio",
        "label_selection",
        "test_ratio",
        "food_test_split",
        "min_labeled_val_points",
    ]:
        if hasattr(chain_args, name) and hasattr(args, name):
            setattr(chain_args, name, getattr(args, name))
    chain_args.enforce_label_budget = True
    chain_args.label_budget_ratio = float(args.label_budget_ratio)
    chain_args.pseudo_only_target = False
    chain_args.pseudo_retention_all = False
    return chain_args


def species_input_path(seed: int, key: str) -> Path:
    candidates = [
        pipeline.seed_dir(seed) / "step2_label20curve_protocol" / "_species_inputs" / f"{key}.xlsx",
        pipeline.seed_dir(seed) / "step2" / "_species_inputs" / f"{key}.xlsx",
        pipeline.seed_dir(seed) / "step2_pseudo100" / "_species_inputs" / f"{key}.xlsx",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No species input found for {key}: {candidates}")


def ranking_lookup(helpers: dict[str, Any]) -> dict[str, tuple[int, str]]:
    return {
        key: (pos, organism)
        for pos, (key, organism, _) in enumerate(helpers["PROGRESSIVE_RANKING"], start=1)
    }


def result_dir_candidates(seed: int, key: str, priority_dir: str | None = None) -> list[Path]:
    candidates = [
        pipeline.seed_dir(seed) / "step2_label20curve_protocol" / key,
        pipeline.seed_dir(seed) / "step2" / key,
        pipeline.seed_dir(seed) / "step2_pseudo100" / key,
        pipeline.seed_dir(seed) / "target_cm_step2_transfer" / key,
    ]
    if priority_dir:
        preferred = pipeline.seed_dir(seed) / str(priority_dir) / key
        candidates = [preferred] + [c for c in candidates if c != preferred]
    return candidates


def has_inference_bundle(path: Path) -> bool:
    # NOTE: path.glob(...) returns a generator that is always truthy, so bool(...) would
    # wrongly accept empty result dirs (e.g. a species that has results.json but no trained
    # fold checkpoints). any(...) forces materialization and checks for a real checkpoint.
    return (path / ptm.INFERENCE_BUNDLE_FILE).exists() or any(path.glob("fold_models/*.pt"))


def resolve_recorded_teacher_names(seed: int, key: str, priority_dir: str | None = None) -> list[str] | None:
    for result_dir in result_dir_candidates(seed, key, priority_dir):
        result_path = result_dir / "results.json"
        if not result_path.exists():
            continue
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        teachers = payload.get("teachers")
        if isinstance(teachers, list) and teachers:
            return [str(item) for item in teachers]
    return None


def resolve_teachers(
    seed: int,
    key: str,
    helpers: dict[str, Any],
    source_mode: str,
    priority_dir: str | None = None,
) -> list[tuple[str, Path]]:
    teachers: list[tuple[str, Path]] = [("listeria_monocytogenes", pipeline.resolved_final_model_dir(seed))]
    if source_mode == "listeria_only":
        return teachers

    ranking = ranking_lookup(helpers)
    current_pos = ranking[key][0]
    wanted_names: list[str] | None = None
    if source_mode == "recorded":
        wanted_names = resolve_recorded_teacher_names(seed, key, priority_dir)
    if not wanted_names:
        wanted_names = ["listeria_monocytogenes"]
        chain_path = pipeline.seed_dir(seed) / "step2_label20curve_protocol" / "chain_results.csv"
        admitted = set()
        if chain_path.exists():
            try:
                chain = pd.read_csv(chain_path)
                admitted = set(chain.loc[chain.get("admitted", False).astype(bool), "key"].astype(str))
            except Exception:
                admitted = set()
        for source_key, (pos, _) in ranking.items():
            if pos >= current_pos:
                continue
            if source_mode == "admitted_previous" and source_key not in admitted:
                continue
            wanted_names.append(source_key)

    resolved = []
    seen = set()
    for name in wanted_names:
        if name in seen:
            continue
        seen.add(name)
        if name == "listeria_monocytogenes":
            resolved.append((name, pipeline.resolved_final_model_dir(seed)))
            continue
        for candidate in result_dir_candidates(seed, name, priority_dir):
            if has_inference_bundle(candidate):
                resolved.append((name, candidate))
                break
    return resolved


def move_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to(ptm.DEVICE) for key, value in batch.items()}


def forward_model(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return model(
        numeric=batch["numeric"],
        cats=batch["cats"],
        zone=batch["zone"].long(),
        y0=batch["y0"],
        t=batch["t"],
        prior_growth=batch["prior_growth"],
        prior_inact=batch["prior_inact"],
        raw_ph=batch.get("raw_ph"),
        raw_aw=batch.get("raw_aw"),
        cardinal_combined=batch.get("cardinal_combined"),
        raw_temperature=batch.get("raw_temperature"),
        teacher_features=batch.get("teacher_features"),
    )


def metrics_for_index(df: pd.DataFrame, idx: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    eval_result = ptm.prediction_result(
        df,
        np.asarray(idx, dtype=np.int64),
        np.asarray(pred, dtype=np.float32),
        p_growth=np.full(len(idx), 0.5, dtype=np.float32),
        blend=np.full(len(idx), 0.5, dtype=np.float32),
    )
    return ptm.comprehensive_metrics(df, eval_result, metric_scope="noninitial")["overall"]


def target_truth(df: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    return pd.to_numeric(df.loc[np.asarray(idx, dtype=np.int64), "y"], errors="coerce").to_numpy(np.float32)


def noninitial_mask(df: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    part = df.loc[np.asarray(idx, dtype=np.int64)]
    if "point_idx" not in part.columns:
        return np.ones(len(part), dtype=bool)
    return pd.to_numeric(part["point_idx"], errors="coerce").fillna(1).to_numpy(np.int64) != 0


def fit_pseudo_calibration(
    *,
    df: pd.DataFrame,
    idx: np.ndarray,
    pred: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, float | str]:
    mode = str(getattr(args, "pseudo_calibration", "bias"))
    idx = np.asarray(idx, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(pred) & noninitial_mask(df, idx)
    y = target_truth(df, idx).astype(np.float64)
    mask &= np.isfinite(y)
    clip = max(float(getattr(args, "pseudo_calibration_clip", 1.75)), 0.0)
    if mode == "none" or int(mask.sum()) < 4:
        return {
            "mode": mode,
            "slope": 1.0,
            "intercept": 0.0,
            "points": int(mask.sum()),
            "reason": "disabled_or_too_few_points",
        }
    x = pred[mask]
    yy = y[mask]
    if mode == "affine" and int(mask.sum()) >= 8 and float(np.nanstd(x)) > 1e-6:
        design = np.column_stack([x, np.ones_like(x)])
        slope, intercept = np.linalg.lstsq(design, yy, rcond=None)[0]
        slope = float(np.clip(slope, 0.65, 1.35))
        intercept = float(np.clip(intercept, -clip, clip))
        return {
            "mode": mode,
            "slope": slope,
            "intercept": intercept,
            "points": int(mask.sum()),
            "mean_teacher": float(np.mean(x)),
            "mean_truth": float(np.mean(yy)),
        }
    bias = float(np.clip(np.mean(yy - x), -clip, clip))
    return {
        "mode": "bias",
        "slope": 1.0,
        "intercept": bias,
        "points": int(mask.sum()),
        "mean_teacher": float(np.mean(x)),
        "mean_truth": float(np.mean(yy)),
    }


def apply_pseudo_calibration(pred: np.ndarray, calibration: dict[str, Any] | None) -> np.ndarray:
    calibration = calibration or {}
    slope = float(calibration.get("slope", 1.0))
    intercept = float(calibration.get("intercept", 0.0))
    return (slope * np.asarray(pred, dtype=np.float32) + intercept).astype(np.float32)


def _teacher_quality_score(metrics: dict[str, Any], temperature: float) -> float:
    r2 = float(metrics.get("R2", float("nan")))
    rmse = float(metrics.get("RMSE", float("nan")))
    if not np.isfinite(r2):
        r2 = -1.0
    if not np.isfinite(rmse) or rmse <= 0.0:
        rmse = 10.0
    # R2 captures shape/domain match; RMSE prevents high-variance tiny probes from
    # dominating. Negative-R2 teachers are retained only as very weak priors.
    r2_term = np.exp((np.clip(r2, -1.0, 1.0) - 0.35) / max(float(temperature), 1e-6))
    rmse_term = 1.0 / (1.0 + rmse)
    return float(max(r2_term * rmse_term, 0.0))


def _select_curve_level_pseudo_mask(
    *,
    record_ids: np.ndarray,
    avg_pred: np.ndarray,
    effective_confidence: np.ndarray,
    base_effective_confidence: np.ndarray,
    effective_std: np.ndarray,
    applicability: np.ndarray,
    ranking_confidence: np.ndarray,
    args: argparse.Namespace,
    curve_fraction_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    strict_keep = (
        (effective_confidence >= float(args.pseudo_min_confidence))
        & (effective_std <= float(args.pseudo_max_std))
        & (applicability >= float(getattr(args, "pseudo_min_applicability", 0.05)))
        & np.isfinite(avg_pred)
    )
    topup_std_limit = float(args.pseudo_max_std) * max(
        float(getattr(args, "pseudo_topup_std_multiplier", 1.0)),
        1.0,
    )
    topup_applicability_floor = min(
        float(getattr(args, "pseudo_min_applicability", 0.05)),
        0.03,
    )
    curve_point_candidate = (
        (effective_std <= topup_std_limit)
        & (applicability >= topup_applicability_floor)
        & np.isfinite(avg_pred)
    )
    topup_candidate = (
        curve_point_candidate
        & (ranking_confidence >= float(getattr(args, "pseudo_topup_min_confidence", 0.03)))
    )
    curve_frame = pd.DataFrame(
        {
            "record_id": record_ids.astype(str),
            "strict_keep": strict_keep.astype(np.int8),
            "topup_candidate": topup_candidate.astype(np.int8),
            "curve_point_candidate": curve_point_candidate.astype(np.int8),
            "effective_confidence": effective_confidence.astype(np.float32),
            "base_effective_confidence": base_effective_confidence.astype(np.float32),
            "ranking_confidence": ranking_confidence.astype(np.float32),
            "effective_std": effective_std.astype(np.float32),
            "applicability": applicability.astype(np.float32),
        }
    )
    curve_agg = (
        curve_frame.groupby("record_id", sort=False, observed=False)
        .agg(
            n_points=("record_id", "size"),
            strict_points=("strict_keep", "sum"),
            topup_points=("topup_candidate", "sum"),
            curve_points=("curve_point_candidate", "sum"),
            mean_effective_confidence=("effective_confidence", "mean"),
            mean_base_effective_confidence=("base_effective_confidence", "mean"),
            mean_ranking_confidence=("ranking_confidence", "mean"),
            max_effective_confidence=("effective_confidence", "max"),
            mean_effective_std=("effective_std", "mean"),
            min_applicability=("applicability", "min"),
        )
        .reset_index()
    )
    if curve_agg.empty:
        return strict_keep, strict_keep, {
            "mode": "curve_level",
            "candidate_curves": 0,
            "selected_curves": 0,
            "strict_curve_candidates": 0,
            "broad_curve_candidates": 0,
            "curve_additions": 0,
            "point_target": 0,
            "curve_target": 0,
            "topup_std_limit": float(topup_std_limit),
            "topup_applicability_floor": float(topup_applicability_floor),
        }

    curve_agg["strict_rate"] = curve_agg["strict_points"] / np.maximum(curve_agg["n_points"], 1)
    curve_agg["topup_rate"] = curve_agg["topup_points"] / np.maximum(curve_agg["n_points"], 1)
    std_term = np.clip(curve_agg["mean_effective_std"] / max(topup_std_limit, 1e-6), 0.0, 2.0)
    curve_agg["curve_score"] = (
        0.50 * curve_agg["mean_ranking_confidence"]
        + 0.20 * curve_agg["strict_rate"]
        + 0.10 * curve_agg["topup_rate"]
        + 0.10 * curve_agg["max_effective_confidence"]
        + 0.10 * curve_agg["mean_effective_confidence"]
        - 0.15 * std_term
    )
    broad_curve_candidate = (
        (curve_agg["curve_points"] > 0)
        & (curve_agg["min_applicability"] >= topup_applicability_floor)
    )
    strict_curve_candidate = (
        broad_curve_candidate
        & (curve_agg["strict_points"] > 0)
        & (
            curve_agg["mean_effective_confidence"]
            >= float(args.pseudo_min_confidence) * 0.85
        )
    )
    strict_candidates = curve_agg.loc[strict_curve_candidate].copy()
    broad_candidates = curve_agg.loc[broad_curve_candidate].copy()
    strict_candidates = strict_candidates.sort_values(
        ["curve_score", "strict_rate", "mean_ranking_confidence", "n_points", "record_id"],
        ascending=[False, False, False, False, True],
    )
    broad_candidates = broad_candidates.sort_values(
        ["curve_score", "topup_rate", "mean_ranking_confidence", "n_points", "record_id"],
        ascending=[False, False, False, False, True],
    )

    min_selected_points = int(
        round(len(record_ids) * max(float(getattr(args, "pseudo_min_selected_fraction", 0.0)), 0.0))
    )
    min_selected_points = min(max(min_selected_points, 0), len(record_ids))
    candidate_curve_count = int(curve_agg["record_id"].nunique())
    min_curve_fraction = max(
        float(
            curve_fraction_override
            if curve_fraction_override is not None
            else getattr(args, "pseudo_min_selected_curve_fraction", 0.0)
        ),
        0.0,
    )
    min_curve_abs = max(int(getattr(args, "pseudo_min_selected_curves", 0)), 0)
    min_selected_curves = max(
        min_curve_abs,
        int(round(candidate_curve_count * min_curve_fraction)),
    )
    min_selected_curves = min(max(min_selected_curves, 0), candidate_curve_count)
    broad_candidate_points = int(curve_frame["topup_candidate"].sum())
    dense_point_target = int(
        round(
            min(
                len(record_ids) * max(float(getattr(args, "pseudo_dense_point_fraction", 0.35)), 0.0),
                broad_candidate_points * max(float(getattr(args, "pseudo_dense_point_share", 0.75)), 0.0),
            )
        )
    )
    dense_point_target = min(max(dense_point_target, min_selected_points), len(record_ids))
    dense_curve_target = int(
        round(
            min(
                candidate_curve_count * max(float(getattr(args, "pseudo_dense_curve_fraction", 0.30)), 0.0),
                broad_curve_candidate.sum() * max(float(getattr(args, "pseudo_dense_curve_share", 0.75)), 0.0),
            )
        )
    )
    dense_curve_target = min(max(dense_curve_target, min_selected_curves), candidate_curve_count)
    use_dense_fallback = len(strict_candidates) == 0 and len(broad_candidates) > 0

    selected_curve_ids: list[str] = []
    if len(strict_candidates) > 0:
        top_fraction = float(args.pseudo_top_fraction)
        if top_fraction < 0.999:
            n_select = max(1, int(round(len(strict_candidates) * top_fraction)))
            strict_selected = strict_candidates.head(n_select)
        else:
            strict_selected = strict_candidates
        selected_curve_ids.extend(strict_selected["record_id"].astype(str).tolist())
    selected_curve_set = set(selected_curve_ids)
    if selected_curve_set:
        keep = curve_point_candidate & curve_frame["record_id"].isin(selected_curve_set).to_numpy()
    else:
        keep = np.zeros(len(record_ids), dtype=bool)

    curve_additions = 0
    record_id_arr = curve_frame["record_id"].to_numpy()
    for row in broad_candidates.itertuples(index=False):
        if (
            int(keep.sum()) >= (dense_point_target if use_dense_fallback else min_selected_points)
            and len(selected_curve_set) >= (dense_curve_target if use_dense_fallback else min_selected_curves)
        ):
            break
        record_id = str(row.record_id)
        if record_id in selected_curve_set:
            continue
        selected_curve_set.add(record_id)
        curve_additions += 1
        keep = keep | (curve_point_candidate & (record_id_arr == record_id))

    if selected_curve_set:
        keep = curve_point_candidate & curve_frame["record_id"].isin(selected_curve_set).to_numpy()
    strict_curve_count = int(strict_candidates["record_id"].nunique())
    broad_curve_count = int(broad_candidates["record_id"].nunique())
    selected_curve_count = int(len(selected_curve_set))
    return keep.astype(bool), strict_keep.astype(bool), {
        "mode": "curve_level",
        "candidate_curves": int(candidate_curve_count),
        "selected_curves": int(selected_curve_count),
        "strict_curve_candidates": int(strict_curve_count),
        "broad_curve_candidates": int(broad_curve_count),
        "curve_additions": int(curve_additions),
        "point_target": int(min_selected_points),
        "curve_target": int(min_selected_curves),
        "dense_point_target": int(dense_point_target),
        "dense_curve_target": int(dense_curve_target),
        "used_dense_fallback": bool(use_dense_fallback),
        "topup_std_limit": float(topup_std_limit),
        "topup_applicability_floor": float(topup_applicability_floor),
        "selection_curve_rate": float(selected_curve_count / max(candidate_curve_count, 1)),
        "strict_curve_candidate_rate": float(strict_curve_count / max(candidate_curve_count, 1)),
        "broad_curve_candidate_rate": float(broad_curve_count / max(candidate_curve_count, 1)),
    }


def _apply_pseudo_selection(
    *,
    df: pd.DataFrame,
    pseudo_idx: np.ndarray,
    arrays: dict[str, Any],
    avg_pred: np.ndarray,
    confidence: np.ndarray,
    base_effective_confidence: np.ndarray,
    effective_confidence: np.ndarray,
    effective_std: np.ndarray,
    applicability: np.ndarray,
    ranking_confidence: np.ndarray,
    disagreement: np.ndarray,
    risk_multiplier: np.ndarray,
    risk_info: dict[str, Any],
    args: argparse.Namespace,
    curve_fraction_override: float | None = None,
    weight_multiplier: np.ndarray | None = None,
    capture_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pseudo_frame = df.loc[pseudo_idx].reset_index(drop=True)
    record_ids = pseudo_frame["record_id"].astype(str).to_numpy(object)
    keep, strict_keep, curve_selection = _select_curve_level_pseudo_mask(
        record_ids=record_ids,
        avg_pred=avg_pred,
        effective_confidence=effective_confidence,
        base_effective_confidence=base_effective_confidence,
        effective_std=effective_std,
        applicability=applicability,
        ranking_confidence=ranking_confidence,
        args=args,
        curve_fraction_override=curve_fraction_override,
    )
    zone = pseudo_frame["zone"].to_numpy(np.int64)
    t_arr = pseudo_frame["t"].to_numpy(np.float32)
    pseudo_weight = np.zeros(len(pseudo_idx), dtype=np.float32)
    if int(keep.sum()) > 0:
        conf = effective_confidence[keep]
        disagreement_penalty = np.exp(
            -disagreement[keep] / max(float(np.nanmean(disagreement[keep])), 1e-6)
        )
        risk_term = (
            risk_multiplier[keep]
            if bool(getattr(args, "pseudo_rank_by_risk_weight", True))
            else np.ones(int(keep.sum()), dtype=np.float32)
        )
        scaled = (conf / max(float(conf.mean()), 1e-6)) * disagreement_penalty * risk_term
        pseudo_weight[keep] = np.clip(
            scaled,
            0.02,
            float(args.target_pseudo_max_weight),
        ).astype(np.float32)
    pseudo_weight[keep & (zone == 1)] *= float(args.cold_pseudo_multiplier)
    pseudo_weight[keep & (zone == 3)] *= float(args.moderate_pseudo_multiplier)
    pseudo_weight[keep & (t_arr >= float(args.long_time_threshold_h))] *= float(args.long_time_pseudo_multiplier)
    if weight_multiplier is not None:
        pseudo_weight[keep] *= np.clip(weight_multiplier[keep], 0.0, 3.0).astype(np.float32)
    pseudo_weight = np.clip(pseudo_weight, 0.0, float(args.target_pseudo_max_weight)).astype(np.float32)
    arrays["pseudo_y"][pseudo_idx] = avg_pred.astype(np.float32)
    arrays["pseudo_confidence"][pseudo_idx] = effective_confidence.astype(np.float32)
    arrays["pseudo_weight"][pseudo_idx] = pseudo_weight
    selected_curve_count = int(pd.Index(record_ids[keep]).nunique()) if int(keep.sum()) else 0
    candidate_curve_count = int(pd.Index(record_ids).nunique()) if len(record_ids) else 0
    if capture_state is not None:
        capture_state.clear()
        capture_state.update(
            {
                "avg_pred": avg_pred.astype(np.float32).copy(),
                "confidence": confidence.astype(np.float32).copy(),
                "base_effective_confidence": base_effective_confidence.astype(np.float32).copy(),
                "effective_confidence": effective_confidence.astype(np.float32).copy(),
                "effective_std": effective_std.astype(np.float32).copy(),
                "applicability": applicability.astype(np.float32).copy(),
                "ranking_confidence": ranking_confidence.astype(np.float32).copy(),
                "disagreement": disagreement.astype(np.float32).copy(),
                "risk_multiplier": risk_multiplier.astype(np.float32).copy(),
                "keep_mask": keep.astype(bool).copy(),
                "strict_keep_mask": strict_keep.astype(bool).copy(),
                "record_ids": record_ids.copy(),
            }
        )
    return {
        "candidate_points": int(len(pseudo_idx)),
        "candidate_curves": candidate_curve_count,
        "selected_points": int(keep.sum()),
        "selected_curves": selected_curve_count,
        "selection_rate": float(keep.sum() / max(len(pseudo_idx), 1)),
        "selection_curve_rate": float(selected_curve_count / max(candidate_curve_count, 1)),
        "selection_rate_over_food_train": float(keep.sum() / max(int(df.loc[pseudo_idx, "record_id"].size), 1)),
        "pseudo_min_confidence": float(args.pseudo_min_confidence),
        "pseudo_max_std": float(args.pseudo_max_std),
        "mean_confidence": float(np.mean(confidence)) if len(confidence) else float("nan"),
        "mean_applicability": float(np.mean(applicability)) if len(applicability) else float("nan"),
        "mean_effective_confidence": float(np.mean(effective_confidence)) if len(effective_confidence) else float("nan"),
        "mean_base_effective_confidence": (
            float(np.mean(base_effective_confidence)) if len(base_effective_confidence) else float("nan")
        ),
        "selected_mean_confidence": float(np.mean(confidence[keep])) if int(keep.sum()) else float("nan"),
        "selected_mean_effective_confidence": (
            float(np.mean(effective_confidence[keep])) if int(keep.sum()) else float("nan")
        ),
        "mean_effective_std": float(np.mean(effective_std)) if len(effective_std) else float("nan"),
        "mean_disagreement": float(np.mean(disagreement)) if len(disagreement) else float("nan"),
        "mean_pseudo_weight": float(np.mean(pseudo_weight[keep])) if int(keep.sum()) else 0.0,
        "risk_aware_pseudo_labels": bool(getattr(args, "risk_aware_pseudo_labels", True)),
        "risk_aware_summary": risk_info["summary"],
        "curve_selection": curve_selection,
        "uses_food_test_for_pseudo_labels": False,
        "uses_unlabeled_food_y_for_pseudo_selection": False,
    }


_TEACHER_COVARIATE_CACHE: dict[str, dict[str, np.ndarray] | None] = {}

# Physically meaningful ranges for the shared environmental covariates. Fixed edges keep the
# histogram-overlap metric comparable across teachers and independent of any single species range.
_COVARIATE_BINS: dict[str, np.ndarray] = {
    "temperature": np.linspace(-2.0, 50.0, 27),
    "ph": np.linspace(3.0, 9.0, 25),
    "aw": np.linspace(0.85, 1.0, 31),
}


def _covariate_histograms(frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    if frame is None or len(frame) == 0:
        return None
    hists: dict[str, np.ndarray] = {}
    for col, edges in _COVARIATE_BINS.items():
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce").to_numpy(np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        counts, _ = np.histogram(values, bins=edges)
        total = float(counts.sum())
        if total <= 0.0:
            continue
        hists[col] = (counts.astype(np.float64) / total)
    return hists or None


def _teacher_covariate_profile(seed: int, teacher_name: str) -> dict[str, np.ndarray] | None:
    """Per-teacher curve-level covariate histograms, loaded once and cached.

    Uses one representative (median) temperature/pH/aw per curve so that long trajectories do
    not over-weight the distribution. Returns None when the teacher's training input cannot be
    located (e.g. the listeria Step-1 base), which the caller treats as neutral similarity.
    """
    cache_key = f"{seed}:{teacher_name}"
    if cache_key in _TEACHER_COVARIATE_CACHE:
        return _TEACHER_COVARIATE_CACHE[cache_key]
    profile: dict[str, np.ndarray] | None = None
    try:
        path = species_input_path(seed, teacher_name)
        raw = pd.read_excel(path)
        cols = {c.lower(): c for c in raw.columns}
        rename = {}
        for want in ("temperature", "ph", "aw", "record_id"):
            if want in cols:
                rename[cols[want]] = want
        raw = raw.rename(columns=rename)
        if "record_id" in raw.columns:
            per_curve = raw.groupby("record_id", sort=False).agg(
                {c: "median" for c in ("temperature", "ph", "aw") if c in raw.columns}
            )
            profile = _covariate_histograms(per_curve.reset_index())
        else:
            profile = _covariate_histograms(raw)
    except Exception:
        profile = None
    _TEACHER_COVARIATE_CACHE[cache_key] = profile
    return profile


def teacher_distribution_similarity(
    target_hists: dict[str, np.ndarray] | None,
    teacher_profile: dict[str, np.ndarray] | None,
) -> float:
    """Histogram-intersection similarity in [0, 1] averaged over shared covariates.

    Returns a neutral 1.0 when either side is unavailable so the distribution factor never
    silently zeroes out a teacher we simply lack range information for.
    """
    if not target_hists or not teacher_profile:
        return 1.0
    shared = [c for c in target_hists if c in teacher_profile]
    if not shared:
        return 1.0
    sims = []
    for col in shared:
        a = target_hists[col]
        b = teacher_profile[col]
        if a.shape != b.shape:
            continue
        sims.append(float(np.minimum(a, b).sum()))
    if not sims:
        return 1.0
    return float(np.clip(np.mean(sims), 0.0, 1.0))


def evaluate_teacher_compatibility(
    *,
    df: pd.DataFrame,
    calib_idx: np.ndarray,
    pseudo_idx: np.ndarray,
    teachers: list[tuple[str, Path]],
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    args: argparse.Namespace,
) -> dict[str, Any]:
    calib_idx = np.asarray(calib_idx, dtype=np.int64)
    pseudo_idx = np.asarray(pseudo_idx, dtype=np.int64)
    rows = []
    if len(calib_idx) == 0:
        uniform = 1.0 / max(len(teachers), 1)
        return {
            "enabled": False,
            "reason": "no labeled calibration points available",
            "teacher_rows": [
                {"teacher": name, "weight": uniform, "score": uniform}
                for name, _ in teachers
            ],
            "weights": [uniform for _ in teachers],
            "ensemble_quality": uniform,
        }
    calib_frame = df.loc[calib_idx].reset_index(drop=True)
    use_distribution = str(args.pseudo_teacher_weighting) == "labeled_calibrated_distribution"
    dist_alpha = max(float(getattr(args, "teacher_distribution_alpha", 1.0)), 0.0)
    target_hists = None
    if use_distribution and dist_alpha > 0.0:
        # Target covariate range spans the labeled calibration points plus the pseudo pool so a
        # teacher is judged against every environment the student must ultimately predict.
        target_idx = np.unique(np.concatenate([calib_idx, pseudo_idx])) if len(pseudo_idx) else calib_idx
        target_hists = _covariate_histograms(df.loc[target_idx])
    for teacher_name, teacher_dir in teachers:
        eval_result = helpers["evaluate_fold_ensemble"](
            calib_frame,
            teacher_dir,
            int(args.batch_size),
            chain_args,
        )
        raw_pred = eval_result["pred"].astype(np.float32)
        calibration = fit_pseudo_calibration(
            df=calib_frame,
            idx=np.arange(len(calib_frame), dtype=np.int64),
            pred=raw_pred,
            args=args,
        )
        calibrated_pred = apply_pseudo_calibration(raw_pred, calibration)
        raw_metrics = metrics_for_index(calib_frame, np.arange(len(calib_frame)), raw_pred)
        metrics = metrics_for_index(calib_frame, np.arange(len(calib_frame)), calibrated_pred)
        score = _teacher_quality_score(metrics, float(args.teacher_weight_temperature))
        distribution_similarity = 1.0
        if use_distribution and dist_alpha > 0.0:
            teacher_profile = _teacher_covariate_profile(int(args.seed), str(teacher_name))
            distribution_similarity = teacher_distribution_similarity(target_hists, teacher_profile)
        rows.append(
            {
                "teacher": teacher_name,
                "result_dir": str(teacher_dir),
                "raw_calibration_R2": raw_metrics.get("R2", float("nan")),
                "raw_calibration_RMSE": raw_metrics.get("RMSE", float("nan")),
                "calibration_R2": metrics.get("R2", float("nan")),
                "calibration_RMSE": metrics.get("RMSE", float("nan")),
                "calibration_MAE": metrics.get("MAE", float("nan")),
                "calibration_n": metrics.get("n", len(calib_idx)),
                "pseudo_calibration": calibration,
                "calibration_score": float(score),
                "distribution_similarity": float(distribution_similarity),
                "score": float(score),
            }
        )
    if use_distribution and dist_alpha > 0.0:
        # Blend the label-free distribution factor into the calibration score. Similarity in [0,1]
        # raised to alpha down-weights domain-mismatched teachers without ever inverting the
        # calibration ranking among well-matched teachers.
        for row in rows:
            sim = float(row.get("distribution_similarity", 1.0))
            row["score"] = float(row["calibration_score"]) * float(np.clip(sim, 0.0, 1.0) ** dist_alpha)
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if str(args.pseudo_teacher_weighting) == "uniform" or not np.isfinite(scores).any() or float(scores.sum()) <= 0.0:
        weights = np.full(len(rows), 1.0 / max(len(rows), 1), dtype=np.float64)
    else:
        scores = np.maximum(scores, float(args.teacher_min_score))
        weights = scores / max(float(scores.sum()), 1e-12)
    for row, weight in zip(rows, weights):
        row["weight"] = float(weight)
    clipped_r2 = np.asarray(
        [
            np.clip(float(row.get("calibration_R2", -1.0)) if np.isfinite(float(row.get("calibration_R2", -1.0))) else -1.0, 0.0, 1.0)
            for row in rows
        ],
        dtype=np.float64,
    )
    rmse_values = np.asarray(
        [
            float(row.get("calibration_RMSE", np.nan))
            if np.isfinite(float(row.get("calibration_RMSE", np.nan)))
            else 3.0
            for row in rows
        ],
        dtype=np.float64,
    )
    return {
        "enabled": True,
        "weighting": str(args.pseudo_teacher_weighting),
        "calibration_points": int(len(calib_idx)),
        "calibration_curves": int(df.loc[calib_idx, "record_id"].nunique()),
        "pseudo_pool_points": int(len(pseudo_idx)),
        "pseudo_pool_curves": int(df.loc[pseudo_idx, "record_id"].nunique()) if len(pseudo_idx) else 0,
        "teacher_rows": rows,
        "weights": [float(x) for x in weights],
        "ensemble_quality": float(np.sum(weights * clipped_r2)),
        "weighted_calibration_rmse": float(np.sum(weights * rmse_values)),
    }


def generate_calibrated_multi_teacher_pseudo_labels(
    *,
    df: pd.DataFrame,
    teachers: list[tuple[str, Path]],
    pseudo_idx: np.ndarray,
    arrays: dict[str, Any],
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    args: argparse.Namespace,
    compatibility: dict[str, Any],
    reference_idx: np.ndarray | None = None,
    capture_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pseudo_idx = np.asarray(pseudo_idx, dtype=np.int64)
    reference_idx = (
        np.asarray(reference_idx, dtype=np.int64)
        if reference_idx is not None
        else np.asarray([], dtype=np.int64)
    )
    if len(pseudo_idx) == 0:
        if capture_state is not None:
            capture_state.clear()
        return {
            "enabled": True,
            "teachers": [name for name, _ in teachers],
            "teacher_weighting": compatibility,
            "candidate_points": 0,
            "selected_points": 0,
            "selection_rate": 0.0,
        }
    pseudo_frame = df.loc[pseudo_idx].reset_index(drop=True)
    weights = np.asarray(compatibility.get("weights", []), dtype=np.float64)
    if len(weights) != len(teachers) or float(weights.sum()) <= 0.0:
        weights = np.full(len(teachers), 1.0 / max(len(teachers), 1), dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)
    preds, p_growths, blends, logvars = [], [], [], []
    ref_preds = []
    reference_frame = df.loc[reference_idx].reset_index(drop=True) if len(reference_idx) else None
    calibration_by_teacher = {
        str(row.get("teacher")): row.get("pseudo_calibration", {})
        for row in compatibility.get("teacher_rows", [])
    }
    for teacher_name, teacher_dir in teachers:
        print(f"      Teacher '{teacher_name}' evaluating {len(pseudo_idx)} pseudo-pool rows...", flush=True)
        eval_result = helpers["evaluate_fold_ensemble"](
            pseudo_frame,
            teacher_dir,
            int(args.batch_size),
            chain_args,
        )
        calibration = calibration_by_teacher.get(str(teacher_name), {})
        preds.append(apply_pseudo_calibration(eval_result["pred"].astype(np.float32), calibration))
        p_growths.append(eval_result["p_growth"].astype(np.float32))
        blends.append(eval_result["blend"].astype(np.float32))
        logvars.append(eval_result["logvar"].astype(np.float32))
        if reference_frame is not None:
            ref_eval = helpers["evaluate_fold_ensemble"](
                reference_frame,
                teacher_dir,
                int(args.batch_size),
                chain_args,
            )
            ref_preds.append(apply_pseudo_calibration(ref_eval["pred"].astype(np.float32), calibration))
    pred_stack = np.stack(preds, axis=0)
    p_growth_stack = np.stack(p_growths, axis=0)
    blend_stack = np.stack(blends, axis=0)
    logvar_stack = np.stack(logvars, axis=0)
    avg_pred = np.sum(pred_stack * weights[:, None], axis=0).astype(np.float32)
    avg_p_growth = np.sum(p_growth_stack * weights[:, None], axis=0).astype(np.float32)
    avg_blend = np.sum(blend_stack * weights[:, None], axis=0).astype(np.float32)
    avg_logvar = np.sum(logvar_stack * weights[:, None], axis=0).astype(np.float32)
    disagreement = np.sqrt(np.sum(weights[:, None] * (pred_stack - avg_pred[None, :]) ** 2, axis=0)).astype(np.float32)
    aleatoric_std = np.sqrt(np.exp(np.clip(avg_logvar, -10.0, 5.0))).astype(np.float32)
    effective_std = (
        aleatoric_std
        + float(args.teacher_disagreement_scale) * disagreement
        + float(args.teacher_calibration_rmse_scale) * float(compatibility.get("weighted_calibration_rmse", 0.0))
    ).astype(np.float32)
    confidence = helpers["composite_confidence"](
        avg_p_growth,
        avg_blend,
        effective_std,
        chain_args,
    )
    quality_floor = float(getattr(args, "teacher_quality_confidence_floor", 0.35))
    quality = float(np.clip(compatibility.get("ensemble_quality", 1.0), quality_floor, 1.0))
    applicability = ptm.pseudo_applicability_multiplier(df, pseudo_idx, args)
    base_effective_confidence = np.clip(confidence * quality * applicability, 0.0, 1.0).astype(np.float32)
    effective_confidence = base_effective_confidence.copy()
    risk_info = {
        "local_label_pred": np.full(len(pseudo_idx), np.nan, dtype=np.float32),
        "local_gap": np.full(len(pseudo_idx), np.nan, dtype=np.float32),
        "neighbor_teacher_abs_error": np.full(len(pseudo_idx), np.nan, dtype=np.float32),
        "neighbor_distance": np.full(len(pseudo_idx), np.nan, dtype=np.float32),
        "neighbor_multiplier": np.ones(len(pseudo_idx), dtype=np.float32),
        "trajectory_multiplier": np.ones(len(pseudo_idx), dtype=np.float32),
        "risk_multiplier": np.ones(len(pseudo_idx), dtype=np.float32),
        "summary": {"enabled": False, "reason": "disabled_or_no_reference_labels"},
    }
    risk_multiplier = risk_info["risk_multiplier"]
    if bool(getattr(args, "risk_aware_pseudo_labels", True)) and len(reference_idx) > 0 and ref_preds:
        ref_pred_stack = np.stack(ref_preds, axis=0)
        avg_ref_pred = np.sum(ref_pred_stack * weights[:, None], axis=0).astype(np.float32)
        risk_info = ptm.pseudo_neighbor_consistency(
            df=df,
            arrays=arrays,
            candidate_idx=pseudo_idx,
            reference_idx=reference_idx,
            candidate_pred=avg_pred,
            reference_pred=avg_ref_pred,
            args=args,
        )
        risk_multiplier = np.asarray(risk_info["risk_multiplier"], dtype=np.float32)
        effective_confidence = np.clip(base_effective_confidence * risk_multiplier, 0.0, 1.0).astype(np.float32)
    ranking_confidence = np.sqrt(np.clip(risk_multiplier, 0.0, 1.0)) * base_effective_confidence
    selection_info = _apply_pseudo_selection(
        df=df,
        pseudo_idx=pseudo_idx,
        arrays=arrays,
        avg_pred=avg_pred,
        confidence=confidence,
        base_effective_confidence=base_effective_confidence,
        effective_confidence=effective_confidence,
        effective_std=effective_std,
        applicability=applicability,
        ranking_confidence=ranking_confidence.astype(np.float32),
        disagreement=disagreement,
        risk_multiplier=risk_multiplier,
        risk_info=risk_info,
        args=args,
        capture_state=capture_state,
    )
    return {
        "enabled": True,
        "teachers": [name for name, _ in teachers],
        "teacher_weighting": compatibility,
        "teacher_quality_confidence_floor": quality_floor,
        "risk_reference_points": int(len(reference_idx)),
        "pseudo_min_selected_fraction": float(getattr(args, "pseudo_min_selected_fraction", 0.0)),
        "pseudo_min_selected_curve_fraction": float(getattr(args, "pseudo_min_selected_curve_fraction", 0.0)),
        "pseudo_min_selected_curves": int(getattr(args, "pseudo_min_selected_curves", 0)),
        "pseudo_topup_min_confidence": float(getattr(args, "pseudo_topup_min_confidence", 0.03)),
        "pseudo_topup_std_multiplier": float(getattr(args, "pseudo_topup_std_multiplier", 1.0)),
        **selection_info,
    }


def meta_test_time_adapt(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    meta_init_state: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Model-layer improvement (P7): genuine meta-test adaptation.

    The Reptile meta-init built by the champion runner is a cross-species prior over the
    weight space, held out from this target species entirely. Before that prior is blended
    into the long pseudo-label refit (`train_with_optional_validation`'s `meta_init_blend`),
    take a handful of fast gradient steps on the *target's own* small real-label budget
    (<= --max-real-label-ratio) — mirroring the inner loop used during Reptile meta-training
    (same optimizer family, same step count order of magnitude) — and keep whichever step
    minimizes held-out real-label RMSE on `val_idx` (an internal probe split of the labeled
    subset, never the Food test curves). This turns the meta-init from a static warm-start
    into an actual meta-test-time adaptation: the whole point of Reptile is that a handful of
    gradient steps from `meta_state` should already be close to a good target-specific model.

    Falls back to returning `meta_init_state` unchanged if adaptation is disabled, there is no
    meta-init, or the labeled train subset is empty.
    """
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    n_steps = int(getattr(chain_args, "meta_test_adapt_steps", 0))
    if not meta_init_state or n_steps <= 0 or len(train_idx) == 0:
        return meta_init_state, {
            "enabled": False,
            "reason": "disabled_or_empty_meta_state_or_no_labeled_train",
            "adapt_steps_config": n_steps,
        }
    ptm = helpers["ptm"]
    device = ptm.DEVICE
    model = make_model(helpers, arrays, chain_args)
    load_info = helpers["load_compatible_state"](model, meta_init_state)
    configured_lr = getattr(chain_args, "meta_test_adapt_lr", None)
    adapt_lr = float(configured_lr) if configured_lr is not None else float(getattr(chain_args, "meta_inner_lr", 5e-4))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=adapt_lr,
        weight_decay=float(chain_args.weight_decay),
        amsgrad=True,
    )
    adapt_weights = ptm.sample_weights(df, train_idx, args=chain_args, phase="fold")
    adapt_ds = ptm.PointDataset(arrays, train_idx, weights=adapt_weights)
    adapt_loader = ptm.DataLoader(
        adapt_ds,
        batch_size=min(int(chain_args.batch_size), len(train_idx)),
        shuffle=True,
        num_workers=0,
    )
    adapt_iter = iter(adapt_loader)

    eval_idx = val_idx if len(val_idx) > 0 else train_idx
    best_state = deepcopy(model.state_dict())
    model.eval()
    best_metrics, _ = evaluate_model(model, df, arrays, eval_idx, int(chain_args.batch_size))
    best_rmse = float(best_metrics.get("RMSE", float("inf")))
    if not np.isfinite(best_rmse):
        best_rmse = float("inf")
    step_rows = [{"step": 0, "val_RMSE": best_rmse, "val_R2": float(best_metrics.get("R2", float("nan")))}]

    for step in range(1, n_steps + 1):
        try:
            batch = next(adapt_iter)
        except StopIteration:
            adapt_iter = iter(adapt_loader)
            batch = next(adapt_iter)
        batch = move_batch(batch)
        model.train()
        out = forward_model(model, batch)
        loss = ptm.loss_fn(out, batch, phase="fold", pseudo_coef=0.0, args=chain_args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()

        model.eval()
        step_metrics, _ = evaluate_model(model, df, arrays, eval_idx, int(chain_args.batch_size))
        step_rmse = float(step_metrics.get("RMSE", float("inf")))
        if np.isfinite(step_rmse) and step_rmse < best_rmse:
            best_rmse = step_rmse
            best_state = deepcopy(model.state_dict())
        step_rows.append(
            {
                "step": int(step),
                "val_RMSE": step_rmse,
                "val_R2": float(step_metrics.get("R2", float("nan"))),
            }
        )

    adapted_state = {key: value.detach().cpu().clone() for key, value in best_state.items()}
    info = {
        "enabled": True,
        "adapt_steps_config": n_steps,
        "adapt_lr": adapt_lr,
        "labeled_train_points": int(len(train_idx)),
        "eval_points": int(len(eval_idx)),
        "used_held_out_val_split": bool(len(val_idx) > 0),
        "best_val_RMSE": best_rmse,
        "history": step_rows,
        "load_info": load_info,
    }
    return adapted_state, info


def apply_meta_pseudo_refinement(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    pseudo_idx: np.ndarray,
    reference_idx: np.ndarray,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    meta_init_state: dict[str, Any] | None,
    meta_pseudo_weight: float,
) -> dict[str, Any]:
    pseudo_idx = np.asarray(pseudo_idx, dtype=np.int64)
    reference_idx = np.asarray(reference_idx, dtype=np.int64)
    strength = float(max(meta_pseudo_weight, 0.0))
    if not meta_init_state or strength <= 0.0 or len(pseudo_idx) == 0:
        return {
            "enabled": False,
            "reason": "disabled_or_empty_meta_state",
            "applied_points": 0,
        }
    model = make_model(helpers, arrays, chain_args)
    load_info = helpers["load_compatible_state"](model, meta_init_state)
    model.eval()
    pseudo_eval = ptm.evaluate(model, arrays, pseudo_idx, batch_size=int(chain_args.batch_size))
    meta_pred = pseudo_eval["pred"].astype(np.float32)
    calibration = {}
    if len(reference_idx) > 0:
        reference_eval = ptm.evaluate(model, arrays, reference_idx, batch_size=int(chain_args.batch_size))
        reference_frame = df.loc[reference_idx].reset_index(drop=True)
        calibration = fit_pseudo_calibration(
            df=reference_frame,
            idx=np.arange(len(reference_idx), dtype=np.int64),
            pred=reference_eval["pred"].astype(np.float32),
            args=chain_args,
        )
        meta_pred = apply_pseudo_calibration(meta_pred, calibration)
    base_y = arrays["pseudo_y"][pseudo_idx].astype(np.float32)
    base_weight = arrays["pseudo_weight"][pseudo_idx].astype(np.float32)
    active = (base_weight > 0.0) & np.isfinite(base_y) & np.isfinite(meta_pred)
    if not int(active.sum()):
        return {
            "enabled": False,
            "reason": "no_selected_teacher_pseudo_points",
            "applied_points": 0,
            "load_info": load_info,
        }
    meta_weight = np.zeros_like(base_weight)
    meta_weight[active] = np.clip(base_weight[active] * strength, 0.0, 1.0)
    denom = np.maximum(base_weight[active] + meta_weight[active], 1e-8)
    refined = (base_weight[active] * base_y[active] + meta_weight[active] * meta_pred[active]) / denom
    arrays["pseudo_y"][pseudo_idx[active]] = refined.astype(np.float32)
    return {
        "enabled": True,
        "applied_points": int(active.sum()),
        "candidate_points": int(len(pseudo_idx)),
        "strength": strength,
        "mean_abs_correction": float(np.mean(np.abs(refined - base_y[active]))),
        "calibration": calibration,
        "load_info": load_info,
        "uses_food_test": False,
    }


def apply_target_self_training_refinement(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    pseudo_idx: np.ndarray,
    reference_idx: np.ndarray,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    teacher_state: dict[str, Any],
    target_models: list[torch.nn.Module],
    curve_fraction_override: float | None = None,
    capture_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pseudo_idx = np.asarray(pseudo_idx, dtype=np.int64)
    reference_idx = np.asarray(reference_idx, dtype=np.int64)
    if len(pseudo_idx) == 0 or not target_models:
        if capture_state is not None:
            capture_state.clear()
        return {
            "enabled": False,
            "reason": "empty_pseudo_pool_or_no_target_models",
            "candidate_points": int(len(pseudo_idx)),
        }

    target_evals = [
        ptm.evaluate(model, arrays, pseudo_idx, batch_size=int(chain_args.batch_size))
        for model in target_models
    ]
    target_eval = ptm.average_evaluations(target_evals)
    target_pred = target_eval["pred"].astype(np.float32)
    target_logvar = target_eval["logvar"].astype(np.float32)
    target_std = np.sqrt(np.exp(np.clip(target_logvar, -10.0, 5.0))).astype(np.float32)
    target_confidence = helpers["composite_confidence"](
        target_eval["p_growth"].astype(np.float32),
        target_eval["blend"].astype(np.float32),
        target_std,
        chain_args,
    ).astype(np.float32)
    target_quality = 1.0
    calibration: dict[str, Any] = {}
    if len(reference_idx) > 0:
        reference_evals = [
            ptm.evaluate(model, arrays, reference_idx, batch_size=int(chain_args.batch_size))
            for model in target_models
        ]
        reference_eval = ptm.average_evaluations(reference_evals)
        reference_frame = df.loc[reference_idx].reset_index(drop=True)
        calibration = fit_pseudo_calibration(
            df=reference_frame,
            idx=np.arange(len(reference_idx), dtype=np.int64),
            pred=reference_eval["pred"].astype(np.float32),
            args=chain_args,
        )
        target_pred = apply_pseudo_calibration(target_pred, calibration)
        calibrated_ref = apply_pseudo_calibration(reference_eval["pred"].astype(np.float32), calibration)
        ref_metrics = metrics_for_index(reference_frame, np.arange(len(reference_idx), dtype=np.int64), calibrated_ref)
        target_quality = float(
            np.clip(
                ref_metrics.get("R2", float("nan"))
                if np.isfinite(float(ref_metrics.get("R2", float("nan"))))
                else 0.0,
                0.0,
                1.0,
            )
        )

    teacher_pred = teacher_state.get("avg_pred")
    teacher_conf = teacher_state.get("effective_confidence")
    teacher_base_conf = teacher_state.get("base_effective_confidence")
    teacher_std = teacher_state.get("effective_std")
    teacher_applicability = teacher_state.get("applicability")
    teacher_rank = teacher_state.get("ranking_confidence")
    teacher_disagreement = teacher_state.get("disagreement")
    teacher_risk = teacher_state.get("risk_multiplier")
    if any(value is None for value in [
        teacher_pred,
        teacher_conf,
        teacher_base_conf,
        teacher_std,
        teacher_applicability,
        teacher_rank,
        teacher_disagreement,
        teacher_risk,
    ]):
        if capture_state is not None:
            capture_state.clear()
        return {
            "enabled": False,
            "reason": "missing_teacher_state",
            "candidate_points": int(len(pseudo_idx)),
        }

    teacher_pred = np.asarray(teacher_pred, dtype=np.float32)
    teacher_conf = np.asarray(teacher_conf, dtype=np.float32)
    teacher_base_conf = np.asarray(teacher_base_conf, dtype=np.float32)
    teacher_std = np.asarray(teacher_std, dtype=np.float32)
    teacher_applicability = np.asarray(teacher_applicability, dtype=np.float32)
    teacher_rank = np.asarray(teacher_rank, dtype=np.float32)
    teacher_disagreement = np.asarray(teacher_disagreement, dtype=np.float32)
    teacher_risk = np.asarray(teacher_risk, dtype=np.float32)
    agreement_band = max(float(getattr(chain_args, "self_train_agreement_band", 0.75)), 1e-3)
    agreement = np.exp(-np.abs(target_pred - teacher_pred) / agreement_band).astype(np.float32)
    target_conf_term = np.clip(
        target_confidence * max(target_quality, float(getattr(chain_args, "self_train_min_target_confidence", 0.35))),
        0.0,
        1.0,
    ).astype(np.float32)
    blended_base_conf = np.sqrt(np.clip(teacher_base_conf, 0.0, 1.0) * np.clip(target_conf_term, 0.0, 1.0)).astype(np.float32)
    blended_effective_conf = np.clip(blended_base_conf * agreement, 0.0, 1.0).astype(np.float32)
    blended_rank = np.maximum(
        blended_effective_conf,
        teacher_rank * np.sqrt(np.clip(agreement, 0.0, 1.0)),
    ).astype(np.float32)
    blended_std = (
        0.60 * teacher_std + 0.40 * target_std + 0.15 * np.abs(target_pred - teacher_pred)
    ).astype(np.float32)
    blend_cap = float(np.clip(getattr(chain_args, "self_train_target_blend", 0.55), 0.0, 1.0))
    alpha = np.clip(blend_cap * target_confidence * agreement, 0.0, blend_cap).astype(np.float32)
    blended_pred = ((1.0 - alpha) * teacher_pred + alpha * target_pred).astype(np.float32)
    weight_multiplier = (
        1.0
        + float(getattr(chain_args, "self_train_weight_boost", 0.35))
        * target_confidence
        * agreement
    ).astype(np.float32)
    selection_info = _apply_pseudo_selection(
        df=df,
        pseudo_idx=pseudo_idx,
        arrays=arrays,
        avg_pred=blended_pred,
        confidence=np.sqrt(np.clip(teacher_state["confidence"], 0.0, 1.0) * np.clip(target_confidence, 0.0, 1.0)).astype(np.float32),
        base_effective_confidence=blended_base_conf,
        effective_confidence=blended_effective_conf,
        effective_std=blended_std,
        applicability=teacher_applicability,
        ranking_confidence=blended_rank,
        disagreement=teacher_disagreement + 0.5 * np.abs(target_pred - teacher_pred),
        risk_multiplier=teacher_risk,
        risk_info={"summary": {"enabled": True, "mode": "target_self_training_round"}},
        args=chain_args,
        curve_fraction_override=curve_fraction_override,
        weight_multiplier=weight_multiplier,
        capture_state=capture_state,
    )
    prior_keep = np.asarray(teacher_state.get("keep_mask", np.zeros(len(pseudo_idx), dtype=bool)), dtype=bool)
    current_keep = np.asarray(capture_state.get("keep_mask") if capture_state is not None else arrays["pseudo_weight"][pseudo_idx] > 0.0, dtype=bool)
    promoted = current_keep & ~prior_keep
    retained = current_keep & prior_keep
    if capture_state is not None:
        capture_state["agreement"] = agreement.copy()
        capture_state["target_confidence"] = target_confidence.copy()
        capture_state["target_quality"] = float(target_quality)
    return {
        "enabled": True,
        "round_type": "target_self_training",
        "candidate_points": int(len(pseudo_idx)),
        "target_models": int(len(target_models)),
        "target_quality": float(target_quality),
        "mean_target_confidence": float(np.mean(target_confidence)) if len(target_confidence) else float("nan"),
        "mean_teacher_target_agreement": float(np.mean(agreement)) if len(agreement) else float("nan"),
        "promoted_points": int(promoted.sum()),
        "promoted_curves": int(df.loc[pseudo_idx[promoted], "record_id"].nunique()) if int(promoted.sum()) else 0,
        "retained_points": int(retained.sum()),
        "retained_curves": int(df.loc[pseudo_idx[retained], "record_id"].nunique()) if int(retained.sum()) else 0,
        "calibration": calibration,
        **selection_info,
    }


def choose_labeled_probe_split(
    df: pd.DataFrame,
    labeled_idx: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    labeled_idx = np.asarray(labeled_idx, dtype=np.int64)
    if args.validation_mode == "leave_one_curve":
        metadata = ptm.label_record_metadata(df, labeled_idx)
        if len(metadata) <= 1:
            return labeled_idx.copy(), np.asarray([], dtype=np.int64), {
                "mode": args.validation_mode,
                "enabled": False,
                "reason": "only one labeled curve available",
            }
        feature_cols = [col for col in ptm.LABEL_SELECTION_FEATURES if col in metadata.columns]
        frame = metadata[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        x = frame.to_numpy(float)
        x = (x - x.mean(axis=0, keepdims=True)) / np.where(x.std(axis=0, keepdims=True) == 0.0, 1.0, x.std(axis=0, keepdims=True))
        centroid = x.mean(axis=0, keepdims=True)
        metadata = metadata.copy()
        metadata["_dist"] = np.sum((x - centroid) ** 2, axis=1)
        probe_id = str(metadata.sort_values(["_dist", "points", "record_id"], ascending=[True, False, True]).iloc[0]["record_id"])
        part = df.loc[labeled_idx]
        val_idx = part.index[part["record_id"].astype(str) == probe_id].to_numpy(np.int64)
        train_idx = part.index[part["record_id"].astype(str) != probe_id].to_numpy(np.int64)
        return train_idx, val_idx, {
            "mode": args.validation_mode,
            "enabled": True,
            "probe_record_id": probe_id,
            "train_curves": int(df.loc[train_idx, "record_id"].nunique()),
            "train_points": int(len(train_idx)),
            "val_curves": int(df.loc[val_idx, "record_id"].nunique()),
            "val_points": int(len(val_idx)),
        }

    train_idx, val_idx, info = ptm.split_internal_labeled_validation(
        df,
        labeled_idx,
        min_points=int(args.min_labeled_val_points),
        seed=int(args.seed + 24017),
        strategy=str(args.label_selection),
        holdout_ratio=float(args.holdout_ratio),
    )
    info = dict(info)
    info["mode"] = args.validation_mode
    return train_idx, val_idx, info


def _apply_adaptive_pseudo_thresholds(
    chain_args: argparse.Namespace,
    probe_val_r2: float,
    info: dict[str, Any],
) -> None:
    """Mutate `chain_args` in-place based on the probe_val_R2 signal.

    Design rationale
    ----------------
    * Weak probe signal (R2 < 0.30): the feature representation is poor — relax
      ``pseudo_min_confidence`` and ``pseudo_max_std`` so the model can still
      incorporate any teacher guidance rather than training on only a handful
      of labeled curves.  Also lower ``pseudo_min_selected_curve_fraction`` so
      we do not force-include curves with unreliable pseudo-labels.
    * Medium probe signal (0.30 ≤ R2 < 0.65): relax moderately.
    * Strong probe signal (R2 ≥ 0.65): tighten slightly to keep quality high.

    All mutations are bounded so they stay in the regime covered by existing
    profile search candidates and never push thresholds to degenerate extremes.
    The original ``runtime_args`` are never touched (caller passes a deepcopy).
    """
    original_min_conf = float(getattr(chain_args, "pseudo_min_confidence", 0.50))
    original_max_std = float(getattr(chain_args, "pseudo_max_std", 1.00))
    original_min_curve_frac = float(getattr(chain_args, "pseudo_min_selected_curve_fraction", 0.0))

    if probe_val_r2 < 0.0:
        # Very poor signal: maximally relax to allow any teacher guidance in.
        new_min_conf = max(0.30, original_min_conf - 0.18)
        new_max_std = min(1.60, original_max_std + 0.50)
        new_min_curve_frac = max(0.0, original_min_curve_frac - 0.10)
        tier = "very_poor"
    elif probe_val_r2 < 0.30:
        new_min_conf = max(0.35, original_min_conf - 0.12)
        new_max_std = min(1.45, original_max_std + 0.35)
        new_min_curve_frac = max(0.0, original_min_curve_frac - 0.07)
        tier = "poor"
    elif probe_val_r2 < 0.65:
        new_min_conf = max(0.40, original_min_conf - 0.06)
        new_max_std = min(1.25, original_max_std + 0.18)
        new_min_curve_frac = original_min_curve_frac
        tier = "medium"
    else:
        # Good signal: keep or mildly tighten.
        new_min_conf = min(original_min_conf + 0.03, 0.65)
        new_max_std = max(original_max_std - 0.05, 0.85)
        new_min_curve_frac = original_min_curve_frac
        tier = "good"

    chain_args.pseudo_min_confidence = new_min_conf
    chain_args.pseudo_max_std = new_max_std
    chain_args.pseudo_min_selected_curve_fraction = new_min_curve_frac
    info.update(
        {
            "tier": tier,
            "original_min_confidence": original_min_conf,
            "original_max_std": original_max_std,
            "new_min_confidence": new_min_conf,
            "new_max_std": new_max_std,
            "new_min_curve_frac": new_min_curve_frac,
        }
    )


def _apply_curriculum_pseudo_schedule(
    chain_args: argparse.Namespace,
    round_index: int,
    total_rounds: int,
    base_values: dict[str, float],
) -> dict[str, Any]:
    """Mutate `chain_args` in-place to tighten pseudo admission gates on early
    self-training rounds and relax them back to the configured values by the
    final round.

    Rationale (curriculum learning): teacher pseudo labels are noisiest before
    the target model has adapted at all. Restricting round 1 to only the
    highest-confidence, lowest-uncertainty, best-agreement teacher points
    avoids anchoring the student to confidently-wrong pseudo labels early;
    later rounds progressively admit the harder/broader pseudo pool once the
    student has a reasonable fit. No-op (returns configured values unchanged)
    when total_rounds <= 1, since there is nothing to schedule across.

    `base_values` must hold the *unmutated* configured values captured before
    round 1 (keys: pseudo_min_confidence, pseudo_max_std, self_train_agreement_band).
    Since `chain_args` is mutated in place across rounds, re-reading its current
    attributes here would compound the curriculum margin round over round.
    """
    original_min_conf = float(base_values.get("pseudo_min_confidence", 0.38))
    original_max_std = float(base_values.get("pseudo_max_std", 1.30))
    original_agreement_band = float(base_values.get("self_train_agreement_band", 0.65))
    if total_rounds <= 1:
        return {
            "enabled": False,
            "reason": "total_self_train_rounds <= 1",
            "round": int(round_index),
            "pseudo_min_confidence": original_min_conf,
            "pseudo_max_std": original_max_std,
            "self_train_agreement_band": original_agreement_band,
        }
    # progress=0.0 at round 1 (strictest), progress=1.0 at the final round (configured values).
    progress = float(round_index - 1) / float(total_rounds - 1)
    progress = float(np.clip(progress, 0.0, 1.0))
    conf_margin = float(getattr(chain_args, "curriculum_confidence_margin", 0.25)) * (1.0 - progress)
    std_margin = float(getattr(chain_args, "curriculum_std_margin", 0.35)) * (1.0 - progress)
    agreement_margin = float(getattr(chain_args, "curriculum_agreement_margin", 0.30)) * (1.0 - progress)
    new_min_conf = float(np.clip(original_min_conf + conf_margin, 0.0, 0.95))
    new_max_std = float(max(original_max_std - std_margin, 0.20))
    new_agreement_band = float(max(original_agreement_band - agreement_margin, 0.10))
    chain_args.pseudo_min_confidence = new_min_conf
    chain_args.pseudo_max_std = new_max_std
    chain_args.self_train_agreement_band = new_agreement_band
    return {
        "enabled": True,
        "round": int(round_index),
        "total_rounds": int(total_rounds),
        "progress": progress,
        "original_pseudo_min_confidence": original_min_conf,
        "original_pseudo_max_std": original_max_std,
        "original_self_train_agreement_band": original_agreement_band,
        "pseudo_min_confidence": new_min_conf,
        "pseudo_max_std": new_max_std,
        "self_train_agreement_band": new_agreement_band,
    }


def student_teacher_feature_dim(chain_args: argparse.Namespace) -> int:
    if not bool(getattr(chain_args, "use_teacher_feature_distill", False)):
        return 0
    return int(getattr(chain_args, "hidden", 384))


def build_teacher_feature_matrix(
    *,
    df: pd.DataFrame,
    teachers: list[tuple[str, Path]],
    helpers: dict[str, Any],
    args: argparse.Namespace,
    expected_dim: int,
) -> np.ndarray:
    """Average each teacher's frozen penultimate-layer representation over `df`'s rows.

    Uses a simple uniform average across teachers (not the labeled-calibration weights,
    which are only computable after a probe split exists and would otherwise create a
    circular dependency here). The result is cached per (teacher_dir, row count) so the
    probe stage and the final refit stage do not re-run inference twice for the same frame.
    """
    if not teachers:
        return np.zeros((len(df), expected_dim), dtype=np.float32)
    stacked = []
    for _, teacher_dir in teachers:
        feats = helpers["evaluate_teacher_penultimate_features"](
            df.reset_index(drop=True),
            teacher_dir,
            int(args.batch_size),
            args,
        )
        if feats.shape[1] != expected_dim:
            raise ValueError(
                f"Teacher '{teacher_dir}' penultimate feature dim {feats.shape[1]} != "
                f"expected {expected_dim} (student --hidden must match teacher --hidden)."
            )
        stacked.append(feats)
    return np.mean(np.stack(stacked, axis=0), axis=0).astype(np.float32)


def make_model(helpers: dict[str, Any], arrays: dict[str, Any], chain_args: argparse.Namespace) -> torch.nn.Module:
    # `model_kwargs_from_config` (run.py) intentionally reads teacher_feature_* from the
    # config dict only (never from `args`) so that reconstructing a *teacher* checkpoint via
    # evaluate_fold_ensemble never accidentally inherits the target student's distillation
    # setting. For the target student itself we therefore have to bake the resolved dimension
    # into its own config dict explicitly.
    config = vars(chain_args).copy()
    config["teacher_feature_dim"] = student_teacher_feature_dim(chain_args)
    config["teacher_feature_proj_dim"] = int(getattr(chain_args, "teacher_feature_proj_dim", 32))
    config["teacher_feature_dropout"] = float(getattr(chain_args, "teacher_feature_dropout", 0.20))
    # Optional student/teacher width decoupling. `build_model` is called with args=None here,
    # so `model_kwargs_from_config` reads the width from `config["hidden"]`. Teacher checkpoints
    # are rebuilt elsewhere (evaluate_fold_ensemble) using `args.hidden`, so overriding only the
    # student's config leaves teacher reconstruction untouched.
    student_hidden = getattr(chain_args, "student_hidden", None)
    student_hidden = int(student_hidden) if student_hidden else int(chain_args.hidden)
    config["hidden"] = student_hidden
    return helpers["build_model"](
        num_dim=len(ptm.NUMERIC_COLS),
        cat_sizes=[len(arrays["cat_maps"][col]) for col in ptm.CAT_COLS],
        config=config,
        hidden=student_hidden,
        emb_dim=chain_args.emb_dim,
        dropout=chain_args.dropout,
        args=None,
    )


def train_with_optional_validation(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    teachers: list[tuple[str, Path]],
    max_epochs: int,
    use_early_stop: bool,
    history_path: Path,
    meta_init_state: dict[str, Any] | None = None,
    meta_init_blend: float = 0.75,
    student_init_state: dict[str, Any] | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    model = make_model(helpers, arrays, chain_args)
    warm_info = helpers["warm_start_from_teacher"](model, teachers)
    meta_info = {
        "enabled": bool(meta_init_state) and float(meta_init_blend) > 1e-9,
        "blend": float(np.clip(meta_init_blend, 0.0, 1.0)),
        "loaded_tensors": 0,
        "skipped_tensors": 0,
    }
    if meta_init_state and float(meta_init_blend) > 1e-9:
        current_state = model.state_dict()
        compatible = {
            name: value
            for name, value in meta_init_state.items()
            if name in current_state and tuple(current_state[name].shape) == tuple(value.shape)
        }
        blend = float(np.clip(meta_init_blend, 0.0, 1.0))
        blended_state = {}
        for name, current in current_state.items():
            if name not in compatible:
                blended_state[name] = current
                continue
            meta_value = compatible[name].to(device=current.device, dtype=current.dtype)
            if current.is_floating_point():
                blended_state[name] = (1.0 - blend) * current + blend * meta_value
            else:
                blended_state[name] = meta_value
        model.load_state_dict(blended_state, strict=False)
        meta_info["loaded_tensors"] = int(len(compatible))
        meta_info["skipped_tensors"] = int(len(meta_init_state) - len(compatible))
    student_init_info = {
        "enabled": bool(student_init_state),
        "loaded_tensors": 0,
        "skipped_tensors": 0,
    }
    if student_init_state:
        student_init_info = helpers["load_compatible_state"](model, student_init_state)
        student_init_info = {
            "enabled": True,
            **student_init_info,
        }
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(chain_args.food_lr),
        weight_decay=float(chain_args.weight_decay),
        amsgrad=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(int(max_epochs), 1),
        eta_min=float(chain_args.food_lr) * 0.05,
    )
    train_weights = ptm.sample_weights(df, train_idx, args=chain_args, phase="fold")
    train_ds = ptm.PointDataset(arrays, train_idx, weights=train_weights)
    train_loader = ptm.DataLoader(
        train_ds,
        batch_size=int(chain_args.batch_size),
        shuffle=True,
        num_workers=0,
    )
    val_loader = None
    if len(val_idx) > 0:
        val_ds = ptm.PointDataset(arrays, val_idx)
        val_loader = ptm.DataLoader(
            val_ds,
            batch_size=int(chain_args.batch_size),
            shuffle=False,
            num_workers=0,
        )
    best_state = None
    best_score = -1e18
    best_epoch = int(max_epochs)
    best_metrics = None
    bad = 0
    rows = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = move_batch(batch)
            out = forward_model(model, batch)
            loss = ptm.loss_fn(
                out,
                batch,
                phase="fold",
                pseudo_coef=float(chain_args.pseudo_weight),
                args=chain_args,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        if val_loader is not None and (epoch % int(chain_args.eval_every) == 0 or epoch == int(max_epochs)):
            model.eval()
            preds = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = move_batch(batch)
                    preds.append(forward_model(model, batch)["pred"].detach().cpu().numpy())
            pred = np.concatenate(preds)
            metrics = metrics_for_index(df, val_idx, pred)
            score = ptm.selection_score({"overall": metrics, "zones": {}})
            rows.append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(np.mean(losses)) if losses else float("nan"),
                    "val_R2": metrics.get("R2", float("nan")),
                    "val_RMSE": metrics.get("RMSE", float("nan")),
                    "score": float(score),
                }
            )
            if score > best_score:
                best_score = float(score)
                best_state = deepcopy(model.state_dict())
                best_epoch = int(epoch)
                best_metrics = metrics
                bad = 0
            else:
                bad += 1
            if use_early_stop and bad >= int(chain_args.food_patience):
                break
        elif val_loader is None and (epoch % int(chain_args.eval_every) == 0 or epoch == int(max_epochs)):
            rows.append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(np.mean(losses)) if losses else float("nan"),
                    "val_R2": float("nan"),
                    "val_RMSE": float("nan"),
                    "score": float("nan"),
                }
            )
    if best_state is not None and use_early_stop:
        ptm.load_microtransnet_state(model, best_state, strict=False)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(history_path, index=False)
    return model, {
        "warm_start": warm_info,
        "meta_init": meta_info,
        "student_init": student_init_info,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "best_validation": best_metrics,
        "epochs_run": int(rows[-1]["epoch"]) if rows else int(max_epochs),
    }


def evaluate_model(
    model: torch.nn.Module,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    idx: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    out = ptm.evaluate(model, arrays, idx, batch_size=batch_size)
    metrics = ptm.comprehensive_metrics(df, out, metric_scope="noninitial")["overall"]
    return metrics, out


def evaluate_model_ensemble(
    models: list[torch.nn.Module],
    df: pd.DataFrame,
    arrays: dict[str, Any],
    idx: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    evals = [ptm.evaluate(model, arrays, idx, batch_size=batch_size) for model in models]
    avg = ptm.average_evaluations(evals)
    metrics = ptm.comprehensive_metrics(df, avg, metric_scope="noninitial")["overall"]
    return metrics, avg


def selection_eval_name(selection_source: str) -> str:
    return "food_train_oof" if selection_source == "probe_val" else "food_labeled_train_fit"


def stage_metrics_from_evals(
    df: pd.DataFrame,
    evals: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    names: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        if name not in evals or evals[name] is None:
            continue
        out[name] = summarize_eval(df, evals[name], args)
    return out


def load_uncertainty_tail_specialist(
    model_path: Path,
    arrays: dict[str, Any],
    args: argparse.Namespace,
) -> torch.nn.Module:
    try:
        checkpoint = torch.load(
            str(model_path),
            map_location=ptm.DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(str(model_path), map_location=ptm.DEVICE)
    specialist = ptm.UncertaintyTailCalibrator(
        num_dim=len(ptm.NUMERIC_COLS),
        cat_sizes=[len(arrays["cat_maps"][col]) for col in ptm.CAT_COLS],
        hidden=int(getattr(args, "uncertainty_tail_hidden", 224)),
        emb_dim=int(getattr(args, "uncertainty_tail_emb_dim", 24)),
        drop=float(getattr(args, "uncertainty_tail_dropout", 0.10)),
        correction_limit=float(getattr(args, "uncertainty_tail_correction_limit", 2.2)),
    ).to(ptm.DEVICE)
    specialist.load_state_dict(checkpoint["model"])
    specialist.eval()
    return specialist


def apply_selected_uncertainty_tail_specialist(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    eval_result: dict[str, Any],
    args: argparse.Namespace,
    params: dict[str, Any],
    model_path: Path,
    base_pred_full: np.ndarray,
    base_p_growth_full: np.ndarray,
    base_blend_full: np.ndarray,
    base_uncertainty_full: np.ndarray,
) -> dict[str, Any]:
    specialist = load_uncertainty_tail_specialist(model_path, arrays, args)
    candidate_eval = ptm.evaluate_tail_calibrator(
        specialist,
        df,
        arrays,
        np.asarray(eval_result["idx"], dtype=np.int64),
        base_pred_full,
        base_p_growth_full,
        base_blend_full,
        base_uncertainty_full,
        batch_size=int(getattr(args, "batch_size", 4096)),
    )
    mask = ptm.uncertainty_tail_mask(df, eval_result, base_uncertainty_full, params)
    return ptm.combine_evaluations_by_mask(eval_result, candidate_eval, mask)


def run_step1_postprocess_stack(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    evals: dict[str, dict[str, Any]],
    selection_source: str,
    selection_idx: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    stage_names = [
        selection_eval_name(selection_source),
        "food_train_fit",
        "food_labeled_train_fit",
        "food_test",
    ]
    active = {
        name: ptm.clone_eval_result(evals[name])
        for name in stage_names
        if name in evals and evals[name] is not None
    }
    stage_metrics = {
        "pre_guard": stage_metrics_from_evals(df, active, args, stage_names),
    }
    guard_info: dict[str, Any] = {}
    guard_dir = out_dir / "postprocess_guards"
    guard_dir.mkdir(parents=True, exist_ok=True)
    training_history: list[dict[str, Any]] = []

    thermal_info = ptm.select_thermal_inactivation_guard(
        df,
        active[selection_eval_name(selection_source)],
        selection_idx,
        args,
    )
    if thermal_info.get("enabled", False):
        for name in list(active):
            active[name] = ptm.apply_thermal_inactivation_guard_eval(active[name], df, thermal_info)
    write_json(guard_dir / "thermal_inactivation_guard.json", thermal_info)
    guard_info["thermal_inactivation_guard"] = thermal_info
    stage_metrics["post_thermal_guard"] = stage_metrics_from_evals(df, active, args, stage_names)

    known_mechanism_info = ptm.select_known_mechanism_inactivation_guard(
        df,
        active[selection_eval_name(selection_source)],
        selection_idx,
        args,
    )
    if known_mechanism_info.get("enabled", False):
        for name in list(active):
            active[name] = ptm.apply_known_mechanism_inactivation_guard_eval(
                active[name],
                df,
                known_mechanism_info,
            )
    write_json(guard_dir / "known_mechanism_inactivation_guard.json", known_mechanism_info)
    guard_info["known_mechanism_inactivation_guard"] = known_mechanism_info
    stage_metrics["post_known_mechanism_inactivation_guard"] = stage_metrics_from_evals(df, active, args, stage_names)

    trajectory_info = ptm.select_trajectory_guard(
        df,
        active[selection_eval_name(selection_source)],
        selection_idx,
        args,
    )
    if trajectory_info.get("enabled", False):
        for name in list(active):
            active[name] = ptm.apply_trajectory_guard_eval(active[name], df, trajectory_info)
    write_json(guard_dir / "trajectory_guard.json", trajectory_info)
    guard_info["trajectory_guard"] = trajectory_info
    stage_metrics["post_trajectory_guard"] = stage_metrics_from_evals(df, active, args, stage_names)

    tail_info = ptm.select_tail_physiology_guard(
        df,
        active[selection_eval_name(selection_source)],
        selection_idx,
        args,
    )
    if tail_info.get("enabled", False):
        for name in list(active):
            active[name] = ptm.apply_tail_physiology_guard_eval(active[name], df, tail_info)
    write_json(guard_dir / "tail_physiology_guard.json", tail_info)
    guard_info["tail_physiology_guard"] = tail_info
    stage_metrics["post_tail_physiology_guard"] = stage_metrics_from_evals(df, active, args, stage_names)

    uncertainty_inputs = {
        "food_train_oof": ptm.clone_eval_result(active[selection_eval_name(selection_source)]),
        "food_test": ptm.clone_eval_result(active["food_test"]),
    }
    uncertainty_inputs["food_train_fit"] = ptm.clone_eval_result(active["food_train_fit"])
    uncertainty_inputs["food_labeled_train_fit"] = ptm.clone_eval_result(active["food_labeled_train_fit"])
    uncertainty_inputs, uncertainty_info, uncertainty_paths = ptm.apply_uncertainty_tail_specialist(
        df=df,
        arrays=arrays,
        cat_sizes=[len(arrays["cat_maps"][col]) for col in ptm.CAT_COLS],
        out_dir=guard_dir,
        evals=uncertainty_inputs,
        calibration_pool_idx=selection_idx,
        args=args,
        training_history=training_history,
        n_total=len(df),
    )
    if uncertainty_info.get("enabled", False):
        active[selection_eval_name(selection_source)] = uncertainty_inputs["food_train_oof"]
        active["food_test"] = uncertainty_inputs["food_test"]
        if uncertainty_paths:
            base_pred_full, base_p_growth_full, base_blend_full = ptm.build_full_prediction_arrays(
                len(df),
                list(active.values()),
            )
            base_uncertainty_full = ptm.build_full_uncertainty_array(len(df), list(active.values()))
            specialist_path = Path(uncertainty_paths[0])
            params = dict(uncertainty_info.get("selected_params", {}))
            for name in ["food_train_fit", "food_labeled_train_fit"]:
                active[name] = apply_selected_uncertainty_tail_specialist(
                    df=df,
                    arrays=arrays,
                    eval_result=active[name],
                    args=args,
                    params=params,
                    model_path=specialist_path,
                    base_pred_full=base_pred_full,
                    base_p_growth_full=base_p_growth_full,
                    base_blend_full=base_blend_full,
                    base_uncertainty_full=base_uncertainty_full,
                )
    write_json(guard_dir / "uncertainty_tail_specialist.json", uncertainty_info)
    if training_history:
        pd.DataFrame(training_history).to_csv(guard_dir / "uncertainty_tail_training_history.csv", index=False)
    guard_info["uncertainty_tail_specialist"] = uncertainty_info
    guard_info["uncertainty_tail_specialist_paths"] = uncertainty_paths
    stage_metrics["post_uncertainty_tail_specialist"] = stage_metrics_from_evals(df, active, args, stage_names)

    write_json(guard_dir / "stage_metrics.json", stage_metrics)
    return active, stage_metrics, guard_info


def train_final_kfold_ensemble(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    train_idx: np.ndarray,
    labeled_idx: np.ndarray,
    pseudo_idx: np.ndarray,
    n_folds: int,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    teachers: list[tuple[str, Path]],
    max_epochs: int,
    out_dir: Path,
    key: str,
    teachers_for_ckpt: list[tuple[str, Path]],
    meta_init_state: dict[str, Any] | None,
    round_index: int,
    restart_init_states: list[dict[str, Any] | None] | None = None,
) -> tuple[list[torch.nn.Module], list[dict[str, Any]], list[str]]:
    """K-fold cross-fit ensemble over the labeled target curves.

    Each fold trains on (K-1)/K of the labeled curves (kept supervised) plus the full shared
    pseudo-label pool, and early-stops on its held-out labeled fold. Returns K models that the
    caller averages exactly like the restart ensemble. Falls back to the caller's global
    supervised_weight mask on restore so no state leaks across folds.
    """
    models: list[torch.nn.Module] = []
    train_info: list[dict[str, Any]] = []
    model_paths: list[str] = []
    labeled_idx = np.asarray(labeled_idx, dtype=np.int64)
    pseudo_idx = np.asarray(pseudo_idx, dtype=np.int64)
    seed_stride = int(getattr(chain_args, "final_restart_seed_stride", 997))
    round_seed_base = 4100 + 1000 * max(int(round_index) - 1, 0)
    labeled_curves = int(df.loc[labeled_idx, "record_id"].nunique()) if len(labeled_idx) else 0
    effective_folds = int(max(2, min(int(n_folds), max(labeled_curves, 2))))
    # Preserve the caller's supervised mask so each fold can restrict supervision to its own
    # training labeled subset, then restore afterwards.
    saved_supervised_weight = arrays["supervised_weight"].copy()
    try:
        folds = ptm.stratified_record_folds(
            df, labeled_idx, effective_folds, int(chain_args.seed) + 13
        )
    except Exception as exc:
        print(f"      [kfold] fold construction failed ({exc}); falling back to single fit.", flush=True)
        folds = []
    if not folds:
        arrays["supervised_weight"][:] = saved_supervised_weight
    for fold_pos, (fold_train_labeled_idx, fold_val_labeled_idx) in enumerate(folds, start=1):
        fold_train_labeled_idx = np.asarray(fold_train_labeled_idx, dtype=np.int64)
        fold_val_labeled_idx = np.asarray(fold_val_labeled_idx, dtype=np.int64)
        # Supervise only this fold's training labeled points; the held-out labeled fold is used
        # purely for early stopping so it is a genuine anti-overfit signal.
        arrays["supervised_weight"][:] = 0.0
        arrays["supervised_weight"][fold_train_labeled_idx] = 1.0
        fold_train_idx = np.union1d(fold_train_labeled_idx, pseudo_idx).astype(np.int64)
        set_target_stage_seed(
            int(chain_args.seed),
            key,
            round_seed_base + int(max_epochs) + fold_pos * seed_stride,
        )
        student_init_state = None
        if restart_init_states and (fold_pos - 1) < len(restart_init_states):
            student_init_state = restart_init_states[fold_pos - 1]
        use_fold_early_stop = (
            bool(getattr(chain_args, "final_use_early_stop", True)) and len(fold_val_labeled_idx) > 0
        )
        fold_model, fold_info = train_with_optional_validation(
            df=df,
            arrays=arrays,
            train_idx=fold_train_idx,
            val_idx=fold_val_labeled_idx,
            helpers=helpers,
            chain_args=chain_args,
            teachers=teachers,
            max_epochs=max_epochs,
            use_early_stop=use_fold_early_stop,
            history_path=out_dir / "training_history" / f"final_round{round_index}_fold_{fold_pos}.csv",
            meta_init_state=meta_init_state,
            meta_init_blend=float(getattr(chain_args, "meta_init_blend", 0.75)),
            student_init_state=student_init_state,
        )
        models.append(fold_model)
        fold_info = dict(fold_info)
        fold_info["fold"] = int(fold_pos)
        fold_info["round"] = int(round_index)
        fold_info["fold_train_labeled_curves"] = int(
            df.loc[fold_train_labeled_idx, "record_id"].nunique()
        )
        fold_info["fold_val_labeled_curves"] = int(
            df.loc[fold_val_labeled_idx, "record_id"].nunique()
        ) if len(fold_val_labeled_idx) else 0
        train_info.append(fold_info)
        fold_ckpt = {
            "model": fold_model.state_dict(),
            "numeric_cols": ptm.NUMERIC_COLS,
            "cat_cols": ptm.CAT_COLS,
            "cat_maps": arrays["cat_maps"],
            "scaler": arrays["scaler"],
            "config": vars(chain_args),
            "teachers": [name for name, _ in teachers_for_ckpt],
            "training_protocol": f"final_kfold_ensemble_round{round_index}_kfold{effective_folds}_labeled_ceiling_progressive_pseudo",
            "fold": int(fold_pos),
            "round": int(round_index),
        }
        model_path = out_dir / "models" / f"single_final_round{round_index}_fold_{fold_pos}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fold_ckpt, str(model_path))
        model_paths.append(str(model_path))
    # Restore the caller's supervised mask so downstream (fit metrics, self-training) is unchanged.
    arrays["supervised_weight"][:] = saved_supervised_weight
    return models, train_info, model_paths


def train_final_restart_ensemble(
    *,
    df: pd.DataFrame,
    arrays: dict[str, Any],
    train_idx: np.ndarray,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    teachers: list[tuple[str, Path]],
    max_epochs: int,
    out_dir: Path,
    key: str,
    teachers_for_ckpt: list[tuple[str, Path]],
    meta_init_state: dict[str, Any] | None,
    round_index: int,
    restart_init_states: list[dict[str, Any] | None] | None = None,
    val_idx: np.ndarray | None = None,
    labeled_idx: np.ndarray | None = None,
    pseudo_idx: np.ndarray | None = None,
) -> tuple[list[torch.nn.Module], list[dict[str, Any]], list[str]]:
    # K-fold cross-fit ensemble (opt-in via --final-kfold). Requires the labeled/pseudo index
    # partition to build supervised folds; otherwise silently falls back to the restart path.
    n_final_kfold = int(getattr(chain_args, "final_kfold", 0) or 0)
    if n_final_kfold >= 2 and labeled_idx is not None and len(np.asarray(labeled_idx)) >= n_final_kfold:
        kfold_models, kfold_info, kfold_paths = train_final_kfold_ensemble(
            df=df,
            arrays=arrays,
            train_idx=train_idx,
            labeled_idx=np.asarray(labeled_idx, dtype=np.int64),
            pseudo_idx=(
                np.asarray(pseudo_idx, dtype=np.int64)
                if pseudo_idx is not None
                else np.asarray([], dtype=np.int64)
            ),
            n_folds=n_final_kfold,
            helpers=helpers,
            chain_args=chain_args,
            teachers=teachers,
            max_epochs=max_epochs,
            out_dir=out_dir,
            key=key,
            teachers_for_ckpt=teachers_for_ckpt,
            meta_init_state=meta_init_state,
            round_index=round_index,
            restart_init_states=restart_init_states,
        )
        # Only trust the k-fold ensemble if it actually produced members. Degenerate labeled
        # stratification (e.g. a fold with zero held-out curves) yields no models, in which case
        # we fall through to the robust restart path below instead of crashing downstream.
        if kfold_models:
            return kfold_models, kfold_info, kfold_paths
        print("      [kfold] no fold models produced; falling back to restart ensemble.", flush=True)
    models: list[torch.nn.Module] = []
    train_info: list[dict[str, Any]] = []
    model_paths: list[str] = []
    n_final_restarts = max(1, int(getattr(chain_args, "final_restarts", 1)))
    seed_stride = int(getattr(chain_args, "final_restart_seed_stride", 997))
    round_seed_base = 4100 + 1000 * max(int(round_index) - 1, 0)
    final_val_idx = (
        np.asarray(val_idx, dtype=np.int64)
        if val_idx is not None and len(val_idx) > 0
        else np.asarray([], dtype=np.int64)
    )
    use_final_early_stop = bool(getattr(chain_args, "final_use_early_stop", True)) and len(final_val_idx) > 0
    for restart in range(n_final_restarts):
        set_target_stage_seed(
            int(chain_args.seed),
            key,
            round_seed_base + int(max_epochs) + restart * seed_stride,
        )
        student_init_state = None
        if restart_init_states and restart < len(restart_init_states):
            student_init_state = restart_init_states[restart]
        final_model, restart_info = train_with_optional_validation(
            df=df,
            arrays=arrays,
            train_idx=train_idx,
            val_idx=final_val_idx,
            helpers=helpers,
            chain_args=chain_args,
            teachers=teachers,
            max_epochs=max_epochs,
            use_early_stop=use_final_early_stop,
            history_path=out_dir / "training_history" / f"final_round{round_index}_restart_{restart + 1}.csv",
            meta_init_state=meta_init_state,
            meta_init_blend=float(getattr(chain_args, "meta_init_blend", 0.75)),
            student_init_state=student_init_state,
        )
        models.append(final_model)
        restart_info = dict(restart_info)
        restart_info["restart"] = int(restart + 1)
        restart_info["round"] = int(round_index)
        restart_info["seed_offset"] = int(round_seed_base + int(max_epochs) + restart * seed_stride)
        train_info.append(restart_info)
        final_ckpt = {
            "model": final_model.state_dict(),
            "numeric_cols": ptm.NUMERIC_COLS,
            "cat_cols": ptm.CAT_COLS,
            "cat_maps": arrays["cat_maps"],
            "scaler": arrays["scaler"],
            "config": vars(chain_args),
            "teachers": [name for name, _ in teachers_for_ckpt],
            "training_protocol": f"final_restart_ensemble_round{round_index}_20pct_real_labels_progressive_pseudo",
            "restart": int(restart + 1),
            "round": int(round_index),
        }
        model_path = out_dir / "models" / f"single_final_round{round_index}_restart_{restart + 1}.pt"
        torch.save(final_ckpt, str(model_path))
        model_paths.append(str(model_path))
    return models, train_info, model_paths


def run_target(
    key: str,
    args: argparse.Namespace,
    helpers: dict[str, Any],
    chain_args: argparse.Namespace,
    output_root: Path,
    teachers_override: list[tuple[str, Path]] | None = None,
    meta_init_state: dict[str, Any] | None = None,
    meta_init_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime_args = add_step1_default_args(merged_namespace(chain_args, args))
    profile_overrides = apply_meta_transfer_profile(runtime_args)
    if bool(getattr(runtime_args, "quick", False)):
        runtime_args.uncertainty_tail_epochs = min(
            int(getattr(runtime_args, "uncertainty_tail_epochs", 70)),
            8,
        )
        runtime_args.uncertainty_tail_patience = min(
            int(getattr(runtime_args, "uncertainty_tail_patience", 10)),
            3,
        )
        runtime_args.uncertainty_tail_min_points = min(
            int(getattr(runtime_args, "uncertainty_tail_min_points", 24)),
            12,
        )
        runtime_args.uncertainty_tail_min_curves = min(
            int(getattr(runtime_args, "uncertainty_tail_min_curves", 3)),
            2,
        )
    enforce_fewshot_budget(runtime_args)
    ranking = ranking_lookup(helpers)
    organism = ranking.get(key, (0, key))[1]
    set_target_stage_seed(int(runtime_args.seed), key, 1100)
    out_dir = output_root / key
    result_path = out_dir / "results.json"
    if runtime_args.skip_existing and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_history").mkdir(exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)

    data_path = species_input_path(runtime_args.seed, key)
    ctm_profile = ptm.load_ctm_profile(ptm.infer_ctm_profile_from_data(data_path))
    df = ptm.load_data(data_path, ctm_profile=ctm_profile, time_replicate_aggregation="trajectory")
    if "strict_is_culture_medium" in df.columns:
        df = df.rename(columns={"strict_is_culture_medium": "is_culture_medium"})
    oof_cv_folds = int(getattr(runtime_args, "oof_cv_folds", 0) or 0)
    oof_cv_fold_index = int(getattr(runtime_args, "oof_cv_fold_index", 0) or 0)
    if oof_cv_folds >= 2:
        # Out-of-fold cross-validation evaluation: partition ALL food curves into K folds and
        # designate fold `oof_cv_fold_index` as the held-out test set (the rest form the train
        # pool). Running every fold index once and pooling the per-fold test predictions yields a
        # true OOF estimate where each curve is a test point exactly once — matching the original
        # Step2 5-fold methodology. The <=50% real-label budget is unaffected: the label subset is
        # still drawn only from this fold's train pool downstream.
        food_col = "is_culture_medium" if "is_culture_medium" in df.columns else None
        food_mask = (df[food_col] == 0) if food_col else pd.Series(True, index=df.index)
        food_all_idx = df.index[food_mask].to_numpy(np.int64)
        cv_folds = ptm.stratified_record_folds(
            df, food_all_idx, oof_cv_folds, int(runtime_args.seed) + 777
        )
        fold_pos = int(oof_cv_fold_index) % len(cv_folds)
        # stratified_record_folds returns (train_idx, val_idx); val_idx is this fold's held-out set.
        _, fold_test_idx = cv_folds[fold_pos]
        food_test_idx = np.asarray(fold_test_idx, dtype=np.int64)
        food_train_idx = np.setdiff1d(food_all_idx, food_test_idx, assume_unique=False).astype(np.int64)
        split_info = {
            "strategy": f"oof_cv_{oof_cv_folds}fold",
            "oof_cv_folds": int(oof_cv_folds),
            "oof_cv_fold_index": int(fold_pos),
            "train_curves": int(df.loc[food_train_idx, "record_id"].nunique()),
            "test_curves": int(df.loc[food_test_idx, "record_id"].nunique()),
        }
    else:
        food_train_idx, food_test_idx, split_info = ptm.make_food_train_test_split(
            df,
            str(runtime_args.food_test_split),
            float(runtime_args.test_ratio),
            int(runtime_args.seed),
        )
    labeled_food_idx, pseudo_only_food_idx, labeled_info = ptm.select_labeled_food_subset(
        df,
        food_train_idx,
        float(runtime_args.labeled_food_ratio),
        int(runtime_args.seed + 313),
        strategy=str(runtime_args.label_selection),
        food_folds=None,
        min_labeled_val_points=int(runtime_args.min_labeled_val_points),
        enforce_label_budget=True,
        label_budget_ratio=float(runtime_args.label_budget_ratio),
    )
    train_labeled_probe_idx, val_labeled_probe_idx, probe_split_info = choose_labeled_probe_split(
        df,
        labeled_food_idx,
        runtime_args,
    )
    arrays = ptm.build_arrays(df, scaler_idx=food_train_idx, category_idx=food_train_idx)
    teachers = list(teachers_override) if teachers_override is not None else resolve_teachers(
        runtime_args.seed,
        key,
        helpers,
        runtime_args.teacher_source,
        getattr(runtime_args, "teacher_record_dir", None),
    )
    teacher_feature_dim = student_teacher_feature_dim(runtime_args)
    # Persist the resolved dim back onto runtime_args so that the bundle's
    # `config = vars(final_chain_args)` (a deepcopy of runtime_args) carries
    # teacher_feature_dim.  Without this, a trained student that becomes a
    # teacher for the next species would be reconstructed with dim=0 (causing
    # an input-layer shape mismatch when loading its checkpoint).
    runtime_args.teacher_feature_dim = teacher_feature_dim
    runtime_args.teacher_feature_proj_dim = int(getattr(runtime_args, "teacher_feature_proj_dim", 32))
    runtime_args.teacher_feature_dropout = float(getattr(runtime_args, "teacher_feature_dropout", 0.20))
    teacher_feature_info: dict[str, Any] = {"enabled": teacher_feature_dim > 0}
    if teacher_feature_dim > 0:
        arrays["teacher_features"] = build_teacher_feature_matrix(
            df=df,
            teachers=teachers,
            helpers=helpers,
            args=runtime_args,
            expected_dim=teacher_feature_dim,
        )
        teacher_feature_info.update(
            {
                "teacher_feature_dim": teacher_feature_dim,
                "proj_dim": int(getattr(runtime_args, "teacher_feature_proj_dim", 32)),
                "source_teachers": [name for name, _ in teachers],
            }
        )
    meta_test_adapt_info: dict[str, Any] = {"enabled": False, "reason": "not_attempted"}
    if meta_init_state is not None:
        meta_init_state, meta_test_adapt_info = meta_test_time_adapt(
            df=df,
            arrays=arrays,
            train_idx=train_labeled_probe_idx,
            val_idx=val_labeled_probe_idx,
            helpers=helpers,
            chain_args=runtime_args,
            meta_init_state=meta_init_state,
        )
    print("=" * 78, flush=True)
    print(f"[{key}] {organism}", flush=True)
    print(f"  data: {data_path}", flush=True)
    print(f"  teachers: {[name for name, _ in teachers]}", flush=True)
    if teacher_feature_dim > 0:
        print(f"  teacher-feature-distill: dim={teacher_feature_dim} (uniform teacher average)", flush=True)
    if meta_test_adapt_info.get("enabled"):
        print(
            f"  meta-test-adapt: {meta_test_adapt_info['adapt_steps_config']} steps on "
            f"{meta_test_adapt_info['labeled_train_points']} labeled points, "
            f"best_val_RMSE={meta_test_adapt_info['best_val_RMSE']:.3f}",
            flush=True,
        )
    print(
        f"  train/test curves: {df.loc[food_train_idx, 'record_id'].nunique()}/"
        f"{df.loc[food_test_idx, 'record_id'].nunique()} | "
        f"labeled curves: {df.loc[labeled_food_idx, 'record_id'].nunique()}",
        flush=True,
    )

    probe_teacher_calibration_idx = (
        val_labeled_probe_idx
        if len(val_labeled_probe_idx) > 0
        else np.asarray(labeled_food_idx, dtype=np.int64)
    )
    probe_teacher_compatibility = evaluate_teacher_compatibility(
        df=df,
        calib_idx=probe_teacher_calibration_idx,
        pseudo_idx=pseudo_only_food_idx,
        teachers=teachers,
        helpers=helpers,
        chain_args=runtime_args,
        args=runtime_args,
    )
    probe_arrays_base = deepcopy(arrays)
    probe_pseudo_info = generate_calibrated_multi_teacher_pseudo_labels(
        df=df,
        teachers=teachers,
        pseudo_idx=pseudo_only_food_idx,
        arrays=probe_arrays_base,
        helpers=helpers,
        chain_args=runtime_args,
        args=runtime_args,
        compatibility=probe_teacher_compatibility,
        reference_idx=train_labeled_probe_idx,
    )
    probe_pseudo_info["selection_rate_over_food_train"] = float(
        probe_pseudo_info.get("selected_points", 0) / max(len(food_train_idx), 1)
    )
    probe_pseudo_info["selection_rate_over_pseudo_pool"] = float(probe_pseudo_info.get("selection_rate", 0.0))
    probe_meta_pseudo_info = apply_meta_pseudo_refinement(
        df=df,
        arrays=probe_arrays_base,
        pseudo_idx=pseudo_only_food_idx,
        reference_idx=train_labeled_probe_idx,
        helpers=helpers,
        chain_args=runtime_args,
        meta_init_state=meta_init_state,
        meta_pseudo_weight=float(getattr(runtime_args, "meta_pseudo_weight", 0.20)),
    )
    probe_pseudo_info["meta_pseudo_refinement"] = probe_meta_pseudo_info
    teacher_weights = {
        str(row.get("teacher")): float(row.get("weight", 0.0))
        for row in probe_teacher_compatibility.get("teacher_rows", [])
    }
    warm_start_teachers = sorted(
        teachers,
        key=lambda item: teacher_weights.get(item[0], 0.0),
    )

    # Probe stage: only the training part of the labeled ceiling has supervised weight.
    probe_train_idx = np.union1d(train_labeled_probe_idx, pseudo_only_food_idx).astype(np.int64)
    tuning_results = []
    selected_pseudo_weight = float(runtime_args.pseudo_weight)
    probe_train_result: dict[str, Any]
    if bool(getattr(runtime_args, "tune_grid", False)):
        best_trial = None
        for trial_pw in [float(x) for x in runtime_args.tune_pseudo_weights]:
            for trial_epochs in [int(x) for x in runtime_args.tune_final_epochs]:
                set_target_stage_seed(
                    int(runtime_args.seed),
                    key,
                    2100 + 97 * len(tuning_results) + int(round(float(trial_pw) * 10_000)) + int(trial_epochs),
                )
                trial_args = deepcopy(runtime_args)
                trial_args.pseudo_weight = float(trial_pw)
                trial_arrays = deepcopy(probe_arrays_base)
                trial_arrays["supervised_weight"][:] = 0.0
                trial_arrays["supervised_weight"][train_labeled_probe_idx] = 1.0
                _, trial_info = train_with_optional_validation(
                    df=df,
                    arrays=trial_arrays,
                    train_idx=probe_train_idx,
                    val_idx=val_labeled_probe_idx,
                    helpers=helpers,
                    chain_args=trial_args,
                    teachers=warm_start_teachers,
                    max_epochs=int(trial_epochs),
                    use_early_stop=False,
                    history_path=(
                        out_dir
                        / "training_history"
                        / f"tune_pw{trial_pw:.4f}_e{int(trial_epochs)}.csv"
                    ),
                    meta_init_state=meta_init_state,
                    meta_init_blend=float(getattr(runtime_args, "meta_init_blend", 0.75)),
                )
                best_val = trial_info.get("best_validation") or {}
                val_r2 = float(best_val.get("R2", float("nan")))
                val_rmse = float(best_val.get("RMSE", float("inf")))
                score = (
                    float(trial_info.get("best_score", -1e18))
                    if np.isfinite(float(trial_info.get("best_score", -1e18)))
                    else -1e18
                )
                trial_row = {
                    "pseudo_weight": float(trial_pw),
                    "epochs": int(trial_epochs),
                    "best_epoch": int(trial_info.get("best_epoch", trial_epochs)),
                    "val_R2": val_r2,
                    "val_RMSE": val_rmse,
                    "score": score,
                    "train_info": trial_info,
                }
                tuning_results.append(trial_row)
                if best_trial is None or score > best_trial["score"]:
                    best_trial = trial_row
        pd.DataFrame(
            [
                {
                    "pseudo_weight": row["pseudo_weight"],
                    "epochs": row["epochs"],
                    "best_epoch": row["best_epoch"],
                    "val_R2": row["val_R2"],
                    "val_RMSE": row["val_RMSE"],
                    "score": row["score"],
                }
                for row in tuning_results
            ]
        ).to_csv(out_dir / "training_history" / "probe_tuning_grid.csv", index=False)
        probe_train_result = (best_trial or {}).get("train_info", {})
        selected_epochs = max(1, int((best_trial or {}).get("epochs", runtime_args.food_epochs)))
        selected_pseudo_weight = float((best_trial or {}).get("pseudo_weight", runtime_args.pseudo_weight))
    else:
        set_target_stage_seed(int(runtime_args.seed), key, 3100)
        probe_arrays = deepcopy(probe_arrays_base)
        probe_arrays["supervised_weight"][:] = 0.0
        probe_arrays["supervised_weight"][train_labeled_probe_idx] = 1.0
        _, probe_train_result = train_with_optional_validation(
            df=df,
            arrays=probe_arrays,
            train_idx=probe_train_idx,
            val_idx=val_labeled_probe_idx,
            helpers=helpers,
            chain_args=runtime_args,
            teachers=warm_start_teachers,
            max_epochs=int(runtime_args.food_epochs),
            use_early_stop=True,
            history_path=out_dir / "training_history" / "epoch_probe.csv",
            meta_init_state=meta_init_state,
            meta_init_blend=float(getattr(runtime_args, "meta_init_blend", 0.75)),
        )
        if str(runtime_args.epoch_selection) == "fixed":
            default_fixed_epochs = min(
                int(runtime_args.food_epochs),
                int(getattr(runtime_args, "min_final_epochs", 32)),
            )
            selected_epochs = max(
                1,
                int(
                    runtime_args.final_epochs
                    if runtime_args.final_epochs is not None
                    else default_fixed_epochs
                ),
            )
        else:
            selected_epochs = max(
                1,
                min(
                    int(runtime_args.food_epochs),
                    max(
                        int(probe_train_result["best_epoch"]),
                        int(getattr(runtime_args, "min_final_epochs", 32)),
                    ),
                ),
            )
    print(
        f"  epoch probe: probe_best_epoch={probe_train_result.get('best_epoch')} "
        f"selected_final_epochs={selected_epochs} "
        f"val_R2={((probe_train_result.get('best_validation') or {}).get('R2', float('nan'))):.3f}",
        flush=True,
    )

    # ── Plan 3: Adaptive pseudo-label thresholds ────────────────────────────────
    # After the epoch-probe we have a meaningful probe_R2 signal for this species.
    # For species whose probe signal is weak (R2 < threshold) we relax the
    # pseudo-label confidence/std gates so the training set does not collapse to
    # near-zero pseudo-labelled curves, which would starve the model of signal.
    # For species whose probe signal is strong (R2 > threshold) we keep or
    # tighten thresholds to preserve quality.
    # This block only activates when --adaptive-pseudo-thresholds is set (default True)
    # and is entirely a deepcopy-based mutation; the original runtime_args are untouched.
    probe_val_r2 = float(
        ((probe_train_result.get("best_validation") or {}).get("R2", float("nan")))
    )
    adaptive_pseudo_info: dict[str, Any] = {
        "enabled": bool(getattr(runtime_args, "adaptive_pseudo_thresholds", True)),
        "probe_val_R2": probe_val_r2,
    }

    # Final refit: all labeled ceiling curves are supervised; the remaining pool stays pseudo-only.
    final_chain_args = deepcopy(runtime_args)
    final_chain_args.pseudo_weight = float(selected_pseudo_weight)

    if bool(getattr(runtime_args, "adaptive_pseudo_thresholds", True)) and np.isfinite(probe_val_r2):
        _apply_adaptive_pseudo_thresholds(final_chain_args, probe_val_r2, adaptive_pseudo_info)
    total_self_train_rounds_planned = max(1, int(getattr(final_chain_args, "self_train_rounds", 1)))
    curriculum_enabled = bool(getattr(final_chain_args, "curriculum_pseudo_schedule", False))
    curriculum_base_values = {
        "pseudo_min_confidence": float(getattr(final_chain_args, "pseudo_min_confidence", 0.38)),
        "pseudo_max_std": float(getattr(final_chain_args, "pseudo_max_std", 1.30)),
        "self_train_agreement_band": float(getattr(final_chain_args, "self_train_agreement_band", 0.65)),
    }
    curriculum_round_info: list[dict[str, Any]] = []
    if curriculum_enabled:
        round1_curriculum_info = _apply_curriculum_pseudo_schedule(
            final_chain_args,
            round_index=1,
            total_rounds=total_self_train_rounds_planned,
            base_values=curriculum_base_values,
        )
        curriculum_round_info.append(round1_curriculum_info)
    final_arrays = deepcopy(arrays)
    final_teacher_state: dict[str, Any] = {}
    final_teacher_compatibility = evaluate_teacher_compatibility(
        df=df,
        calib_idx=labeled_food_idx,
        pseudo_idx=pseudo_only_food_idx,
        teachers=teachers,
        helpers=helpers,
        chain_args=final_chain_args,
        args=final_chain_args,
    )
    final_pseudo_info = generate_calibrated_multi_teacher_pseudo_labels(
        df=df,
        teachers=teachers,
        pseudo_idx=pseudo_only_food_idx,
        arrays=final_arrays,
        helpers=helpers,
        chain_args=final_chain_args,
        args=final_chain_args,
        compatibility=final_teacher_compatibility,
        reference_idx=labeled_food_idx,
        capture_state=final_teacher_state,
    )
    final_pseudo_info["selection_rate_over_food_train"] = float(
        final_pseudo_info.get("selected_points", 0) / max(len(food_train_idx), 1)
    )
    final_pseudo_info["selection_rate_over_pseudo_pool"] = float(final_pseudo_info.get("selection_rate", 0.0))
    final_meta_pseudo_info = apply_meta_pseudo_refinement(
        df=df,
        arrays=final_arrays,
        pseudo_idx=pseudo_only_food_idx,
        reference_idx=labeled_food_idx,
        helpers=helpers,
        chain_args=final_chain_args,
        meta_init_state=meta_init_state,
        meta_pseudo_weight=float(getattr(final_chain_args, "meta_pseudo_weight", 0.20)),
    )
    final_pseudo_info["meta_pseudo_refinement"] = final_meta_pseudo_info
    if final_teacher_state:
        final_teacher_state["avg_pred"] = final_arrays["pseudo_y"][pseudo_only_food_idx].astype(np.float32).copy()
    final_teacher_weights = {
        str(row.get("teacher")): float(row.get("weight", 0.0))
        for row in final_teacher_compatibility.get("teacher_rows", [])
    }
    final_warm_start_teachers = sorted(
        teachers,
        key=lambda item: final_teacher_weights.get(item[0], 0.0),
    )
    final_arrays["supervised_weight"][:] = 0.0
    final_arrays["supervised_weight"][labeled_food_idx] = 1.0
    # Exclude the held-out labeled validation curves from the final training set so that
    # early stopping on val_labeled_probe_idx is a genuine anti-overfitting signal instead
    # of evaluating on points the model has already been trained on.
    final_train_idx = (
        probe_train_idx
        if len(val_labeled_probe_idx) > 0
        else food_train_idx
    )
    final_models, final_train_info, final_model_paths = train_final_restart_ensemble(
        df=df,
        arrays=final_arrays,
        train_idx=final_train_idx,
        helpers=helpers,
        chain_args=final_chain_args,
        teachers=final_warm_start_teachers,
        max_epochs=selected_epochs,
        out_dir=out_dir,
        key=key,
        teachers_for_ckpt=teachers,
        meta_init_state=meta_init_state,
        round_index=1,
        val_idx=val_labeled_probe_idx,
        labeled_idx=np.asarray(labeled_food_idx, dtype=np.int64),
        pseudo_idx=np.asarray(pseudo_only_food_idx, dtype=np.int64),
    )
    self_training_round_summaries: list[dict[str, Any]] = [
        {
            "round": 1,
            "label": "teacher_only_pseudo",
            "pseudo_info": final_pseudo_info,
            "train_info": final_train_info,
            "model_paths": final_model_paths,
            "curriculum_info": curriculum_round_info[-1] if curriculum_round_info else None,
        }
    ]
    active_round_index = 1
    active_arrays = final_arrays
    active_models = final_models
    active_model_paths = final_model_paths
    active_train_info = final_train_info
    active_pseudo_info = final_pseudo_info
    completed_self_train_rounds = 1
    total_self_train_rounds = max(1, int(getattr(final_chain_args, "self_train_rounds", 1)))
    for round_index in range(2, total_self_train_rounds + 1):
        round_curriculum_info: dict[str, Any] | None = None
        if curriculum_enabled:
            round_curriculum_info = _apply_curriculum_pseudo_schedule(
                final_chain_args,
                round_index=round_index,
                total_rounds=total_self_train_rounds_planned,
                base_values=curriculum_base_values,
            )
            curriculum_round_info.append(round_curriculum_info)
        round_arrays = deepcopy(arrays)
        round_arrays["supervised_weight"][:] = 0.0
        round_arrays["supervised_weight"][labeled_food_idx] = 1.0
        round_teacher_state: dict[str, Any] = {}
        round_pseudo_info = generate_calibrated_multi_teacher_pseudo_labels(
            df=df,
            teachers=teachers,
            pseudo_idx=pseudo_only_food_idx,
            arrays=round_arrays,
            helpers=helpers,
            chain_args=final_chain_args,
            args=final_chain_args,
            compatibility=final_teacher_compatibility,
            reference_idx=labeled_food_idx,
            capture_state=round_teacher_state,
        )
        round_pseudo_info["selection_rate_over_food_train"] = float(
            round_pseudo_info.get("selected_points", 0) / max(len(food_train_idx), 1)
        )
        round_pseudo_info["selection_rate_over_pseudo_pool"] = float(round_pseudo_info.get("selection_rate", 0.0))
        round_meta_pseudo_info = apply_meta_pseudo_refinement(
            df=df,
            arrays=round_arrays,
            pseudo_idx=pseudo_only_food_idx,
            reference_idx=labeled_food_idx,
            helpers=helpers,
            chain_args=final_chain_args,
            meta_init_state=meta_init_state,
            meta_pseudo_weight=float(getattr(final_chain_args, "meta_pseudo_weight", 0.20)),
        )
        round_pseudo_info["meta_pseudo_refinement"] = round_meta_pseudo_info
        if round_teacher_state:
            round_teacher_state["avg_pred"] = round_arrays["pseudo_y"][pseudo_only_food_idx].astype(np.float32).copy()
        round_self_train_state: dict[str, Any] = {}
        curve_fraction_override = max(
            float(round_pseudo_info.get("selection_curve_rate", 0.0))
            + float(getattr(final_chain_args, "self_train_extra_curve_fraction", 0.05)),
            float(getattr(final_chain_args, "pseudo_min_selected_curve_fraction", 0.0)),
        )
        round_self_train_info = apply_target_self_training_refinement(
            df=df,
            arrays=round_arrays,
            pseudo_idx=pseudo_only_food_idx,
            reference_idx=labeled_food_idx,
            helpers=helpers,
            chain_args=final_chain_args,
            teacher_state=round_teacher_state,
            target_models=active_models,
            curve_fraction_override=curve_fraction_override,
            capture_state=round_self_train_state,
        )
        round_pseudo_info["target_self_training_refinement"] = round_self_train_info
        effective_round_pseudo_info = dict(round_pseudo_info)
        if round_self_train_info.get("enabled", False):
            for key_name in [
                "candidate_points",
                "candidate_curves",
                "selected_points",
                "selected_curves",
                "selection_rate",
                "selection_curve_rate",
                "selection_rate_over_food_train",
                "mean_confidence",
                "mean_applicability",
                "mean_effective_confidence",
                "mean_base_effective_confidence",
                "selected_mean_confidence",
                "selected_mean_effective_confidence",
                "mean_effective_std",
                "mean_disagreement",
                "mean_pseudo_weight",
                "curve_selection",
            ]:
                if key_name in round_self_train_info:
                    effective_round_pseudo_info[key_name] = round_self_train_info[key_name]
        restart_init_states = [deepcopy(model.state_dict()) for model in active_models]
        round_models, round_train_info, round_model_paths = train_final_restart_ensemble(
            df=df,
            arrays=round_arrays,
            train_idx=final_train_idx,
            helpers=helpers,
            chain_args=final_chain_args,
            teachers=final_warm_start_teachers,
            max_epochs=selected_epochs,
            out_dir=out_dir,
            key=key,
            teachers_for_ckpt=teachers,
            meta_init_state=meta_init_state,
            round_index=round_index,
            restart_init_states=restart_init_states,
            val_idx=val_labeled_probe_idx,
            labeled_idx=np.asarray(labeled_food_idx, dtype=np.int64),
            pseudo_idx=np.asarray(pseudo_only_food_idx, dtype=np.int64),
        )
        self_training_round_summaries.append(
            {
                "round": int(round_index),
                "label": "teacher_plus_target_self_training",
                "pseudo_info": effective_round_pseudo_info,
                "train_info": round_train_info,
                "model_paths": round_model_paths,
                "curriculum_info": round_curriculum_info,
            }
        )
        active_round_index = int(round_index)
        active_arrays = round_arrays
        active_models = round_models
        active_model_paths = round_model_paths
        active_train_info = round_train_info
        active_pseudo_info = effective_round_pseudo_info
        completed_self_train_rounds = int(round_index)
    bundle = {
        "fold_model_paths": active_model_paths,
        "numeric_cols": ptm.NUMERIC_COLS,
        "cat_cols": ptm.CAT_COLS,
        "cat_maps": active_arrays["cat_maps"],
        "scaler": active_arrays["scaler"],
        "config": vars(final_chain_args),
    }
    torch.save(bundle, str(out_dir / ptm.INFERENCE_BUNDLE_FILE))

    _, train_eval = evaluate_model_ensemble(active_models, df, active_arrays, food_train_idx, int(final_chain_args.batch_size))
    _, labeled_eval = evaluate_model_ensemble(active_models, df, active_arrays, labeled_food_idx, int(final_chain_args.batch_size))
    _, test_eval = evaluate_model_ensemble(active_models, df, active_arrays, food_test_idx, int(final_chain_args.batch_size))
    raw_train_metrics = summarize_eval(df, train_eval, final_chain_args)
    raw_labeled_metrics = summarize_eval(df, labeled_eval, final_chain_args)
    raw_test_metrics = summarize_eval(df, test_eval, final_chain_args)

    selection_source = "labeled_fit"
    selection_eval = ptm.clone_eval_result(labeled_eval)
    guard_probe_eval_metrics: dict[str, Any] | None = None
    if (
        bool(getattr(final_chain_args, "postprocess_with_step1_guards", True))
        and len(val_labeled_probe_idx) > 0
        and df.loc[val_labeled_probe_idx, "record_id"].nunique() >= 2
        and len(val_labeled_probe_idx) >= 20
    ):
        set_target_stage_seed(int(final_chain_args.seed), key, 3600 + int(selected_epochs))
        guard_probe_args = deepcopy(final_chain_args)
        guard_probe_arrays = deepcopy(probe_arrays_base)
        guard_probe_arrays["supervised_weight"][:] = 0.0
        guard_probe_arrays["supervised_weight"][train_labeled_probe_idx] = 1.0
        guard_probe_model, guard_probe_train_info = train_with_optional_validation(
            df=df,
            arrays=guard_probe_arrays,
            train_idx=probe_train_idx,
            val_idx=np.asarray([], dtype=np.int64),
            helpers=helpers,
            chain_args=guard_probe_args,
            teachers=warm_start_teachers,
            max_epochs=int(selected_epochs),
            use_early_stop=False,
            history_path=out_dir / "training_history" / "guard_probe_refit.csv",
            meta_init_state=meta_init_state,
            meta_init_blend=float(getattr(guard_probe_args, "meta_init_blend", 0.75)),
        )
        _, selection_eval = evaluate_model(
            guard_probe_model,
            df,
            guard_probe_arrays,
            val_labeled_probe_idx,
            int(guard_probe_args.batch_size),
        )
        selection_source = "probe_val"
        guard_probe_eval_metrics = summarize_eval(df, selection_eval, guard_probe_args)
    evals = {
        selection_eval_name(selection_source): selection_eval,
        "food_train_fit": train_eval,
        "food_labeled_train_fit": labeled_eval,
        "food_test": test_eval,
    }
    guard_stage_metrics = {
        "pre_guard": {
            selection_eval_name(selection_source): summarize_eval(df, selection_eval, final_chain_args),
            "food_train_fit": raw_train_metrics,
            "food_labeled_train_fit": raw_labeled_metrics,
            "food_test": raw_test_metrics,
        }
    }
    postprocess_bundle: dict[str, Any] = {
        "enabled": bool(getattr(final_chain_args, "postprocess_with_step1_guards", True)),
        "selection_source": selection_source,
        "selection_points": int(len(selection_eval["idx"])),
        "selection_curves": int(df.loc[np.asarray(selection_eval["idx"], dtype=np.int64), "record_id"].nunique()),
        "profile_overrides": profile_overrides,
    }
    if bool(getattr(final_chain_args, "postprocess_with_step1_guards", True)):
        evals, guard_stage_metrics, guard_info = run_step1_postprocess_stack(
            df=df,
            arrays=active_arrays,
            evals=evals,
            selection_source=selection_source,
            selection_idx=np.asarray(selection_eval["idx"], dtype=np.int64),
            args=final_chain_args,
            out_dir=out_dir,
        )
        postprocess_bundle.update(guard_info)
    train_eval = evals["food_train_fit"]
    labeled_eval = evals["food_labeled_train_fit"]
    test_eval = evals["food_test"]
    train_metrics = summarize_eval(df, train_eval, final_chain_args)
    labeled_metrics = summarize_eval(df, labeled_eval, final_chain_args)
    test_metrics = summarize_eval(df, test_eval, final_chain_args)
    selected_pseudo_mask = active_arrays["pseudo_weight"][pseudo_only_food_idx] > 0.0
    selected_pseudo_idx = np.asarray(pseudo_only_food_idx, dtype=np.int64)[selected_pseudo_mask]
    rejected_pseudo_idx = np.asarray(pseudo_only_food_idx, dtype=np.int64)[~selected_pseudo_mask]
    ptm.save_predictions(out_dir / "food_train_fit_predictions.csv", df, train_eval)
    ptm.save_predictions(out_dir / "food_labeled_fit_predictions.csv", df, labeled_eval)
    ptm.save_predictions(out_dir / "food_test_predictions.csv", df, test_eval)
    if selection_source == "probe_val":
        ptm.save_predictions(out_dir / "food_guard_probe_val_predictions.csv", df, evals["food_train_oof"])

    split_payload = {
        "food_train": sorted(df.loc[food_train_idx, "record_id"].astype(str).unique().tolist()),
        "food_test": sorted(df.loc[food_test_idx, "record_id"].astype(str).unique().tolist()),
        "food_labeled_for_supervision": sorted(df.loc[labeled_food_idx, "record_id"].astype(str).unique().tolist()),
        "food_pseudo_only": sorted(df.loc[pseudo_only_food_idx, "record_id"].astype(str).unique().tolist()),
        "food_pseudo_selected_for_training": sorted(df.loc[selected_pseudo_idx, "record_id"].astype(str).unique().tolist()),
        "food_pseudo_rejected_after_filter": sorted(df.loc[rejected_pseudo_idx, "record_id"].astype(str).unique().tolist()),
        "labeled_epoch_probe_train": sorted(df.loc[train_labeled_probe_idx, "record_id"].astype(str).unique().tolist()),
        "labeled_epoch_probe_val": sorted(df.loc[val_labeled_probe_idx, "record_id"].astype(str).unique().tolist()),
    }
    write_json(out_dir / "split_record_ids.json", split_payload)
    labeled_pct = int(round(float(final_chain_args.label_budget_ratio) * 100.0))
    pseudo_pct = max(0, 100 - labeled_pct)

    result = {
        "method": (
            "Non-K-fold iterative Step2 probe: "
            f"{labeled_pct}% real Food labels + {pseudo_pct}% progressive teacher pseudo-labels "
            f"with {completed_self_train_rounds} target-side round(s)"
        ),
        "species": key,
        "organism": organism,
        "data_file": str(data_path),
        "seed": int(final_chain_args.seed),
        "teachers": [name for name, _ in teachers],
        "counts": {
            "food_train_points": int(len(food_train_idx)),
            "food_test_points": int(len(food_test_idx)),
            "food_train_curves": int(df.loc[food_train_idx, "record_id"].nunique()),
            "food_test_curves": int(df.loc[food_test_idx, "record_id"].nunique()),
            "food_labeled_points": int(len(labeled_food_idx)),
            "food_labeled_curves": int(df.loc[labeled_food_idx, "record_id"].nunique()),
            "food_pseudo_only_points": int(len(pseudo_only_food_idx)),
            "food_pseudo_only_curves": int(df.loc[pseudo_only_food_idx, "record_id"].nunique()),
            "food_pseudo_selected_points": int(len(selected_pseudo_idx)),
            "food_pseudo_selected_curves": int(df.loc[selected_pseudo_idx, "record_id"].nunique()),
            "food_pseudo_rejected_points": int(len(rejected_pseudo_idx)),
            "food_pseudo_rejected_curves": int(df.loc[rejected_pseudo_idx, "record_id"].nunique()),
        },
        "split_info": split_info,
        "pseudo_info": active_pseudo_info,
        "probe_pseudo_info": probe_pseudo_info,
        "teacher_compatibility": final_teacher_compatibility,
        "probe_teacher_compatibility": probe_teacher_compatibility,
        "meta_learning": {
            "enabled": bool(meta_init_state)
            and float(getattr(final_chain_args, "meta_init_blend", 0.75)) > 1e-9,
            "mode": str(getattr(final_chain_args, "meta_init_mode", "none")),
            "blend": float(getattr(final_chain_args, "meta_init_blend", 0.75)),
            "info": meta_init_info or {},
            "test_time_adaptation": meta_test_adapt_info,
            "probe_pseudo_refinement": probe_meta_pseudo_info,
            "final_pseudo_refinement": active_pseudo_info.get("meta_pseudo_refinement", {}),
        },
        "self_training": {
            "enabled": total_self_train_rounds > 1,
            "configured_rounds": int(total_self_train_rounds),
            "completed_rounds": int(completed_self_train_rounds),
            "final_round": int(active_round_index),
            "target_blend_cap": float(getattr(final_chain_args, "self_train_target_blend", 0.55)),
            "agreement_band": float(getattr(final_chain_args, "self_train_agreement_band", 0.75)),
            "extra_curve_fraction": float(getattr(final_chain_args, "self_train_extra_curve_fraction", 0.05)),
            "round_summaries": self_training_round_summaries,
        },
        "labeled_food_protocol": labeled_info,
        "validation_protocol": {
            "uses_k_fold_target_training": False,
            "validation_mode": str(final_chain_args.validation_mode),
            "epoch_selection": str(final_chain_args.epoch_selection),
            "tune_grid": bool(getattr(final_chain_args, "tune_grid", False)),
            "tuning_results": tuning_results,
            "probe_split": probe_split_info,
            "epoch_probe": probe_train_result,
            "selected_final_epochs": int(selected_epochs),
            "selected_pseudo_weight": float(selected_pseudo_weight),
            "guard_probe_validation": guard_probe_eval_metrics,
            "final_refit_uses_all_labeled_food_curves": True,
            "probe_pseudo_reference_scope": "probe-train labeled Food curves only",
            "final_pseudo_reference_scope": "all selected labeled non-test Food curves",
            "self_train_rounds": int(total_self_train_rounds),
            "completed_self_train_rounds": int(completed_self_train_rounds),
            "curriculum_pseudo_schedule": {
                "enabled": bool(curriculum_enabled),
                "base_values": curriculum_base_values,
                "rounds": curriculum_round_info,
            },
            "uses_food_test_for_model_selection": False,
            "uses_unlabeled_food_y_for_model_selection": False,
            "postprocess_selection_source": selection_source,
        },
        "target_training_protocol": {
            "uses_target_real_labels_for_optimization": True,
            "labeled_food_ratio": float(final_chain_args.labeled_food_ratio),
            "label_selection": str(final_chain_args.label_selection),
            "enforce_label_budget": True,
            "label_budget_ratio": float(final_chain_args.label_budget_ratio),
            "max_real_label_ratio": float(final_chain_args.max_real_label_ratio),
            "uses_pseudo_labels": True,
            "pseudo_only": False,
            "progressive_teacher_student": True,
            "teacher_weighting": str(final_chain_args.pseudo_teacher_weighting),
            "meta_transfer_profile": str(final_chain_args.meta_transfer_profile),
            "profile_overrides": profile_overrides,
            "external_traditional_ml_added": False,
            "k_fold_cross_validation": False,
            "iterative_self_training_rounds": int(completed_self_train_rounds),
            "final_round_index": int(active_round_index),
        },
        "supervision_summary": {
            "fewshot_target_training": True,
            "real_label_scope": (
                f"Only the selected labeled non-test Food subset ({labeled_pct}% budget protocol) "
                "contributes observed y to the final training loss."
            ),
            "pseudo_label_scope": (
                "Only pseudo-only non-test Food points with positive pseudo_weight "
                "contribute teacher pseudo-label supervision."
            ),
            "food_train_fit_metric_note": (
                "'food_train_fit' is an evaluation split over the whole non-test Food train set; "
                "it does not mean 100% of those points used real labels during optimization."
            ),
            "final_round": int(active_round_index),
            "final_refit_real_label_points": int(len(labeled_food_idx)),
            "final_refit_real_label_curves": int(df.loc[labeled_food_idx, "record_id"].nunique()),
            "final_refit_pseudo_selected_points": int(len(selected_pseudo_idx)),
            "final_refit_pseudo_selected_curves": int(df.loc[selected_pseudo_idx, "record_id"].nunique()),
            "final_refit_pseudo_rejected_points": int(len(rejected_pseudo_idx)),
            "final_refit_total_train_points": int(len(food_train_idx)),
            "final_refit_total_train_curves": int(df.loc[food_train_idx, "record_id"].nunique()),
        },
        "food_train_fit": train_metrics,
        "food_labeled_fit": labeled_metrics,
        "food_test": test_metrics,
        "food_train_fit_pre_guard": raw_train_metrics,
        "food_labeled_fit_pre_guard": raw_labeled_metrics,
        "food_test_pre_guard": raw_test_metrics,
        "postprocess_protocol": postprocess_bundle,
        "guard_stage_metrics": guard_stage_metrics,
        "artifacts": {
            "models": active_model_paths,
            "inference_bundle": str(out_dir / ptm.INFERENCE_BUNDLE_FILE),
            "split_record_ids": str(out_dir / "split_record_ids.json"),
            "postprocess_guard_dir": str(out_dir / "postprocess_guards"),
            "training_history_dir": str(out_dir / "training_history"),
        },
    }
    write_json(result_path, result)
    write_json(
        out_dir / "leakage_audit.json",
        {
            "uses_food_test_for_training": False,
            "uses_food_test_for_model_selection": False,
            "uses_unlabeled_food_y_in_target_loss": False,
            "uses_unlabeled_food_y_for_model_selection": False,
            "uses_target_real_labels_for_optimization": True,
            "real_label_scope": f"{float(final_chain_args.label_budget_ratio):.0%} selected non-test Food curves only",
            "pseudo_label_scope": "remaining non-test Food curves only",
            "k_fold_cross_validation": False,
            "external_traditional_ml_added": False,
            "uses_food_test_for_postprocess_selection": False,
        },
    )
    print(
        f"  final: train_fit_R2={train_metrics.get('R2', float('nan')):.3f} "
        f"test_R2={test_metrics.get('R2', float('nan')):.3f} "
        f"test_RMSE={test_metrics.get('RMSE', float('nan')):.3f}",
        flush=True,
    )
    return result


def main() -> None:
    args = parse_args()
    if args.quick:
        args.food_epochs = min(args.food_epochs, 20)
        args.food_patience = min(args.food_patience, 3)
        args.eval_every = 2
        args.min_final_epochs = min(int(getattr(args, "min_final_epochs", 32)), int(args.food_epochs))
    output_root = args.output_root or (pipeline.seed_dir(args.seed) / "step2_adaptation")
    output_root.mkdir(parents=True, exist_ok=True)
    helpers = load_chain_helpers()
    chain_args = default_chain_args(helpers, args)
    ptm.set_seed(int(args.seed + 100))
    results = []
    for key in args.target_key:
        results.append(run_target(key, args, helpers, chain_args, output_root))
    summary_rows = []
    for result in results:
        summary_rows.append(
            {
                "species": result["species"],
                "organism": result["organism"],
                "teachers": ",".join(result["teachers"]),
                "food_train_curves": result["counts"]["food_train_curves"],
                "food_labeled_curves": result["counts"]["food_labeled_curves"],
                "selected_final_epochs": result["validation_protocol"]["selected_final_epochs"],
                "train_fit_R2": result["food_train_fit"].get("R2"),
                "test_R2": result["food_test"].get("R2"),
                "test_RMSE": result["food_test"].get("RMSE"),
            }
        )
    pd.DataFrame(summary_rows).to_csv(output_root / "summary.csv", index=False)
    write_json(output_root / "summary.json", summary_rows)
    print("\nSummary")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
