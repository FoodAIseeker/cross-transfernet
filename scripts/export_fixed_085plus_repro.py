#!/usr/bin/env python3
"""Export the fixed submission-facing Step-1 0.85+ protocol.

This script does not search over guard combinations. It applies a frozen,
pre-declared transparent post-hoc protocol on top of an existing locked
Step-1 baseline:

- disable the separate moderate, thermal and inactivation-router guards
- enable trajectory guard
- enable tail physiology guard

The enabled guards select their internal parameters from Food-train OOF data.
They use recorded target-curve study type at prediction time. Food-test
population measurements are used for scoring.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import microtransnet as ptm


FIXED_PROTOCOL_NAME = "step1_085plus_repro_fixed_guard_protocol_v1"
FIXED_GUARD_COMBO = {
    "moderate_mechanism_guard": False,
    "thermal_inactivation_guard": False,
    "known_mechanism_inactivation_guard": False,
    "trajectory_guard": True,
    "tail_physiology_guard": True,
}


def archive_existing_dir(path: Path) -> Path:
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.name}.backup_{timestamp}")
    counter = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.backup_{timestamp}_{counter}")
        counter += 1
    path.rename(backup)
    return backup


def load_eval_from_csv(df: pd.DataFrame, csv_path: Path, idx: np.ndarray) -> dict[str, np.ndarray]:
    pred_df = pd.read_csv(csv_path)
    extras: dict[str, np.ndarray] = {}
    extra_columns = [
        "delta",
        "base_delta",
        "direct_delta",
        "growth_delta",
        "inact_delta",
        "cold_residual",
        "cool_residual",
        "moderate_residual",
        "optimal_residual",
        "thermal_residual",
        "specialist_delta",
        "bias_delta",
        "stress_interaction_gate",
        "stress_interaction_delta_rms",
        "cold_cool_expert_gate",
        "cold_cool_expert_correction",
        "cold_cool_expert_delta",
        "logvar",
        "aleatoric_std",
        "thermal_gate",
        "optimal_gate",
        "cool_gate",
    ]
    for column in extra_columns:
        if column in pred_df.columns:
            extras[column] = pred_df[column].to_numpy(float)
    return ptm.prediction_result(
        df,
        idx,
        pred_df["pred"].to_numpy(float),
        p_growth=pred_df["p_growth_pred"].to_numpy(float),
        blend=pred_df["blend"].to_numpy(float),
        cold_gate=pred_df["cold_gate"].to_numpy(float),
        moderate_gate=pred_df["moderate_gate"].to_numpy(float),
        **extras,
    )


def disabled_guard_payload(name: str, reason: str) -> dict[str, object]:
    return {
        "enabled": False,
        "policy": f"{name} disabled by the fixed submission-facing reproducible protocol.",
        "uses_food_test_for_selection": False,
        "reason": reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    out_dir = args.out_dir.resolve()
    asset_dir = result_dir / "run_assets"

    config = json.loads((asset_dir / "training_config.json").read_text(encoding="utf-8"))
    ctm_profile = ptm.load_ctm_profile(config.get("ctm_profile", "listeria_monocytogenes"), None)
    df = ptm.load_data(
        Path(config["data"]),
        ctm_profile=ctm_profile,
        time_replicate_aggregation=config.get("time_replicate_aggregation", "none"),
    )
    split_indices = np.load(asset_dir / "split_indices.npz", allow_pickle=True)
    food_train_idx = split_indices["food_train"]
    food_test_idx = split_indices["food_test"]
    calibration_pool_idx = split_indices["food_labeled_for_supervision"]

    base_oof_eval = load_eval_from_csv(df, result_dir / "food_train_oof_base_predictions.csv", food_train_idx)
    base_test_eval = load_eval_from_csv(df, result_dir / "food_test_base_predictions.csv", food_test_idx)

    protocol_args = argparse.Namespace(**config)
    protocol_args.moderate_mechanism_guard = False
    protocol_args.thermal_inactivation_guard = False
    protocol_args.known_mechanism_inactivation_guard = False
    protocol_args.trajectory_guard = True
    protocol_args.tail_physiology_guard = True

    food_oof_eval = ptm.clone_eval_result(base_oof_eval)
    food_test_eval = ptm.clone_eval_result(base_test_eval)

    trajectory_guard_info = ptm.select_trajectory_guard(
        df,
        food_oof_eval,
        calibration_pool_idx,
        protocol_args,
    )
    if trajectory_guard_info.get("enabled", False):
        food_oof_eval = ptm.apply_trajectory_guard_eval(food_oof_eval, df, trajectory_guard_info)
        food_test_eval = ptm.apply_trajectory_guard_eval(food_test_eval, df, trajectory_guard_info)

    tail_guard_info = ptm.select_tail_physiology_guard(
        df,
        food_oof_eval,
        calibration_pool_idx,
        protocol_args,
    )
    if tail_guard_info.get("enabled", False):
        food_oof_eval = ptm.apply_tail_physiology_guard_eval(food_oof_eval, df, tail_guard_info)
        food_test_eval = ptm.apply_tail_physiology_guard_eval(food_test_eval, df, tail_guard_info)

    food_train_oof_metrics = ptm.comprehensive_metrics(df, food_oof_eval, metric_scope="noninitial")
    food_test_metrics = ptm.comprehensive_metrics(df, food_test_eval, metric_scope="noninitial")

    oof_mask, _ = ptm.performance_eval_mask(df, food_oof_eval)
    test_mask, _ = ptm.performance_eval_mask(df, food_test_eval)
    scored_oof = ptm.filtered_eval_result(food_oof_eval, oof_mask)
    scored_test = ptm.filtered_eval_result(food_test_eval, test_mask)
    oof_errors = np.abs(scored_oof["truth"] - scored_oof["pred"])
    test_errors = np.abs(scored_test["truth"] - scored_test["pred"])
    q95 = float(np.quantile(oof_errors, 0.95, method="higher"))

    if out_dir.exists():
        backup = archive_existing_dir(out_dir)
        print(f"[archive] existing output moved to {backup}")
    shutil.copytree(result_dir, out_dir)

    ptm.save_predictions(out_dir / "food_train_oof_predictions.csv", df, food_oof_eval)
    ptm.save_predictions(out_dir / "food_test_predictions.csv", df, food_test_eval)

    out_asset_dir = out_dir / "run_assets"
    out_asset_dir.mkdir(parents=True, exist_ok=True)

    protocol_summary = {
        "protocol_name": FIXED_PROTOCOL_NAME,
        "fixed_guard_combo": FIXED_GUARD_COMBO,
        "uses_recorded_study_type_for_prediction": bool(
            (trajectory_guard_info.get("enabled", False)
             and trajectory_guard_info.get("mechanism_mode") == "known_mechanism")
            or tail_guard_info.get("enabled", False)
        ),
        "uses_food_test_labels_for_selection": False,
        "uses_only_non_test_food_labels_for_selection": True,
        "selection_scope": "food_train_oof_noninitial",
        "selection_rule": (
            "No guard-combination search is performed. Only the frozen trajectory "
            "guard and frozen tail physiology guard are enabled. Their internal "
            "parameters are selected from Food-train OOF only."
        ),
        "source_result_dir": str(result_dir),
    }
    (out_asset_dir / "fixed_guard_protocol.json").write_text(
        json.dumps(protocol_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_asset_dir / "trajectory_guard.json").write_text(
        json.dumps(trajectory_guard_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_asset_dir / "tail_physiology_guard.json").write_text(
        json.dumps(tail_guard_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_asset_dir / "moderate_mechanism_guard.json").write_text(
        json.dumps(
            disabled_guard_payload("moderate_mechanism_guard", "disabled by fixed protocol"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_asset_dir / "thermal_inactivation_guard.json").write_text(
        json.dumps(
            disabled_guard_payload("thermal_inactivation_guard", "disabled by fixed protocol"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_asset_dir / "known_mechanism_inactivation_guard.json").write_text(
        json.dumps(
            disabled_guard_payload("known_mechanism_inactivation_guard", "disabled by fixed protocol"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    result_payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    result_payload["food_train_oof"] = food_train_oof_metrics
    result_payload["food_test"] = food_test_metrics
    result_payload["uncertainty"] = {
        "method": "empirical pointwise interval from absolute out-of-fold residuals",
        "calibration_source": "food_train_oof",
        "metric_scope": "noninitial",
        "calibration_n": int(oof_errors.size),
        "q95": q95,
        "food_test_n": int(test_errors.size),
        "food_test_covered_n": int(np.count_nonzero(test_errors <= q95)),
        "food_test_coverage_pct": float(np.mean(test_errors <= q95) * 100.0),
        "food_test_mean_width": 2.0 * q95,
    }
    result_payload["moderate_mechanism_guard"] = disabled_guard_payload(
        "moderate_mechanism_guard", "disabled by fixed protocol"
    )
    result_payload["thermal_inactivation_guard"] = disabled_guard_payload(
        "thermal_inactivation_guard", "disabled by fixed protocol"
    )
    result_payload["known_mechanism_inactivation_guard"] = disabled_guard_payload(
        "known_mechanism_inactivation_guard", "disabled by fixed protocol"
    )
    result_payload["trajectory_guard"] = trajectory_guard_info
    result_payload["tail_physiology_guard"] = tail_guard_info
    result_payload["fixed_guard_protocol"] = protocol_summary
    result_payload["guard_sweep_source_result_dir"] = str(result_dir)
    result_payload["model_configuration"].update(FIXED_GUARD_COMBO)

    audit = result_payload["leakage_audit"]
    audit.update({
        "uses_observed_is_growth_at_neural_inference": False,
        "uses_observed_is_growth_at_inference": protocol_summary["uses_recorded_study_type_for_prediction"],
        "uses_known_experimental_mechanism_for_trajectory_guard": bool(
            trajectory_guard_info.get("enabled", False)
            and trajectory_guard_info.get("mechanism_mode") == "known_mechanism"
        ),
        "uses_known_experimental_mechanism_for_tail_physiology_guard": bool(
            tail_guard_info.get("enabled", False)
        ),
    })
    (out_asset_dir / "leakage_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "results.json").write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "protocol_name": FIXED_PROTOCOL_NAME,
                "fixed_guard_combo": FIXED_GUARD_COMBO,
                "food_train_oof": food_train_oof_metrics["overall"],
                "food_test": food_test_metrics["overall"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
