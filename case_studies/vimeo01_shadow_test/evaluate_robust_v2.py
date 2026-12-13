from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case_studies/vimeo01_shadow_test"
REPORTS = CASE / "reports_robust_v2"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


case = load_module("vimeo01_case", CASE / "run_shadow_inference.py")
base = case.base


def tcn_prediction(pose, strides, artifact_path: Path) -> tuple[np.ndarray, np.ndarray]:
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    x = case.temporal_sequences(
        pose, strides, list(artifact["feature_names"]), int(artifact["sequence_length"]),
        float(artifact["pre_contact_window_s"]),
    )
    normalized = (
        x - artifact["normalization_mean"].numpy()
    ) / np.clip(artifact["normalization_std"].numpy(), 1e-4, None)
    model = base.tcn.RunScopeTCN(int(artifact["input_features"]))
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(normalized, dtype=torch.float32)).numpy()
    probability = base.softmax(logits)
    return base.decode_probabilities(probability), probability


def main() -> None:
    torch.set_num_threads(4)
    REPORTS.mkdir(parents=True, exist_ok=True)
    pose, strides = case.prepare()
    v1_prediction, v1_probability = tcn_prediction(
        pose, strides, ROOT / "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt"
    )
    robust_prediction, robust_probability = tcn_prediction(
        pose, strides,
        ROOT / "experiments/temporal_tcn_robust_v2/artifacts/temporal_tcn_robust_v2.pt",
    )

    boundary_artifact = joblib.load(
        ROOT / "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib"
    )
    features = base.boundary_features(pose, strides, case.ASSUMED_SPEED_M_S)
    boundary_values = base.br.constrain(
        boundary_artifact["model"].predict(features[boundary_artifact["feature_names"]].to_numpy())
    )
    boundary_probability = base.boundary_probabilities(strides, boundary_values, 64)
    boundary_prediction = base.decode_probabilities(boundary_probability)

    predictions = {
        "boundary_regression": boundary_prediction,
        "temporal_tcn_v1": v1_prediction,
        "temporal_tcn_robust_v2": robust_prediction,
    }
    transitions = case.transition_table(strides, predictions, 64)
    agreement = base.agreement_report(predictions, transitions)
    transitions.to_csv(REPORTS / "model_stage_boundaries.csv", index=False, encoding="utf-8-sig")

    median_duration = float(strides["detected_stride_duration_s"].median())
    eligible = strides.index[
        (strides["mean_tracked_foot_visibility"] >= strides["mean_tracked_foot_visibility"].median())
        & (np.abs(strides["detected_stride_duration_s"] - median_duration) <= 0.06)
    ]
    representative = int(
        min(eligible, key=lambda index: float(strides.loc[index, "track_jump_mean_of_joint_max"]))
    )
    boundary_v1 = agreement["phase_boundary_absolute_differences"][
        "boundary_regression__vs__temporal_tcn_v1"
    ]["mean_absolute_ms"]
    boundary_robust = agreement["phase_boundary_absolute_differences"][
        "boundary_regression__vs__temporal_tcn_robust_v2"
    ]["mean_absolute_ms"]
    mean_visibility = float(strides["mean_tracked_foot_visibility"].mean())
    board = case.render_rejection(
        REPORTS / "three_model_four_stage_comparison.jpg",
        mean_visibility,
        float(boundary_robust),
    )
    report = {
        "status": "ROBUST_V2_APPLIED_BUT_CAPTURE_GATE_STILL_FAILED",
        "ground_truth_available": False,
        "f1_calculated_on_vimeo": False,
        "training_data_leakage": False,
        "vimeo_video_used_for_training": False,
        "metrics": {
            "mean_foot_visibility": mean_visibility,
            "v1_mean_max_probability": float(v1_probability.max(axis=2).mean()),
            "robust_v2_mean_max_probability": float(robust_probability.max(axis=2).mean()),
            "v1_vs_robust_sample_agreement": float(np.mean(v1_prediction == robust_prediction)),
            "boundary_vs_v1_mean_boundary_difference_ms": float(boundary_v1),
            "boundary_vs_robust_v2_mean_boundary_difference_ms": float(boundary_robust),
        },
        "development_evidence": json.loads(
            (ROOT / "experiments/temporal_tcn_robust_v2/reports/MODEL_MANIFEST.json").read_text(encoding="utf-8")
        )["development_loso_macro_f1_means"],
        "decision": (
            "Hide phase skeletons and keep output as Unknown because pose visibility remains below 0.80. "
            "Robust phase training cannot reconstruct feet hidden by the treadmill."
        ),
        "robust_four_stage_board": str(board),
        "agreement": agreement,
    }
    (REPORTS / "robust_v2_external_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
