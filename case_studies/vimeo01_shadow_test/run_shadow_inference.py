from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case_studies/vimeo01_shadow_test"
VIDEO = CASE / "artifacts/input/vimeo01_runner_roi_enhanced.mp4"
POSE_PATH = CASE / "artifacts/pose_roi/vimeo01_runner_roi_enhanced_mediapipe_33_landmarks.csv"
REPORTS = CASE / "reports"
FPS = 25.0
ASSUMED_SPEED_M_S = 2.25


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module(
    "quintic_shadow_base", CASE.parent / "quintic_300fps_shadow_test/run_shadow_inference.py"
)
base.VIDEO_300 = VIDEO
base.REPORTS = REPORTS


def render_rejection(output_path: Path, foot_visibility: float, boundary_difference_ms: float) -> Path:
    """Create the only user-facing output allowed after a failed capture gate."""
    capture = cv2.VideoCapture(str(VIDEO))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count // 2))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        frame = np.zeros((720, 540, 3), dtype=np.uint8)
    frame = cv2.resize(frame, (540, 720), interpolation=cv2.INTER_AREA)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (540, 720), (8, 8, 8), -1)
    frame = cv2.addWeighted(frame, 0.32, overlay, 0.68, 0.0)
    cv2.rectangle(frame, (0, 0), (540, 105), (25, 25, 150), -1)
    cv2.putText(frame, "ANALYSIS REJECTED", (28, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(frame, "OUTPUT: UNKNOWN", (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (190, 190, 190), 2, cv2.LINE_AA)
    messages = [
        "Foot landmarks are invalid.",
        "No phase or Good/Bad result is shown.",
        f"Foot visibility: {foot_visibility:.3f}  (required >= 0.800)",
        f"Boundary disagreement: {boundary_difference_ms:.1f} ms  (required <= 80 ms)",
        "Record again with both feet fully visible.",
    ]
    for index, message in enumerate(messages):
        color = (95, 95, 255) if index < 2 else (220, 220, 220)
        cv2.putText(frame, message, (28, 165 + index * 55), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2 if index < 2 else 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return output_path


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    pose = pd.read_csv(POSE_PATH)
    pose["fps"] = FPS
    pose["source_time_s"] = pose["time_s"]
    landmark_columns = [
        name for name in pose.columns
        if name.endswith(("_x", "_y", "_z", "_visibility", "_presence"))
    ]
    pose[landmark_columns] = pose[landmark_columns].interpolate(limit_direction="both")
    rows = []
    for side in ("left", "right"):
        peaks, _, direction = base.br.detect_contacts(pose, side)
        for first, second in zip(peaks[:-1], peaks[1:]):
            duration = (second - first) / FPS
            if not 0.45 <= duration <= 1.20:
                continue
            visibility = float(
                np.nanmean(
                    [
                        pose.loc[first:second, f"{side}_heel_visibility"].mean(),
                        pose.loc[first:second, f"{side}_foot_index_visibility"].mean(),
                    ]
                )
            )
            joint_max_steps = []
            for joint in ("hip", "knee", "ankle", "heel", "foot_index"):
                xy = pose.loc[first:second, [f"{side}_{joint}_x", f"{side}_{joint}_y"]].to_numpy(dtype=float)
                joint_max_steps.append(float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).max()))
            rows.append(
                {
                    "side": side,
                    "detected_start_frame_analysis": int(first),
                    "detected_end_frame_analysis": int(second),
                    # Aliases retained for the shared renderer and boundary feature helper.
                    "detected_start_frame_60fps": int(first),
                    "detected_end_frame_60fps": int(second),
                    "detected_start_source_time_s": float(first / FPS),
                    "detected_stride_duration_s": float(duration),
                    "mean_tracked_foot_visibility": visibility,
                    "track_jump_mean_of_joint_max": float(np.mean(joint_max_steps)),
                    "direction": float(direction),
                }
            )
    table = pd.DataFrame(rows).sort_values("detected_start_source_time_s").reset_index(drop=True)
    table.insert(0, "stride_id", [f"V{i:02d}" for i in range(1, len(table) + 1)])
    return pose, table


def temporal_sequences(
    pose: pd.DataFrame, table: pd.DataFrame, feature_names: list[str], length: int, pre_window: float
) -> np.ndarray:
    sequences = []
    for row in table.itertuples(index=False):
        first = float(row.detected_start_frame_analysis)
        second = float(row.detected_end_frame_analysis)
        positions = np.linspace(first - pre_window * FPS, second, length)
        positions = np.clip(positions, 0.0, len(pose) - 1.0)
        signals, _ = base.prep.trial_features(pose, str(row.side))
        sequences.append(
            np.column_stack([base.prep.resample(signals[name], positions) for name in feature_names])
        )
    return np.stack(sequences).astype(np.float32)


def transition_table(
    strides: pd.DataFrame, predictions: dict[str, np.ndarray], sequence_length: int
) -> pd.DataFrame:
    rows = []
    for stride_index, stride in strides.iterrows():
        times = np.linspace(-0.12, float(stride["detected_stride_duration_s"]), sequence_length)
        for model_name, model_predictions in predictions.items():
            for stage, sample_index in base.transition_indices(model_predictions[stride_index]).items():
                local_time = float(times[sample_index])
                source_time = float(stride["detected_start_source_time_s"] + local_time)
                rows.append(
                    {
                        "stride_id": stride["stride_id"], "side": stride["side"],
                        "model": model_name, "stage": stage, "stage_name": base.STAGES[stage],
                        "sequence_sample": sample_index, "local_time_s": local_time,
                        "source_time_s": source_time,
                        "source_frame": int(round(source_time * FPS)),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    torch.set_num_threads(4)
    REPORTS.mkdir(parents=True, exist_ok=True)
    pose, strides = prepare()

    boundary_artifact = joblib.load(
        ROOT / "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib"
    )
    feature_names = list(boundary_artifact["feature_names"])
    features = base.boundary_features(pose, strides, ASSUMED_SPEED_M_S)
    boundary_prediction = base.br.constrain(
        boundary_artifact["model"].predict(features[feature_names].to_numpy())
    )

    tcn_artifact = torch.load(
        ROOT / "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt",
        map_location="cpu", weights_only=True,
    )
    sequence_length = int(tcn_artifact["sequence_length"])
    x = temporal_sequences(
        pose, strides, list(tcn_artifact["feature_names"]), sequence_length,
        float(tcn_artifact["pre_contact_window_s"]),
    )
    normalized = (
        x - tcn_artifact["normalization_mean"].numpy()
    ) / np.clip(tcn_artifact["normalization_std"].numpy(), 1e-4, None)
    temporal_model = base.tcn.RunScopeTCN(int(tcn_artifact["input_features"]))
    temporal_model.load_state_dict(tcn_artifact["model_state_dict"])
    temporal_model.eval()
    with torch.no_grad():
        logits = temporal_model(torch.tensor(normalized, dtype=torch.float32)).numpy()
    tcn_probability = base.softmax(logits)
    boundary_probability = base.boundary_probabilities(strides, boundary_prediction, sequence_length)
    hybrid_weights = np.asarray([0.75, 0.50, 0.50, 0.50])
    hybrid_probability = tcn_probability * hybrid_weights + boundary_probability * (1.0 - hybrid_weights)
    hybrid_probability /= np.clip(hybrid_probability.sum(axis=-1, keepdims=True), 1e-8, None)
    predictions = {
        "boundary_regression": base.decode_probabilities(boundary_probability),
        "temporal_tcn": base.decode_probabilities(tcn_probability),
        "hybrid": base.decode_probabilities(hybrid_probability),
    }
    transitions = transition_table(strides, predictions, sequence_length)
    agreement = base.agreement_report(predictions, transitions)

    pose_detection = float(pose["pose_detected"].mean())
    mean_visibility = float(strides["mean_tracked_foot_visibility"].mean())
    left_strides = int((strides["side"] == "left").sum())
    right_strides = int((strides["side"] == "right").sum())
    boundary_tcn_ms = float(
        agreement["phase_boundary_absolute_differences"]
        ["boundary_regression__vs__temporal_tcn"]["mean_absolute_ms"]
    )
    gates = {
        "pose_detection_gte_0_90": pose_detection >= 0.90,
        "accepted_strides_gte_12": len(strides) >= 12,
        "each_side_strides_gte_6": min(left_strides, right_strides) >= 6,
        "mean_foot_visibility_gte_0_80": mean_visibility >= 0.80,
        "all_three_agreement_gte_0_80": agreement["all_three_sample_agreement"] >= 0.80,
        "boundary_tcn_mean_difference_lte_80ms": boundary_tcn_ms <= 80.0,
    }
    passed = all(gates.values())

    median_duration = float(strides["detected_stride_duration_s"].median())
    eligible = strides.index[
        (strides["mean_tracked_foot_visibility"] >= strides["mean_tracked_foot_visibility"].median())
        & (np.abs(strides["detected_stride_duration_s"] - median_duration) <= 0.06)
    ]
    representative = int(
        min(eligible, key=lambda index: float(strides.loc[index, "track_jump_mean_of_joint_max"]))
    )
    board_path = REPORTS / "three_model_four_stage_comparison.jpg"
    if passed:
        board_path = base.render_board(pose, strides, predictions, representative)
    else:
        board_path = render_rejection(board_path, mean_visibility, boundary_tcn_ms)

    strides.to_csv(REPORTS / "detected_strides.csv", index=False, encoding="utf-8-sig")
    transitions.to_csv(REPORTS / "predicted_stage_boundaries.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "QUALITY_GATE_PASSED" if passed else "QUALITY_GATE_FAILED_OUTPUT_UNKNOWN",
        "source_video": str(VIDEO),
        "retraining_performed": False,
        "ground_truth_available": False,
        "f1_calculated": False,
        "metrics": {
            "pose_detection_rate": pose_detection,
            "accepted_strides": int(len(strides)),
            "left_strides": left_strides,
            "right_strides": right_strides,
            "mean_tracked_foot_visibility": mean_visibility,
            "all_three_model_agreement": float(agreement["all_three_sample_agreement"]),
            "boundary_tcn_mean_boundary_difference_ms": boundary_tcn_ms,
        },
        "quality_gates": gates,
        "agreement": agreement,
        "decision": (
            "Show predicted phases with confidence." if passed
            else "Do not issue phases or Good/Bad. Hide invalid skeletons, return Unknown, and route to robustness-training workflow."
        ),
        "comparison_board": str(board_path),
    }
    (REPORTS / "quality_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
