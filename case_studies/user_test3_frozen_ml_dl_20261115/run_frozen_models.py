from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case_studies/user_test3_frozen_ml_dl_20261115"
VIDEO = Path("local_inputs/test3.MOV")
POSE_PATH = CASE / "artifacts/pose/test3_mediapipe_33_landmarks.csv"
REPORTS = CASE / "reports"
ASSUMED_SPEED_M_S = 2.25


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module(
    "test3_frozen_model_base",
    ROOT / "case_studies/quintic_300fps_shadow_test/run_shadow_inference.py",
)
base.VIDEO_300 = VIDEO
base.REPORTS = REPORTS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    capture = cv2.VideoCapture(str(VIDEO))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    pose = pd.read_csv(POSE_PATH)
    pose["fps"] = fps
    pose["source_time_s"] = pose["time_s"]
    landmark_columns = [
        name
        for name in pose.columns
        if name.endswith(("_x", "_y", "_z", "_visibility", "_presence"))
    ]
    pose[landmark_columns] = pose[landmark_columns].interpolate(limit_direction="both")

    rows: list[dict] = []
    for side in ("left", "right"):
        peaks, _, direction = base.br.detect_contacts(pose, side)
        for first, second in zip(peaks[:-1], peaks[1:]):
            duration = (second - first) / fps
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
                xy = pose.loc[
                    first:second, [f"{side}_{joint}_x", f"{side}_{joint}_y"]
                ].to_numpy(dtype=float)
                joint_max_steps.append(
                    float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).max())
                )
            rows.append(
                {
                    "side": side,
                    "detected_start_frame_60fps": int(first),
                    "detected_end_frame_60fps": int(second),
                    "detected_start_source_time_s": float(first / fps),
                    "detected_stride_duration_s": float(duration),
                    "mean_tracked_foot_visibility": visibility,
                    "track_jump_mean_of_joint_max": float(np.mean(joint_max_steps)),
                    "direction": float(direction),
                }
            )
    table = pd.DataFrame(rows).sort_values("detected_start_source_time_s").reset_index(drop=True)
    table.insert(0, "stride_id", [f"T{i:03d}" for i in range(1, len(table) + 1)])
    return pose, table, fps


def temporal_sequences(
    pose: pd.DataFrame,
    table: pd.DataFrame,
    feature_names: list[str],
    length: int,
    pre_window: float,
    fps: float,
) -> np.ndarray:
    signals_by_side = {
        side: base.prep.trial_features(pose, side)[0] for side in ("left", "right")
    }
    sequences = []
    for row in table.itertuples(index=False):
        first = float(row.detected_start_frame_60fps)
        second = float(row.detected_end_frame_60fps)
        positions = np.linspace(first - pre_window * fps, second, length)
        positions = np.clip(positions, 0.0, len(pose) - 1.0)
        signals = signals_by_side[str(row.side)]
        sequences.append(
            np.column_stack(
                [base.prep.resample(signals[name], positions) for name in feature_names]
            )
        )
    return np.stack(sequences).astype(np.float32)


def tcn_probabilities(
    artifact_path: Path,
    pose: pd.DataFrame,
    strides: pd.DataFrame,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    x = temporal_sequences(
        pose,
        strides,
        list(artifact["feature_names"]),
        int(artifact["sequence_length"]),
        float(artifact["pre_contact_window_s"]),
        fps,
    )
    normalized = (x - artifact["normalization_mean"].numpy()) / np.clip(
        artifact["normalization_std"].numpy(), 1e-4, None
    )
    model = base.tcn.RunScopeTCN(int(artifact["input_features"]))
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(normalized, dtype=torch.float32)).numpy()
    probability = base.softmax(logits)
    return base.decode_probabilities(probability), probability, artifact


def transitions_table(
    strides: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    sequence_length: int,
    fps: float,
) -> pd.DataFrame:
    rows = []
    for stride_index, stride in strides.iterrows():
        local_times = np.linspace(-0.12, float(stride["detected_stride_duration_s"]), sequence_length)
        for model_name, model_predictions in predictions.items():
            for stage, sample_index in base.transition_indices(
                model_predictions[stride_index]
            ).items():
                local_time = float(local_times[sample_index])
                source_time = float(stride["detected_start_source_time_s"] + local_time)
                rows.append(
                    {
                        "stride_id": stride["stride_id"],
                        "side": stride["side"],
                        "model": model_name,
                        "stage": stage,
                        "stage_name": base.STAGES[stage],
                        "sequence_sample": sample_index,
                        "local_time_s": local_time,
                        "source_time_s": source_time,
                        "source_frame": int(round(source_time * fps)),
                    }
                )
    return pd.DataFrame(rows)


def frame_predictions_table(
    strides: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    sequence_length: int,
    fps: float,
) -> pd.DataFrame:
    """Expand each model's 64-step stride output onto the source-video frames.

    Rows remain foot/stride specific because the left and right gait cycles overlap in
    time. This avoids collapsing two simultaneously valid foot phases into one label.
    """
    rows = []
    for stride_index, stride in strides.iterrows():
        first = int(stride["detected_start_frame_60fps"])
        second = int(stride["detected_end_frame_60fps"])
        sample_times = np.linspace(
            -0.12, float(stride["detected_stride_duration_s"]), sequence_length
        )
        for source_frame in range(first, second + 1):
            local_time = (source_frame - first) / fps
            sample_index = int(np.argmin(np.abs(sample_times - local_time)))
            for model_name, model_predictions in predictions.items():
                stage = int(model_predictions[stride_index, sample_index])
                rows.append(
                    {
                        "source_frame": source_frame,
                        "source_time_s": source_frame / fps,
                        "stride_id": stride["stride_id"],
                        "side": stride["side"],
                        "model": model_name,
                        "sequence_sample": sample_index,
                        "predicted_stage": stage,
                        "stage_name": base.STAGES[stage],
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    torch.set_num_threads(4)
    REPORTS.mkdir(parents=True, exist_ok=True)
    pose, strides, fps = prepare()
    if strides.empty:
        raise RuntimeError("No valid strides detected")

    boundary_path = ROOT / "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib"
    boundary_artifact = joblib.load(boundary_path)
    boundary_features = base.boundary_features(pose, strides, ASSUMED_SPEED_M_S)
    boundary_values = base.br.constrain(
        boundary_artifact["model"].predict(
            boundary_features[list(boundary_artifact["feature_names"])].to_numpy()
        )
    )

    tcn_v1_path = ROOT / "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt"
    robust_path = ROOT / "experiments/temporal_tcn_robust_v2/artifacts/temporal_tcn_robust_v2.pt"
    tcn_v1_prediction, tcn_v1_probability, tcn_artifact = tcn_probabilities(
        tcn_v1_path, pose, strides, fps
    )
    robust_prediction, robust_probability, _ = tcn_probabilities(
        robust_path, pose, strides, fps
    )
    sequence_length = int(tcn_artifact["sequence_length"])
    boundary_probability = base.boundary_probabilities(
        strides, boundary_values, sequence_length
    )
    boundary_prediction = base.decode_probabilities(boundary_probability)

    hybrid_manifest = json.loads(
        (ROOT / "experiments/hybrid_v1/artifacts/hybrid_v1.json").read_text(
            encoding="utf-8"
        )
    )
    hybrid_weights = np.asarray(hybrid_manifest["classwise_tcn_weights"], dtype=float)
    hybrid_probability = (
        tcn_v1_probability * hybrid_weights
        + boundary_probability * (1.0 - hybrid_weights)
    )
    hybrid_probability /= np.clip(
        hybrid_probability.sum(axis=-1, keepdims=True), 1e-8, None
    )
    hybrid_prediction = base.decode_probabilities(hybrid_probability)

    predictions = {
        "boundary_regression": boundary_prediction,
        "temporal_tcn": tcn_v1_prediction,
        "temporal_tcn_robust_v2": robust_prediction,
        "hybrid": hybrid_prediction,
    }
    transitions = transitions_table(strides, predictions, sequence_length, fps)
    frame_predictions = frame_predictions_table(
        strides, predictions, sequence_length, fps
    )
    agreement = base.agreement_report(predictions, transitions)

    median_duration = float(strides["detected_stride_duration_s"].median())
    eligible = strides.index[
        (strides["mean_tracked_foot_visibility"] >= 0.85)
        & (np.abs(strides["detected_stride_duration_s"] - median_duration) <= 0.06)
        & (strides["detected_start_source_time_s"] >= 2.0)
        & (strides["detected_start_source_time_s"] <= 30.0)
    ]
    if not len(eligible):
        eligible = strides.index
    representative = int(
        min(
            eligible,
            key=lambda index: float(strides.loc[index, "track_jump_mean_of_joint_max"]),
        )
    )
    board_path = base.render_board(pose, strides, predictions, representative)

    strides_path = REPORTS / "detected_strides.csv"
    transitions_path = REPORTS / "predicted_stage_boundaries.csv"
    frame_predictions_path = REPORTS / "per_stride_frame_predictions.csv"
    strides.to_csv(strides_path, index=False, encoding="utf-8-sig")
    transitions.to_csv(transitions_path, index=False, encoding="utf-8-sig")
    frame_predictions.to_csv(
        frame_predictions_path, index=False, encoding="utf-8-sig"
    )

    model_evidence = {
        "machine_learning_boundary_regression": json.loads(
            (ROOT / "experiments/boundary_regression_v1/reports/MODEL_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        ),
        "deep_learning_temporal_tcn": json.loads(
            (ROOT / "experiments/temporal_tcn_v1/reports/MODEL_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        ),
        "deep_learning_robust_tcn": json.loads(
            (ROOT / "experiments/temporal_tcn_robust_v2/reports/MODEL_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        ),
        "hybrid": json.loads(
            (ROOT / "experiments/hybrid_v1/reports/MODEL_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        ),
    }
    report = {
        "status": "FROZEN_ML_DL_EXTERNAL_INFERENCE_COMPLETE",
        "source_video": str(VIDEO),
        "source_sha256": sha256(VIDEO),
        "test_video_used_for_training": False,
        "retraining_performed": False,
        "ground_truth_available_for_test_video": False,
        "test_video_f1_calculated": False,
        "video": {
            "frames": int(len(pose)),
            "fps": fps,
            "duration_s": float(len(pose) / fps),
        },
        "pose": {
            "detection_rate": float(pose["pose_detected"].mean()),
            "mean_left_foot_visibility": float(
                np.nanmean(
                    [pose["left_heel_visibility"].mean(), pose["left_foot_index_visibility"].mean()]
                )
            ),
            "mean_right_foot_visibility": float(
                np.nanmean(
                    [pose["right_heel_visibility"].mean(), pose["right_foot_index_visibility"].mean()]
                )
            ),
        },
        "inference": {
            "accepted_strides": int(len(strides)),
            "left_strides": int((strides["side"] == "left").sum()),
            "right_strides": int((strides["side"] == "right").sum()),
            "assumed_speed_m_s": ASSUMED_SPEED_M_S,
            "models": list(predictions),
            "mean_max_probability": {
                "temporal_tcn": float(tcn_v1_probability.max(axis=2).mean()),
                "temporal_tcn_robust_v2": float(robust_probability.max(axis=2).mean()),
                "hybrid": float(hybrid_probability.max(axis=2).mean()),
            },
        },
        "agreement_not_accuracy": agreement,
        "representative_stride": strides.iloc[representative].to_dict(),
        "model_validation_evidence": model_evidence,
        "outputs": {
            "comparison_board": str(board_path),
            "detected_strides": str(strides_path),
            "predicted_stage_boundaries": str(transitions_path),
            "per_stride_frame_predictions": str(frame_predictions_path),
        },
        "interpretation": (
            "The new user video is a strictly inference-only external sample. "
            "Its phase outputs are valid model predictions, but no F1 is reported "
            "because the video has no independent force or expert frame labels."
        ),
    }
    report_path = REPORTS / "FROZEN_MODEL_EXTERNAL_INFERENCE_REPORT.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
