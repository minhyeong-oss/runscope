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
CASE = ROOT / "case_studies/quintic_300fps_shadow_test"
POSE_PATH = CASE / "artifacts/pose/Treadmill_Running_60fps_analysis_mediapipe_33_landmarks.csv"
VIDEO_300 = ROOT / "test_videos/quintic/Treadmill_Running_300fps.avi"
REPORTS = CASE / "reports"
ASSUMED_SPEED_M_S = 2.25
SENSITIVITY_SPEEDS = (1.75, 2.25, 2.75)
STAGES = {1: "LANDING", 2: "BRAKING", 3: "PROPULSION", 4: "RECOVERY"}
COLORS = {1: (0, 220, 255), 2: (70, 70, 255), 3: (70, 220, 90), 4: (255, 150, 60)}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


br = load_module("quintic_boundary", ROOT / "experiments/boundary_regression_v1/src/train_boundary_regression.py")
prep = load_module("quintic_prepare", ROOT / "experiments/temporal_tcn_v1/src/prepare_sequences.py")
tcn = load_module("quintic_tcn", ROOT / "experiments/temporal_tcn_v1/src/train_tcn.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def boundary_probabilities(table: pd.DataFrame, predictions: np.ndarray, length: int) -> np.ndarray:
    probabilities = []
    for row, boundary in zip(table.itertuples(index=False), br.constrain(predictions)):
        times = np.linspace(-0.12, float(row.detected_stride_duration_s), length)
        labels = np.where(
            times < boundary[0],
            4,
            np.where(
                times < boundary[0] + 0.030,
                1,
                np.where(times < boundary[1], 2, np.where(times < boundary[2], 3, 4)),
            ),
        ).astype(int)
        probability = np.full((length, 4), 0.025, dtype=np.float32)
        probability[np.arange(length), labels - 1] = 0.925
        probabilities.append(probability)
    return np.stack(probabilities)


def decode_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return np.stack(
        [tcn.monotonic_decode(np.log(np.clip(item, 1e-8, 1.0))) for item in probabilities]
    )


def transition_indices(labels: np.ndarray) -> dict[int, int]:
    result: dict[int, int] = {}
    cursor = 0
    for stage in (1, 2, 3):
        candidates = np.flatnonzero((labels == stage) & (np.arange(len(labels)) >= cursor))
        if not len(candidates):
            raise RuntimeError(f"Decoded path is missing stage {stage}: {labels.tolist()}")
        result[stage] = int(candidates[0])
        cursor = result[stage]
    candidates = np.flatnonzero((labels == 4) & (np.arange(len(labels)) > result[3]))
    if not len(candidates):
        raise RuntimeError(f"Decoded path is missing final recovery: {labels.tolist()}")
    result[4] = int(candidates[0])
    return result


def representative_index(labels: np.ndarray, stage: int) -> int:
    indices = np.flatnonzero(labels == stage)
    if stage == 4 and np.any(labels == 3):
        indices = indices[indices > np.flatnonzero(labels == 3).max()]
    if not len(indices):
        return transition_indices(labels)[stage]
    return int(indices[len(indices) // 2])


def draw_pose(
    frame: np.ndarray,
    pose: pd.DataFrame,
    source_time: float,
    side: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    output = frame.copy()
    row = pose.iloc[int(np.argmin(np.abs(pose["source_time_s"].to_numpy() - source_time)))]
    height, width = output.shape[:2]
    opposite = "right" if side == "left" else "left"

    def point(name: str) -> tuple[int, int]:
        return int(float(row[f"{name}_x"]) * width), int(float(row[f"{name}_y"]) * height)

    def chain(names: list[str], line_color: tuple[int, int, int], thickness: int) -> None:
        for first, second in zip(names[:-1], names[1:]):
            p1, p2 = point(first), point(second)
            cv2.line(output, p1, p2, line_color, thickness, cv2.LINE_AA)
            cv2.circle(output, p1, thickness + 2, line_color, -1, cv2.LINE_AA)
            cv2.circle(output, p2, thickness + 2, line_color, -1, cv2.LINE_AA)

    gray = (185, 185, 185)
    chain(
        [f"{opposite}_shoulder", f"{opposite}_hip", f"{opposite}_knee", f"{opposite}_ankle", f"{opposite}_heel", f"{opposite}_foot_index"],
        gray,
        2,
    )
    chain(
        [f"{side}_shoulder", f"{side}_hip", f"{side}_knee", f"{side}_ankle", f"{side}_heel", f"{side}_foot_index"],
        color,
        5,
    )
    return output


def stitched_display_side(
    pose: pd.DataFrame, anchor_frame: int, anchor_side: str, target_frame: int
) -> str:
    """Follow one physical leg across MediaPipe's occasional left/right label swaps.

    This is display-only. Model inputs remain the frozen pipeline's raw MediaPipe
    convention so the external-video run is comparable with training.
    """
    joints = ("hip", "knee", "ankle", "heel", "foot_index")

    def vector(frame_index: int, side: str) -> np.ndarray:
        row = pose.iloc[int(np.clip(frame_index, 0, len(pose) - 1))]
        return np.asarray(
            [value for joint in joints for value in (row[f"{side}_{joint}_x"], row[f"{side}_{joint}_y"])],
            dtype=float,
        )

    current_side = anchor_side
    current_vector = vector(anchor_frame, current_side)
    step = 1 if target_frame > anchor_frame else -1
    for frame_index in range(anchor_frame + step, target_frame + step, step):
        candidates = {side: vector(frame_index, side) for side in ("left", "right")}
        current_side = min(candidates, key=lambda side: float(np.linalg.norm(candidates[side] - current_vector)))
        current_vector = candidates[current_side]
    return current_side


def prepare_pose_and_strides() -> tuple[pd.DataFrame, pd.DataFrame]:
    pose = pd.read_csv(POSE_PATH)
    pose["fps"] = 60.0
    pose["source_time_s"] = pose["time_s"]
    landmark_columns = [
        name for name in pose.columns
        if name.endswith(("_x", "_y", "_z", "_visibility", "_presence"))
    ]
    pose[landmark_columns] = pose[landmark_columns].interpolate(limit_direction="both")
    rows = []
    for side in ("left", "right"):
        peaks, _, direction = br.detect_contacts(pose, side)
        for first, second in zip(peaks[:-1], peaks[1:]):
            duration = (second - first) / 60.0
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
                    "detected_start_frame_60fps": int(first),
                    "detected_end_frame_60fps": int(second),
                    "detected_start_source_time_s": float(first / 60.0),
                    "detected_stride_duration_s": float(duration),
                    "mean_tracked_foot_visibility": visibility,
                    "track_jump_mean_of_joint_max": float(np.mean(joint_max_steps)),
                    "direction": float(direction),
                }
            )
    table = pd.DataFrame(rows).sort_values("detected_start_source_time_s").reset_index(drop=True)
    table.insert(0, "stride_id", [f"Q{i:02d}" for i in range(1, len(table) + 1)])
    return pose, table


def boundary_features(pose: pd.DataFrame, table: pd.DataFrame, speed: float) -> pd.DataFrame:
    rows = []
    for row in table.itertuples(index=False):
        features = br.sample_features(
            pose,
            int(row.detected_start_frame_60fps),
            int(row.detected_end_frame_60fps),
            str(row.side),
            float(row.direction),
            speed,
        )
        rows.append(features)
    return pd.DataFrame(rows)


def temporal_sequences(
    pose: pd.DataFrame, table: pd.DataFrame, feature_names: list[str], length: int, pre_window: float
) -> np.ndarray:
    sequences = []
    for row in table.itertuples(index=False):
        first = float(row.detected_start_frame_60fps)
        second = float(row.detected_end_frame_60fps)
        positions = np.linspace(first - pre_window * 60.0, second, length)
        positions = np.clip(positions, 0.0, len(pose) - 1.0)
        signals, _ = prep.trial_features(pose, str(row.side))
        sequences.append(np.column_stack([prep.resample(signals[name], positions) for name in feature_names]))
    return np.stack(sequences).astype(np.float32)


def transitions_table(
    strides: pd.DataFrame, predictions: dict[str, np.ndarray], sequence_length: int
) -> pd.DataFrame:
    rows = []
    for stride_index, stride in strides.iterrows():
        local_times = np.linspace(-0.12, float(stride["detected_stride_duration_s"]), sequence_length)
        for model_name, model_predictions in predictions.items():
            transitions = transition_indices(model_predictions[stride_index])
            for stage, sample_index in transitions.items():
                local_time = float(local_times[sample_index])
                source_time = float(stride["detected_start_source_time_s"] + local_time)
                rows.append(
                    {
                        "stride_id": stride["stride_id"],
                        "side": stride["side"],
                        "model": model_name,
                        "stage": stage,
                        "stage_name": STAGES[stage],
                        "sequence_sample": sample_index,
                        "local_time_s": local_time,
                        "source_time_s": source_time,
                        "source_frame_300fps": int(round(source_time * 300.0)),
                    }
                )
    return pd.DataFrame(rows)


def agreement_report(predictions: dict[str, np.ndarray], transitions: pd.DataFrame) -> dict:
    names = list(predictions)
    pairwise = {}
    for first_index, first in enumerate(names):
        for second in names[first_index + 1 :]:
            pairwise[f"{first}__vs__{second}"] = float(np.mean(predictions[first] == predictions[second]))
    stacked = np.stack([predictions[name] for name in names])
    all_three = float(np.mean(np.all(stacked == stacked[0:1], axis=0)))
    boundary_differences = {}
    pivot = transitions.pivot_table(
        index=["stride_id", "stage_name"], columns="model", values="local_time_s", aggfunc="first"
    )
    for first_index, first in enumerate(names):
        for second in names[first_index + 1 :]:
            values = (pivot[first] - pivot[second]).abs() * 1000.0
            boundary_differences[f"{first}__vs__{second}"] = {
                "mean_absolute_ms": float(values.mean()),
                "median_absolute_ms": float(values.median()),
                "max_absolute_ms": float(values.max()),
            }
    return {
        "metric_type": "model agreement, not accuracy",
        "pairwise_sample_agreement": pairwise,
        "all_three_sample_agreement": all_three,
        "phase_boundary_absolute_differences": boundary_differences,
    }


def render_board(
    pose: pd.DataFrame,
    strides: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    representative: int,
) -> Path:
    capture = cv2.VideoCapture(str(VIDEO_300))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    tile_width, image_height, header_height = 420, 258, 78
    display_names = {
        "boundary_regression": "BOUNDARY REGRESSION",
        "temporal_tcn": "TEMPORAL TCN",
        "temporal_tcn_robust_v2": "TEMPORAL TCN ROBUST V2",
        "hybrid": "HYBRID",
    }
    rows = []
    stride = strides.iloc[representative]
    local_times = np.linspace(-0.12, float(stride["detected_stride_duration_s"]), 64)
    for model_name, model_predictions in predictions.items():
        tiles = []
        labels = model_predictions[representative]
        for stage in (1, 2, 3, 4):
            sample_index = representative_index(labels, stage)
            source_time = float(stride["detected_start_source_time_s"] + local_times[sample_index])
            source_frame = max(0, int(round(source_time * source_fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read source frame {source_frame}")
            pose_frame = int(np.argmin(np.abs(pose["source_time_s"].to_numpy() - source_time)))
            display_side = stitched_display_side(
                pose,
                int(stride["detected_start_frame_60fps"]),
                str(stride["side"]),
                pose_frame,
            )
            frame = draw_pose(frame, pose, source_time, display_side, COLORS[stage])
            frame = cv2.resize(frame, (tile_width, image_height), interpolation=cv2.INTER_AREA)
            tile = np.full((image_height + header_height, tile_width, 3), 18, dtype=np.uint8)
            tile[header_height:] = frame
            cv2.putText(tile, display_names[model_name], (13, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(tile, "NO FORCE GT / NO F1", (255, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{stage}. {STAGES[stage]}", (13, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.66, COLORS[stage], 2, cv2.LINE_AA)
            cv2.putText(tile, f"t={source_time:.3f}s  f={source_frame}", (225, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 205, 205), 1, cv2.LINE_AA)
            cv2.putText(tile, f"TRACKED FOOT / {stride['stride_id']}", (13, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    capture.release()
    board = np.vstack(rows)
    path = REPORTS / "three_model_four_stage_comparison.jpg"
    cv2.imwrite(str(path), board, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def main() -> None:
    torch.set_num_threads(4)
    REPORTS.mkdir(parents=True, exist_ok=True)
    pose, strides = prepare_pose_and_strides()

    boundary_artifact = joblib.load(ROOT / "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib")
    feature_names = list(boundary_artifact["feature_names"])
    features = boundary_features(pose, strides, ASSUMED_SPEED_M_S)
    raw_boundary = boundary_artifact["model"].predict(features[feature_names].to_numpy())
    constrained_boundary = br.constrain(raw_boundary)

    tcn_artifact = torch.load(
        ROOT / "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt",
        map_location="cpu",
        weights_only=True,
    )
    sequence_length = int(tcn_artifact["sequence_length"])
    x = temporal_sequences(
        pose,
        strides,
        list(tcn_artifact["feature_names"]),
        sequence_length,
        float(tcn_artifact["pre_contact_window_s"]),
    )
    mean = tcn_artifact["normalization_mean"].numpy()
    std = tcn_artifact["normalization_std"].numpy()
    normalized = (x - mean) / np.clip(std, 1e-4, None)
    temporal_model = tcn.RunScopeTCN(int(tcn_artifact["input_features"]))
    temporal_model.load_state_dict(tcn_artifact["model_state_dict"])
    temporal_model.eval()
    with torch.no_grad():
        logits = temporal_model(torch.tensor(normalized, dtype=torch.float32)).numpy()
    tcn_probability = softmax(logits)
    boundary_probability = boundary_probabilities(strides, constrained_boundary, sequence_length)
    hybrid_weights = np.asarray([0.75, 0.50, 0.50, 0.50], dtype=float)
    hybrid_probability = tcn_probability * hybrid_weights + boundary_probability * (1.0 - hybrid_weights)
    hybrid_probability /= np.clip(hybrid_probability.sum(axis=-1, keepdims=True), 1e-8, None)
    predictions = {
        "boundary_regression": decode_probabilities(boundary_probability),
        "temporal_tcn": decode_probabilities(tcn_probability),
        "hybrid": decode_probabilities(hybrid_probability),
    }

    transitions = transitions_table(strides, predictions, sequence_length)
    transitions.to_csv(REPORTS / "predicted_stage_boundaries.csv", index=False, encoding="utf-8-sig")
    strides.to_csv(REPORTS / "detected_strides.csv", index=False, encoding="utf-8-sig")
    agreement = agreement_report(predictions, transitions)

    sensitivity_predictions = []
    for speed in SENSITIVITY_SPEEDS:
        speed_features = boundary_features(pose, strides, speed)
        prediction = br.constrain(boundary_artifact["model"].predict(speed_features[feature_names].to_numpy()))
        sensitivity_predictions.append(prediction)
    sensitivity_stack = np.stack(sensitivity_predictions)
    sensitivity_range_ms = (sensitivity_stack.max(axis=0) - sensitivity_stack.min(axis=0)) * 1000.0
    speed_sensitivity = {
        "speeds_m_s": list(SENSITIVITY_SPEEDS),
        "mean_boundary_range_ms": {
            name: float(sensitivity_range_ms[:, index].mean())
            for index, name in enumerate(("initial_contact", "propulsion", "recovery", "next_contact"))
        },
        "max_any_boundary_range_ms": float(sensitivity_range_ms.max()),
    }

    median_duration = float(strides["detected_stride_duration_s"].median())
    central = strides.index[(strides["detected_start_source_time_s"] >= 2.0) & (strides["detected_start_source_time_s"] <= 8.0)]
    eligible = central[strides.loc[central, "mean_tracked_foot_visibility"].to_numpy() >= 0.90]
    if not len(eligible):
        eligible = central
    duration_matched = eligible[
        np.abs(strides.loc[eligible, "detected_stride_duration_s"].to_numpy() - median_duration) <= 0.025
    ]
    if not len(duration_matched):
        duration_matched = eligible
    representative = int(
        min(duration_matched, key=lambda index: float(strides.loc[index, "track_jump_mean_of_joint_max"]))
    )
    board_path = render_board(pose, strides, predictions, representative)

    contact_candidates = transitions[transitions["stage"] == 1].copy()
    contact_candidates.rename(
        columns={
            "source_time_s": "model_initial_contact_time_s",
            "source_frame_300fps": "model_initial_contact_frame_300fps",
        },
        inplace=True,
    )
    contact_candidates.to_csv(REPORTS / "initial_contact_candidates_300fps.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": "UNLABELED_PUBLIC_VIDEO_SHADOW_INFERENCE_COMPLETE",
        "source_video": str(VIDEO_300),
        "source_sha256": sha256(VIDEO_300),
        "video": {"fps": 300.0, "frames": 2997, "duration_s": 9.99, "width": 880, "height": 540},
        "pose": {
            "analysis_fps": 60.0,
            "frames": int(len(pose)),
            "detection_rate": float(pose["pose_detected"].mean()),
        },
        "inference": {
            "accepted_strides": int(len(strides)),
            "left_strides": int((strides["side"] == "left").sum()),
            "right_strides": int((strides["side"] == "right").sum()),
            "assumed_treadmill_speed_m_s": ASSUMED_SPEED_M_S,
            "retraining_performed": False,
            "subj04_or_subj11_accessed": False,
        },
        "agreement": agreement,
        "speed_sensitivity": speed_sensitivity,
        "representative_stride": strides.iloc[representative].to_dict(),
        "display_note": "The colored leg is identity-stitched for display across MediaPipe left/right swaps; frozen-model inputs were not altered.",
        "outputs": {
            "comparison_board": str(board_path),
            "stage_boundaries": str(REPORTS / "predicted_stage_boundaries.csv"),
            "initial_contact_candidates": str(REPORTS / "initial_contact_candidates_300fps.csv"),
        },
        "accuracy_note": "No force or expert phase labels exist for this video. Agreement is not F1 and is not accuracy.",
    }
    (REPORTS / "shadow_inference_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
