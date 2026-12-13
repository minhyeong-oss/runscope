"""Frozen per-video feature extraction and inference from the test3 inference pipeline."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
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
class NoStride(ValueError):
    pass


def prepare(video, pose_path) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    pose = pd.read_csv(pose_path)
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
    if not rows:
        raise NoStride("분석 가능한 연속 보폭이 없습니다.")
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
