from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "reports"
TWENTE = ROOT / "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt"
RIGLET = ROOT / "experiments/riglet_overground_landing_v1/artifacts/transfer_four_stage_70_15_15"
RIDGE = ROOT / "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib"
HYBRID = ROOT / "experiments/hybrid_v1/artifacts/hybrid_v1.json"


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame_stages(prediction: np.ndarray, stride, fps: float, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    start = int(stride.detected_start_frame_60fps)
    end = int(stride.detected_end_frame_60fps)
    positions = np.clip(np.linspace(start - 0.12 * fps, end, len(prediction)), 0, num_frames - 1)
    frames = np.arange(max(0, int(np.floor(positions[0]))), min(num_frames - 1, end) + 1)
    nearest = np.abs(frames[:, None] - positions).argmin(axis=1)
    return frames, prediction[nearest]


def representative_frames(predictions: np.ndarray, stride, fps: float, num_frames: int) -> dict[int, int]:
    frames, stages = frame_stages(predictions, stride, fps, num_frames)
    departed = np.flatnonzero(stages == 3)
    if not len(departed):
        return {}
    eligible = {stage: frames[stages == stage] for stage in (1, 2, 3)}
    eligible[4] = frames[departed[-1] + 1:][stages[departed[-1] + 1:] == 4]
    if any(not len(values) for values in eligible.values()):
        return {}
    return {stage: int(values[len(values) // 2]) for stage, values in eligible.items()}


def draw_legs(pixels: np.ndarray, landmarks: pd.Series, tracked: str, color: tuple[int, int, int]) -> np.ndarray:
    height, width = pixels.shape[:2]
    opposite = "right" if tracked == "left" else "left"
    for side, line_color, thickness in ((opposite, (176, 176, 176), 3), (tracked, color, 6)):
        points = []
        for joint in ("hip", "knee", "ankle"):
            prefix = f"{side}_{joint}"
            x, y = (landmarks[f"{prefix}_{axis}"] for axis in ("x", "y"))
            visible = landmarks[f"{prefix}_visibility"] >= 0.55 and 0 <= x <= 1 and 0 <= y <= 1
            points.append((round(x * width), round(y * height)) if visible else None)
        for a, b in zip(points, points[1:]):
            if a is not None and b is not None:
                cv2.line(pixels, a, b, line_color, thickness, cv2.LINE_AA)
        for point in points:
            if point is not None:
                cv2.circle(pixels, point, thickness + 1, line_color, -1, cv2.LINE_AA)
    return pixels


def render(display, name, video, pose, stride, fps, frames, destination):
    width, height, gap = 365, 445, 10
    board = Image.new("RGB", (4 * width + 5 * gap, height + 200), "#0f141c")
    draw = ImageDraw.Draw(board)
    draw.text((20, 17), f"{name} · Riglet 미세조정 TCN 4단계 예측", font=display.font(32), fill="#f5f7fa")
    draw.text((20, 63), f"보폭 {stride.stride_id} · 약 {fps:.1f} fps · 색 선은 추적 다리, 회색 선은 반대 다리", font=display.font(20), fill="#bdc9d8")
    capture = cv2.VideoCapture(str(video))
    original_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        x0, y0, x1, y1 = display.crop_box(pose, list(frames.values()), original_width, original_height)
        for stage, frame in frames.items():
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read {name} frame {frame}")
            side = display.display_module.stitched_display_side(pose, int(stride.detected_start_frame_60fps), stride.side, frame)
            color = display.COLORS[stage]
            overlay = draw_legs(pixels, pose.iloc[frame], side, tuple(reversed(color)))
            scene = Image.fromarray(cv2.cvtColor(overlay[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            scene.thumbnail((width, height), Image.Resampling.LANCZOS)
            x = gap + (stage - 1) * (width + gap)
            board.paste(scene, (x + (width - scene.width) // 2, 102 + (height - scene.height) // 2))
            english, korean = display.STAGES[stage]
            draw.text((x + 10, 553), f"{stage}  {english} · {korean}", font=display.font(23), fill=color)
            draw.text((x + 10, 585), f"프레임 {frame} · {frame / fps:.3f}초", font=display.font(18), fill="#e0e8f0")
        board.save(destination, optimize=True)
    finally:
        capture.release()


def main() -> None:
    torch.set_num_threads(4)
    previous = load_module("previous_user_inference", "case_studies/user_test3_frozen_ml_dl_20261115/run_frozen_models.py")
    display = load_module("previous_storyboard", "case_studies/test2_test3_landing_one_frame_four_stage_20261115/render_predictions.py")
    header = torch.load(TWENTE, map_location="cpu", weights_only=True)
    freeze = json.loads((RIGLET / "FREEZE.json").read_text())
    if previous.sha256(TWENTE) != freeze["source_models"][TWENTE.name]:
        raise RuntimeError("Parent TCN checkpoint changed")
    if previous.sha256(RIGLET / "riglet_tcn.pt") != freeze["artifacts"][0]:
        raise RuntimeError("Riglet TCN checkpoint changed")
    ridge = joblib.load(RIDGE)
    weights = np.array(json.loads(HYBRID.read_text())["classwise_tcn_weights"])
    previous_report = json.loads((display.CASE / "reports/TEST2_TEST3_PREDICTION_REPORT.json").read_text())
    report = {"f1": None, "ground_truth": None, "fine_tuned_on_user_video": False, "videos": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in display.VIDEO_SPECS.items():
        previous.VIDEO, previous.POSE_PATH = spec["video"], spec["pose"]
        pose, strides, fps = previous.prepare()
        x = previous.temporal_sequences(pose, strides, header["feature_names"], 64, 0.12, fps)
        normalized = (x - header["normalization_mean"].numpy()) / header["normalization_std"].numpy()
        model = previous.base.tcn.RunScopeTCN(header["input_features"]).eval()
        outputs = {}
        for key, state in (("twente_tcn", header["model_state_dict"]),
                           ("riglet_transfer_tcn", torch.load(RIGLET / "riglet_tcn.pt", map_location="cpu", weights_only=True))):
            model.load_state_dict(state)
            with torch.inference_mode():
                probability = torch.softmax(model(torch.from_numpy(normalized)), dim=-1).numpy()
            outputs[key] = previous.base.decode_probabilities(probability)
            if key == "twente_tcn":
                features = previous.base.boundary_features(pose, strides, previous.ASSUMED_SPEED_M_S)
                boundaries = ridge["model"].predict(features[ridge["feature_names"]].to_numpy())
                boundary_probability = previous.base.boundary_probabilities(strides, boundaries, 64)
                outputs["twente_hybrid"] = previous.base.decode_probabilities(probability * weights + boundary_probability * (1.0 - weights))
        records = []
        for i, stride in enumerate(strides.itertuples(index=False)):
            for key, output in outputs.items():
                frames, phases = frame_stages(output[i], stride, fps, len(pose))
                records.extend({"stride": stride.stride_id, "side": stride.side, "model": key,
                                "frame": int(frame), "time_s": frame / fps, "phase": int(phase)}
                               for frame, phase in zip(frames, phases))
        pd.DataFrame(records).to_csv(OUT / f"{name}_per_frame.csv", index=False)
        preferred = previous_report["videos"][name]["representative_stride"]
        order = strides.assign(preferred=strides.stride_id.eq(preferred)).sort_values(
            ["preferred", "mean_tracked_foot_visibility", "track_jump_mean_of_joint_max"], ascending=[False, False, True]
        )
        for i in order.index:
            row = strides.iloc[i]
            frames = representative_frames(outputs["riglet_transfer_tcn"][i], row, fps, len(pose))
            if frames:
                break
        else:
            raise RuntimeError(f"No visually representable 4-stage stride in {name}")
        board = OUT / f"{name}_riglet_transfer_four_stage.png"
        render(display, name, spec["video"], pose, row, fps, frames, board)
        report["videos"][name] = {
            "fps": fps,
            "detected_strides": len(strides),
            "pose_frames": len(pose),
            "representative_stride": row.stride_id,
            "representative_frames": {key: representative_frames(values[i], row, fps, len(pose)) for key, values in outputs.items()},
            "board": board.name,
        }
    (OUT / "INFERENCE_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
