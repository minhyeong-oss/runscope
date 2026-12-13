from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "case_studies/test2_test3_landing_one_frame_four_stage_20261115"
LANDING_MODEL = ROOT / "experiments/landing_event_v3/artifacts/ridge_alpha1000.joblib"
LANDING_FREEZE = ROOT / "experiments/landing_event_v3/artifacts/FROZEN_SELECTION.json"
FEATURE_SOURCE = ROOT / "experiments/temporal_tcn_v1/src/prepare_sequences.py"
DISPLAY_SOURCE = ROOT / "case_studies/quintic_300fps_shadow_test/run_shadow_inference.py"
FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
STAGES = {
    1: ("LANDING", "착지"),
    2: ("BRAKING", "제동"),
    3: ("PROPULSION", "추진"),
    4: ("RECOVERY", "회복"),
}
COLORS = {
    1: (255, 207, 63),
    2: (255, 91, 100),
    3: (50, 215, 119),
    4: (72, 157, 255),
}
VIDEO_SPECS = {
    "test2": {
        "video": Path("local_inputs/test2.MOV"),
        "pose": ROOT
        / "case_studies/user_test2_frozen_ml_dl_20261115/artifacts/pose/test2_mediapipe_33_landmarks.csv",
        "inference": ROOT / "case_studies/user_test2_frozen_ml_dl_20261115/reports",
    },
    "test3": {
        "video": Path("local_inputs/test3.MOV"),
        "pose": ROOT
        / "case_studies/user_test3_frozen_ml_dl_20261115/artifacts/pose/test3_mediapipe_33_landmarks.csv",
        "inference": ROOT / "case_studies/user_test3_frozen_ml_dl_20261115/reports",
    },
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


features_module = load_module("user_video_features", FEATURE_SOURCE)
display_module = load_module("user_video_display", DISPLAY_SOURCE)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size)


def prepare_pose(path: Path, fps: float) -> pd.DataFrame:
    pose = pd.read_csv(path)
    pose["fps"] = fps
    pose["source_time_s"] = pose["time_s"]
    landmark_columns = [
        column
        for column in pose.columns
        if column.endswith(("_x", "_y", "_z", "_visibility", "_presence"))
    ]
    pose[landmark_columns] = pose[landmark_columns].interpolate(limit_direction="both")
    return pose


def landing_predictions(
    pose: pd.DataFrame,
    strides: pd.DataFrame,
    artifact: dict,
    fps: float,
) -> pd.DataFrame:
    feature_names = list(artifact["feature_names"])
    signals_by_side = {
        side: features_module.trial_features(pose, side)[0]
        for side in ("left", "right")
    }
    source_time = pose["source_time_s"].to_numpy(dtype=float)
    row_positions = np.arange(len(pose), dtype=float)
    sequences = []
    sample_times_by_stride = []
    for stride in strides.itertuples(index=False):
        detected_start = float(stride.detected_start_source_time_s)
        sample_times = detected_start - 0.19 + np.linspace(0.0, 0.48, 64)
        positions = np.interp(sample_times, source_time, row_positions)
        signals = signals_by_side[str(stride.side)]
        sequences.append(
            np.column_stack(
                [features_module.resample(signals[name], positions) for name in feature_names]
            ).astype(np.float32)
        )
        sample_times_by_stride.append(sample_times)
    x = np.stack(sequences)
    x_flat = x[:, ::4].reshape(len(x), -1)
    onset_indices = np.clip(
        np.rint(artifact["model"].predict(x_flat)), 0, 63
    ).astype(int)
    rows = []
    for stride, onset, sample_times in zip(
        strides.itertuples(index=False), onset_indices, sample_times_by_stride
    ):
        predicted_time = float(sample_times[onset])
        center_frame = int(round(predicted_time * fps))
        rows.append(
            {
                "stride_id": str(stride.stride_id),
                "side": str(stride.side),
                "predicted_landing_sequence_index": int(onset),
                "predicted_landing_time_s": predicted_time,
                "predicted_landing_center_frame": center_frame,
                "landing_candidate_frame_minus_1": max(0, center_frame - 1),
                "landing_candidate_frame_plus_1": center_frame + 1,
                "one_frame_tolerance_ms": 1000.0 / fps,
            }
        )
    return pd.DataFrame(rows)


def representative_stage_frames(
    stride_id: str,
    landing: pd.DataFrame,
    frame_predictions: pd.DataFrame,
) -> dict[int, int]:
    landing_row = landing[landing["stride_id"] == stride_id]
    if len(landing_row) != 1:
        raise RuntimeError(f"Missing landing prediction for {stride_id}")
    result = {1: int(landing_row["predicted_landing_center_frame"].iloc[0])}
    hybrid = frame_predictions[
        (frame_predictions["stride_id"] == stride_id)
        & (frame_predictions["model"] == "hybrid")
    ].sort_values("source_frame")
    for stage in (2, 3, 4):
        rows = hybrid[hybrid["predicted_stage"] == stage]
        if rows.empty:
            raise RuntimeError(f"Hybrid output lacks stage {stage} for {stride_id}")
        result[stage] = int(rows["source_frame"].iloc[len(rows) // 2])
    return result


def crop_box(pose: pd.DataFrame, frames: list[int], width: int, height: int):
    joints = [
        "nose",
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
        "left_heel",
        "right_heel",
        "left_foot_index",
        "right_foot_index",
    ]
    rows = pose.iloc[
        sorted(
            {
                index
                for frame in frames
                for index in range(max(0, frame - 2), min(len(pose), frame + 3))
            }
        )
    ]
    xs, ys = [], []
    for joint in joints:
        visibility_name = f"{joint}_visibility"
        valid = rows[visibility_name] >= 0.20 if visibility_name in rows else np.ones(len(rows), dtype=bool)
        xs.extend(rows.loc[valid, f"{joint}_x"].dropna().tolist())
        ys.extend(rows.loc[valid, f"{joint}_y"].dropna().tolist())
    if not xs or not ys:
        return 0, 0, width, height
    return (
        max(0, int((min(xs) - 0.05) * width)),
        max(0, int((min(ys) - 0.05) * height)),
        min(width, int((max(xs) + 0.05) * width)),
        min(height, int((max(ys) + 0.07) * height)),
    )


def render_board(
    name: str,
    video_path: Path,
    pose: pd.DataFrame,
    strides: pd.DataFrame,
    landing: pd.DataFrame,
    stage_frames: dict[int, int],
    representative_stride: str,
    fps: float,
    output_dir: Path,
) -> tuple[Path, list[dict]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = strides[strides["stride_id"] == representative_stride].iloc[0]
    anchor = int(stride["detected_start_frame_60fps"])
    tracked_side = str(stride["side"])
    frames = [max(0, min(frame_count - 1, value)) for value in stage_frames.values()]
    crop = crop_box(pose, frames, width, height)
    x0, y0, x1, y1 = crop
    card_width, image_height, text_height = 440, 570, 220
    cards = []
    manifest = []
    landing_row = landing[landing["stride_id"] == representative_stride].iloc[0]
    for stage in (1, 2, 3, 4):
        frame_index = max(0, min(frame_count - 1, int(stage_frames[stage])))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read {name} frame {frame_index}")
        source_time = frame_index / fps
        display_side = display_module.stitched_display_side(
            pose, anchor, tracked_side, frame_index
        )
        color_rgb = COLORS[stage]
        color_bgr = tuple(reversed(color_rgb))
        drawn = display_module.draw_pose(frame, pose, source_time, display_side, color_bgr)
        drawn_rgb = cv2.cvtColor(drawn[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        scene = Image.fromarray(drawn_rgb).convert("RGB")
        scene.thumbnail((card_width, image_height), Image.Resampling.LANCZOS)
        fitted = Image.new("RGB", (card_width, image_height), (8, 12, 17))
        fitted.paste(scene, ((card_width - scene.width) // 2, (image_height - scene.height) // 2))
        card = Image.new("RGB", (card_width, image_height + text_height), (17, 22, 29))
        card.paste(fitted, (0, 0))
        draw = ImageDraw.Draw(card)
        draw.rectangle((0, 0, card.width - 1, card.height - 1), outline=color_rgb, width=7)
        english, korean = STAGES[stage]
        draw.text((18, image_height + 16), f"{stage}. {english} · {korean}", font=font(27), fill=color_rgb)
        draw.text((18, image_height + 59), f"예측 frame {frame_index} · {source_time:.3f}s", font=font(21), fill=(242, 245, 247))
        if stage == 1:
            minus = int(landing_row["landing_candidate_frame_minus_1"])
            plus = int(landing_row["landing_candidate_frame_plus_1"])
            draw.text((18, image_height + 96), f"Landing 후보: frame {minus}–{plus} (±1)", font=font(21), fill=color_rgb)
            draw.text((18, image_height + 132), "중앙 프레임을 출력하고 앞뒤 1프레임을 허용", font=font(18), fill=(180, 188, 198))
        else:
            draw.text((18, image_height + 96), "Hybrid 4단계 모델의 구간 대표 프레임", font=font(19), fill=(180, 188, 198))
        draw.text((18, image_height + 177), "정답 없음 · 예측 결과 · F1 계산 안 함", font=font(18), fill=(151, 160, 174))
        cards.append(card)
        image_path = output_dir / f"{name}_stage_{stage}_{english.lower()}.png"
        card.save(image_path, optimize=True)
        manifest.append(
            {
                "stage": stage,
                "stage_name": english.lower(),
                "frame": frame_index,
                "source_time_s": source_time,
                "display_side": display_side,
                "image": str(image_path),
                "landing_candidate_range": [
                    int(landing_row["landing_candidate_frame_minus_1"]),
                    int(landing_row["landing_candidate_frame_plus_1"]),
                ]
                if stage == 1
                else None,
            }
        )
    capture.release()

    header_height = 180
    board = Image.new("RGB", (card_width * 4, header_height + cards[0].height), (8, 12, 17))
    draw = ImageDraw.Draw(board)
    draw.text((28, 22), f"RunScope · {name} 동결 모델 4단계 예측", font=font(38), fill=(242, 245, 247))
    draw.text((28, 74), f"대표 보폭 {representative_stride} · Landing만 ±1프레임 · test 재학습 없음", font=font(24), fill=(180, 188, 198))
    draw.text((28, 118), "힘판/수동 정답이 없어 이 영상의 F1은 계산하지 않음", font=font(22), fill=(255, 188, 77))
    for index, card in enumerate(cards):
        board.paste(card, (index * card_width, header_height))
    board_path = output_dir / f"{name}_four_stage_prediction_board.png"
    board.save(board_path, optimize=True)
    return board_path, manifest


def process_video(name: str, spec: dict, artifact: dict) -> dict:
    output_dir = CASE / "reports" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(spec["video"])
    inference = Path(spec["inference"])
    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    pose = prepare_pose(Path(spec["pose"]), fps)
    strides = pd.read_csv(inference / "detected_strides.csv")
    frame_predictions = pd.read_csv(inference / "per_stride_frame_predictions.csv")
    inference_report = json.loads(
        (inference / "FROZEN_MODEL_EXTERNAL_INFERENCE_REPORT.json").read_text(
            encoding="utf-8"
        )
    )
    landing = landing_predictions(pose, strides, artifact, fps)
    landing_path = output_dir / f"{name}_landing_predictions.csv"
    landing.to_csv(landing_path, index=False, encoding="utf-8-sig")
    representative_stride = str(inference_report["representative_stride"]["stride_id"])
    stage_frames = representative_stage_frames(
        representative_stride, landing, frame_predictions
    )
    board, images = render_board(
        name,
        video_path,
        pose,
        strides,
        landing,
        stage_frames,
        representative_stride,
        fps,
        output_dir,
    )
    return {
        "video": str(video_path),
        "sha256": sha256(video_path),
        "fps": fps,
        "frame_count": frame_count,
        "detected_strides": int(len(strides)),
        "representative_stride": representative_stride,
        "landing_one_frame_tolerance_ms": 1000.0 / fps,
        "ground_truth_available": False,
        "f1": None,
        "retraining_performed": False,
        "landing_predictions": str(landing_path),
        "board": str(board),
        "stage_images": images,
    }


def main() -> None:
    freeze = json.loads(LANDING_FREEZE.read_text(encoding="utf-8"))
    if freeze["selected_candidate"] != "ridge_alpha1000":
        raise RuntimeError("Unexpected landing model selection")
    if sha256(LANDING_MODEL) != freeze["selected_artifact_sha256"]:
        raise RuntimeError("Landing model hash mismatch")
    artifact = joblib.load(LANDING_MODEL)
    outputs = {
        name: process_video(name, spec, artifact)
        for name, spec in VIDEO_SPECS.items()
    }
    report = {
        "status": "TEST2_TEST3_FROZEN_FOUR_STAGE_PREDICTION_COMPLETE",
        "landing_model": str(LANDING_MODEL),
        "landing_model_sha256": sha256(LANDING_MODEL),
        "landing_policy": (
            "Predicted landing center frame with a ±1 native-frame uncertainty display."
        ),
        "other_stage_policy": (
            "Representative braking, propulsion, and recovery frames from the frozen hybrid model."
        ),
        "test_videos_used_for_training": False,
        "ground_truth_available": False,
        "f1_calculated": False,
        "videos": outputs,
    }
    report_path = CASE / "reports/TEST2_TEST3_PREDICTION_REPORT.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "videos": outputs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
