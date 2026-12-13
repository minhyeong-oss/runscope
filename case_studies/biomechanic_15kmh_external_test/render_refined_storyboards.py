from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


PHASE_NAMES = {1: "1 LANDING", 2: "2 BRAKING", 3: "3 PROPULSION", 4: "4 RECOVERY"}
PHASE_COLORS = {
    1: (30, 205, 245),
    2: (70, 70, 225),
    3: (75, 185, 85),
    4: (215, 130, 55),
}
LEG_JOINTS = ("hip", "knee", "ankle", "heel", "foot_index")
CHAIN_SEGMENTS = (
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("ankle", "foot_index"),
)


def smooth_landmarks(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    coordinate_columns = [
        column for column in result.columns
        if column.endswith("_x") or column.endswith("_y")
    ]
    result[coordinate_columns] = (
        result[coordinate_columns]
        .interpolate(limit_direction="both")
        .rolling(5, center=True, min_periods=1)
        .median()
    )
    return result


def leg_vector(row: pd.Series, side: str) -> np.ndarray:
    return np.asarray(
        [value for joint in LEG_JOINTS for value in (row[f"{side}_{joint}_x"], row[f"{side}_{joint}_y"])],
        dtype=float,
    )


def physical_leg_labels(
    landmarks: pd.DataFrame,
    anchor_frame: int,
    target_frame: int,
    facing: str,
) -> tuple[str, str]:
    """Track the contact leg across occasional MediaPipe left/right label swaps."""
    anchor = landmarks.iloc[anchor_frame]
    direction = 1.0 if facing == "right" else -1.0
    anchor_active = max(
        ("left", "right"),
        key=lambda side: direction * float(anchor[f"{side}_heel_x"]),
    )
    anchor_opposite = "right" if anchor_active == "left" else "left"
    active_label, opposite_label = anchor_active, anchor_opposite
    active_vector = leg_vector(anchor, active_label)
    opposite_vector = leg_vector(anchor, opposite_label)
    step = 1 if target_frame >= anchor_frame else -1
    for frame_index in range(anchor_frame + step, target_frame + step, step):
        row = landmarks.iloc[frame_index]
        left_vector = leg_vector(row, "left")
        right_vector = leg_vector(row, "right")
        same_cost = np.linalg.norm(active_vector - left_vector) + np.linalg.norm(opposite_vector - right_vector)
        swap_cost = np.linalg.norm(active_vector - right_vector) + np.linalg.norm(opposite_vector - left_vector)
        if same_cost <= swap_cost:
            active_label, opposite_label = "left", "right"
            active_vector, opposite_vector = left_vector, right_vector
        else:
            active_label, opposite_label = "right", "left"
            active_vector, opposite_vector = right_vector, left_vector
    return active_label, opposite_label


def runner_crop(
    landmarks: pd.DataFrame,
    start: int,
    end: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    names = (
        "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
        "left_foot_index", "right_foot_index",
    )
    section = landmarks.iloc[start:end]
    xs = [float(value) for name in names for value in section[f"{name}_x"].dropna()]
    ys = [float(value) for name in names for value in section[f"{name}_y"].dropna()]
    x0 = max(0, int((min(xs) - 0.055) * width))
    x1 = min(width, int((max(xs) + 0.055) * width))
    y0 = max(0, int((min(ys) - 0.045) * height))
    y1 = min(height, int((max(ys) + 0.045) * height))
    return x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)


def draw_leg(
    frame: np.ndarray,
    row: pd.Series,
    side: str,
    color: tuple[int, int, int],
    thickness: int,
    minimum_visibility: float,
) -> tuple[int, int]:
    height, width = frame.shape[:2]
    drawn = 0
    skipped = 0
    for first_joint, second_joint in CHAIN_SEGMENTS:
        first = f"{side}_{first_joint}"
        second = f"{side}_{second_joint}"
        visibility = min(float(row[f"{first}_visibility"]), float(row[f"{second}_visibility"]))
        if visibility < minimum_visibility:
            skipped += 1
            continue
        p1 = (
            int(np.clip(float(row[f"{first}_x"]), 0.0, 1.0) * width),
            int(np.clip(float(row[f"{first}_y"]), 0.0, 1.0) * height),
        )
        p2 = (
            int(np.clip(float(row[f"{second}_x"]), 0.0, 1.0) * width),
            int(np.clip(float(row[f"{second}_y"]), 0.0, 1.0) * height),
        )
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
        cv2.circle(frame, p1, thickness + 2, color, -1, cv2.LINE_AA)
        cv2.circle(frame, p2, thickness + 2, color, -1, cv2.LINE_AA)
        drawn += 1
    return drawn, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Render corrected four-stage MediaPipe storyboards")
    parser.add_argument("source_video", type=Path)
    parser.add_argument("mediapipe_landmarks", type=Path)
    parser.add_argument("phase_summary", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--facing", choices=("left", "right"), default="right")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(args.source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.source_video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    landmarks = smooth_landmarks(pd.read_csv(args.mediapipe_landmarks))
    summary = pd.read_csv(args.phase_summary)
    index_rows: list[dict] = []

    for _, stride in summary.iterrows():
        stride_id = str(stride["stride_id"])
        anatomical_side = str(stride["anatomical_side_in_this_clip"])
        start = int(stride["start_frame_inclusive"])
        end = int(stride["end_frame_exclusive"])
        report = json.loads(Path(str(stride["report_json"])).read_text(encoding="utf-8"))
        crop_x0, crop_y0, crop_x1, crop_y1 = runner_crop(landmarks, start, end, width, height)
        crop_width, crop_height = crop_x1 - crop_x0, crop_y1 - crop_y0
        phase_frames: list[tuple[int, int]] = []
        for phase_range in report["phase_ranges"]:
            midpoint_ms = (float(phase_range["start_ms"]) + float(phase_range["end_ms"])) / 2.0
            frame_index = min(end - 1, start + int(round(midpoint_ms / 1000.0 * fps)))
            phase_frames.append((int(phase_range["phase_label"]), frame_index))
        anchor_frame = phase_frames[0][1]

        images: list[Image.Image] = []
        display_rows: list[dict] = []
        for phase, frame_index in phase_frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {frame_index}")
            active_side, opposite_side = physical_leg_labels(
                landmarks, anchor_frame, frame_index, args.facing
            )
            row = landmarks.iloc[frame_index]
            gray_drawn, gray_skipped = draw_leg(
                frame, row, opposite_side, (205, 205, 205), 3, 0.70
            )
            active_drawn, active_skipped = draw_leg(
                frame, row, active_side, PHASE_COLORS[phase], 6, 0.70
            )
            frame = frame[crop_y0:crop_y1, crop_x0:crop_x1]
            cv2.rectangle(frame, (0, 0), (crop_width, min(76, crop_height)), (18, 18, 18), -1)
            cv2.putText(
                frame, f"{anatomical_side.upper()} FOOT - {PHASE_NAMES[phase]}",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, PHASE_COLORS[phase], 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame, f"{stride_id} / MediaPipe heel+toe / visibility gate 0.70",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (225, 225, 225), 1, cv2.LINE_AA,
            )
            images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            display_rows.append({
                "stride_id": stride_id,
                "phase": phase,
                "frame_index": frame_index,
                "active_mediapipe_side": active_side,
                "opposite_mediapipe_side": opposite_side,
                "active_segments_drawn": active_drawn,
                "active_segments_skipped": active_skipped,
                "opposite_segments_drawn": gray_drawn,
                "opposite_segments_skipped": gray_skipped,
            })

        board = Image.new("RGB", (crop_width * 2, crop_height * 2), "white")
        for index, image in enumerate(images):
            board.paste(image, ((index % 2) * crop_width, (index // 2) * crop_height))
        base = f"{stride_id}_{anatomical_side}_frames_{start}_{end}_refined"
        board_path = args.output_dir / f"{base}_four_stage_board.jpg"
        gif_path = args.output_dir / f"{base}_four_stage.gif"
        board.save(board_path, quality=94)
        images[0].save(
            gif_path, save_all=True, append_images=images[1:],
            duration=[800, 1100, 900, 1200], loop=0,
        )
        for display_row in display_rows:
            display_row.update({
                "storyboard_jpg": str(board_path),
                "four_stage_gif": str(gif_path),
            })
            index_rows.append(display_row)

    capture.release()
    index = pd.DataFrame(index_rows)
    index_path = args.output_dir / "refined_four_stage_scene_index.csv"
    index.to_csv(index_path, index=False, encoding="utf-8-sig")
    board_paths = index.drop_duplicates("stride_id")["storyboard_jpg"].tolist()
    cell_width, cell_height, columns = 320, 460, 3
    rows = (len(board_paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), (24, 24, 24))
    for board_index, board_path in enumerate(board_paths):
        image = Image.open(board_path).convert("RGB")
        thumbnail = ImageOps.contain(image, (cell_width - 12, cell_height - 12))
        x = (board_index % columns) * cell_width + (cell_width - thumbnail.width) // 2
        y = (board_index // columns) * cell_height + (cell_height - thumbnail.height) // 2
        sheet.paste(thumbnail, (x, y))
    contact_sheet_path = args.output_dir / "refined_all_strides_contact_sheet.jpg"
    sheet.save(contact_sheet_path, quality=92)
    print(json.dumps({
        "strides_rendered": len(board_paths),
        "index_csv": str(index_path),
        "contact_sheet": str(contact_sheet_path),
    }, indent=2))


if __name__ == "__main__":
    main()
