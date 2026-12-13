from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks, savgol_filter


ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = Path(__file__).resolve().parent
RAW_VIDEO = Path("local_inputs/test3.MOV")
POSE_VIDEO = Path("local_inputs/test3_pose.mp4")
LANDMARKS = CASE_DIR / "test3_yolo_landmarks.csv"

NOMINAL_SPEED_M_S = 2.25
TRACKED_POSE_SIDE = "left"

# Frozen 2.2 m/s temporal-prior-v2 boundaries used by the existing pipeline.
LANDING_END = 0.038461538461538464
PROPULSION_START = 0.25807525807525805
RECOVERY_START = 0.4430379746835443

STAGES = {
    1: ("LANDING", "착지", (34, 205, 245)),
    2: ("BRAKING", "제동", (78, 76, 240)),
    3: ("PROPULSION", "추진", (112, 214, 41)),
    4: ("RECOVERY", "회복", (245, 139, 58)),
}

CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


def robust_z(values: np.ndarray) -> np.ndarray:
    center = float(np.nanmedian(values))
    scale = float(np.nanpercentile(values, 75) - np.nanpercentile(values, 25))
    return (values - center) / max(scale, 1e-6)


def detect_contacts(landmarks: pd.DataFrame, fps: float) -> tuple[np.ndarray, np.ndarray]:
    side = TRACKED_POSE_SIDE
    forward_position = (
        landmarks[f"{side}_hip_x"].to_numpy()
        - landmarks[f"{side}_ankle_x"].to_numpy()
    )
    low_position = landmarks[f"{side}_ankle_y"].to_numpy()
    raw_score = robust_z(forward_position) + 0.7 * robust_z(low_position)
    window = 11 if len(raw_score) >= 11 else max(3, len(raw_score) // 2 * 2 + 1)
    smooth_score = savgol_filter(raw_score, window, 2)
    contacts, _ = find_peaks(
        smooth_score,
        distance=max(12, int(round(fps * 0.45))),
        prominence=0.55,
    )
    if len(contacts) < 5:
        raise RuntimeError(f"Only {len(contacts)} contact candidates were detected")
    intervals = np.diff(contacts)
    median_interval = float(np.median(intervals))
    good = np.ones(len(contacts), dtype=bool)
    for index in range(1, len(contacts) - 1):
        previous = contacts[index] - contacts[index - 1]
        following = contacts[index + 1] - contacts[index]
        if previous < 0.70 * median_interval and following < 0.70 * median_interval:
            good[index] = False
    contacts = contacts[good]
    return contacts, smooth_score


def stage_from_fraction(fraction: float) -> int:
    if fraction < LANDING_END:
        return 1
    if fraction < PROPULSION_START:
        return 2
    if fraction < RECOVERY_START:
        return 3
    return 4


def build_timeline(
    frame_count: int, fps: float, contacts: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    median_interval = int(round(float(np.median(np.diff(contacts)))))
    extended = contacts.astype(int).tolist()
    while extended[0] > 0:
        extended.insert(0, extended[0] - median_interval)
    while extended[-1] <= frame_count - 1:
        extended.append(extended[-1] + median_interval)
    extended_array = np.asarray(extended, dtype=int)

    rows = []
    first_detected = int(contacts[0])
    last_detected = int(contacts[-1])
    for frame_index in range(frame_count):
        cycle_position = int(np.searchsorted(extended_array, frame_index, side="right") - 1)
        cycle_position = max(0, min(cycle_position, len(extended_array) - 2))
        cycle_start = int(extended_array[cycle_position])
        cycle_end = int(extended_array[cycle_position + 1])
        fraction = (frame_index - cycle_start) / max(1, cycle_end - cycle_start)
        stage = stage_from_fraction(float(fraction))
        edge_extrapolated = cycle_start < first_detected or cycle_end > last_detected
        rows.append(
            {
                "frame_index": frame_index,
                "time_s": frame_index / fps,
                "cycle_index": cycle_position,
                "cycle_start_frame": cycle_start,
                "cycle_end_frame_exclusive": cycle_end,
                "cycle_fraction": float(fraction),
                "predicted_stage": stage,
                "stage_name": STAGES[stage][0].lower(),
                "stage_name_ko": STAGES[stage][1],
                "tracked_pose_side": TRACKED_POSE_SIDE,
                "phase_source": (
                    "edge_extrapolated_temporal_prior"
                    if edge_extrapolated
                    else "detected_contact_temporal_prior"
                ),
                "ground_truth_available": False,
            }
        )
    return pd.DataFrame(rows), extended_array


def landmark_point(row: pd.Series, joint: str, width: int, height: int) -> tuple[int, int]:
    return (
        int(float(row[f"{joint}_x"]) * width),
        int(float(row[f"{joint}_y"]) * height),
    )


def draw_pose(frame: np.ndarray, row: pd.Series, color: tuple[int, int, int]) -> None:
    height, width = frame.shape[:2]
    for first, second in CONNECTIONS:
        if float(row[f"{first}_confidence"]) < 0.25 or float(row[f"{second}_confidence"]) < 0.25:
            continue
        cv2.line(
            frame,
            landmark_point(row, first, width, height),
            landmark_point(row, second, width, height),
            (215, 215, 215),
            3,
            cv2.LINE_AA,
        )
    active = [
        f"{TRACKED_POSE_SIDE}_shoulder",
        f"{TRACKED_POSE_SIDE}_hip",
        f"{TRACKED_POSE_SIDE}_knee",
        f"{TRACKED_POSE_SIDE}_ankle",
    ]
    for first, second in zip(active, active[1:]):
        if float(row[f"{first}_confidence"]) < 0.25 or float(row[f"{second}_confidence"]) < 0.25:
            continue
        first_point = landmark_point(row, first, width, height)
        second_point = landmark_point(row, second, width, height)
        cv2.line(frame, first_point, second_point, color, 9, cv2.LINE_AA)
        cv2.circle(frame, first_point, 8, color, -1, cv2.LINE_AA)
        cv2.circle(frame, second_point, 8, color, -1, cv2.LINE_AA)


def draw_phase_panel(frame: np.ndarray, timeline_row: pd.Series) -> None:
    height, width = frame.shape[:2]
    stage = int(timeline_row["predicted_stage"])
    stage_name, _, color = STAGES[stage]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 150), (8, 12, 18), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.putText(
        frame,
        f"RUNSCOPE  ALL-FRAME  |  {stage}. {stage_name}",
        (28, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        3,
        cv2.LINE_AA,
    )
    source_label = (
        "EDGE EXTRAPOLATED"
        if str(timeline_row["phase_source"]).startswith("edge")
        else "CONTACT-CYCLE PRIOR"
    )
    cv2.putText(
        frame,
        f"frame {int(timeline_row['frame_index']):04d}  |  "
        f"cycle {int(timeline_row['cycle_index']):02d}  |  "
        f"progress {float(timeline_row['cycle_fraction']) * 100:05.1f}%  |  {source_label}",
        (28, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (232, 236, 242),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Non-motorized treadmill | nominal 2.25 m/s prior | no force truth",
        (28, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 178, 190),
        1,
        cv2.LINE_AA,
    )

    bar_y0, bar_y1 = height - 38, height - 13
    boundaries = [0.0, LANDING_END, PROPULSION_START, RECOVERY_START, 1.0]
    for stage_id in range(1, 5):
        x0 = int(boundaries[stage_id - 1] * width)
        x1 = int(boundaries[stage_id] * width)
        cv2.rectangle(frame, (x0, bar_y0), (x1, bar_y1), STAGES[stage_id][2], -1)
    marker_x = int(float(timeline_row["cycle_fraction"]) * (width - 1))
    cv2.line(frame, (marker_x, bar_y0 - 10), (marker_x, bar_y1 + 4), (255, 255, 255), 4)


def render_video(
    input_path: Path,
    output_path: Path,
    timeline: pd.DataFrame,
    landmarks: pd.DataFrame,
    include_new_pose: bool,
) -> dict[str, float | int | str]:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    frames_written = 0
    while frames_written < len(timeline):
        ok, frame = cap.read()
        if not ok:
            break
        timeline_row = timeline.iloc[frames_written]
        stage = int(timeline_row["predicted_stage"])
        if include_new_pose:
            draw_pose(frame, landmarks.iloc[frames_written], STAGES[stage][2])
        draw_phase_panel(frame, timeline_row)
        writer.write(frame)
        frames_written += 1
    writer.release()
    cap.release()
    return {
        "input": str(input_path),
        "output": str(output_path),
        "frames_written": frames_written,
        "fps": fps,
        "width": width,
        "height": height,
    }


def render_board(
    timeline: pd.DataFrame,
    landmarks: pd.DataFrame,
    contacts: np.ndarray,
) -> tuple[Path, list[dict[str, int | float | str]]]:
    representative_start = int(contacts[len(contacts) // 2])
    next_start = int(contacts[len(contacts) // 2 + 1])
    duration = next_start - representative_start
    stage_fractions = {
        1: 0.0,
        2: (LANDING_END + PROPULSION_START) / 2,
        3: (PROPULSION_START + RECOVERY_START) / 2,
        4: (RECOVERY_START + 1.0) / 2,
    }
    selected = {
        stage: min(len(timeline) - 1, representative_start + int(round(fraction * duration)))
        for stage, fraction in stage_fractions.items()
    }

    cap = cv2.VideoCapture(str(RAW_VIDEO))
    cards: list[Image.Image] = []
    manifest: list[dict[str, int | float | str]] = []
    font_path = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
    title_font = ImageFont.truetype(font_path, 29)
    status_font = ImageFont.truetype(font_path, 21)
    small_font = ImageFont.truetype(font_path, 17)
    for stage, frame_index in selected.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read representative frame {frame_index}")
        draw_pose(frame, landmarks.iloc[frame_index], STAGES[stage][2])
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image.thumbnail((390, 690), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (410, 820), (16, 21, 28))
        card.paste(image, ((410 - image.width) // 2, 10))
        draw = ImageDraw.Draw(card)
        english, korean, bgr = STAGES[stage]
        rgb = (bgr[2], bgr[1], bgr[0])
        text_y = 710
        draw.text(
            (16, text_y),
            f"{stage}. {english} · {korean}",
            font=title_font,
            fill=rgb,
        )
        draw.text(
            (16, text_y + 43),
            f"frame {frame_index} · {frame_index / 30.1107:.2f}s",
            font=status_font,
            fill=(240, 243, 247),
        )
        draw.text(
            (16, text_y + 78),
            "연속 접촉열 + 2.25 m/s 시간 prior",
            font=small_font,
            fill=(165, 174, 187),
        )
        cards.append(card)
        manifest.append(
            {
                "stage": stage,
                "stage_name": english.lower(),
                "frame_index": frame_index,
                "time_s": frame_index / 30.11070110701107,
            }
        )
    cap.release()

    board = Image.new("RGB", (410 * 4, 955), (7, 11, 16))
    draw = ImageDraw.Draw(board)
    header_font = ImageFont.truetype(font_path, 36)
    subtitle_font = ImageFont.truetype(font_path, 21)
    draw.text(
        (24, 20),
        "RunScope · test3 무동력 트레드밀 4단계",
        font=header_font,
        fill=(244, 246, 249),
    )
    draw.text(
        (24, 72),
        "1,017개 전 프레임 분류 · 힘판 정답 없음 · 속도 2.25 m/s 가정",
        font=subtitle_font,
        fill=(170, 179, 191),
    )
    draw.text(
        (24, 108),
        "대표 1보폭 · 색 관절선은 COCO left 포즈 트랙",
        font=subtitle_font,
        fill=(170, 179, 191),
    )
    for index, card in enumerate(cards):
        board.paste(card, (410 * index, 135))
    output_path = CASE_DIR / "test3_all_frame_four_stage_board.png"
    board.save(output_path, optimize=True)
    return output_path, manifest


def main() -> None:
    landmarks = pd.read_csv(LANDMARKS)
    cap = cv2.VideoCapture(str(RAW_VIDEO))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = min(len(landmarks), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()

    contacts, contact_score = detect_contacts(landmarks.iloc[:frame_count], fps)
    timeline, extended_contacts = build_timeline(frame_count, fps, contacts)
    timeline["contact_score"] = contact_score[:frame_count]
    timeline_path = CASE_DIR / "test3_all_frames_four_stage.csv"
    timeline.to_csv(timeline_path, index=False)

    raw_render = render_video(
        RAW_VIDEO,
        CASE_DIR / "test3_raw_all_frames_four_stage.mp4",
        timeline,
        landmarks,
        include_new_pose=True,
    )
    pose_render = render_video(
        POSE_VIDEO,
        CASE_DIR / "test3_pose_source_all_frames_four_stage.mp4",
        timeline,
        landmarks,
        include_new_pose=False,
    )
    board_path, board_manifest = render_board(timeline, landmarks, contacts)

    intervals = np.diff(contacts)
    stride_duration_s = float(np.median(intervals) / fps)
    stage_counts = timeline["stage_name"].value_counts().to_dict()
    report = {
        "status": "ALL_FRAMES_CLASSIFIED_EXPERIMENTAL_NONMOTORIZED",
        "analysis_date": "2026-11-15",
        "source_relationship": {
            "test3.MOV": "raw source used for pose extraction and phase analysis",
            "test3_pose.mp4": "same recording with an existing white pose overlay; used for visual cross-check",
            "independent_videos": False,
        },
        "input_condition": {
            "treadmill": "curved non-motorized",
            "fps": fps,
            "frames_analyzed": frame_count,
            "duration_s": frame_count / fps,
            "nominal_speed_prior_m_s": NOMINAL_SPEED_M_S,
            "measured_speed_available": False,
            "force_ground_truth_available": False,
        },
        "contact_cycle": {
            "tracked_pose_side": TRACKED_POSE_SIDE,
            "detected_contacts": int(len(contacts)),
            "first_detected_frame": int(contacts[0]),
            "last_detected_frame": int(contacts[-1]),
            "median_same_foot_interval_frames": float(np.median(intervals)),
            "median_stride_duration_s": stride_duration_s,
            "estimated_step_cadence_spm": 120.0 / stride_duration_s,
            "detected_contact_frames": contacts.astype(int).tolist(),
            "extended_edge_contact_frames": extended_contacts.astype(int).tolist(),
        },
        "all_frame_output": {
            "classified_frames": int(len(timeline)),
            "coverage_percent": 100.0,
            "edge_extrapolated_frames": int(
                timeline["phase_source"].str.startswith("edge").sum()
            ),
            "stage_frame_counts": stage_counts,
        },
        "phase_boundaries_cycle_fraction": {
            "landing_end": LANDING_END,
            "propulsion_start": PROPULSION_START,
            "recovery_start": RECOVERY_START,
        },
        "representative_board": board_manifest,
        "outputs": {
            "timeline_csv": str(timeline_path),
            "raw_all_frame_video": raw_render,
            "pose_source_all_frame_video": pose_render,
            "four_stage_board": str(board_path),
        },
        "interpretation": {
            "phase_f1": None,
            "reason": "No force plate or manual four-stage truth is attached to this recording.",
            "scope": "Kinematic contact-cycle visualization using a frozen motorized-treadmill temporal prior.",
            "warning": "Do not use this result as validated non-motorized-treadmill accuracy or medical form assessment.",
        },
    }
    report_path = CASE_DIR / "TEST3_ALL_FRAME_REPORT.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
