from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "case_studies/subj05_run81_model_comparison/reports"
PHASES = {1: "LANDING", 2: "BRAKING", 3: "PROPULSION", 4: "RECOVERY"}
COLORS = {1: (0, 220, 255), 2: (70, 70, 255), 3: (70, 220, 90), 4: (255, 150, 60)}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def representative_index(labels: np.ndarray, phase: int) -> int:
    indices = np.flatnonzero(labels == phase)
    if phase == 4 and np.any(labels == 3):
        after_propulsion = indices[indices > np.flatnonzero(labels == 3).max()]
        if len(after_propulsion):
            indices = after_propulsion
    if not len(indices):
        return int(np.argmin(np.abs(labels - phase)))
    return int(indices[len(indices) // 2])


def draw_pose(frame: np.ndarray, pose: pd.DataFrame, source_time: float, side: str, color: tuple[int, int, int]) -> np.ndarray:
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

    gray = (205, 205, 205)
    chain([f"{opposite}_shoulder", f"{opposite}_hip", f"{opposite}_knee", f"{opposite}_ankle", f"{opposite}_heel", f"{opposite}_foot_index"], gray, 3)
    chain([f"{side}_shoulder", f"{side}_hip", f"{side}_knee", f"{side}_ankle", f"{side}_heel", f"{side}_foot_index"], color, 6)
    chain([f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"], color, 5)
    return output


def main() -> None:
    hybrid = load_module("case_hybrid", ROOT / "experiments/hybrid_v1/src/evaluate_hybrid.py")
    sequences = np.load(ROOT / "experiments/temporal_tcn_v1/artifacts/development_sequences_64.npz")
    oof = np.load(ROOT / "experiments/hybrid_v1/artifacts/development_oof_component_probabilities.npz")
    matched_all = pd.read_csv(ROOT / "experiments/boundary_regression_v1/artifacts/development_matched_strides.csv")
    matched = matched_all.iloc[sequences["source_rows"].astype(int)].reset_index(drop=True)
    mask = (sequences["subjects"].astype(str) == "Subj05") & (matched["run"].to_numpy() == 81)
    truth = oof["truth"][mask]
    case_table = matched[mask].reset_index(drop=True)
    definitions = {
        "boundary_regression": hybrid.CONFIGS["ridge_only"],
        "temporal_tcn": hybrid.CONFIGS["tcn_only"],
        "hybrid": hybrid.CONFIGS["tcn_landing_equal_others"],
    }
    predictions, metrics = {}, {}
    for name, weights in definitions.items():
        prediction = hybrid.decoded_hybrid(oof["tcn"][mask], oof["boundary"][mask], weights)
        predictions[name] = prediction
        metrics[name] = hybrid.score(truth, prediction)

    hybrid_stride_scores = np.asarray([
        f1_score(target, prediction, labels=[1, 2, 3, 4], average="macro")
        for target, prediction in zip(truth, predictions["hybrid"])
    ])
    median_score = float(np.median(hybrid_stride_scores))
    representative = int(np.argmin(np.abs(hybrid_stride_scores - median_score)))
    stride = case_table.iloc[representative]
    duration = float(stride["detected_stride_duration_s"])
    local_times = np.linspace(-0.12, duration, 64)
    video = ROOT / "test_videos/twente/Subj05_run81_side_10s_to_22s.mp4"
    pose = pd.read_csv(
        ROOT / "experiments/boundary_regression_v1/artifacts/raw_pose/Subj05_run81_side_10s_to_22s_mediapipe.csv"
    )
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    tile_width, image_height, header_height = 480, 272, 76
    rows = []
    display_names = {
        "boundary_regression": "BOUNDARY REGRESSION (OOF)",
        "temporal_tcn": "TEMPORAL TCN (OOF)",
        "hybrid": "HYBRID (OOF)",
    }
    for name in definitions:
        tiles = []
        prediction = predictions[name][representative]
        for phase in (1, 2, 3, 4):
            sample_index = representative_index(prediction, phase)
            source_time = float(stride["detected_start_source_time_s"] + local_times[sample_index])
            clip_time = source_time - 10.0
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(clip_time * fps))))
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read video at {clip_time:.3f}s")
            frame = draw_pose(frame, pose, source_time, str(stride["side"]), COLORS[phase])
            frame = cv2.resize(frame, (tile_width, image_height), interpolation=cv2.INTER_AREA)
            tile = np.full((image_height + header_height, tile_width, 3), 18, dtype=np.uint8)
            tile[header_height:] = frame
            cv2.putText(tile, display_names[name], (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            if phase == 1:
                cv2.putText(tile, f"F1 {metrics[name]['macro_f1']:.3f}", (390, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{phase}. {PHASES[phase]}", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS[phase], 2, cv2.LINE_AA)
            cv2.putText(tile, f"t={clip_time:.3f}s", (335, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 205, 205), 1, cv2.LINE_AA)
            tiles.append(tile)
        row = np.hstack(tiles)
        rows.append(row)
    capture.release()
    board = np.vstack(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    board_path = OUTPUT / "three_model_four_stage_comparison.jpg"
    cv2.imwrite(str(board_path), board, [cv2.IMWRITE_JPEG_QUALITY, 94])
    metric_rows = []
    for name, values in metrics.items():
        metric_rows.append({"model": name, "matched_strides": int(mask.sum()), **values})
    pd.DataFrame(metric_rows).to_csv(OUTPUT / "model_metrics.csv", index=False, encoding="utf-8-sig")
    report = {
        "source_video": str(video),
        "evaluation": "Subj05-out OOF; each component was trained without Subj05",
        "matched_strides": int(mask.sum()),
        "sequence_samples": int(truth.size),
        "metrics": metrics,
        "representative_stride": {
            "selection": "hybrid per-stride F1 closest to the video median",
            "side": str(stride["side"]),
            "detected_start_source_time_s": float(stride["detected_start_source_time_s"]),
            "duration_s": duration,
            "hybrid_stride_macro_f1": float(hybrid_stride_scores[representative]),
        },
        "outputs": {"comparison_board": str(board_path), "metrics_csv": str(OUTPUT / "model_metrics.csv")},
        "note": "Pose keypoint v1 is a detector, not a four-stage classifier; its run81 marker correlation is reported separately.",
    }
    (OUTPUT / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
