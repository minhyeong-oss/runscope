from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


CASE_DIR = Path(__file__).resolve().parent
LANDMARKS = CASE_DIR / "test3_yolo_landmarks.csv"
PREDICTIONS = CASE_DIR / "test3_all_frames_four_stage.csv"
ALL_FRAME_REPORT = CASE_DIR / "TEST3_ALL_FRAME_REPORT.json"

WIDTH = 1080
HEIGHT = 1920
LABELS = [1, 2, 3, 4]
NAMES = ["landing", "braking", "propulsion", "recovery"]


def knee_flexion_deg(group: pd.DataFrame) -> np.ndarray:
    hip = np.c_[group["left_hip_x"].to_numpy() * WIDTH, group["left_hip_y"].to_numpy() * HEIGHT]
    knee = np.c_[group["left_knee_x"].to_numpy() * WIDTH, group["left_knee_y"].to_numpy() * HEIGHT]
    ankle = np.c_[group["left_ankle_x"].to_numpy() * WIDTH, group["left_ankle_y"].to_numpy() * HEIGHT]
    hip_vector = hip - knee
    ankle_vector = ankle - knee
    denominator = np.linalg.norm(hip_vector, axis=1) * np.linalg.norm(ankle_vector, axis=1)
    cosine = (hip_vector * ankle_vector).sum(axis=1) / np.maximum(denominator, 1e-9)
    internal_angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return 180.0 - internal_angle


def visual_pseudo_truth(group: pd.DataFrame) -> tuple[np.ndarray, int, int]:
    """Create kinematic review labels independent of the fixed phase fractions.

    Landing uses the detected cycle anchor. Braking-to-propulsion is maximum
    stance knee flexion. Propulsion-to-recovery is the maximum posterior ankle
    position relative to the hip in the expected stance window.
    """
    length = len(group)
    flexion = knee_flexion_deg(group)
    braking_search_start = max(1, int(np.floor(0.05 * length)))
    braking_search_end = max(braking_search_start + 1, int(np.ceil(0.45 * length)))
    propulsion_start = braking_search_start + int(
        np.argmax(flexion[braking_search_start:braking_search_end])
    )

    posterior_ankle = group["left_ankle_x"].to_numpy() - group["left_hip_x"].to_numpy()
    toe_search_start = max(propulsion_start + 1, int(np.floor(0.35 * length)))
    toe_search_end = max(toe_search_start + 1, int(np.ceil(0.70 * length)))
    recovery_start = toe_search_start + int(
        np.argmax(posterior_ankle[toe_search_start:toe_search_end])
    )
    recovery_start = min(recovery_start, length - 1)

    truth = np.full(length, 4, dtype=int)
    truth[0] = 1
    truth[1:propulsion_start] = 2
    truth[propulsion_start:recovery_start] = 3
    truth[recovery_start:] = 4
    return truth, propulsion_start, recovery_start


def bootstrap_macro_f1(cycles: list[tuple[np.ndarray, np.ndarray]], repetitions: int = 2000) -> dict[str, float]:
    rng = np.random.default_rng(20261115)
    scores = []
    for _ in range(repetitions):
        selected = rng.integers(0, len(cycles), size=len(cycles))
        truth = np.concatenate([cycles[index][0] for index in selected])
        prediction = np.concatenate([cycles[index][1] for index in selected])
        scores.append(f1_score(truth, prediction, labels=LABELS, average="macro"))
    return {
        "method": "cycle-cluster bootstrap",
        "repetitions": repetitions,
        "lower_95": float(np.quantile(scores, 0.025)),
        "upper_95": float(np.quantile(scores, 0.975)),
    }


def render_confusion(matrix: np.ndarray, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 6.4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(4), [name.title() for name in NAMES])
    axis.set_yticks(range(4), [name.title() for name in NAMES])
    axis.set_xlabel("Temporal-prior prediction")
    axis.set_ylabel("Visual kinematic pseudo-label")
    axis.set_title("test3 non-motorized · framewise pseudo-label agreement")
    threshold = matrix.max() / 2
    for row in range(4):
        for column in range(4):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    landmarks = pd.read_csv(LANDMARKS)
    predictions = pd.read_csv(PREDICTIONS)
    source_report = json.loads(ALL_FRAME_REPORT.read_text(encoding="utf-8"))
    contacts = np.asarray(source_report["contact_cycle"]["detected_contact_frames"], dtype=int)
    fps = float(source_report["input_condition"]["fps"])

    frame_rows = []
    cycle_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    boundary_rows = []
    all_truth: list[int] = []
    all_prediction: list[int] = []

    for cycle_index, (start, end) in enumerate(zip(contacts[:-1], contacts[1:])):
        landmark_cycle = landmarks.iloc[start:end].reset_index(drop=True)
        truth, truth_propulsion_start, truth_recovery_start = visual_pseudo_truth(landmark_cycle)
        predicted = predictions.iloc[start:end]["predicted_stage"].astype(int).to_numpy()
        predicted_propulsion_start = int(np.flatnonzero(predicted == 3)[0])
        predicted_recovery_start = int(np.flatnonzero(predicted == 4)[0])

        cycle_arrays.append((truth, predicted))
        all_truth.extend(truth.tolist())
        all_prediction.extend(predicted.tolist())
        boundary_rows.append(
            {
                "cycle_index": cycle_index,
                "start_frame": int(start),
                "end_frame_exclusive": int(end),
                "cycle_frames": int(end - start),
                "pseudo_propulsion_start_frame": int(start + truth_propulsion_start),
                "predicted_propulsion_start_frame": int(start + predicted_propulsion_start),
                "propulsion_boundary_abs_error_frames": abs(
                    truth_propulsion_start - predicted_propulsion_start
                ),
                "pseudo_recovery_start_frame": int(start + truth_recovery_start),
                "predicted_recovery_start_frame": int(start + predicted_recovery_start),
                "recovery_boundary_abs_error_frames": abs(
                    truth_recovery_start - predicted_recovery_start
                ),
            }
        )
        for offset, (truth_label, predicted_label) in enumerate(zip(truth, predicted)):
            frame_rows.append(
                {
                    "frame_index": int(start + offset),
                    "time_s": float((start + offset) / fps),
                    "cycle_index": cycle_index,
                    "pseudo_truth_stage": int(truth_label),
                    "pseudo_truth_name": NAMES[int(truth_label) - 1],
                    "predicted_stage": int(predicted_label),
                    "predicted_name": NAMES[int(predicted_label) - 1],
                    "match": bool(truth_label == predicted_label),
                }
            )

    truth_array = np.asarray(all_truth, dtype=int)
    prediction_array = np.asarray(all_prediction, dtype=int)
    classification = classification_report(
        truth_array,
        prediction_array,
        labels=LABELS,
        target_names=NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(truth_array, prediction_array, labels=LABELS)
    boundary_table = pd.DataFrame(boundary_rows)
    frame_table = pd.DataFrame(frame_rows)

    per_stage = {
        name: {
            "precision": float(classification[name]["precision"]),
            "recall": float(classification[name]["recall"]),
            "f1": float(classification[name]["f1-score"]),
            "support_frames": int(classification[name]["support"]),
        }
        for name in NAMES
    }
    non_anchor_macro_f1 = float(np.mean([per_stage[name]["f1"] for name in NAMES[1:]]))
    report = {
        "status": "VISUAL_KINEMATIC_PSEUDOLABEL_AGREEMENT_ONLY",
        "evaluated_complete_cycles": int(len(cycle_arrays)),
        "evaluated_frames": int(len(truth_array)),
        "excluded_edge_extrapolated_frames": int(
            len(predictions) - len(truth_array)
        ),
        "metrics": {
            "accuracy": float(accuracy_score(truth_array, prediction_array)),
            "macro_f1_all_four_stages": float(
                f1_score(truth_array, prediction_array, labels=LABELS, average="macro")
            ),
            "macro_f1_excluding_shared_landing_anchor": non_anchor_macro_f1,
            "weighted_f1": float(
                f1_score(truth_array, prediction_array, labels=LABELS, average="weighted")
            ),
            "per_stage": per_stage,
            "bootstrap_95_interval_for_four_stage_macro_f1": bootstrap_macro_f1(cycle_arrays),
        },
        "confusion_matrix_labels": NAMES,
        "confusion_matrix": matrix.astype(int).tolist(),
        "boundary_agreement": {
            "braking_to_propulsion_mae_frames": float(
                boundary_table["propulsion_boundary_abs_error_frames"].mean()
            ),
            "braking_to_propulsion_mae_ms": float(
                boundary_table["propulsion_boundary_abs_error_frames"].mean() * 1000 / fps
            ),
            "propulsion_to_recovery_mae_frames": float(
                boundary_table["recovery_boundary_abs_error_frames"].mean()
            ),
            "propulsion_to_recovery_mae_ms": float(
                boundary_table["recovery_boundary_abs_error_frames"].mean() * 1000 / fps
            ),
        },
        "pseudo_truth_definition": {
            "landing": "the same kinematic contact-cycle anchor used to segment the prediction; not independent",
            "braking": "after landing until maximum 2D left-knee flexion in 5-45% of the cycle",
            "propulsion": "after peak knee flexion until maximum posterior ankle position relative to the hip in 35-70% of the cycle",
            "recovery": "after the kinematic toe-off surrogate until the next contact anchor",
        },
        "interpretation": {
            "is_force_ground_truth_f1": False,
            "is_manual_expert_ground_truth_f1": False,
            "landing_f1_is_independent": False,
            "recommended_number_to_report": "macro_f1_excluding_shared_landing_anchor",
            "warning_ko": "이 점수는 영상 운동학 규칙과 시간-prior 예측의 일치도이며 실제 정확도나 의료적 자세 점수가 아닙니다.",
        },
    }

    frame_path = CASE_DIR / "test3_visual_pseudolabel_frame_comparison.csv"
    boundary_path = CASE_DIR / "test3_visual_pseudolabel_boundary_comparison.csv"
    matrix_path = CASE_DIR / "test3_visual_pseudolabel_confusion_matrix.csv"
    figure_path = CASE_DIR / "test3_visual_pseudolabel_confusion_matrix.png"
    report_path = CASE_DIR / "TEST3_VISUAL_PSEUDOLABEL_F1.json"
    frame_table.to_csv(frame_path, index=False)
    boundary_table.to_csv(boundary_path, index=False)
    pd.DataFrame(matrix, index=NAMES, columns=NAMES).to_csv(matrix_path)
    render_confusion(matrix, figure_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
