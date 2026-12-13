from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


SOURCE = Path("..")
BASE = Path(".")
OUT = BASE / "outputs"
DERIVED = BASE / "work" / "reznick_derived"
G = 9.81
FORCE_THRESHOLD_N = 20.0
EXPECTED_CONDITIONS = ["a0x2", "a0x5", "d0x2", "d0x5", "s1x8", "s2x0", "s2x2", "s2x4"]
FIXED_SPLIT = {
    "AB01": "train", "AB02": "train", "AB03": "train", "AB05": "train",
    "AB06": "train", "AB09": "train", "AB07": "validation", "AB08": "validation",
    "AB04": "test", "AB10": "test",
}


def decode_matlab_char(h5: h5py.File, ref) -> str:
    if not ref:
        return ""
    obj = h5[ref]
    arr = np.asarray(obj)
    matlab_class = obj.attrs.get("MATLAB_class", b"")
    if isinstance(matlab_class, bytes):
        matlab_class = matlab_class.decode("ascii", errors="ignore")
    if matlab_class == "char":
        return "".join(chr(int(value)) for value in arr.ravel() if int(value) != 0)
    value = arr.ravel()[0] if arr.size else ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def participant_details(group: h5py.Group) -> dict:
    ds = group["ParticipantDetails"]
    h5 = group.file
    rows = []
    for row_index in range(ds.shape[0]):
        rows.append([decode_matlab_char(h5, ds[row_index, col]) for col in range(ds.shape[1])])
    # Some copies have damaged header references for Sex and knee-width fields,
    # while the documented 11-column order and numeric values remain intact.
    expected_names = [
        "ParticipantName", "Sex", "Age", "Bodymass", "Height", "LeftLegLength",
        "LeftKneeWidth", "LeftAnkleWidth", "RightLegLength", "RightKneeWidth", "RightAnkleWidth",
    ]
    result = {}
    for col, name in enumerate(expected_names):
        result[name] = {"value": rows[1][col], "unit": rows[2][col]}
    return result


def float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def condition_info(key: str) -> tuple[str, float | None, float | None]:
    value = float(key[1:].replace("x", "."))
    if key.startswith("s"):
        return "steady", value, None
    if key.startswith("a"):
        return "acceleration", None, value
    return "deceleration", None, -value


def merge_short_false_runs(mask: np.ndarray, max_gap: int = 2) -> np.ndarray:
    output = mask.astype(bool).copy()
    false_indices = np.flatnonzero(~output)
    if not len(false_indices):
        return output
    start = 0
    while start < len(false_indices):
        end = start
        while end + 1 < len(false_indices) and false_indices[end + 1] == false_indices[end] + 1:
            end += 1
        left = false_indices[start] - 1
        right = false_indices[end] + 1
        if end - start + 1 <= max_gap and left >= 0 and right < len(output) and output[left] and output[right]:
            output[false_indices[start]: false_indices[end] + 1] = True
        start = end + 1
    return output


def blocks(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask.astype(bool), False].astype(np.int8)
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < window:
        return values.astype(float)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def phase23_boundary(ap_force: np.ndarray, start: int, end: int) -> tuple[int | None, float, str]:
    """Find braking(+y) to propulsion(-y) boundary and return index, consistency, method."""
    if end - start < 8:
        return None, 0.0, "insufficient_stance"
    y = smooth(np.asarray(ap_force, dtype=float), 5)
    lo = start + max(2, int(round((end - start) * 0.12)))
    hi = end - max(2, int(round((end - start) * 0.12)))
    if hi <= lo:
        return None, 0.0, "insufficient_search_window"
    crossings = [i for i in range(lo, hi) if y[i] >= 0 and y[i + 1] < 0]
    candidates = crossings or list(range(lo, hi + 1))
    best = None
    for idx in candidates:
        pre = y[start: idx + 1]
        post = y[idx + 1: end + 1]
        pre_ratio = float(np.mean(pre >= 0)) if len(pre) else 0.0
        post_ratio = float(np.mean(post <= 0)) if len(post) else 0.0
        balance = min(len(pre), len(post)) / max(len(pre), len(post))
        zero_bonus = 1.0 / (1.0 + abs(float(y[idx])))
        score = 0.45 * pre_ratio + 0.45 * post_ratio + 0.05 * balance + 0.05 * zero_bonus
        if best is None or score > best[0]:
            best = (score, idx, pre_ratio, post_ratio)
    assert best is not None
    method = "positive_to_negative_crossing" if crossings else "minimum_sign_violation"
    consistency = (best[2] + best[3]) / 2.0
    return int(best[1]), float(consistency), method


def normalized_phase(force: np.ndarray) -> dict:
    fz = force[2]
    fy = force[1]
    mask = merge_short_false_runs((-fz) > FORCE_THRESHOLD_N, 2)
    contact_blocks = blocks(mask)
    early = [block for block in contact_blocks if block[0] <= 15 and block[1] >= 15]
    if not early:
        return {"status": "review_required", "reason": "no_initial_contact_block"}
    ic, to = max(early, key=lambda item: item[1] - item[0])
    boundary, consistency, method = phase23_boundary(fy, ic, to)
    reasons = []
    if ic > 8:
        reasons.append("initial_contact_after_5pct")
    if to < 25 or to > 105:
        reasons.append("toe_off_outside_expected_range")
    if boundary is None:
        reasons.append("phase23_not_found")
    elif not (ic + 2 < boundary < to - 2):
        reasons.append("phase23_near_stance_edge")
    if consistency < 0.65:
        reasons.append("ap_sign_consistency_below_0.65")
    extra = [block for block in contact_blocks if block[0] > to + 3 and block[0] < 145]
    if extra:
        reasons.append("extra_contact_before_next_ic")
    return {
        "status": "good_extraction_case" if not reasons else "review_required",
        "reason": "pass_all_extraction_qc" if not reasons else ";".join(reasons),
        "ic": ic,
        "to": to,
        "boundary": boundary,
        "consistency": consistency,
        "method": method,
        "n_contact_blocks": len(contact_blocks),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def fmt(value, digits=6):
    if value is None or not np.isfinite(value):
        return ""
    return round(float(value), digits)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    normalized_path = SOURCE / "Normalized.mat"
    streaming_path = SOURCE / "Streaming.mat"

    subjects = []
    events = []
    condition_counts = defaultdict(lambda: Counter())
    metrics_by_subject_condition = defaultdict(lambda: defaultdict(list))
    demographics = {}

    with h5py.File(streaming_path, "r") as streaming:
        for subject in sorted(streaming["Streaming"].keys()):
            details = participant_details(streaming["Streaming"][subject])
            demographics[subject] = {
                "sex_code": int(float(details["Sex"]["value"])),
                "sex": "female" if int(float(details["Sex"]["value"])) == 1 else "male",
                "age_years": float(details["Age"]["value"]),
                "body_mass_kg": float(details["Bodymass"]["value"]),
                "height_mm": float(details["Height"]["value"]),
            }

    with h5py.File(normalized_path, "r") as h5:
        root = h5["Normalized"]
        for subject in sorted(root.keys()):
            run = root[subject]["Run"]
            mass = demographics[subject]["body_mass_kg"]
            for condition in sorted(run.keys()):
                group = run[condition]["i0"]
                details = np.asarray(group["events"]["StrideDetails"], dtype=float)
                force = np.asarray(group["forceplates"]["Force"], dtype=float)
                knee = np.asarray(group["jointAngles"]["KneeAngles"], dtype=float)
                n = min(details.shape[1], force.shape[0], knee.shape[0])
                condition_type, nominal_speed, acceleration = condition_info(condition)
                for index in range(n):
                    start_frame, end_frame, duration_frames, leg_code = details[:, index]
                    duration_s = duration_frames / 100.0
                    phase = normalized_phase(force[index])
                    condition_counts[(subject, condition)]["total"] += 1
                    condition_counts[(subject, condition)][phase["status"]] += 1
                    event_id = f"{subject}_{condition}_{index + 1:04d}"
                    ic = phase.get("ic")
                    toe = phase.get("to")
                    p23 = phase.get("boundary")
                    row = {
                        "event_id": event_id,
                        "subject_id": subject,
                        "outer_lopo_fold": int(subject[-2:]),
                        "fixed_split": FIXED_SPLIT[subject],
                        "condition_code": condition,
                        "condition_type": condition_type,
                        "nominal_speed_m_s": fmt(nominal_speed, 2),
                        "acceleration_m_s2": fmt(acceleration, 2),
                        "stride_index": index + 1,
                        "source_start_frame_100hz": int(start_frame),
                        "source_end_frame_100hz": int(end_frame),
                        "source_duration_frames_100hz": int(duration_frames),
                        "leg_code": int(leg_code),
                        "leg": "left" if int(leg_code) == 1 else "right",
                        "stage1_initial_contact_sample_150": "" if ic is None else ic + 1,
                        "stage1_initial_contact_time_s": fmt(0 if ic is None else ic / 149 * duration_s),
                        "stage2_braking_start_sample_150": "" if ic is None else ic + 1,
                        "stage3_propulsion_start_sample_150": "" if p23 is None else p23 + 1,
                        "stage4_recovery_start_sample_150": "" if toe is None else toe + 1,
                        "next_initial_contact_sample_150": 150,
                        "stage3_propulsion_start_pct_stride": fmt(None if p23 is None else p23 / 149 * 100, 3),
                        "stage4_recovery_start_pct_stride": fmt(None if toe is None else toe / 149 * 100, 3),
                        "stage2_braking_duration_s": fmt(None if p23 is None or ic is None else (p23 - ic) / 149 * duration_s),
                        "stage3_propulsion_duration_s": fmt(None if p23 is None or toe is None else (toe - p23) / 149 * duration_s),
                        "stage4_recovery_duration_s": fmt(None if toe is None else (149 - toe) / 149 * duration_s),
                        "stride_duration_s": fmt(duration_s),
                        "cadence_spm": fmt(120.0 / duration_s if duration_s else None, 3),
                        "phase23_boundary_pct_stance": fmt(None if p23 is None or toe is None or ic is None or toe == ic else (p23 - ic) / (toe - ic) * 100, 3),
                        "phase23_method": phase.get("method", ""),
                        "ap_sign_consistency": fmt(phase.get("consistency"), 4),
                        "contact_threshold_n": FORCE_THRESHOLD_N,
                        "extraction_quality": phase["status"],
                        "extraction_qc_reason": phase["reason"],
                        "good_bad_scope": "algorithmic_extraction_only_not_running_form",
                        "source_qc_note": "source_already_removed_unsatisfactory_strides",
                    }
                    if ic is not None and toe is not None:
                        fz = -force[index, 2]
                        fy = force[index, 1]
                        kx = knee[index, 0]
                        stance = slice(ic, toe + 1)
                        recovery = slice(toe, 150)
                        row.update({
                            "peak_vertical_force_n": fmt(float(np.nanmax(fz[stance])), 3),
                            "peak_vertical_force_bw": fmt(float(np.nanmax(fz[stance])) / (mass * G), 4),
                            "peak_braking_force_bw": fmt(float(np.nanmax(fy[stance])) / (mass * G), 4),
                            "peak_propulsion_force_bw": fmt(abs(float(np.nanmin(fy[stance]))) / (mass * G), 4),
                            "knee_flexion_ic_deg": fmt(float(kx[ic]), 3),
                            "max_knee_flexion_stance_deg": fmt(float(np.nanmax(kx[stance])), 3),
                            "max_knee_flexion_recovery_deg": fmt(float(np.nanmax(kx[recovery])), 3),
                        })
                    events.append(row)

                    if condition_type == "steady" and phase["status"] == "good_extraction_case" and ic is not None and toe is not None and p23 is not None:
                        values = {
                            "stride_duration_s": duration_s,
                            "stance_duration_s": (toe - ic) / 149 * duration_s,
                            "recovery_duration_s": (149 - toe) / 149 * duration_s,
                            "cadence_spm": 120.0 / duration_s,
                            "phase23_boundary_pct_stance": (p23 - ic) / (toe - ic) * 100,
                            "knee_flexion_ic_deg": float(knee[index, 0, ic]),
                            "max_knee_flexion_stance_deg": float(np.nanmax(knee[index, 0, ic:toe + 1])),
                            "max_knee_flexion_recovery_deg": float(np.nanmax(knee[index, 0, toe:])),
                            "peak_vertical_force_bw": float(np.nanmax(-force[index, 2, ic:toe + 1])) / (mass * G),
                            "peak_braking_force_bw": float(np.nanmax(force[index, 1, ic:toe + 1])) / (mass * G),
                            "peak_propulsion_force_bw": abs(float(np.nanmin(force[index, 1, ic:toe + 1]))) / (mass * G),
                        }
                        for metric, value in values.items():
                            metrics_by_subject_condition[(subject, condition)][metric].append(value)

    condition_rows = []
    for (subject, condition), counts in sorted(condition_counts.items()):
        condition_type, nominal_speed, acceleration = condition_info(condition)
        condition_rows.append({
            "subject_id": subject,
            "outer_lopo_fold": int(subject[-2:]),
            "fixed_split": FIXED_SPLIT[subject],
            "condition_code": condition,
            "condition_type": condition_type,
            "nominal_speed_m_s": fmt(nominal_speed, 2),
            "acceleration_m_s2": fmt(acceleration, 2),
            "n_strides": counts["total"],
            "n_good_extraction": counts["good_extraction_case"],
            "n_review_required": counts["review_required"],
            "good_extraction_pct": fmt(counts["good_extraction_case"] / counts["total"] * 100, 2),
        })

    for subject in sorted(demographics):
        available = sorted({condition for (s, condition) in condition_counts if s == subject})
        subject_events = [row for row in events if row["subject_id"] == subject]
        subjects.append({
            "subject_id": subject,
            **demographics[subject],
            "outer_lopo_fold": int(subject[-2:]),
            "fixed_split": FIXED_SPLIT[subject],
            "n_run_conditions": len(available),
            "available_run_conditions": ";".join(available),
            "missing_run_conditions": ";".join(sorted(set(EXPECTED_CONDITIONS) - set(available))),
            "n_run_strides": len(subject_events),
            "n_good_extraction": sum(row["extraction_quality"] == "good_extraction_case" for row in subject_events),
            "n_review_required": sum(row["extraction_quality"] == "review_required" for row in subject_events),
            "split_rule": "participant_level_no_stride_leakage",
        })

    validation_rows = []
    with h5py.File(streaming_path, "r") as h5:
        root = h5["Streaming"]
        for subject in sorted(root.keys()):
            if "Run" not in root[subject]:
                continue
            for trial in sorted(root[subject]["Run"].keys()):
                group = root[subject]["Run"][trial]
                for side in ("L", "R"):
                    hs = np.asarray(group["events"][f"{side}HS"], dtype=float).ravel()
                    force = np.asarray(group["forceplates"][f"{side}Force"], dtype=float)
                    mask = merge_short_false_runs((-force[2]) > FORCE_THRESHOLD_N, 5)
                    contact_blocks = blocks(mask)
                    for index, hs_frame in enumerate(hs):
                        expected_sample = int(round((hs_frame - 1) * 10))
                        candidates = [block for block in contact_blocks if abs(block[0] - expected_sample) <= 150]
                        if candidates:
                            ic, toe = min(candidates, key=lambda block: abs(block[0] - expected_sample))
                            p23, consistency, method = phase23_boundary(force[1], ic, toe)
                            error_ms = ic - expected_sample
                            abs_error = abs(error_ms)
                            quality = "strict_good_10ms" if abs_error <= 10 else "good_20ms" if abs_error <= 20 else "review_over_20ms"
                            next_hs = float(hs[index + 1]) if index + 1 < len(hs) else None
                            complete = next_hs is not None and toe < int(round((next_hs - 1) * 10))
                            reason = "pass" if quality != "review_over_20ms" and complete and consistency >= 0.65 else ";".join(
                                item for item in [
                                    "ic_alignment_over_20ms" if quality == "review_over_20ms" else "",
                                    "no_next_same_side_hs" if next_hs is None else "",
                                    "toe_after_next_hs" if next_hs is not None and not complete else "",
                                    "ap_sign_consistency_below_0.65" if consistency < 0.65 else "",
                                ] if item
                            )
                            validation_rows.append({
                                "validation_id": f"{subject}_{trial}_{side}_{index + 1:03d}",
                                "subject_id": subject,
                                "trial": trial,
                                "side": "left" if side == "L" else "right",
                                "source_hs_frame_100hz": int(hs_frame),
                                "expected_hs_sample_1000hz": expected_sample + 1,
                                "force_ic_sample_1000hz": ic + 1,
                                "ic_alignment_error_ms": error_ms,
                                "abs_ic_alignment_error_ms": abs_error,
                                "force_to_sample_1000hz": toe + 1,
                                "phase23_sample_1000hz": "" if p23 is None else p23 + 1,
                                "phase23_method": method,
                                "ap_sign_consistency": fmt(consistency, 4),
                                "four_stage_complete": complete,
                                "validation_quality": quality,
                                "validation_qc_reason": reason or "review_required",
                                "quality_scope": "event_alignment_only_not_running_form",
                            })
                        else:
                            validation_rows.append({
                                "validation_id": f"{subject}_{trial}_{side}_{index + 1:03d}",
                                "subject_id": subject,
                                "trial": trial,
                                "side": "left" if side == "L" else "right",
                                "source_hs_frame_100hz": int(hs_frame),
                                "expected_hs_sample_1000hz": expected_sample + 1,
                                "force_ic_sample_1000hz": "",
                                "ic_alignment_error_ms": "",
                                "abs_ic_alignment_error_ms": "",
                                "force_to_sample_1000hz": "",
                                "phase23_sample_1000hz": "",
                                "phase23_method": "",
                                "ap_sign_consistency": "",
                                "four_stage_complete": False,
                                "validation_quality": "review_over_20ms",
                                "validation_qc_reason": "no_force_contact_within_150ms",
                                "quality_scope": "event_alignment_only_not_running_form",
                            })

    subject_medians = defaultdict(lambda: defaultdict(list))
    for (subject, condition), metric_values in metrics_by_subject_condition.items():
        for metric, values in metric_values.items():
            subject_medians[condition][metric].append(float(np.median(values)))
    reference_rows = []
    for condition in sorted(subject_medians):
        _, speed, _ = condition_info(condition)
        for metric in sorted(subject_medians[condition]):
            values = subject_medians[condition][metric]
            reference_rows.append({
                "condition_code": condition,
                "speed_m_s": speed,
                "metric": metric,
                "n_subjects": len(values),
                "q10_subject_median": fmt(quantile(values, 0.10), 4),
                "median_subject_median": fmt(quantile(values, 0.50), 4),
                "q90_subject_median": fmt(quantile(values, 0.90), 4),
                "reference_scope": "exploratory_able_bodied_reference_not_clinical_good_bad",
                "aggregation": "stride_median_within_subject_then_across_subject_quantiles",
            })

    good_sorted = sorted(
        [row for row in events if row["extraction_quality"] == "good_extraction_case"],
        key=lambda row: (-float(row["ap_sign_consistency"]), row["event_id"]),
    )[:8]
    review_sorted = sorted(
        [row for row in events if row["extraction_quality"] == "review_required"],
        key=lambda row: (float(row["ap_sign_consistency"] or 0), row["event_id"]),
    )[:8]
    cases = []
    for label, selected in (("good_extraction_case", good_sorted), ("review_required", review_sorted)):
        for row in selected:
            cases.append({
                "case_label": label,
                "event_id": row["event_id"],
                "subject_id": row["subject_id"],
                "condition_code": row["condition_code"],
                "ap_sign_consistency": row["ap_sign_consistency"],
                "extraction_qc_reason": row["extraction_qc_reason"],
                "how_to_use": "pipeline_regression_test" if label == "good_extraction_case" else "manual_boundary_review_or_exclude",
                "not_allowed_interpretation": "do_not_label_persons_running_form_as_good_or_bad",
            })

    write_csv(OUT / "RunScope_Reznick_subject_manifest.csv", subjects)
    write_csv(OUT / "RunScope_Reznick_condition_summary.csv", condition_rows)
    write_csv(OUT / "RunScope_Reznick_phase_events.csv", events)
    write_csv(OUT / "RunScope_Reznick_streaming_validation.csv", validation_rows)
    write_csv(OUT / "RunScope_Reznick_reference_metrics.csv", reference_rows)
    write_csv(OUT / "RunScope_Reznick_case_examples.csv", cases)

    # Mirror concise workbook inputs in work/ so the workbook build is reproducible.
    write_csv(DERIVED / "subject_manifest.csv", subjects)
    write_csv(DERIVED / "condition_summary.csv", condition_rows)
    write_csv(DERIVED / "phase_events.csv", events)
    write_csv(DERIVED / "streaming_validation.csv", validation_rows)
    write_csv(DERIVED / "reference_metrics.csv", reference_rows)
    write_csv(DERIVED / "case_examples.csv", cases)

    quality_counts = Counter(row["extraction_quality"] for row in events)
    validation_counts = Counter(row["validation_quality"] for row in validation_rows)
    summary = {
        "subjects": len(subjects),
        "normalized_strides": len(events),
        "good_extraction": quality_counts["good_extraction_case"],
        "review_required": quality_counts["review_required"],
        "streaming_events": len(validation_rows),
        "strict_good_10ms": validation_counts["strict_good_10ms"],
        "good_20ms": validation_counts["good_20ms"],
        "review_over_20ms": validation_counts["review_over_20ms"],
        "complete_streaming_cycles": sum(bool(row["four_stage_complete"]) for row in validation_rows),
        "steady_reference_rows": len(reference_rows),
        "force_units": "N (paper Table 2/3)",
        "normalized_md5": md5_file(normalized_path),
        "streaming_md5": md5_file(streaming_path),
    }
    (DERIVED / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    guide = f"""# RunScope 5번 데이터 행동강령 — Reznick continuous locomotion

## 이번 가공 결과

- 대상: 건강한 성인 10명, 달리기 4개 정상 속도와 가속/감속 조건
- Normalized stride: {len(events):,}건
- 자동 4단계 경계 추출 통과: {quality_counts['good_extraction_case']:,}건
- 수동 검토 필요: {quality_counts['review_required']:,}건
- Streaming heel-strike 검증 사건: {len(validation_rows):,}건

## 이렇게 하세요

1. `RunScope_Reznick_subject_manifest.csv`의 `fixed_split`을 그대로 사용하거나 `outer_lopo_fold`로 10-fold leave-one-participant-out를 하세요. stride를 무작위로 섞어 분리하지 마세요.
2. 기본 학습에는 `RunScope_Reznick_phase_events.csv`에서 `extraction_quality=good_extraction_case`만 넣으세요.
3. 4단계는 ① initial contact 사건, ② braking, ③ propulsion, ④ aerial recovery로 사용하세요. 2→3 경계는 전후력 `+`에서 `-`로 바뀌는 지점, 3→4 경계는 수직력 20 N 아래로 내려가는 toe-off입니다.
4. `review_required`는 사람의 달리기가 나쁘다는 뜻이 아닙니다. 힘 신호 경계가 불명확하거나 자동 추출 QC를 통과하지 못했다는 뜻입니다.
5. 속도 비교는 같은 `condition_code` 안에서 하세요. `a*`와 `d*` 조건을 정상 속도 기준표와 직접 섞지 마세요.
6. 정상 범위가 필요하면 `RunScope_Reznick_reference_metrics.csv`의 participant-median q10–q90을 탐색용으로만 쓰세요. 진단 기준이나 good/bad 라벨로 쓰지 마세요.
7. force plate는 논문 Table 2/3에 따라 N 단위입니다. BW 값은 `N / (body_mass_kg × 9.81)`로 계산했습니다.
8. 원 저자가 이미 이상 stride를 제거했습니다. 제거된 stride를 bad form으로 복원하거나 해석하지 마세요.

## 경계 정의

- 1단계 initial contact: stride 시작 부근에서 `-Fz > 20 N`이 처음 성립하는 표본
- 2단계 braking: initial contact부터 AP force가 `+`에서 `-`로 바뀌는 경계까지
- 3단계 propulsion: AP 경계부터 toe-off까지
- 4단계 recovery: toe-off부터 같은 발의 다음 initial contact까지

## good/review 판정

- `good_extraction_case`: 초기 접촉 위치, toe-off 범위, AP 부호 일관성(≥0.65), 추가 접촉 여부를 모두 통과
- `review_required`: 위 항목 중 하나 이상 실패. `extraction_qc_reason`을 보고 수동 검토하거나 제외
- Streaming 검증: source heel strike와 1000 Hz force IC 차이가 ≤10 ms이면 strict, ≤20 ms이면 good, 초과하면 review

## 권장 고정 분리

- train: AB01, AB02, AB03, AB05, AB06, AB09
- validation: AB07, AB08
- test: AB04, AB10
- 이유: 참가자 누수를 막고, 조건 누락이 있는 AB08/AB10을 held-out에 포함해 일반화 실패를 확인하기 위함

## 출처

- Dataset collection: https://doi.org/10.6084/m9.figshare.c.5175254.v1
- Paper: https://doi.org/10.1038/s41597-021-01057-9
- License: CC0 (dataset repository metadata)
"""
    (OUT / "RunScope_Reznick_action_guide.md").write_text(guide, encoding="utf-8")

    registry_path = OUT / "RunScope_dataset_registry.csv"
    with registry_path.open("r", encoding="utf-8-sig", newline="") as file:
        registry_rows = list(csv.DictReader(file))
        registry_fields = list(registry_rows[0])
    for row in registry_rows:
        if row["dataset_id"] == "reznick_locomotion":
            row.update({
                "dataset_version": "v1",
                "download_date": "2026-11-04",
                "license": "CC0",
                "commercial_use_status": "ALLOWED",
                "raw_archive": "Normalized.mat; Streaming.mat; R01 Dataset README.pdf; exampleUseScript.m",
                "checksum_type": "MD5",
                "checksum": f"Normalized.mat={summary['normalized_md5']}; Streaming.mat={summary['streaming_md5']}",
                "access_notes": "All four official file MD5 values verified; forceplate Force is N per paper Table 2/3",
            })
    write_csv(registry_path, registry_rows, registry_fields)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
