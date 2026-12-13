from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import h5py
import numpy as np

from process_reznick import (
    DERIVED, EXPECTED_CONDITIONS, FIXED_SPLIT, FORCE_THRESHOLD_N, G, OUT, SOURCE,
    blocks, condition_info, fmt, merge_short_false_runs, participant_details,
    phase23_boundary, quantile, write_csv,
)


def main() -> None:
    normalized_inventory = list(csv.DictReader((OUT / "RunScope_Reznick_condition_summary.csv").open(encoding="utf-8-sig")))
    normalized_lookup = {(row["subject_id"], row["condition_code"]): int(row["n_strides"]) for row in normalized_inventory}

    phase_rows = []
    demographics = {}
    with h5py.File(SOURCE / "Streaming.mat", "r") as h5:
        root = h5["Streaming"]
        for subject in sorted(root.keys()):
            details = participant_details(root[subject])
            mass = float(details["Bodymass"]["value"])
            sex_code = int(float(details["Sex"]["value"]))
            demographics[subject] = {
                "sex_code": sex_code,
                "sex": "female" if sex_code == 1 else "male",
                "age_years": float(details["Age"]["value"]),
                "body_mass_kg": mass,
                "height_mm": float(details["Height"]["value"]),
            }
            run = root[subject]["Run"]
            for trial in sorted(run.keys()):
                speed = float(trial[1:].replace("x", "."))
                group = run[trial]
                for side in ("L", "R"):
                    hs = np.asarray(group["events"][f"{side}HS"], dtype=float).ravel()
                    force = np.asarray(group["forceplates"][f"{side}Force"], dtype=float)
                    knee = np.asarray(group["jointAngles"][f"{side}KneeAngles"], dtype=float)
                    contact_blocks = blocks(merge_short_false_runs((-force[2]) > FORCE_THRESHOLD_N, 5))
                    for index, hs_frame in enumerate(hs):
                        expected = int(round((hs_frame - 1) * 10))
                        next_hs = float(hs[index + 1]) if index + 1 < len(hs) else None
                        candidates = [block for block in contact_blocks if abs(block[0] - expected) <= 150]
                        ic = toe = p23 = None
                        consistency = 0.0
                        method = ""
                        error_ms = None
                        reasons = []
                        if not candidates:
                            reasons.append("no_force_contact_within_150ms")
                        else:
                            ic, toe = min(candidates, key=lambda block: abs(block[0] - expected))
                            p23, consistency, method = phase23_boundary(force[1], ic, toe)
                            error_ms = ic - expected
                            if abs(error_ms) > 40:
                                reasons.append("source_hs_vs_20n_ic_over_40ms")
                            if p23 is None:
                                reasons.append("phase23_not_found")
                            if consistency < 0.65:
                                reasons.append("ap_sign_consistency_below_0.65")
                        complete = bool(next_hs is not None and toe is not None and toe < int(round((next_hs - 1) * 10)))
                        if next_hs is None:
                            reasons.append("no_next_same_side_hs")
                        elif toe is not None and not complete:
                            reasons.append("toe_after_next_same_side_hs")
                        quality = "good_extraction_case" if not reasons else "review_required"
                        duration_s = None if next_hs is None else (next_hs - hs_frame) / 100.0
                        stride_end = None if next_hs is None else int(round((next_hs - 1) * 10))
                        row = {
                            "event_id": f"{subject}_{trial}_{side}_{index + 1:03d}",
                            "subject_id": subject,
                            "outer_lopo_fold": int(subject[-2:]),
                            "fixed_split": FIXED_SPLIT[subject],
                            "condition_code": trial,
                            "nominal_speed_m_s": speed,
                            "side": "left" if side == "L" else "right",
                            "source_hs_frame_100hz": int(hs_frame),
                            "stage1_initial_contact_sample_1000hz": expected + 1,
                            "force_20n_ic_sample_1000hz": "" if ic is None else ic + 1,
                            "force_ic_offset_from_source_hs_ms": fmt(error_ms, 1),
                            "stage2_braking_start_s": fmt(None if ic is None else (ic - expected) / 1000.0, 4),
                            "stage3_propulsion_start_sample_1000hz": "" if p23 is None else p23 + 1,
                            "stage3_propulsion_start_s": fmt(None if p23 is None else (p23 - expected) / 1000.0, 4),
                            "stage4_recovery_start_sample_1000hz": "" if toe is None else toe + 1,
                            "stage4_recovery_start_s": fmt(None if toe is None else (toe - expected) / 1000.0, 4),
                            "next_initial_contact_sample_1000hz": "" if stride_end is None else stride_end + 1,
                            "next_initial_contact_s": fmt(duration_s, 4),
                            "stride_duration_s": fmt(duration_s, 4),
                            "braking_duration_s": fmt(None if ic is None or p23 is None else (p23 - ic) / 1000.0, 4),
                            "propulsion_duration_s": fmt(None if p23 is None or toe is None else (toe - p23) / 1000.0, 4),
                            "recovery_duration_s": fmt(None if toe is None or stride_end is None else (stride_end - toe) / 1000.0, 4),
                            "stance_duration_s": fmt(None if ic is None or toe is None else (toe - ic) / 1000.0, 4),
                            "cadence_spm": fmt(None if not duration_s else 120.0 / duration_s, 3),
                            "phase23_boundary_pct_stance": fmt(None if ic is None or p23 is None or toe is None or toe == ic else (p23 - ic) / (toe - ic) * 100, 3),
                            "phase23_method": method,
                            "ap_sign_consistency": fmt(consistency, 4) if p23 is not None else "",
                            "force_threshold_n": FORCE_THRESHOLD_N,
                            "four_stage_complete": complete,
                            "extraction_quality": quality,
                            "extraction_qc_reason": "pass_all_extraction_qc" if quality == "good_extraction_case" else ";".join(reasons),
                            "good_bad_scope": "algorithmic_extraction_only_not_running_form",
                        }
                        if ic is not None and toe is not None:
                            stance = slice(ic, toe + 1)
                            knee_ic = max(0, min(knee.shape[1] - 1, int(round(ic / 10))))
                            knee_to = max(knee_ic + 1, min(knee.shape[1], int(round(toe / 10)) + 1))
                            knee_end = knee.shape[1] if stride_end is None else max(knee_to, min(knee.shape[1], int(round(stride_end / 10)) + 1))
                            row.update({
                                "peak_vertical_force_n": fmt(float(np.nanmax(-force[2, stance])), 3),
                                "peak_vertical_force_bw": fmt(float(np.nanmax(-force[2, stance])) / (mass * G), 4),
                                "peak_braking_force_bw": fmt(float(np.nanmax(force[1, stance])) / (mass * G), 4),
                                "peak_propulsion_force_bw": fmt(abs(float(np.nanmin(force[1, stance]))) / (mass * G), 4),
                                "knee_flexion_ic_deg": fmt(float(knee[0, knee_ic]), 3),
                                "max_knee_flexion_stance_deg": fmt(float(np.nanmax(knee[0, knee_ic:knee_to])), 3),
                                "max_knee_flexion_recovery_deg": fmt(float(np.nanmax(knee[0, knee_to:knee_end])), 3) if knee_end > knee_to else "",
                            })
                        phase_rows.append(row)

    condition_rows = []
    for subject in sorted(demographics):
        available = sorted({row["condition_code"] for row in phase_rows if row["subject_id"] == subject})
        normalized_available = sorted({condition for (s, condition) in normalized_lookup if s == subject})
        for condition in sorted(set(available) | set(normalized_available)):
            rows = [row for row in phase_rows if row["subject_id"] == subject and row["condition_code"] == condition]
            ctype, speed, acceleration = condition_info(condition)
            condition_rows.append({
                "subject_id": subject,
                "outer_lopo_fold": int(subject[-2:]),
                "fixed_split": FIXED_SPLIT[subject],
                "condition_code": condition,
                "condition_type": ctype,
                "nominal_speed_m_s": fmt(speed, 2),
                "acceleration_m_s2": fmt(acceleration, 2),
                "normalized_stride_inventory": normalized_lookup.get((subject, condition), 0),
                "streaming_phase_events": len(rows),
                "n_good_extraction": sum(row["extraction_quality"] == "good_extraction_case" for row in rows),
                "n_review_required": sum(row["extraction_quality"] == "review_required" for row in rows),
                "phase_source": "Streaming.mat_forceplate" if rows else "not_extracted_from_normalized_force",
            })

    subject_rows = []
    for subject in sorted(demographics):
        rows = [row for row in phase_rows if row["subject_id"] == subject]
        norm_conditions = sorted({condition for (s, condition) in normalized_lookup if s == subject})
        stream_conditions = sorted({row["condition_code"] for row in rows})
        subject_rows.append({
            "subject_id": subject,
            **demographics[subject],
            "outer_lopo_fold": int(subject[-2:]),
            "fixed_split": FIXED_SPLIT[subject],
            "normalized_conditions": ";".join(norm_conditions),
            "streaming_run_conditions": ";".join(stream_conditions),
            "missing_expected_normalized_conditions": ";".join(sorted(set(EXPECTED_CONDITIONS) - set(norm_conditions))),
            "n_streaming_phase_events": len(rows),
            "n_good_extraction": sum(row["extraction_quality"] == "good_extraction_case" for row in rows),
            "n_review_required": sum(row["extraction_quality"] == "review_required" for row in rows),
            "split_rule": "participant_level_no_stride_leakage",
        })

    validation_rows = []
    for row in phase_rows:
        error = row["force_ic_offset_from_source_hs_ms"]
        if error == "":
            validation = "review_no_force_match"
        elif abs(float(error)) <= 10:
            validation = "strict_good_10ms"
        elif abs(float(error)) <= 20:
            validation = "good_20ms"
        else:
            validation = "review_over_20ms"
        validation_rows.append({
            "event_id": row["event_id"],
            "subject_id": row["subject_id"],
            "condition_code": row["condition_code"],
            "side": row["side"],
            "source_hs_frame_100hz": row["source_hs_frame_100hz"],
            "force_20n_ic_sample_1000hz": row["force_20n_ic_sample_1000hz"],
            "ic_alignment_error_ms": error,
            "alignment_class": validation,
            "four_stage_complete": row["four_stage_complete"],
            "phase_extraction_quality": row["extraction_quality"],
            "quality_scope": "event_alignment_and_extraction_only_not_running_form",
        })

    subject_metrics = defaultdict(lambda: defaultdict(list))
    metric_names = [
        "stride_duration_s", "stance_duration_s", "recovery_duration_s", "cadence_spm",
        "phase23_boundary_pct_stance", "peak_vertical_force_bw", "peak_braking_force_bw",
        "peak_propulsion_force_bw", "knee_flexion_ic_deg", "max_knee_flexion_stance_deg",
        "max_knee_flexion_recovery_deg",
    ]
    for row in phase_rows:
        if row["extraction_quality"] != "good_extraction_case":
            continue
        for metric in metric_names:
            if row.get(metric, "") != "":
                subject_metrics[(row["subject_id"], row["condition_code"])][metric].append(float(row[metric]))
    across = defaultdict(lambda: defaultdict(list))
    for (subject, condition), values in subject_metrics.items():
        for metric, items in values.items():
            across[condition][metric].append(float(np.median(items)))
    reference_rows = []
    for condition in sorted(across):
        speed = float(condition[1:].replace("x", "."))
        for metric in sorted(across[condition]):
            values = across[condition][metric]
            reference_rows.append({
                "condition_code": condition,
                "speed_m_s": speed,
                "metric": metric,
                "n_subjects": len(values),
                "q10_subject_median": fmt(quantile(values, .10), 4),
                "median_subject_median": fmt(quantile(values, .50), 4),
                "q90_subject_median": fmt(quantile(values, .90), 4),
                "reference_scope": "exploratory_able_bodied_reference_not_clinical_good_bad",
                "aggregation": "stride_median_within_subject_then_across_subject_quantiles",
            })

    good_cases = sorted(
        (row for row in phase_rows if row["extraction_quality"] == "good_extraction_case"),
        key=lambda row: (-float(row["ap_sign_consistency"]), abs(float(row["force_ic_offset_from_source_hs_ms"]))),
    )[:8]
    review_cases = sorted(
        (row for row in phase_rows if row["extraction_quality"] == "review_required"),
        key=lambda row: (row["extraction_qc_reason"], row["event_id"]),
    )[:8]
    cases = []
    for label, rows in (("good_extraction_case", good_cases), ("review_required", review_cases)):
        for row in rows:
            cases.append({
                "case_label": label,
                "event_id": row["event_id"],
                "subject_id": row["subject_id"],
                "condition_code": row["condition_code"],
                "ap_sign_consistency": row["ap_sign_consistency"],
                "ic_alignment_error_ms": row["force_ic_offset_from_source_hs_ms"],
                "extraction_qc_reason": row["extraction_qc_reason"],
                "how_to_use": "pipeline_regression_test" if label == "good_extraction_case" else "manual_boundary_review_or_exclude",
                "not_allowed_interpretation": "do_not_label_persons_running_form_as_good_or_bad",
            })

    write_csv(OUT / "RunScope_Reznick_subject_manifest.csv", subject_rows)
    write_csv(OUT / "RunScope_Reznick_condition_summary.csv", condition_rows)
    write_csv(OUT / "RunScope_Reznick_phase_events.csv", phase_rows)
    write_csv(OUT / "RunScope_Reznick_streaming_validation.csv", validation_rows)
    write_csv(OUT / "RunScope_Reznick_reference_metrics.csv", reference_rows)
    write_csv(OUT / "RunScope_Reznick_case_examples.csv", cases)
    for source, name in [
        (subject_rows, "subject_manifest.csv"), (condition_rows, "condition_summary.csv"),
        (phase_rows, "phase_events.csv"), (validation_rows, "streaming_validation.csv"),
        (reference_rows, "reference_metrics.csv"), (cases, "case_examples.csv"),
    ]:
        write_csv(DERIVED / name, source)

    qc = Counter(row["extraction_quality"] for row in phase_rows)
    alignment = Counter(row["alignment_class"] for row in validation_rows)
    summary = json.loads((DERIVED / "summary.json").read_text(encoding="utf-8"))
    summary.update({
        "normalized_stride_inventory": summary.pop("normalized_strides", 4208),
        "streaming_phase_events": len(phase_rows),
        "good_extraction": qc["good_extraction_case"],
        "review_required": qc["review_required"],
        "four_stage_complete": sum(bool(row["four_stage_complete"]) for row in phase_rows),
        "strict_good_10ms": alignment["strict_good_10ms"],
        "good_20ms": alignment["good_20ms"],
        "review_over_20ms": alignment["review_over_20ms"],
        "review_no_force_match": alignment["review_no_force_match"],
        "steady_reference_rows": len(reference_rows),
        "primary_phase_source": "Streaming.mat (1000 Hz forceplate)",
    })
    (DERIVED / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    guide = f"""# RunScope 5번 데이터 행동강령 — Reznick continuous locomotion

## 이번 가공 결과

- 참가자: 10명
- Normalized 달리기 stride 인벤토리: {summary['normalized_stride_inventory']:,}건
- Streaming 4단계 사건: {len(phase_rows):,}건
- 자동 경계 추출 통과: {qc['good_extraction_case']:,}건
- 수동 검토 필요: {qc['review_required']:,}건

## 이 순서대로 하세요

1. `RunScope_Reznick_subject_manifest.csv`의 `fixed_split`을 그대로 쓰거나 `outer_lopo_fold`로 10-fold leave-one-participant-out를 하세요. stride 행을 무작위로 섞지 마세요.
2. 기본 학습은 `RunScope_Reznick_phase_events.csv`에서 `extraction_quality=good_extraction_case`만 선택하세요.
3. 4단계는 ① source initial contact, ② braking, ③ propulsion, ④ aerial recovery입니다. 2→3은 AP force가 +에서 −로 바뀌는 지점, 3→4는 수직력 20 N toe-off입니다.
4. `review_required`는 달리기 자세가 나쁘다는 뜻이 아닙니다. 자동 경계 추출이나 신호 정렬을 다시 봐야 한다는 뜻입니다.
5. `strict_good_10ms`와 `good_20ms`는 source heel-strike와 20 N force 접촉의 정렬 오차 등급일 뿐 자세 등급이 아닙니다.
6. 같은 `condition_code` 안에서 비교하세요. 속도가 다른 행을 한 기준 범위로 합치지 마세요.
7. 기준 범위가 필요하면 `RunScope_Reznick_reference_metrics.csv`의 participant-median q10–q90을 탐색용으로만 쓰세요. s2x2처럼 `n_subjects`가 작으면 기준으로 쓰지 마세요.
8. force plate는 논문 Table 2/3에 따라 N 단위로 처리했고 BW는 `N/(kg×9.81)`로 계산했습니다.
9. 원 저자가 제거한 이상 stride와 이번 `review_required`를 사람의 bad form 라벨로 바꾸지 마세요.

## good/review 규칙

- good: force 접촉 발견, 같은 발 다음 HS 존재, toe-off가 다음 HS보다 앞, AP 부호 일관성 ≥0.65, source HS와 20 N IC 차이 ≤40 ms
- review: 위 조건 중 하나라도 실패. `extraction_qc_reason`을 확인해 수동 검토 또는 제외

## 권장 고정 분리

- train: AB01, AB02, AB03, AB05, AB06, AB09
- validation: AB07, AB08
- test: AB04, AB10
- 참가자 누수를 막고, 조건 누락이 있는 AB08/AB10을 held-out에 포함해 일반화 실패를 확인합니다.

## 출처

- Dataset: https://doi.org/10.6084/m9.figshare.c.5175254.v1
- Paper: https://doi.org/10.1038/s41597-021-01057-9
- License: CC0
"""
    (OUT / "RunScope_Reznick_action_guide.md").write_text(guide, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
