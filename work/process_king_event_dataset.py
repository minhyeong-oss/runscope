#!/usr/bin/env python3
"""Create reproducible RunScope derivatives for the King IC/TO timing dataset.

The source workbook is never modified.  Only the official ``All data`` sheet is
used.  The workbook contains event timestamps, not raw waveforms; therefore the
support-to-propulsion boundary is explicitly stored as an external surrogate,
never as native ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(".")
SOURCE = Path(
    "../"
    "Data for Initial contact and toe off event identification for treadmill running at different speeds/"
    "All Subjects All Speeds Combined Data File.xlsx"
)
FUKUCHI_REFERENCE = BASE_DIR / "outputs" / "RunScope_Fukuchi_reference_metrics.csv"
DERIVED_DIR = BASE_DIR / "work" / "king_derived"
OUTPUT_DIR = BASE_DIR / "outputs"

DATASET = "King treadmill running IC/TO event timing dataset"
DOI = "10.17632/pxy6j5hyjz.1"
PAPER_DOI = "10.1016/j.jbiomech.2019.04.023"
SOURCE_SHEET = "All data"
RANDOM_SEED = 20261101


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(text: str) -> str:
    return hashlib.sha256(f"{RANDOM_SEED}:{text}".encode("utf-8")).hexdigest()


def assign_splits(subject_class: dict[int, str]) -> dict[int, dict[str, object]]:
    """Balanced, deterministic participant-level 10/2/2 and five-fold split."""
    groups: dict[str, list[int]] = defaultdict(list)
    for subject, strike in subject_class.items():
        groups[strike].append(subject)
    for strike in groups:
        groups[strike] = sorted(groups[strike], key=lambda s: stable_hash(f"fixed:{strike}:{s}"))

    fixed: dict[int, str] = {}
    # Seven participants per self-reported class: 5 train, 1 validation, 1 test.
    for subjects in groups.values():
        for subject in subjects[:5]:
            fixed[subject] = "train"
        fixed[subjects[5]] = "validation"
        fixed[subjects[6]] = "test"

    # Greedy fold balancing within self-reported strike class.
    fold: dict[int, int] = {}
    fold_total = [0] * 5
    fold_class = {strike: [0] * 5 for strike in groups}
    for strike in sorted(groups):
        for subject in sorted(groups[strike], key=lambda s: stable_hash(f"fold:{strike}:{s}")):
            target = min(range(5), key=lambda f: (fold_class[strike][f], fold_total[f], f))
            fold[subject] = target + 1
            fold_total[target] += 1
            fold_class[strike][target] += 1

    return {subject: {"split": fixed[subject], "fold_5": fold[subject]} for subject in subject_class}


def load_propulsion_reference() -> tuple[np.ndarray, np.ndarray, str]:
    reference = pd.read_csv(FUKUCHI_REFERENCE)
    rows = reference[reference["metric_code"] == "propulsion_start_pct_stance"].copy()
    rows = rows.sort_values("speed_m_s")
    if len(rows) != 3:
        raise ValueError("Expected three Fukuchi propulsion-start reference speeds")
    speeds = rows["speed_m_s"].to_numpy(dtype=float)
    fractions = rows["median"].to_numpy(dtype=float) / 100.0
    detail = "; ".join(
        f"{speed:.1f} m/s={fraction * 100:.3f}% stance"
        for speed, fraction in zip(speeds, fractions, strict=True)
    )
    return speeds, fractions, detail


def propulsion_fraction(speed: float, ref_speeds: np.ndarray, ref_fractions: np.ndarray) -> float:
    # Clamp outside 2.5–4.5 m/s; interpolate linearly inside that range.
    return float(np.interp(speed, ref_speeds, ref_fractions))


def load_auxiliary_foot_maps() -> tuple[dict[tuple, dict], dict[tuple, dict]]:
    """Recover L/R from the workbook's FFS/RFS working sheets.

    Those sheets are not used for event timing or labels.  They are used only
    to recover the explicit Foot field, with provenance retained per event.
    """
    sheets = pd.read_excel(
        SOURCE,
        sheet_name=["FFS", "RFS"],
        usecols="A:N",
        engine="openpyxl",
    )
    strict_candidates: dict[tuple, list[dict]] = defaultdict(list)
    fallback_candidates: dict[tuple, list[dict]] = defaultdict(list)
    for sheet_name, frame in sheets.items():
        for zero_index, row in frame.iterrows():
            if pd.isna(row["Subject #"]):
                continue
            old_subject = int(row["Subject #"])
            if not 34 <= old_subject <= 47:
                continue
            speed_m_s = round(float(row["Speed"]) * 0.447, 6)
            record = {
                "foot_side": str(row["Foot"]),
                "foot_source_sheet": sheet_name,
                "foot_source_row": int(zero_index) + 2,
                "old_subject_id": old_subject,
                "working_speed_mph": float(row["Speed"]),
            }
            strict_key = (
                old_subject,
                speed_m_s,
                str(row["SRFS"]),
                round(float(row["ICFP"]), 6),
                round(float(row["TOFP"]), 6),
                str(row["FSCategory"]),
            )
            fallback_key = (old_subject, speed_m_s, round(float(row["ICFP"]), 6))
            strict_candidates[strict_key].append(record)
            fallback_candidates[fallback_key].append(record)

    strict = {key: values[0] for key, values in strict_candidates.items() if len(values) == 1}
    fallback = {key: values[0] for key, values in fallback_candidates.items() if len(values) == 1}
    return strict, fallback


def q10(series: pd.Series) -> float:
    return float(series.quantile(0.10))


def q90(series: pd.Series) -> float:
    return float(series.quantile(0.90))


def build_events(raw: pd.DataFrame, split_map: dict[int, dict[str, object]]) -> pd.DataFrame:
    ref_speeds, ref_fractions, _ = load_propulsion_reference()
    foot_strict, foot_fallback = load_auxiliary_foot_maps()

    rename = {
        "Subject #": "subject_number",
        "Speed": "speed_m_s",
        "Self Reported FootStrike": "self_reported_foot_strike",
        "ICMIlner": "ic_milner_s",
        "ICAlvim": "ic_alvim_s",
        "ICAlvim-mod": "ic_alvim_mod_s",
        "ICFP": "ic_forceplate_s",
        "TOFellin": "to_fellin_s",
        "TOFP": "to_forceplate_s",
        "FSCategory (measured)": "measured_foot_strike",
    }
    events = raw.rename(columns=rename).copy()
    events["source_row"] = np.arange(2, len(events) + 2)
    events["subject_number"] = events["subject_number"].astype(int)
    events["subject_id"] = events["subject_number"].map(lambda value: f"KING{value:02d}")
    events["speed_code"] = events["speed_m_s"].map(lambda value: f"V{int(round(value * 1000)):04d}")
    events["condition_id"] = events["subject_id"] + "_" + events["speed_code"]
    events["split"] = events["subject_number"].map(lambda value: split_map[value]["split"])
    events["fold_5"] = events["subject_number"].map(lambda value: split_map[value]["fold_5"]).astype(int)

    foot_records = []
    for row in events.itertuples(index=False):
        old_subject = int(row.subject_number) + 33
        speed = round(float(row.speed_m_s), 6)
        strict_key = (
            old_subject,
            speed,
            str(row.self_reported_foot_strike),
            round(float(row.ic_forceplate_s), 6),
            round(float(row.to_forceplate_s), 6),
            str(row.measured_foot_strike),
        )
        record = foot_strict.get(strict_key)
        method = "strict_gt_key"
        if record is None:
            fallback_key = (old_subject, speed, round(float(row.ic_forceplate_s), 6))
            record = foot_fallback.get(fallback_key)
            method = "unique_subject_speed_icfp_fallback"
        if record is None:
            raise ValueError(f"Unable to recover a unique foot for source row {row.source_row}")
        foot_records.append({**record, "foot_match_method": method})
    foot_frame = pd.DataFrame(foot_records)
    events = pd.concat([events.reset_index(drop=True), foot_frame], axis=1)

    events = events.sort_values(["subject_number", "speed_m_s", "ic_forceplate_s"], kind="stable").reset_index(drop=True)
    events["contact_index"] = events.groupby(["subject_number", "speed_m_s"]).cumcount() + 1
    events["event_id"] = events.apply(
        lambda row: f"{row.subject_id}_{row.speed_code}_E{int(row.contact_index):03d}", axis=1
    )

    events["relative_foot"] = np.where(events["contact_index"] % 2 == 1, "A", "B")
    events["absolute_foot_side"] = events["foot_side"]
    events["relative_foot_method"] = "observed_contact_order_parity"
    events["absolute_foot_from_auxiliary_sheet"] = True
    events["foot_speed_conversion"] = "working_sheet_mph_x_0.447"

    for column in [
        "ic_milner_s", "ic_alvim_s", "ic_alvim_mod_s", "ic_forceplate_s", "to_fellin_s", "to_forceplate_s"
    ]:
        events[column] = pd.to_numeric(events[column], errors="raise")

    events["ic_milner_error_ms"] = (events["ic_milner_s"] - events["ic_forceplate_s"]) * 1000.0
    events["ic_alvim_error_ms"] = (events["ic_alvim_s"] - events["ic_forceplate_s"]) * 1000.0
    events["ic_alvim_mod_error_ms"] = (events["ic_alvim_mod_s"] - events["ic_forceplate_s"]) * 1000.0
    events["to_fellin_error_ms"] = (events["to_fellin_s"] - events["to_forceplate_s"]) * 1000.0
    for source in ["ic_milner", "ic_alvim", "ic_alvim_mod", "to_fellin"]:
        events[f"{source}_abs_error_ms"] = events[f"{source}_error_ms"].abs()

    tolerance = 1e-7
    strict = (
        (events["ic_milner_abs_error_ms"] <= 10.0 + tolerance)
        & (events["to_fellin_abs_error_ms"] <= 10.0 + tolerance)
    )
    usable = (
        (events["ic_milner_abs_error_ms"] <= 20.0 + tolerance)
        & (events["to_fellin_abs_error_ms"] <= 20.0 + tolerance)
    )
    events["detection_quality"] = np.select(
        [strict, usable],
        ["strict_good_10ms", "good_20ms"],
        default="review_over_20ms",
    )
    events["good_detection_20ms"] = usable
    events["strict_good_detection_10ms"] = strict
    events["good_bad_scope"] = "event_detection_accuracy_only"
    events["running_form_good_bad_available"] = False

    events["event_order_qc"] = events["ic_forceplate_s"] < events["to_forceplate_s"]
    events["stance_duration_s"] = events["to_forceplate_s"] - events["ic_forceplate_s"]
    events["phase23_boundary_fraction_stance"] = events["speed_m_s"].map(
        lambda speed: propulsion_fraction(float(speed), ref_speeds, ref_fractions)
    )
    events["phase23_boundary_estimated_s"] = (
        events["ic_forceplate_s"]
        + events["phase23_boundary_fraction_stance"] * events["stance_duration_s"]
    )
    events["phase23_boundary_midstance_sensitivity_s"] = (
        events["ic_forceplate_s"] + 0.5 * events["stance_duration_s"]
    )
    events["phase23_boundary_source"] = "external_Fukuchi_speed_interpolated_median"
    events["phase23_boundary_ground_truth_available"] = False
    events["phase23_boundary_warning"] = "surrogate_only_not_native_ground_truth"

    events["stage1_landing_event_s"] = events["ic_forceplate_s"]
    events["stage1_boundary_source"] = "force_plate_IC_ground_truth"
    events["stage2_support_start_s"] = events["ic_forceplate_s"]
    events["stage2_support_end_estimated_s"] = events["phase23_boundary_estimated_s"]
    events["stage2_support_duration_estimated_s"] = (
        events["phase23_boundary_estimated_s"] - events["ic_forceplate_s"]
    )
    events["stage3_propulsion_start_estimated_s"] = events["phase23_boundary_estimated_s"]
    events["stage3_propulsion_end_s"] = events["to_forceplate_s"]
    events["stage3_propulsion_duration_estimated_s"] = (
        events["to_forceplate_s"] - events["phase23_boundary_estimated_s"]
    )

    group_cols = ["subject_number", "speed_m_s"]
    events["next_contact_ic_s"] = events.groupby(group_cols)["ic_forceplate_s"].shift(-1)
    foot_group_cols = ["subject_number", "speed_m_s", "absolute_foot_side"]
    events["next_same_foot_ic_s"] = events.groupby(foot_group_cols)["ic_forceplate_s"].shift(-1)
    events["next_same_foot_contact_index"] = events.groupby(foot_group_cols)["contact_index"].shift(-1)
    events["step_interval_s"] = events["next_contact_ic_s"] - events["ic_forceplate_s"]
    events["stride_interval_s"] = events["next_same_foot_ic_s"] - events["ic_forceplate_s"]
    events["stage4_recovery_start_s"] = events["to_forceplate_s"]
    events["stage4_recovery_end_s"] = events["next_same_foot_ic_s"]
    events["stage4_recovery_duration_s"] = (
        events["next_same_foot_ic_s"] - events["to_forceplate_s"]
    )

    events["cycle_complete_qc"] = events["next_same_foot_ic_s"].notna()
    events["contact_sequence_qc"] = (
        events["cycle_complete_qc"]
        & ((events["next_same_foot_contact_index"] - events["contact_index"]) == 2)
    )
    events["high_confidence_four_stage_cycle"] = (
        events["event_order_qc"] & events["cycle_complete_qc"] & events["contact_sequence_qc"]
    )
    events["cycle_qc_label"] = np.select(
        [~events["cycle_complete_qc"], ~events["contact_sequence_qc"]],
        ["incomplete_boundary", "review_contact_gap"],
        default="complete_surrogate_cycle",
    )
    events["algorithm_agreement_qc"] = events["good_detection_20ms"]
    events["recommended_use"] = np.select(
        [
            events["high_confidence_four_stage_cycle"] & events["good_detection_20ms"],
            events["high_confidence_four_stage_cycle"],
        ],
        ["preferred_detection_and_phase_analysis", "phase_analysis_with_detection_review"],
        default="boundary_or_gap_review_only",
    )
    events["four_stage_rule_ko"] = (
        "1 착지=ICFP; 2 버티기=ICFP~외부 추정 경계; "
        "3 밀어내기=외부 추정 경계~TOFP; 4 회수=TOFP~보조시트로 복원한 동일 발 다음 ICFP"
    )

    column_order = [
        "dataset", "source_doi", "paper_doi", "source_sheet", "source_row", "event_id",
        "subject_id", "subject_number", "speed_code", "speed_m_s", "condition_id", "contact_index",
        "self_reported_foot_strike", "measured_foot_strike", "relative_foot", "absolute_foot_side",
        "relative_foot_method", "absolute_foot_from_auxiliary_sheet", "foot_source_sheet", "foot_source_row",
        "foot_match_method", "old_subject_id", "working_speed_mph", "foot_speed_conversion", "split", "fold_5",
        "ic_milner_s", "ic_alvim_s", "ic_alvim_mod_s", "ic_forceplate_s", "to_fellin_s", "to_forceplate_s",
        "ic_milner_error_ms", "ic_milner_abs_error_ms", "ic_alvim_error_ms", "ic_alvim_abs_error_ms",
        "ic_alvim_mod_error_ms", "ic_alvim_mod_abs_error_ms", "to_fellin_error_ms", "to_fellin_abs_error_ms",
        "detection_quality", "good_detection_20ms", "strict_good_detection_10ms", "good_bad_scope",
        "running_form_good_bad_available", "event_order_qc", "stance_duration_s",
        "stage1_landing_event_s", "stage1_boundary_source", "stage2_support_start_s",
        "stage2_support_end_estimated_s", "stage2_support_duration_estimated_s",
        "stage3_propulsion_start_estimated_s", "stage3_propulsion_end_s",
        "stage3_propulsion_duration_estimated_s", "phase23_boundary_fraction_stance",
        "phase23_boundary_estimated_s", "phase23_boundary_midstance_sensitivity_s",
        "phase23_boundary_source", "phase23_boundary_ground_truth_available", "phase23_boundary_warning",
        "next_contact_ic_s", "step_interval_s", "next_same_foot_ic_s", "next_same_foot_contact_index", "stride_interval_s",
        "stage4_recovery_start_s", "stage4_recovery_end_s", "stage4_recovery_duration_s",
        "cycle_complete_qc", "contact_sequence_qc", "high_confidence_four_stage_cycle", "cycle_qc_label",
        "algorithm_agreement_qc", "recommended_use", "four_stage_rule_ko",
    ]
    events["dataset"] = DATASET
    events["source_doi"] = DOI
    events["paper_doi"] = PAPER_DOI
    events["source_sheet"] = SOURCE_SHEET
    return events[column_order]


def build_subject_manifest(events: pd.DataFrame, split_map: dict[int, dict[str, object]]) -> pd.DataFrame:
    rows = []
    for subject, group in events.groupby("subject_number", sort=True):
        reported = str(group["self_reported_foot_strike"].mode().iloc[0])
        rows.append({
            "dataset": DATASET,
            "source_doi": DOI,
            "subject_id": f"KING{int(subject):02d}",
            "subject_number": int(subject),
            "self_reported_foot_strike": reported,
            "n_speeds": int(group["speed_m_s"].nunique()),
            "n_contacts": int(len(group)),
            "measured_RFS_contacts": int((group["measured_foot_strike"] == "RFS").sum()),
            "measured_nRFS_contacts": int((group["measured_foot_strike"] == "nRFS").sum()),
            "self_vs_measured_agreement_pct": float(
                np.mean(
                    np.where(
                        reported == "RFS",
                        group["measured_foot_strike"] == "RFS",
                        group["measured_foot_strike"] == "nRFS",
                    )
                ) * 100.0
            ),
            "split": split_map[int(subject)]["split"],
            "fold_5": split_map[int(subject)]["fold_5"],
            "grouped_split_rule": "all six speeds and all contacts remain with participant",
            "absolute_foot_side_available": True,
            "absolute_foot_side_source": "auxiliary FFS/RFS sheets with unique event linkage",
            "running_form_good_bad_label_available": False,
        })
    return pd.DataFrame(rows)


def build_condition_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (subject, speed), group in events.groupby(["subject_number", "speed_m_s"], sort=True):
        valid_step = group["step_interval_s"].dropna()
        valid_recovery = group.loc[group["high_confidence_four_stage_cycle"], "stage4_recovery_duration_s"].dropna()
        median_step = float(valid_step.median())
        reported = str(group["self_reported_foot_strike"].iloc[0])
        agreement = np.where(
            reported == "RFS",
            group["measured_foot_strike"] == "RFS",
            group["measured_foot_strike"] == "nRFS",
        )
        rows.append({
            "dataset": DATASET,
            "subject_id": str(group["subject_id"].iloc[0]),
            "subject_number": int(subject),
            "speed_code": str(group["speed_code"].iloc[0]),
            "speed_m_s": float(speed),
            "self_reported_foot_strike": reported,
            "split": str(group["split"].iloc[0]),
            "fold_5": int(group["fold_5"].iloc[0]),
            "n_contacts": int(len(group)),
            "n_measured_RFS": int((group["measured_foot_strike"] == "RFS").sum()),
            "n_measured_nRFS": int((group["measured_foot_strike"] == "nRFS").sum()),
            "self_vs_measured_agreement_pct": float(np.mean(agreement) * 100.0),
            "strict_good_10ms_count": int(group["strict_good_detection_10ms"].sum()),
            "good_20ms_count": int(group["good_detection_20ms"].sum()),
            "good_20ms_rate_pct": float(group["good_detection_20ms"].mean() * 100.0),
            "review_over_20ms_count": int((~group["good_detection_20ms"]).sum()),
            "complete_surrogate_cycle_count": int(group["cycle_complete_qc"].sum()),
            "high_confidence_four_stage_cycle_count": int(group["high_confidence_four_stage_cycle"].sum()),
            "median_stance_ms": float(group["stance_duration_s"].median() * 1000.0),
            "median_step_interval_s": median_step,
            "cadence_spm": float(60.0 / median_step),
            "median_recovery_ms": float(valid_recovery.median() * 1000.0) if len(valid_recovery) else np.nan,
            "phase23_boundary_fraction_stance": float(group["phase23_boundary_fraction_stance"].iloc[0]),
            "phase23_boundary_source": "external_Fukuchi_speed_interpolated_median",
        })
    return pd.DataFrame(rows)


def build_detection_accuracy(events: pd.DataFrame) -> pd.DataFrame:
    algorithms = [
        ("ICMilner", "IC", "ic_milner_error_ms"),
        ("ICAlvim", "IC", "ic_alvim_error_ms"),
        ("ICAlvim-mod", "IC", "ic_alvim_mod_error_ms"),
        ("TOFellin", "TO", "to_fellin_error_ms"),
    ]
    rows = []
    speed_groups: list[tuple[str, pd.DataFrame]] = [("ALL", events)]
    speed_groups.extend((f"{speed:.3f}", group) for speed, group in events.groupby("speed_m_s", sort=True))
    for speed_label, group in speed_groups:
        for algorithm, event_type, error_column in algorithms:
            error = group[error_column].dropna().astype(float)
            absolute = error.abs()
            rows.append({
                "dataset": DATASET,
                "speed_group": speed_label,
                "speed_m_s": np.nan if speed_label == "ALL" else float(speed_label),
                "algorithm": algorithm,
                "event_type": event_type,
                "reference_event": "ICFP" if event_type == "IC" else "TOFP",
                "n_events": int(len(error)),
                "mean_signed_error_ms": float(error.mean()),
                "median_signed_error_ms": float(error.median()),
                "mae_ms": float(absolute.mean()),
                "median_absolute_error_ms": float(absolute.median()),
                "p95_absolute_error_ms": float(absolute.quantile(0.95)),
                "within_10ms_count": int((absolute <= 10.0 + 1e-7).sum()),
                "within_10ms_pct": float((absolute <= 10.0 + 1e-7).mean() * 100.0),
                "within_20ms_count": int((absolute <= 20.0 + 1e-7).sum()),
                "within_20ms_pct": float((absolute <= 20.0 + 1e-7).mean() * 100.0),
                "interpretation": "algorithm timing accuracy only; not running-form quality",
            })
    return pd.DataFrame(rows)


def build_speed_reference(condition_summary: pd.DataFrame) -> pd.DataFrame:
    metric_map = {
        "cadence_spm": ("Cadence", "spm", "whole_cycle"),
        "median_stance_ms": ("Median stance duration", "ms", "stance"),
        "median_recovery_ms": ("Median recovery duration", "ms", "recovery"),
        "good_20ms_rate_pct": ("ICMilner + TOFellin within 20 ms", "%", "detection_qc"),
        "self_vs_measured_agreement_pct": ("Self-report vs measured strike agreement", "%", "foot_strike"),
        "phase23_boundary_fraction_stance": ("External phase 2→3 surrogate", "fraction stance", "support_to_propulsion"),
    }
    rows = []
    for speed, group in condition_summary.groupby("speed_m_s", sort=True):
        for metric, (label, unit, phase) in metric_map.items():
            values = group[metric].dropna().astype(float)
            rows.append({
                "dataset": DATASET,
                "speed_code": str(group["speed_code"].iloc[0]),
                "speed_m_s": float(speed),
                "metric_code": metric,
                "metric_label": label,
                "phase": phase,
                "unit": unit,
                "n_subjects": int(len(values)),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "q10_exploratory_low": q10(values),
                "median": float(values.median()),
                "q90_exploratory_high": q90(values),
                "reference_status": "exploratory_14_subjects",
                "label_rule_ko": "속도별 q10~q90은 탐색 범위일 뿐 good/bad 또는 임상 기준이 아님",
            })
    return pd.DataFrame(rows)


def build_cases(events: pd.DataFrame) -> pd.DataFrame:
    cases: list[pd.DataFrame] = []

    strict = events[events["detection_quality"] == "strict_good_10ms"].copy()
    strict["case_type"] = "strict_good_detection"
    strict["case_reason"] = "ICMilner and TOFellin both within 10 ms of force plate"
    strict["rank_score"] = strict["ic_milner_abs_error_ms"] + strict["to_fellin_abs_error_ms"]
    cases.append(strict.nsmallest(6, "rank_score"))

    good20 = events[events["detection_quality"] == "good_20ms"].copy()
    good20["case_type"] = "usable_good_20ms"
    good20["case_reason"] = "both errors within 20 ms but at least one exceeds 10 ms"
    good20["rank_score"] = good20[["ic_milner_abs_error_ms", "to_fellin_abs_error_ms"]].max(axis=1)
    cases.append(good20.nlargest(6, "rank_score"))

    review = events[events["detection_quality"] == "review_over_20ms"].copy()
    review["case_type"] = "review_detection"
    review["case_reason"] = "ICMilner or TOFellin exceeds 20 ms vs force plate"
    review["rank_score"] = review[["ic_milner_abs_error_ms", "to_fellin_abs_error_ms"]].max(axis=1)
    cases.append(review.nlargest(8, "rank_score"))

    incomplete = events[events["cycle_qc_label"] == "incomplete_boundary"].copy()
    incomplete["case_type"] = "incomplete_phase4_boundary"
    incomplete["case_reason"] = "condition-end event has no observed i+2 IC; not a bad run"
    incomplete["rank_score"] = incomplete["contact_index"].astype(float)
    cases.append(incomplete.groupby(["subject_number", "speed_m_s"], sort=True).tail(1).head(6))

    gap = events[events["cycle_qc_label"] == "review_contact_gap"].copy()
    gap["case_type"] = "review_contact_gap"
    gap["case_reason"] = "same-foot link is valid, but one opposite-foot contact is absent from observed order"
    gap["rank_score"] = gap["stride_interval_s"]
    cases.append(gap)

    selected = pd.concat(cases, ignore_index=True)
    columns = [
        "case_type", "case_reason", "event_id", "subject_id", "speed_m_s", "contact_index",
        "self_reported_foot_strike", "measured_foot_strike", "absolute_foot_side", "foot_match_method", "ic_forceplate_s",
        "to_forceplate_s", "ic_milner_error_ms", "to_fellin_error_ms", "detection_quality",
        "cycle_qc_label", "high_confidence_four_stage_cycle", "recommended_use", "rank_score",
    ]
    return selected[columns]


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL, na_rep="")


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_excel(SOURCE, sheet_name=SOURCE_SHEET, engine="openpyxl")
    expected_columns = [
        "Subject #", "Speed", "Self Reported FootStrike", "ICMIlner", "ICAlvim",
        "ICAlvim-mod", "ICFP", "TOFellin", "TOFP", "FSCategory (measured)",
    ]
    if list(raw.columns) != expected_columns:
        raise ValueError(f"Unexpected All data columns: {list(raw.columns)}")
    if len(raw) != 4491 or raw.isna().any().any():
        raise ValueError("Source integrity check failed: expected 4,491 complete rows")

    subject_class = {
        int(subject): str(group["Self Reported FootStrike"].mode().iloc[0])
        for subject, group in raw.groupby("Subject #")
    }
    split_map = assign_splits(subject_class)
    events = build_events(raw, split_map)
    subjects = build_subject_manifest(events, split_map)
    conditions = build_condition_summary(events)
    detection = build_detection_accuracy(events)
    reference = build_speed_reference(conditions)
    cases = build_cases(events)
    ref_speeds, ref_fractions, propulsion_detail = load_propulsion_reference()

    outputs = {
        "subject_manifest.csv": subjects,
        "condition_summary.csv": conditions,
        "four_stage_events.csv": events,
        "detection_accuracy.csv": detection,
        "speed_reference.csv": reference,
        "case_examples.csv": cases,
    }
    for filename, frame in outputs.items():
        write_csv(frame, DERIVED_DIR / filename)

    output_names = {
        "subject_manifest.csv": "RunScope_King_subject_manifest.csv",
        "condition_summary.csv": "RunScope_King_condition_summary.csv",
        "four_stage_events.csv": "RunScope_King_four_stage_events.csv",
        "detection_accuracy.csv": "RunScope_King_detection_accuracy.csv",
        "speed_reference.csv": "RunScope_King_speed_reference.csv",
        "case_examples.csv": "RunScope_King_case_examples.csv",
    }
    for source_name, output_name in output_names.items():
        shutil.copy2(DERIVED_DIR / source_name, OUTPUT_DIR / output_name)

    summary = {
        "dataset": DATASET,
        "source_file": str(SOURCE),
        "source_sheet": SOURCE_SHEET,
        "source_sha256": sha256_file(SOURCE),
        "source_doi": DOI,
        "paper_doi": PAPER_DOI,
        "subjects": int(events["subject_number"].nunique()),
        "speeds": int(events["speed_m_s"].nunique()),
        "conditions": int(events["condition_id"].nunique()),
        "contacts": int(len(events)),
        "measured_RFS": int((events["measured_foot_strike"] == "RFS").sum()),
        "measured_nRFS": int((events["measured_foot_strike"] == "nRFS").sum()),
        "strict_good_10ms": int(events["strict_good_detection_10ms"].sum()),
        "good_20ms_total": int(events["good_detection_20ms"].sum()),
        "good_20ms_only": int((events["detection_quality"] == "good_20ms").sum()),
        "review_over_20ms": int((~events["good_detection_20ms"]).sum()),
        "complete_surrogate_cycles": int(events["cycle_complete_qc"].sum()),
        "high_confidence_four_stage_cycles": int(events["high_confidence_four_stage_cycle"].sum()),
        "incomplete_boundary_events": int((events["cycle_qc_label"] == "incomplete_boundary").sum()),
        "contact_gap_review_events": int((events["cycle_qc_label"] == "review_contact_gap").sum()),
        "high_confidence_good_detection_cycles": int(
            (events["high_confidence_four_stage_cycle"] & events["good_detection_20ms"]).sum()
        ),
        "high_confidence_review_detection_cycles": int(
            (events["high_confidence_four_stage_cycle"] & ~events["good_detection_20ms"]).sum()
        ),
        "split_counts": subjects["split"].value_counts().sort_index().to_dict(),
        "fold_counts": {str(k): int(v) for k, v in subjects["fold_5"].value_counts().sort_index().items()},
        "phase23_native_ground_truth_available": False,
        "phase23_surrogate_method": "Fukuchi speed-interpolated median proportion of stance",
        "phase23_surrogate_reference": propulsion_detail,
        "phase23_reference_speeds": ref_speeds.tolist(),
        "phase23_reference_fractions": ref_fractions.tolist(),
        "absolute_foot_side_available": True,
        "absolute_foot_method": "linked from auxiliary FFS/RFS working sheets; 4,439 strict + 52 unique ICFP fallback",
        "relative_foot_method": "observed contact order parity retained as a separate QC field",
        "good_bad_scope": "event detection accuracy only; no running-form or clinical good/bad label",
    }
    (DERIVED_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
