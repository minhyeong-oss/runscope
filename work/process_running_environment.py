#!/usr/bin/env python3
"""Prepare RunScope derivatives for the Baker treadmill/overground/outdoor dataset.

The raw CSV files are read-only.  Force-plate windows provide native IC, braking,
propulsion, and TO labels.  The post-TO portion is only a fixed partial swing
window, so it is never represented as a complete recovery phase.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(".")
RAW_ROOT = Path("../running_treadmill_overground_outside")
DERIVED_DIR = BASE_DIR / "work" / "running_env_derived"
OUTPUT_DIR = BASE_DIR / "outputs"

DATASET = "Kinematic and Kinetic Data of Treadmill, Overground and Outdoor Running"
DATASET_SHORT = "Baker running environments"
DATASET_DOI = "10.5281/zenodo.16541185"
PAPER_DOI = "10.1371/journal.pone.0330042"
VERSION = "0.1"
EXPECTED_ARCHIVE_MD5 = "d0ede3df73a04279e31e98a699bde86d"
RANDOM_SEED = 20261103


def stable_hash(text: str) -> str:
    return hashlib.sha256(f"{RANDOM_SEED}:{text}".encode("utf-8")).hexdigest()


def parse_path(path: Path) -> dict[str, object]:
    rel = path.relative_to(RAW_ROOT)
    setting = rel.parts[0]
    participant = int(re.search(r"(\d+)", rel.parts[1]).group(1))
    result: dict[str, object] = {
        "setting": setting,
        "participant_number": participant,
        "subject_id": f"ENV_P{participant:02d}",
        "relative_path": rel.as_posix(),
    }
    if setting == "TM_FP":
        speed_text = rel.parts[2].replace("speed_", "")
        cadence_text = rel.parts[3].replace("cadence_", "")
        result.update({
            "record_kind": "stride",
            "speed_condition": speed_text,
            "cadence_condition": cadence_text,
            "session": None,
            "record_number": int(re.search(r"(\d+)", rel.stem).group(1)),
        })
    else:
        match = re.match(r"set_(\d+)_(stride|straightaway)_(\d+)", rel.stem)
        if not match:
            raise ValueError(f"Unexpected filename: {rel}")
        result.update({
            "record_kind": match.group(2),
            "speed_condition": None,
            "cadence_condition": None,
            "session": int(match.group(1)),
            "record_number": int(match.group(3)),
        })
    stem = re.sub(r"[^A-Za-z0-9]+", "_", rel.with_suffix("").as_posix()).strip("_")
    result["file_id"] = f"ENV_{stem}"
    return result


def assign_splits() -> dict[int, dict[str, object]]:
    groups = {
        "outdoor_available": list(range(11, 16)),
        "no_outdoor": list(range(1, 11)),
    }
    result: dict[int, dict[str, object]] = {}
    for group_name, participants in groups.items():
        ordered = sorted(participants, key=lambda value: stable_hash(f"split:{group_name}:{value}"))
        n_validation = max(1, round(len(ordered) * 2 / 15))
        n_test = max(1, round(len(ordered) * 2 / 15))
        n_train = len(ordered) - n_validation - n_test
        for participant in ordered[:n_train]:
            result[participant] = {"split": "train", "outdoor_group": group_name}
        for participant in ordered[n_train : n_train + n_validation]:
            result[participant] = {"split": "validation", "outdoor_group": group_name}
        for participant in ordered[n_train + n_validation :]:
            result[participant] = {"split": "test", "outdoor_group": group_name}

    # Each participant is the held-out test participant in one recommended outer fold.
    for participant in result:
        result[participant]["outer_lopo_fold"] = participant
    return result


def contact_blocks(mask: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True])
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def time_axis(delta_time: np.ndarray) -> np.ndarray:
    if len(delta_time) == 0:
        return np.array([], dtype=float)
    return np.r_[0.0, np.cumsum(delta_time[:-1])]


def zero_crossing_after_braking_min(ap: np.ndarray, times: np.ndarray) -> tuple[float | None, float | None, int]:
    if len(ap) < 2 or not np.any(ap < 0) or not np.any(ap > 0):
        return None, None, 0
    minimum = int(np.argmin(ap))
    candidates = [index for index in range(max(1, minimum + 1), len(ap)) if ap[index - 1] < 0 <= ap[index]]
    if not candidates:
        return None, None, 0
    # Choose the transition that best separates negative braking from positive
    # propulsion.  This rejects both brief impact transients near IC and small
    # sign reversals close to TO without imposing a fixed %stance boundary.
    def sign_violation_score(index: int) -> float:
        positive_before = float(np.sum(np.maximum(ap[:index], 0.0)))
        negative_after = float(np.sum(np.maximum(-ap[index:], 0.0)))
        return positive_before + negative_after

    index = min(candidates, key=sign_violation_score)
    before = float(ap[index - 1])
    after = float(ap[index])
    fraction = 0.0 if after == before else -before / (after - before)
    crossing_time = float(times[index - 1] + fraction * (times[index] - times[index - 1]))
    crossing_frame = float((index - 1) + fraction)
    return crossing_time, crossing_frame, len(candidates)


def setting_role(setting: str) -> str:
    return {
        "TM_FP": "force_ground_truth_model_development",
        "OG_FP": "force_ground_truth_overground_external_test_or_finetune",
        "OG": "imu_only_in_lab_domain_shift_test",
        "OUT": "imu_only_outdoor_domain_shift_test",
    }[setting]


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL, na_rep="")


def process_files(split_map: dict[int, dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    paths = sorted(RAW_ROOT.rglob("*.csv"))

    for path in paths:
        meta = parse_path(path)
        setting = str(meta["setting"])
        participant = int(meta["participant_number"])
        force_available = setting in {"TM_FP", "OG_FP"}
        usecols = ["delta_time", "speed"]
        if force_available:
            usecols += ["ap_grf", "ml_grf", "v_grf"]
        frame = pd.read_csv(path, usecols=usecols)
        with path.open("r", encoding="utf-8", newline="") as handle:
            column_count = len(next(csv.reader(handle)))

        dt = frame["delta_time"].to_numpy(dtype=float)
        speed = frame["speed"].to_numpy(dtype=float)
        duration = float(np.sum(dt))
        key_missing = int(frame.isna().sum().sum())
        split = split_map[participant]
        manifest = {
            "dataset": DATASET_SHORT,
            "dataset_version": VERSION,
            "source_doi": DATASET_DOI,
            **meta,
            "split": split["split"],
            "outer_lopo_fold": split["outer_lopo_fold"],
            "outdoor_availability_group": split["outdoor_group"],
            "row_count": int(len(frame)),
            "column_count": int(column_count),
            "file_size_bytes": int(path.stat().st_size),
            "median_delta_time_s": float(np.median(dt)),
            "sampling_rate_hz": float(1.0 / np.median(dt)),
            "window_duration_s": duration,
            "median_speed_m_s": float(np.median(speed)),
            "min_speed_m_s": float(np.min(speed)),
            "max_speed_m_s": float(np.max(speed)),
            "key_missing_cells": key_missing,
            "force_available": force_available,
            "phase123_ground_truth_available": force_available,
            "complete_phase4_ground_truth_available": False,
            "setting_role": setting_role(setting),
            "running_form_good_bad_available": False,
        }

        if not force_available:
            manifest.update({
                "event_id": None,
                "contact_block_count": None,
                "target_contact_found": False,
                "qc_label": "domain_shift_no_force_ground_truth",
                "qc_reason": "force_plate_unavailable",
                "eligible_for_primary_reference": False,
            })
            manifest_rows.append(manifest)
            continue

        v = frame["v_grf"].to_numpy(dtype=float)
        ap = frame["ap_grf"].to_numpy(dtype=float)
        ml = frame["ml_grf"].to_numpy(dtype=float)
        blocks = contact_blocks(v > 0.0)
        event_id = f"{meta['file_id']}_EVENT"
        if not blocks:
            manifest.update({
                "event_id": event_id,
                "contact_block_count": 0,
                "target_contact_found": False,
                "qc_label": "review_required",
                "qc_reason": "no_positive_v_grf_contact",
                "eligible_for_primary_reference": False,
            })
            manifest_rows.append(manifest)
            continue

        # The intended target stance is the last block, followed by the fixed post-TO padding.
        target_start, target_end = blocks[-1]
        to_index = target_end + 1
        target_contact_valid = to_index < len(frame)
        times = time_axis(dt)
        ic_time = float(times[target_start])
        to_time = float(times[to_index]) if target_contact_valid else math.nan
        stance_ap = ap[target_start : target_end + 1]
        stance_v = v[target_start : target_end + 1]
        stance_ml = ml[target_start : target_end + 1]
        stance_times = times[target_start : target_end + 1]
        crossing_time, crossing_frame_rel, crossing_count = zero_crossing_after_braking_min(stance_ap, stance_times)
        boundary_valid = crossing_time is not None and target_contact_valid and ic_time < crossing_time < to_time
        preceding_overlap = len(blocks) > 1
        pre_clean_start = blocks[-2][1] + 1 if preceding_overlap else 0
        clean_pre_swing_frames = target_start - pre_clean_start
        post_to_frames = len(frame) - to_index
        missing_or_nonfinite = key_missing > 0 or not np.isfinite(frame.to_numpy(dtype=float)).all()
        reasons = []
        if preceding_overlap:
            reasons.append("preceding_contact_overlap_in_pre_window")
        if not target_contact_valid:
            reasons.append("target_to_not_observed")
        if not boundary_valid:
            reasons.append("ap_braking_to_propulsion_crossing_unavailable")
        if missing_or_nonfinite:
            reasons.append("missing_or_nonfinite_key_value")
        if post_to_frames < 27:
            reasons.append("short_post_to_window")
        good = not reasons
        qc_label = "good_extraction_case" if good else "review_required"
        qc_reason = ";".join(reasons)

        manifest.update({
            "event_id": event_id,
            "contact_block_count": int(len(blocks)),
            "target_contact_found": True,
            "qc_label": qc_label,
            "qc_reason": qc_reason,
            "eligible_for_primary_reference": good,
        })
        manifest_rows.append(manifest)

        phase23_fraction = (crossing_time - ic_time) / (to_time - ic_time) if boundary_valid else math.nan
        negative_ap = np.minimum(stance_ap, 0.0)
        positive_ap = np.maximum(stance_ap, 0.0)
        event_rows.append({
            "dataset": DATASET_SHORT,
            "dataset_version": VERSION,
            "source_doi": DATASET_DOI,
            "paper_doi": PAPER_DOI,
            "event_id": event_id,
            "file_id": meta["file_id"],
            "relative_path": meta["relative_path"],
            "setting": setting,
            "setting_role": setting_role(setting),
            "subject_id": meta["subject_id"],
            "participant_number": participant,
            "split": split["split"],
            "outer_lopo_fold": split["outer_lopo_fold"],
            "speed_condition": meta["speed_condition"],
            "cadence_condition": meta["cadence_condition"],
            "session": meta["session"],
            "record_number": meta["record_number"],
            "median_speed_m_s": float(np.median(speed)),
            "sampling_rate_hz": float(1.0 / np.median(dt)),
            "window_rows": int(len(frame)),
            "window_duration_s": duration,
            "contact_block_count": int(len(blocks)),
            "preceding_contact_overlap": preceding_overlap,
            "clean_pre_swing_frames": int(clean_pre_swing_frames),
            "post_to_frames": int(post_to_frames),
            "target_ic_frame_0based": int(target_start),
            "target_to_frame_0based": int(to_index) if target_contact_valid else None,
            "stage1_landing_event_s": ic_time,
            "stage1_boundary_source": "forceplate_20N_segmentation_then_zeroed_normalized_v_grf",
            "stage2_braking_start_s": ic_time,
            "stage2_braking_end_s": crossing_time,
            "stage2_braking_duration_s": crossing_time - ic_time if boundary_valid else math.nan,
            "stage3_propulsion_start_s": crossing_time,
            "stage3_propulsion_end_s": to_time,
            "stage3_propulsion_duration_s": to_time - crossing_time if boundary_valid else math.nan,
            "phase23_boundary_source": "native_ap_grf_crossing_with_minimum_sign_violation_after_braking_min",
            "phase23_boundary_ground_truth_available": boundary_valid,
            "phase23_boundary_frame_relative": crossing_frame_rel,
            "phase23_boundary_pct_stance": phase23_fraction * 100.0 if boundary_valid else math.nan,
            "ap_zero_crossings_after_braking_min": int(crossing_count),
            "stance_duration_s": to_time - ic_time if target_contact_valid else math.nan,
            "stage4_partial_recovery_start_s": to_time,
            "stage4_partial_recovery_end_s": duration,
            "stage4_partial_recovery_observed_s": duration - to_time if target_contact_valid else math.nan,
            "stage4_complete_recovery_available": False,
            "stage4_limitation": "window_has_fixed_post_TO_padding_not_next_same_foot_IC",
            "peak_braking_grf_bw": float(-np.min(stance_ap)),
            "peak_propulsion_grf_bw": float(np.max(stance_ap)),
            "peak_vertical_grf_bw": float(np.max(stance_v)),
            "peak_abs_ml_grf_bw": float(np.max(np.abs(stance_ml))),
            "braking_impulse_bw_s": float(-np.trapezoid(negative_ap, stance_times)),
            "propulsion_impulse_bw_s": float(np.trapezoid(positive_ap, stance_times)),
            "grf_scale_note": "dataset values are body-weight normalized; source segmentation used 20 N before normalization",
            "qc_label": qc_label,
            "qc_reason": qc_reason,
            "eligible_for_primary_reference": good,
            "running_form_good_bad_available": False,
            "good_bad_scope": "window_and_event_extraction_QC_only",
            "four_stage_rule_ko": (
                "1 착지=forceplate IC; 2 제동=IC~AP GRF 0교차; 3 추진=0교차~TO; "
                "4 회수=TO 뒤 고정 padding 일부만 관측, 완전 회수 아님"
            ),
        })

    manifest = pd.DataFrame(manifest_rows).sort_values(
        ["participant_number", "setting", "relative_path"], kind="stable"
    ).reset_index(drop=True)
    events = pd.DataFrame(event_rows).sort_values(
        ["participant_number", "setting", "relative_path"], kind="stable"
    ).reset_index(drop=True)
    return manifest, events


def build_subject_manifest(manifest: pd.DataFrame, events: pd.DataFrame, split_map: dict[int, dict[str, object]]) -> pd.DataFrame:
    rows = []
    for participant in range(1, 16):
        files = manifest[manifest["participant_number"] == participant]
        event_group = events[events["participant_number"] == participant]
        rows.append({
            "dataset": DATASET_SHORT,
            "source_doi": DATASET_DOI,
            "subject_id": f"ENV_P{participant:02d}",
            "participant_number": participant,
            "split": split_map[participant]["split"],
            "outer_lopo_fold": participant,
            "recommended_primary_evaluation": "15-fold leave-one-participant-out",
            "has_TM_FP": bool((files["setting"] == "TM_FP").any()),
            "has_OG_FP": bool((files["setting"] == "OG_FP").any()),
            "has_OG": bool((files["setting"] == "OG").any()),
            "has_OUT": bool((files["setting"] == "OUT").any()),
            "TM_FP_files": int((files["setting"] == "TM_FP").sum()),
            "OG_FP_files": int((files["setting"] == "OG_FP").sum()),
            "OG_files": int((files["setting"] == "OG").sum()),
            "OUT_files": int((files["setting"] == "OUT").sum()),
            "force_event_windows": int(len(event_group)),
            "good_extraction_windows": int((event_group["qc_label"] == "good_extraction_case").sum()),
            "review_windows": int((event_group["qc_label"] == "review_required").sum()),
            "complete_phase4_ground_truth_available": False,
            "running_form_good_bad_available": False,
        })
    return pd.DataFrame(rows)


def condition_key(row: pd.Series) -> str:
    if row["setting"] == "TM_FP":
        return f"speed_{row['speed_condition']}_cadence_{row['cadence_condition']}"
    return f"set_{int(row['session'])}"


def build_condition_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    data = manifest.copy()
    data["condition_key"] = data.apply(condition_key, axis=1)
    group_cols = ["subject_id", "participant_number", "setting", "condition_key", "split", "outer_lopo_fold"]
    rows = []
    for keys, group in data.groupby(group_cols, sort=True, dropna=False):
        subject_id, participant, setting, condition, split, fold = keys
        rows.append({
            "dataset": DATASET_SHORT,
            "subject_id": subject_id,
            "participant_number": int(participant),
            "setting": setting,
            "setting_role": setting_role(str(setting)),
            "condition_key": condition,
            "split": split,
            "outer_lopo_fold": int(fold),
            "n_files": int(len(group)),
            "force_available": bool(group["force_available"].iloc[0]),
            "median_speed_m_s": float(group["median_speed_m_s"].median()),
            "q10_speed_m_s": float(group["median_speed_m_s"].quantile(0.10)),
            "q90_speed_m_s": float(group["median_speed_m_s"].quantile(0.90)),
            "median_sampling_rate_hz": float(group["sampling_rate_hz"].median()),
            "median_window_duration_s": float(group["window_duration_s"].median()),
            "good_extraction_files": int((group["qc_label"] == "good_extraction_case").sum()),
            "review_files": int((group["qc_label"] == "review_required").sum()),
            "domain_shift_no_force_files": int((group["qc_label"] == "domain_shift_no_force_ground_truth").sum()),
            "complete_phase4_ground_truth_available": False,
        })
    return pd.DataFrame(rows)


def speed_reference_group(row: pd.Series) -> str:
    if row["setting"] == "TM_FP":
        return f"nominal_{row['speed_condition']}_m_s"
    rounded = round(float(row["median_speed_m_s"]) * 2.0) / 2.0
    return f"observed_bin_{rounded:.1f}_m_s"


def build_reference_metrics(events: pd.DataFrame) -> pd.DataFrame:
    clean = events[events["eligible_for_primary_reference"]].copy()
    clean["speed_group"] = clean.apply(speed_reference_group, axis=1)
    metrics = {
        "stance_duration_s": ("Stance duration", "s", "stance"),
        "phase23_boundary_pct_stance": ("Braking-to-propulsion boundary", "% stance", "braking_to_propulsion"),
        "peak_braking_grf_bw": ("Peak braking GRF", "BW", "braking"),
        "peak_propulsion_grf_bw": ("Peak propulsion GRF", "BW", "propulsion"),
        "peak_vertical_grf_bw": ("Peak vertical GRF", "BW", "stance"),
        "braking_impulse_bw_s": ("Braking impulse", "BW·s", "braking"),
        "propulsion_impulse_bw_s": ("Propulsion impulse", "BW·s", "propulsion"),
    }
    participant_rows = []
    for (setting, speed_group, subject), group in clean.groupby(["setting", "speed_group", "subject_id"], sort=True):
        for metric, (label, unit, phase) in metrics.items():
            participant_rows.append({
                "setting": setting,
                "speed_group": speed_group,
                "subject_id": subject,
                "metric_code": metric,
                "metric_label": label,
                "unit": unit,
                "phase": phase,
                "value": float(group[metric].median()),
            })
    participant = pd.DataFrame(participant_rows)
    rows = []
    for keys, group in participant.groupby(
        ["setting", "speed_group", "metric_code", "metric_label", "unit", "phase"], sort=True
    ):
        setting, speed_group, metric_code, metric_label, unit, phase = keys
        values = group["value"].astype(float)
        rows.append({
            "dataset": DATASET_SHORT,
            "setting": setting,
            "speed_group": speed_group,
            "metric_code": metric_code,
            "metric_label": metric_label,
            "phase": phase,
            "unit": unit,
            "n_subjects": int(group["subject_id"].nunique()),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else math.nan,
            "q10_exploratory_low": float(values.quantile(0.10)),
            "median": float(values.median()),
            "q90_exploratory_high": float(values.quantile(0.90)),
            "reference_status": "participant_level_exploratory",
            "label_rule_ko": "같은 setting·speed group의 q10~q90 탐색 범위이며 good/bad 또는 임상 기준이 아님",
        })
    return pd.DataFrame(rows)


def build_environment_summary(manifest: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for setting in ["TM_FP", "OG_FP", "OG", "OUT"]:
        files = manifest[manifest["setting"] == setting]
        event_group = events[events["setting"] == setting]
        rows.append({
            "dataset": DATASET_SHORT,
            "setting": setting,
            "setting_role": setting_role(setting),
            "n_participants": int(files["participant_number"].nunique()),
            "n_files": int(len(files)),
            "force_available": bool(files["force_available"].iloc[0]),
            "phase123_ground_truth_windows": int(len(event_group)),
            "good_extraction_windows": int((event_group["qc_label"] == "good_extraction_case").sum()),
            "review_windows": int((event_group["qc_label"] == "review_required").sum()),
            "median_speed_m_s": float(files["median_speed_m_s"].median()),
            "median_window_duration_s": float(files["window_duration_s"].median()),
            "complete_phase4_ground_truth_available": False,
            "recommended_use": {
                "TM_FP": "model development with force ground truth",
                "OG_FP": "held-out overground force test or participant fine-tuning",
                "OG": "in-lab no-force domain-shift inference only",
                "OUT": "outdoor no-force domain-shift inference only",
            }[setting],
        })
    return pd.DataFrame(rows)


def build_cases(manifest: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    clean = events[events["qc_label"] == "good_extraction_case"].copy()
    clean["distance_from_median"] = (
        clean["phase23_boundary_pct_stance"]
        - clean.groupby("setting")["phase23_boundary_pct_stance"].transform("median")
    ).abs()
    for _, row in clean.nsmallest(6, "distance_from_median").iterrows():
        rows.append({
            "case_type": "good_extraction_case",
            "case_reason": "single target contact and valid native AP-GRF braking-to-propulsion crossing",
            "file_id": row["file_id"],
            "setting": row["setting"],
            "subject_id": row["subject_id"],
            "relative_path": row["relative_path"],
            "speed_m_s": row["median_speed_m_s"],
            "contact_block_count": row["contact_block_count"],
            "phase23_boundary_pct_stance": row["phase23_boundary_pct_stance"],
            "qc_label": row["qc_label"],
            "phase4_complete": False,
            "action": "preferred phase 1-3 training/reference example",
        })
    overlap = events[events["preceding_contact_overlap"]].head(12)
    for _, row in overlap.iterrows():
        rows.append({
            "case_type": "review_pre_window_overlap",
            "case_reason": "previous contact appears inside the fixed pre-IC padding; target stance remains the last contact block",
            "file_id": row["file_id"],
            "setting": row["setting"],
            "subject_id": row["subject_id"],
            "relative_path": row["relative_path"],
            "speed_m_s": row["median_speed_m_s"],
            "contact_block_count": row["contact_block_count"],
            "phase23_boundary_pct_stance": row["phase23_boundary_pct_stance"],
            "qc_label": row["qc_label"],
            "phase4_complete": False,
            "action": "review or exclude from clean-window training",
        })
    multiple_crossing = events[
        (events["ap_zero_crossings_after_braking_min"] > 1)
        & (~events["preceding_contact_overlap"])
    ].head(6)
    for _, row in multiple_crossing.iterrows():
        rows.append({
            "case_type": "diagnostic_multiple_ap_crossing",
            "case_reason": "more than one negative-to-positive AP crossing after braking minimum; minimum sign-violation crossing is used",
            "file_id": row["file_id"],
            "setting": row["setting"],
            "subject_id": row["subject_id"],
            "relative_path": row["relative_path"],
            "speed_m_s": row["median_speed_m_s"],
            "contact_block_count": row["contact_block_count"],
            "phase23_boundary_pct_stance": row["phase23_boundary_pct_stance"],
            "qc_label": row["qc_label"],
            "phase4_complete": False,
            "action": "retain with crossing-count diagnostic",
        })
    domain = pd.concat([
        manifest[manifest["setting"] == "OG"].head(3),
        manifest[manifest["setting"] == "OUT"].head(3),
    ])
    for _, row in domain.iterrows():
        rows.append({
            "case_type": "domain_shift_no_force_ground_truth",
            "case_reason": "IMU-only straightaway; no native force event or phase label",
            "file_id": row["file_id"],
            "setting": row["setting"],
            "subject_id": row["subject_id"],
            "relative_path": row["relative_path"],
            "speed_m_s": row["median_speed_m_s"],
            "contact_block_count": None,
            "phase23_boundary_pct_stance": None,
            "qc_label": row["qc_label"],
            "phase4_complete": False,
            "action": "use only as held-out environment inference input",
        })
    return pd.DataFrame(rows)


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    split_map = assign_splits()
    manifest, events = process_files(split_map)
    subjects = build_subject_manifest(manifest, events, split_map)
    conditions = build_condition_summary(manifest)
    references = build_reference_metrics(events)
    environment = build_environment_summary(manifest, events)
    cases = build_cases(manifest, events)

    frames = {
        "environment_summary.csv": environment,
        "subject_manifest.csv": subjects,
        "condition_summary.csv": conditions,
        "file_manifest.csv": manifest,
        "phase_events.csv": events,
        "reference_metrics.csv": references,
        "case_examples.csv": cases,
    }
    output_names = {
        "environment_summary.csv": "RunScope_Baker_environment_summary.csv",
        "subject_manifest.csv": "RunScope_Baker_subject_manifest.csv",
        "condition_summary.csv": "RunScope_Baker_condition_summary.csv",
        "file_manifest.csv": "RunScope_Baker_file_manifest.csv",
        "phase_events.csv": "RunScope_Baker_phase_events.csv",
        "reference_metrics.csv": "RunScope_Baker_reference_metrics.csv",
        "case_examples.csv": "RunScope_Baker_case_examples.csv",
    }
    for filename, frame in frames.items():
        write_csv(frame, DERIVED_DIR / filename)
        shutil.copy2(DERIVED_DIR / filename, OUTPUT_DIR / output_names[filename])

    summary = {
        "dataset": DATASET,
        "dataset_version": VERSION,
        "source_doi": DATASET_DOI,
        "paper_doi": PAPER_DOI,
        "source_folder": str(RAW_ROOT),
        "archive_expected_md5": EXPECTED_ARCHIVE_MD5,
        "archive_checksum_status": "not_verified_zip_absent_extracted_folder_only",
        "license_field_status": "not_stated_on_record",
        "commercial_reuse_status": "LICENSE_HOLD_until_author_or_repository_confirmation",
        "csv_files": int(len(manifest)),
        "participants": int(manifest["participant_number"].nunique()),
        "setting_file_counts": {key: int(value) for key, value in manifest["setting"].value_counts().sort_index().items()},
        "force_ground_truth_windows": int(len(events)),
        "good_extraction_windows": int((events["qc_label"] == "good_extraction_case").sum()),
        "review_windows": int((events["qc_label"] == "review_required").sum()),
        "preceding_contact_overlap_windows": int(events["preceding_contact_overlap"].sum()),
        "phase23_native_boundary_windows": int(events["phase23_boundary_ground_truth_available"].sum()),
        "complete_phase4_windows": int(events["stage4_complete_recovery_available"].sum()),
        "partial_phase4_windows": int(events["stage4_partial_recovery_observed_s"].notna().sum()),
        "split_counts": {key: int(value) for key, value in subjects["split"].value_counts().sort_index().items()},
        "recommended_primary_evaluation": "15-fold leave-one-participant-out; fixed 11/2/2 split also supplied",
        "good_bad_scope": "event/window extraction QC only; no running-form or clinical good/bad label",
        "stage4_limitation": "force windows contain fixed post-TO padding, not the next same-foot IC",
    }
    (DERIVED_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
