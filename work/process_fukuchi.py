#!/usr/bin/env python3
"""Build reproducible RunScope-ready derivatives from the Fukuchi RBDS package.

The raw package is read-only. All generated files are written under work/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RAW_ROOT = Path("../4543435")
DERIVED_ROOT = Path("work/fukuchi_derived")
METADATA_FILE = RAW_ROOT / "39452932_RBDSinfo.txt"

DATASET = "Fukuchi Running Biomechanics Dataset"
DOI = "10.6084/m9.figshare.4543435"
FORCE_HZ = 300.0
MARKER_HZ = 150.0
FORCE_THRESHOLD_N = 20.0
FILTER_CUTOFF_HZ = 10.0
RANDOM_SEED = 20261031
GRAVITY = 9.80665


MARKER_COLUMNS = [
    "Time",
    "R.ASISX", "R.ASISZ", "L.ASISX", "L.ASISZ",
    "R.PSISX", "R.PSISZ", "L.PSISX", "L.PSISZ",
    "R.Heel.BottomX", "R.Heel.BottomZ", "R.MT1X", "R.MT1Z", "R.MT5X", "R.MT5Z",
    "L.Heel.BottomX", "L.Heel.BottomZ", "L.MT1X", "L.MT1Z", "L.MT5X", "L.MT5Z",
]


METRIC_DEFINITIONS = {
    "cadence_spm": ("Cadence", "spm", "whole_cycle", "force events"),
    "stance_time_ms": ("Median stance time", "ms", "support_and_propulsion", "force events"),
    "flight_time_ms": ("Median flight time to next contact", "ms", "recovery", "force events"),
    "peak_vgrf_bw": ("Median peak vertical GRF", "BW", "support", "force events"),
    "propulsion_start_pct_stance": ("Propulsion start within stance", "% stance", "support_to_propulsion", "force events"),
    "foot_pelvis_x_cm": ("Foot-to-pelvis AP distance at IC", "cm", "landing", "force plus markers"),
    "foot_pelvis_height_pct": ("Foot-to-pelvis AP distance at IC", "% body height", "landing", "force plus markers"),
    "hip_angle_ic_z_deg": ("Hip angle Z at IC", "deg", "landing", "processed kinematics"),
    "knee_angle_ic_z_deg": ("Knee angle Z at IC", "deg", "landing", "processed kinematics"),
    "ankle_angle_ic_z_deg": ("Ankle angle Z at IC", "deg", "landing", "processed kinematics"),
    "max_knee_angle_z_support_deg": ("Maximum knee angle Z during support", "deg", "support", "processed kinematics"),
    "knee_angle_z_to_deg": ("Knee angle Z at toe-off", "deg", "propulsion", "processed kinematics"),
    "min_hip_angle_z_propulsion_deg": ("Minimum hip angle Z during propulsion", "deg", "propulsion", "processed kinematics"),
    "min_ankle_angle_z_propulsion_deg": ("Minimum ankle angle Z during propulsion", "deg", "propulsion", "processed kinematics"),
    "max_knee_angle_z_recovery_deg": ("Maximum knee angle Z during recovery", "deg", "recovery", "processed kinematics"),
}


def clean_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if text in {"-", "nan", "NaN", "None"}:
        return ""
    return text


def stable_hash(text: str) -> str:
    return hashlib.sha256(f"{RANDOM_SEED}:{text}".encode("utf-8")).hexdigest()


def actual_file_map() -> dict:
    result: dict[tuple, str] = {}
    run_re = re.compile(r"^RBDS0*(\d+)runT(\d+)(markers|forces)?\.(txt|c3d)$", re.I)
    static_re = re.compile(r"^RBDS0*(\d+)static\.(txt|c3d)$", re.I)
    processed_re = re.compile(r"^RBDS0*(\d+)processed\.txt$", re.I)
    for path in RAW_ROOT.iterdir():
        if not path.is_file():
            continue
        name = path.name
        m = run_re.match(name)
        if m:
            subject, speed, kind, ext = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4).lower()
            file_kind = kind.lower() if kind else ext
            result[(subject, speed, file_kind)] = name
            continue
        m = static_re.match(name)
        if m:
            result[(int(m.group(1)), "static", m.group(2).lower())] = name
            continue
        m = processed_re.match(name)
        if m:
            result[(int(m.group(1)), "processed", "txt")] = name
    return result


def load_metadata() -> tuple[pd.DataFrame, dict[int, dict], set[str]]:
    df = pd.read_csv(METADATA_FILE, sep="\t", dtype=str, keep_default_na=False)
    declared = set(df["FileName"].map(clean_text))
    subject_rows = {}
    for sid, group in df.groupby(df["Subject"].astype(int)):
        static = group[group["FileName"].str.endswith("static.txt", na=False)]
        row = (static.iloc[0] if not static.empty else group.iloc[0]).to_dict()
        subject_rows[int(sid)] = {k: clean_text(v) for k, v in row.items()}
    return df, subject_rows, declared


def assign_subject_splits(subject_rows: dict[int, dict], file_map: dict) -> dict[int, dict]:
    subjects = sorted(subject_rows)
    strata_by_subject = {}
    for sid in subjects:
        batch = "original" if sid <= 28 else "extension"
        speeds = sorted(k[1] for k in file_map if k[0] == sid and isinstance(k[1], int) and k[2] == "forces")
        profile = "three_speed" if {25, 35, 45}.issubset(set(speeds)) else "t35_only"
        strata_by_subject[sid] = f"{batch}_{profile}"

    grouped: dict[str, list[int]] = defaultdict(list)
    for sid in subjects:
        grouped[strata_by_subject[sid]].append(sid)
    for key in grouped:
        grouped[key] = sorted(grouped[key], key=lambda sid: stable_hash(f"split:{sid}"))

    # Participant-grouped five-fold assignment, greedily balanced within each stratum.
    fold_by_subject: dict[int, int] = {}
    fold_totals = [0] * 5
    fold_strata: dict[str, list[int]] = {key: [0] * 5 for key in grouped}
    for key in sorted(grouped, key=lambda k: (-len(grouped[k]), k)):
        for sid in grouped[key]:
            fold = min(range(5), key=lambda f: (fold_strata[key][f], fold_totals[f], f))
            fold_by_subject[sid] = fold
            fold_strata[key][fold] += 1
            fold_totals[fold] += 1

    # Reproducible 27/6/6 split. For each stratum n>=3, reserve at least one val/test.
    split_by_subject: dict[int, str] = {}
    for key, group in grouped.items():
        n = len(group)
        n_val = max(1, round(n * 6 / len(subjects))) if n >= 3 else 0
        n_test = max(1, round(n * 6 / len(subjects))) if n >= 3 else 0
        if n_val + n_test > n:
            n_test = max(0, n - n_val)
        n_train = n - n_val - n_test
        ordered = sorted(group, key=lambda sid: stable_hash(f"fixed:{sid}"))
        for sid in ordered[:n_train]:
            split_by_subject[sid] = "train"
        for sid in ordered[n_train : n_train + n_val]:
            split_by_subject[sid] = "validation"
        for sid in ordered[n_train + n_val :]:
            split_by_subject[sid] = "test"

    return {sid: {"fold_5": fold_by_subject[sid], "split": split_by_subject[sid]} for sid in subjects}


def to_float(value):
    try:
        text = clean_text(value)
        return float(text) if text else np.nan
    except (TypeError, ValueError):
        return np.nan


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cross_speed_duplicate_conditions(file_map: dict) -> set[tuple[int, int]]:
    duplicate_conditions: set[tuple[int, int]] = set()
    for sid in sorted({k[0] for k in file_map if isinstance(k[0], int)}):
        hashes_by_kind: dict[str, dict[str, list[int]]] = {"forces": defaultdict(list), "markers": defaultdict(list)}
        for kind in ["forces", "markers"]:
            for key, name in file_map.items():
                if key[0] == sid and isinstance(key[1], int) and key[2] == kind:
                    hashes_by_kind[kind][sha256_file(RAW_ROOT / name)].append(int(key[1]))
        force_dupes = {speed for speeds in hashes_by_kind["forces"].values() if len(speeds) > 1 for speed in speeds}
        marker_dupes = {speed for speeds in hashes_by_kind["markers"].values() if len(speeds) > 1 for speed in speeds}
        for speed in force_dupes & marker_dupes:
            duplicate_conditions.add((sid, speed))
    return duplicate_conditions


def build_manifest(subject_rows: dict[int, dict], declared: set[str], file_map: dict,
                   split_map: dict[int, dict], duplicate_conditions: set[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for sid in sorted(subject_rows):
        meta = subject_rows[sid]
        speeds = sorted({k[1] for k in file_map if k[0] == sid and isinstance(k[1], int)})
        primary_force_speeds = {k[1] for k in file_map if k[0] == sid and isinstance(k[1], int) and k[2] == "forces"}
        acquisition_batch = "original_001_028" if sid <= 28 else "extension_029_039"
        speed_group = "three_speed" if {25, 35, 45}.issubset(primary_force_speeds) else "t35_only"
        for speed in speeds:
            marker = file_map.get((sid, speed, "markers"), "")
            force = file_map.get((sid, speed, "forces"), "")
            c3d = file_map.get((sid, speed, "c3d"), "")
            processed = file_map.get((sid, "processed", "txt"), "")
            static_txt = file_map.get((sid, "static", "txt"), "")
            static_c3d = file_map.get((sid, "static", "c3d"), "")
            analysis_eligible = bool(marker and force and processed)
            cross_speed_duplicate = (sid, speed) in duplicate_conditions
            exclusion_reason = "" if analysis_eligible else "missing marker/force TXT or processed speed; retain as C3D-only auxiliary"
            expected_c3d = f"RBDS{sid:03d}runT{speed}.c3d"
            rows.append({
                "dataset": DATASET,
                "source_doi": DOI,
                "metadata_version": METADATA_FILE.name,
                "subject_id": f"RBDS{sid:03d}",
                "subject_number": sid,
                "acquisition_batch": acquisition_batch,
                "speed_code": f"T{speed}",
                "speed_m_s": speed / 10.0,
                "speed_availability_group": speed_group,
                "age_years": to_float(meta.get("Age")),
                "height_cm": to_float(meta.get("Height")),
                "mass_kg": to_float(meta.get("Mass")),
                "gender": meta.get("Gender", ""),
                "dominance": meta.get("Dominance", ""),
                "runner_level": meta.get("Level", ""),
                "experience_years": to_float(meta.get("Experience")),
                "sessions_per_week": to_float(meta.get("SessionsPerWk")),
                "weekly_volume": meta.get("Volume", "").replace("> 45 km", ">45 km"),
                "pace_min_per_km": to_float(meta.get("Pace")),
                "injury_history": meta.get("Injury", ""),
                "injury_location_history": meta.get("InjuryLoc", ""),
                "right_foot_strike": meta.get(f"RFSI{speed}", ""),
                "left_foot_strike": meta.get(f"LFSI{speed}", ""),
                "static_marker_file": static_txt,
                "static_c3d_file": static_c3d,
                "marker_file": marker,
                "force_file": force,
                "c3d_file": c3d,
                "processed_file": processed,
                "has_marker_txt": bool(marker),
                "has_force_txt": bool(force),
                "has_c3d": bool(c3d),
                "has_processed_txt": bool(processed),
                "c3d_exact_metadata_name_match": bool(c3d and c3d == expected_c3d and expected_c3d in declared),
                "processed_left_kinetics_valid": not (36 <= sid <= 39),
                "analysis_eligible": analysis_eligible,
                "cross_speed_duplicate_txt": cross_speed_duplicate,
                "raw_txt_reference_eligible": bool(analysis_eligible and not cross_speed_duplicate),
                "exclusion_reason": exclusion_reason,
                "split": split_map[sid]["split"],
                "fold_5": split_map[sid]["fold_5"],
                "injury_not_a_good_bad_label": True,
            })
    return pd.DataFrame(rows)


def interpolate_for_filter(values: np.ndarray) -> np.ndarray:
    s = pd.Series(values, dtype=float)
    return s.interpolate(limit_direction="both").fillna(0.0).to_numpy()


def butterworth_coefficients(cutoff_hz: float, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Second-order coefficients corrected for one bidirectional Visual3D pass."""
    design_cutoff = fs_hz / math.pi * math.atan(
        math.tan(math.pi * cutoff_hz / fs_hz) / (math.sqrt(2.0) - 1.0) ** 0.25
    )
    omega = 2.0 * math.pi * design_cutoff / fs_hz
    cos_w = math.cos(omega)
    sin_w = math.sin(omega)
    q = 1.0 / math.sqrt(2.0)
    alpha = sin_w / (2.0 * q)
    b0 = (1.0 - cos_w) / 2.0
    b1 = 1.0 - cos_w
    b2 = b0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha
    b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
    return np.array([b0, b1, b2], dtype=float), np.array([1.0, a1, a2], dtype=float)


def biquad_lfilter(values: np.ndarray, b: np.ndarray, a: np.ndarray, zi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    output = np.empty_like(values, dtype=float)
    z1, z2 = float(zi[0]), float(zi[1])
    for i, value in enumerate(values):
        y = b[0] * value + z1
        z1 = b[1] * value - a[1] * y + z2
        z2 = b[2] * value - a[2] * y
        output[i] = y
    return output, np.array([z1, z2], dtype=float)


def filtered_force(values: np.ndarray) -> np.ndarray:
    """Bidirectional 2-pole filtering: zero phase, effective fourth order."""
    data = interpolate_for_filter(values)
    b, a = butterworth_coefficients(FILTER_CUTOFF_HZ, FORCE_HZ)
    edge = min(3 * max(len(a), len(b)), len(data) - 1)
    left = 2.0 * data[0] - data[edge:0:-1]
    right = 2.0 * data[-1] - data[-2 : -edge - 2 : -1]
    extended = np.concatenate([left, data, right])
    # Steady-state initial conditions, equivalent to scipy.signal.lfilter_zi.
    zi = np.array([1.0 - b[0], b[2] - a[2]], dtype=float)
    forward, _ = biquad_lfilter(extended, b, a, zi * extended[0])
    backward, _ = biquad_lfilter(forward[::-1], b, a, zi * forward[-1])
    result = backward[::-1]
    return result[edge:-edge] if edge else result


def contact_pairs(contact: np.ndarray) -> list[tuple[int, int]]:
    rises = np.flatnonzero((~contact[:-1]) & contact[1:]) + 1
    falls = np.flatnonzero(contact[:-1] & (~contact[1:])) + 1
    pairs = []
    j = 0
    for rise in rises:
        while j < len(falls) and falls[j] <= rise:
            j += 1
        if j < len(falls):
            pairs.append((int(rise), int(falls[j])))
            j += 1
    return pairs


def interpolated_crossing_sample(sample_numbers: np.ndarray, values: np.ndarray, before: int, after: int, level: float) -> float:
    x0, x1 = float(sample_numbers[before]), float(sample_numbers[after])
    y0, y1 = float(values[before]), float(values[after])
    if not np.isfinite([x0, x1, y0, y1]).all() or y1 == y0:
        return x1
    fraction = float(np.clip((level - y0) / (y1 - y0), 0.0, 1.0))
    return x0 + fraction * (x1 - x0)


def propulsion_boundary(fx: np.ndarray, start: int, end: int) -> tuple[int, str]:
    length = end - start
    lo = start + max(1, int(0.20 * length))
    hi = start + max(2, int(0.80 * length))
    hi = min(hi, end - 1)
    if hi <= lo:
        return start + max(1, length // 2), "mid_stance_fallback"
    segment = fx[lo : hi + 1]
    crossings = np.flatnonzero((segment[:-1] < 0) & (segment[1:] >= 0))
    if len(crossings):
        return lo + int(crossings[0]) + 1, "ap_force_sign_crossing"
    return lo + int(np.nanargmin(np.abs(segment))), "minimum_abs_ap_force_fallback"


def marker_at(marker: pd.DataFrame, time_s: float) -> pd.Series | None:
    if marker.empty or "Time" not in marker:
        return None
    times = marker["Time"].to_numpy(dtype=float)
    idx = int(np.searchsorted(times, time_s, side="left"))
    if idx >= len(times):
        idx = len(times) - 1
    if idx > 0 and abs(times[idx - 1] - time_s) <= abs(times[idx] - time_s):
        idx -= 1
    return marker.iloc[idx]


def point_mean(row: pd.Series, prefix: str) -> tuple[float, float]:
    xs = [row.get(f"{prefix}.Heel.BottomX"), row.get(f"{prefix}.MT1X"), row.get(f"{prefix}.MT5X")]
    zs = [row.get(f"{prefix}.Heel.BottomZ"), row.get(f"{prefix}.MT1Z"), row.get(f"{prefix}.MT5Z")]
    return float(np.nanmean(pd.to_numeric(xs, errors="coerce"))), float(np.nanmean(pd.to_numeric(zs, errors="coerce")))


def pelvis_mean(row: pd.Series) -> tuple[float, float]:
    xs = [row.get("R.ASISX"), row.get("L.ASISX"), row.get("R.PSISX"), row.get("L.PSISX")]
    zs = [row.get("R.ASISZ"), row.get("L.ASISZ"), row.get("R.PSISZ"), row.get("L.PSISZ")]
    return float(np.nanmean(pd.to_numeric(xs, errors="coerce"))), float(np.nanmean(pd.to_numeric(zs, errors="coerce")))


def assign_side_and_marker_metrics(
    marker: pd.DataFrame,
    event_time_s: float,
    eval_time_s: float,
    cop_x: float,
    cop_z: float,
    height_cm: float,
) -> dict:
    eval_row = marker_at(marker, eval_time_s)
    ic_row = marker_at(marker, event_time_s)
    if eval_row is None or ic_row is None or not np.isfinite(cop_x) or not np.isfinite(cop_z):
        return {"foot_side": "unassigned", "side_assignment_confidence": "unavailable"}
    rx, rz = point_mean(eval_row, "R")
    lx, lz = point_mean(eval_row, "L")
    if not all(np.isfinite([rx, rz, lx, lz])):
        return {"foot_side": "unassigned", "side_assignment_confidence": "unavailable"}
    rdist = float(math.hypot(cop_x - rx, cop_z - rz))
    ldist = float(math.hypot(cop_x - lx, cop_z - lz))
    side = "R" if rdist <= ldist else "L"
    chosen = min(rdist, ldist)
    margin = abs(rdist - ldist)
    if chosen <= 350 and margin >= 80:
        confidence = "high"
    elif chosen <= 500 and margin >= 30:
        confidence = "medium"
    else:
        confidence = "low"
    foot_x, foot_z = point_mean(ic_row, side)
    pelvis_x, pelvis_z = pelvis_mean(ic_row)
    distance_mm = foot_x - pelvis_x if np.isfinite(foot_x) and np.isfinite(pelvis_x) else np.nan
    height_pct = distance_mm / (height_cm * 10.0) * 100.0 if np.isfinite(distance_mm) and height_cm > 0 else np.nan
    return {
        "foot_side": side,
        "side_assignment_confidence": confidence,
        "cop_to_selected_foot_distance_mm": chosen,
        "side_distance_margin_mm": margin,
        "foot_pelvis_x_cm": distance_mm / 10.0 if np.isfinite(distance_mm) else np.nan,
        "foot_pelvis_height_pct": height_pct,
        "ic_marker_time_s": float(ic_row.get("Time")),
        "ic_marker_frame": int(round(float(ic_row.get("Time")) * MARKER_HZ)) + 1,
    }


def load_marker(path: Path) -> tuple[pd.DataFrame, int, int, float]:
    header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
    usecols = [c for c in MARKER_COLUMNS if c in header]
    marker = pd.read_csv(path, sep="\t", usecols=usecols, na_values=["", "NaN"], keep_default_na=True)
    marker = marker.apply(pd.to_numeric, errors="coerce")
    missing_fraction = float(marker.drop(columns=["Time"], errors="ignore").isna().mean().mean()) if len(marker.columns) > 1 else 1.0
    return marker, len(marker), len(header), missing_fraction


def extract_events(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = []
    file_qc = []
    eligible = manifest[manifest["analysis_eligible"]].copy()
    for condition in eligible.itertuples(index=False):
        sid = int(condition.subject_number)
        speed = int(str(condition.speed_code).replace("T", ""))
        force_path = RAW_ROOT / condition.force_file
        marker_path = RAW_ROOT / condition.marker_file
        force = pd.read_csv(force_path, sep="\t", na_values=["", "NaN"], keep_default_na=True)
        for col in ["Time", "Fx", "Fy", "Fz", "COPx", "COPz"]:
            force[col] = pd.to_numeric(force[col], errors="coerce")
        marker, marker_rows, marker_columns, marker_missing_fraction = load_marker(marker_path)

        fx = filtered_force(force["Fx"].to_numpy(dtype=float))
        fy_raw = force["Fy"].to_numpy(dtype=float)
        fy = filtered_force(fy_raw)
        vertical_sign_flipped = False
        if np.nanpercentile(fy, 95) < 20 and abs(np.nanpercentile(fy, 5)) > 100:
            fy *= -1
            vertical_sign_flipped = True
        contact = fy >= FORCE_THRESHOLD_N
        pairs = contact_pairs(contact)
        mass_kg = float(condition.mass_kg)
        height_cm = float(condition.height_cm)
        condition_events = []
        for contact_index, (start, end) in enumerate(pairs, start=1):
            if end <= start + 1:
                continue
            time_values = force["Time"].to_numpy(dtype=float)
            ic_frame = int(round(time_values[start]))
            to_frame = int(round(time_values[end]))
            ic_sample = interpolated_crossing_sample(time_values, fy, start - 1, start, FORCE_THRESHOLD_N)
            to_sample = interpolated_crossing_sample(time_values, fy, end - 1, end, FORCE_THRESHOLD_N)
            ic_time = (ic_sample - 1.0) / FORCE_HZ
            to_time = (to_sample - 1.0) / FORCE_HZ
            boundary, boundary_method = propulsion_boundary(fx, start, end)
            boundary_frame = int(round(time_values[boundary]))
            if boundary_method == "ap_force_sign_crossing" and boundary > 0:
                boundary_sample = interpolated_crossing_sample(time_values, fx, boundary - 1, boundary, 0.0)
            else:
                boundary_sample = float(time_values[boundary])
            boundary_time = (boundary_sample - 1.0) / FORCE_HZ
            eval_hi = min(end, start + int(round(0.05 * FORCE_HZ)))
            eval_idx = start + int(np.nanargmax(fy[start:eval_hi])) if eval_hi > start else start
            eval_frame = int(round(time_values[eval_idx]))
            eval_time = (eval_frame - 1) / FORCE_HZ
            marker_side = assign_side_and_marker_metrics(
                marker,
                ic_time,
                eval_time,
                float(force["COPx"].iloc[eval_idx]),
                float(force["COPz"].iloc[eval_idx]),
                height_cm,
            )
            stance_s = to_time - ic_time
            peak_n = float(np.nanmax(fy[start:end]))
            peak_bw = peak_n / (mass_kg * GRAVITY) if mass_kg > 0 else np.nan
            support_s = boundary_time - ic_time
            propulsion_s = to_time - boundary_time
            reasons = []
            if not (0.08 <= stance_s <= 0.50):
                reasons.append("stance_duration_outside_0.08_to_0.50_s")
            if not (0.5 <= peak_bw <= 5.0):
                reasons.append("peak_vgrf_outside_0.5_to_5.0_BW")
            if not (0.10 <= support_s / stance_s <= 0.90):
                reasons.append("support_propulsion_boundary_near_edge")
            if boundary_method != "ap_force_sign_crossing":
                reasons.append("ap_force_boundary_fallback")
            if marker_side.get("side_assignment_confidence") in {"low", "unavailable"}:
                reasons.append("foot_side_assignment_low_or_unavailable")
            event = {
                "dataset": DATASET,
                "subject_id": condition.subject_id,
                "subject_number": sid,
                "speed_code": condition.speed_code,
                "speed_m_s": condition.speed_m_s,
                "source_force_file": condition.force_file,
                "source_marker_file": condition.marker_file,
                "contact_index": contact_index,
                "force_sampling_hz": FORCE_HZ,
                "marker_sampling_hz": MARKER_HZ,
                "force_filter": "Visual3D-equivalent one bidirectional Butterworth pass, effective 4th order, 10 Hz zero-phase cutoff",
                "contact_threshold_n": FORCE_THRESHOLD_N,
                "ic_force_frame": ic_frame,
                "ic_time_s": ic_time,
                "propulsion_start_force_frame": boundary_frame,
                "propulsion_start_time_s": boundary_time,
                "to_force_frame": to_frame,
                "to_time_s": to_time,
                "stance_duration_s": stance_s,
                "support_duration_s": support_s,
                "propulsion_duration_s": propulsion_s,
                "propulsion_start_pct_stance": support_s / stance_s * 100.0,
                "peak_vgrf_n": peak_n,
                "peak_vgrf_bw": peak_bw,
                "propulsion_boundary_method": boundary_method,
                "contact_valid": not any(r.startswith("stance_duration") or r.startswith("peak_vgrf") for r in reasons),
                "vertical_sign_flipped": vertical_sign_flipped,
                "qc_reasons_pre_cycle": ";".join(reasons),
                "cross_speed_duplicate_txt": bool(condition.cross_speed_duplicate_txt),
                "eligible_for_reference": bool(condition.raw_txt_reference_eligible),
                **marker_side,
            }
            if event["cross_speed_duplicate_txt"]:
                event["qc_reasons_pre_cycle"] = ";".join(filter(None, [event["qc_reasons_pre_cycle"], "cross_speed_duplicate_force_and_marker_txt"]))
            condition_events.append(event)

        # Add next contact and same-foot cycle boundaries after foot assignment.
        for i, event in enumerate(condition_events):
            if i + 1 < len(condition_events):
                next_contact = condition_events[i + 1]
                event["next_contact_ic_time_s"] = next_contact["ic_time_s"]
                event["step_interval_s"] = next_contact["ic_time_s"] - event["ic_time_s"]
                event["flight_time_to_next_contact_s"] = next_contact["ic_time_s"] - event["to_time_s"]
            else:
                event["next_contact_ic_time_s"] = np.nan
                event["step_interval_s"] = np.nan
                event["flight_time_to_next_contact_s"] = np.nan
            next_same = None
            if event.get("foot_side") in {"R", "L"}:
                for candidate in condition_events[i + 1 :]:
                    if candidate.get("foot_side") == event.get("foot_side"):
                        next_same = candidate
                        break
            reasons = [x for x in event.pop("qc_reasons_pre_cycle", "").split(";") if x]
            if next_same:
                stride_s = next_same["ic_time_s"] - event["ic_time_s"]
                recovery_s = next_same["ic_time_s"] - event["to_time_s"]
                event["next_same_foot_ic_force_frame"] = next_same["ic_force_frame"]
                event["next_same_foot_ic_time_s"] = next_same["ic_time_s"]
                event["stride_duration_s"] = stride_s
                event["recovery_duration_s"] = recovery_s
                event["toe_off_pct_gait_cycle"] = event["stance_duration_s"] / stride_s * 100.0
                event["propulsion_start_pct_gait_cycle"] = event["support_duration_s"] / stride_s * 100.0
                if not (0.35 <= stride_s <= 1.50):
                    reasons.append("stride_duration_outside_0.35_to_1.50_s")
                if not (0.0 < recovery_s < 1.40):
                    reasons.append("recovery_duration_invalid")
            else:
                event["next_same_foot_ic_force_frame"] = np.nan
                event["next_same_foot_ic_time_s"] = np.nan
                event["stride_duration_s"] = np.nan
                event["recovery_duration_s"] = np.nan
                event["toe_off_pct_gait_cycle"] = np.nan
                event["propulsion_start_pct_gait_cycle"] = np.nan
                reasons.append("next_same_foot_ic_unavailable")
            event["cycle_valid"] = bool(event["contact_valid"] and not any("stride_duration" in r or "recovery_duration" in r or "next_same" in r for r in reasons))
            event["qc_reasons"] = ";".join(reasons)
            event["qc_label"] = (
                "good_extraction_case"
                if event["cycle_valid"]
                and event.get("side_assignment_confidence") in {"high", "medium"}
                and event["propulsion_boundary_method"] == "ap_force_sign_crossing"
                and event["eligible_for_reference"]
                else "review_required"
            )
            event["four_stage_rule_ko"] = "1 착지=IC 이벤트; 2 버티기=IC~AP GRF 전환; 3 밀어내기=전환~TO; 4 회수=TO~동일 발 다음 IC"
            events.append(event)

        file_qc.append({
            "subject_id": condition.subject_id,
            "speed_code": condition.speed_code,
            "force_file": condition.force_file,
            "marker_file": condition.marker_file,
            "force_rows": len(force),
            "marker_rows": marker_rows,
            "marker_columns": marker_columns,
            "recording_duration_s": (float(force["Time"].iloc[-1]) - 1.0) / FORCE_HZ,
            "short_recording": len(force) < 6000,
            "marker_core_missing_fraction": marker_missing_fraction,
            "vertical_force_missing_count": int(force["Fy"].isna().sum()),
            "detected_contacts": len(condition_events),
            "starts_during_contact": bool(contact[0]),
            "ends_during_contact": bool(contact[-1]),
        })

    events_df = pd.DataFrame(events).sort_values(["subject_number", "speed_m_s", "ic_time_s"]).reset_index(drop=True)
    file_qc_df = pd.DataFrame(file_qc).sort_values(["subject_id", "speed_code"]).reset_index(drop=True)
    return events_df, file_qc_df


def add_metric(rows: list[dict], subject_id: str, subject_number: int, speed_code: str, speed_m_s: float, side: str,
               metric_code: str, value, valid: bool = True, reason: str = "") -> None:
    label, unit, phase, source = METRIC_DEFINITIONS[metric_code]
    rows.append({
        "dataset": DATASET,
        "subject_id": subject_id,
        "subject_number": subject_number,
        "speed_code": speed_code,
        "speed_m_s": speed_m_s,
        "side": side,
        "metric_code": metric_code,
        "metric_label": label,
        "phase": phase,
        "value": float(value) if value is not None and np.isfinite(value) else np.nan,
        "unit": unit,
        "source": source,
        "valid_metric": bool(valid and value is not None and np.isfinite(value)),
        "invalid_reason": reason,
    })


def aggregate_force_metrics(events: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for (sid, speed_code), group in events.groupby(["subject_id", "speed_code"], sort=True):
        subject_number = int(group["subject_number"].iloc[0])
        speed_m_s = float(group["speed_m_s"].iloc[0])
        valid = group[group["contact_valid"] & group["eligible_for_reference"]]
        step = valid["step_interval_s"].dropna()
        step = step[(step >= 0.18) & (step <= 0.80)]
        cadence = 60.0 / step.median() if len(step) else np.nan
        add_metric(rows, sid, subject_number, speed_code, speed_m_s, "Bilateral", "cadence_spm", cadence, len(step) >= 4, "fewer_than_4_valid_step_intervals" if len(step) < 4 else "")
        add_metric(rows, sid, subject_number, speed_code, speed_m_s, "Bilateral", "stance_time_ms", valid["stance_duration_s"].median() * 1000.0, len(valid) >= 4, "fewer_than_4_valid_contacts" if len(valid) < 4 else "")
        flight = valid["flight_time_to_next_contact_s"].dropna()
        flight = flight[(flight >= -0.02) & (flight <= 0.80)]
        add_metric(rows, sid, subject_number, speed_code, speed_m_s, "Bilateral", "flight_time_ms", flight.median() * 1000.0 if len(flight) else np.nan, len(flight) >= 4, "fewer_than_4_valid_flight_intervals" if len(flight) < 4 else "")
        add_metric(rows, sid, subject_number, speed_code, speed_m_s, "Bilateral", "peak_vgrf_bw", valid["peak_vgrf_bw"].median(), len(valid) >= 4, "fewer_than_4_valid_contacts" if len(valid) < 4 else "")
        add_metric(rows, sid, subject_number, speed_code, speed_m_s, "Bilateral", "propulsion_start_pct_stance", valid["propulsion_start_pct_stance"].median(), len(valid) >= 4, "fewer_than_4_valid_contacts" if len(valid) < 4 else "")
        for side in ["R", "L"]:
            side_group = valid[(valid["foot_side"] == side) & valid["side_assignment_confidence"].isin(["high", "medium"])]
            add_metric(rows, sid, subject_number, speed_code, speed_m_s, side, "foot_pelvis_x_cm", side_group["foot_pelvis_x_cm"].median(), len(side_group) >= 3, "fewer_than_3_confident_side_contacts" if len(side_group) < 3 else "")
            add_metric(rows, sid, subject_number, speed_code, speed_m_s, side, "foot_pelvis_height_pct", side_group["foot_pelvis_height_pct"].median(), len(side_group) >= 3, "fewer_than_3_confident_side_contacts" if len(side_group) < 3 else "")
    return rows


def raw_phase_boundaries(events: pd.DataFrame) -> dict[tuple[int, int, str], tuple[float, float]]:
    result = {}
    valid = events[events["cycle_valid"] & events["eligible_for_reference"] & events["foot_side"].isin(["R", "L"])]
    for (sid, speed, side), group in valid.groupby(["subject_number", "speed_m_s", "foot_side"]):
        propulsion = float(group["propulsion_start_pct_gait_cycle"].median())
        toe_off = float(group["toe_off_pct_gait_cycle"].median())
        if 0 < propulsion < toe_off < 100:
            result[(int(sid), int(round(float(speed) * 10)), side)] = (propulsion, toe_off)
    return result


def processed_phase_boundary(processed: pd.DataFrame, pct: np.ndarray, sid: int, speed: int, side: str) -> tuple[float, float] | None:
    """Find propulsion start and toe-off from the first contiguous processed GRF stance block."""
    x_col = f"{side}grfX{speed}"
    y_col = f"{side}grfY{speed}"
    if x_col not in processed.columns or y_col not in processed.columns:
        return None
    if side == "L" and 36 <= sid <= 39:
        return None
    x = processed[x_col].to_numpy(dtype=float)
    y = processed[y_col].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite[0]:
        return None
    first_gap = next((i for i in range(1, len(finite)) if not finite[i]), None)
    end_idx = (first_gap - 1) if first_gap is not None else (len(finite) - 1)
    if end_idx < 10 or np.nanmax(np.abs(y[: end_idx + 1])) > 100:
        return None
    lo = max(1, int(round(0.20 * end_idx)))
    hi = min(end_idx - 1, int(round(0.80 * end_idx)))
    crossings = np.flatnonzero((x[lo:hi] < 0) & (x[lo + 1 : hi + 1] >= 0))
    if len(crossings):
        boundary_idx = lo + int(crossings[0]) + 1
    else:
        boundary_idx = lo + int(np.nanargmin(np.abs(x[lo : hi + 1])))
    propulsion_pct = float(pct[boundary_idx])
    toe_off_pct = float(pct[end_idx])
    if 0 < propulsion_pct < toe_off_pct < 100:
        return propulsion_pct, toe_off_pct
    return None


def processed_kinematic_metrics(manifest: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    boundaries = raw_phase_boundaries(events)
    eligible = manifest[manifest["analysis_eligible"]].copy()
    for sid, subject_conditions in eligible.groupby("subject_number"):
        sid = int(sid)
        processed_name = subject_conditions["processed_file"].iloc[0]
        processed = pd.read_csv(RAW_ROOT / processed_name, sep="\t", na_values=["", "NaN"], keep_default_na=True)
        processed = processed.apply(pd.to_numeric, errors="coerce")
        pct = processed["PercGcycle"].to_numpy(dtype=float)
        for condition in subject_conditions.itertuples(index=False):
            speed = int(str(condition.speed_code).replace("T", ""))
            for side in ["R", "L"]:
                boundary = processed_phase_boundary(processed, pct, sid, speed, side)
                if boundary is None:
                    boundary = boundaries.get((sid, speed, side))
                if not boundary:
                    for metric in [
                        "hip_angle_ic_z_deg", "knee_angle_ic_z_deg", "ankle_angle_ic_z_deg",
                        "max_knee_angle_z_support_deg", "knee_angle_z_to_deg",
                        "min_hip_angle_z_propulsion_deg", "min_ankle_angle_z_propulsion_deg",
                        "max_knee_angle_z_recovery_deg",
                    ]:
                        add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, metric, np.nan, False, "valid_raw_phase_boundaries_unavailable")
                    continue
                propulsion_pct, toe_off_pct = boundary
                prefix = side
                cols = {
                    "hip": f"{prefix}hipAngZ{speed}",
                    "knee": f"{prefix}kneeAngZ{speed}",
                    "ankle": f"{prefix}ankleAngZ{speed}",
                }
                if any(col not in processed.columns for col in cols.values()):
                    for metric in [
                        "hip_angle_ic_z_deg", "knee_angle_ic_z_deg", "ankle_angle_ic_z_deg",
                        "max_knee_angle_z_support_deg", "knee_angle_z_to_deg",
                        "min_hip_angle_z_propulsion_deg", "min_ankle_angle_z_propulsion_deg",
                        "max_knee_angle_z_recovery_deg",
                    ]:
                        add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, metric, np.nan, False, "processed_kinematic_column_missing")
                    continue
                hip = processed[cols["hip"]].to_numpy(dtype=float)
                knee = processed[cols["knee"]].to_numpy(dtype=float)
                ankle = processed[cols["ankle"]].to_numpy(dtype=float)
                support_mask = (pct >= 0) & (pct <= propulsion_pct)
                propulsion_mask = (pct >= propulsion_pct) & (pct <= toe_off_pct)
                recovery_mask = pct >= toe_off_pct
                to_idx = int(np.nanargmin(np.abs(pct - toe_off_pct)))
                plausible = np.isfinite([hip[0], knee[0], ankle[0]]).all() and np.nanmax(np.abs(np.concatenate([hip, knee, ankle]))) < 180
                reason = "" if plausible else "missing_or_implausible_angle_over_180_deg"
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "hip_angle_ic_z_deg", hip[0], plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "knee_angle_ic_z_deg", knee[0], plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "ankle_angle_ic_z_deg", ankle[0], plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "max_knee_angle_z_support_deg", np.nanmax(knee[support_mask]), plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "knee_angle_z_to_deg", knee[to_idx], plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "min_hip_angle_z_propulsion_deg", np.nanmin(hip[propulsion_mask]), plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "min_ankle_angle_z_propulsion_deg", np.nanmin(ankle[propulsion_mask]), plausible, reason)
                add_metric(rows, condition.subject_id, sid, condition.speed_code, condition.speed_m_s, side, "max_knee_angle_z_recovery_deg", np.nanmax(knee[recovery_mask]), plausible, reason)
    return rows


def build_reference_metrics(subject_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = subject_metrics[subject_metrics["valid_metric"] & subject_metrics["value"].notna()].copy()
    # One observation per participant: average R/L where a metric is side-specific.
    participant = (
        valid.groupby([
            "dataset", "subject_id", "subject_number", "speed_code", "speed_m_s",
            "metric_code", "metric_label", "phase", "unit", "source",
        ], as_index=False)["value"].mean()
    )
    refs = []
    for keys, group in participant.groupby(["speed_code", "speed_m_s", "metric_code", "metric_label", "phase", "unit", "source"], sort=True):
        speed_code, speed_m_s, metric_code, metric_label, phase, unit, source = keys
        values = group["value"].to_numpy(dtype=float)
        n = len(values)
        refs.append({
            "dataset": DATASET,
            "speed_code": speed_code,
            "speed_m_s": speed_m_s,
            "metric_code": metric_code,
            "metric_label": metric_label,
            "phase": phase,
            "unit": unit,
            "source": source,
            "n_subjects": n,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if n > 1 else np.nan,
            "q05_deviation_low": float(np.quantile(values, 0.05)),
            "q10_typical_low": float(np.quantile(values, 0.10)),
            "q25": float(np.quantile(values, 0.25)),
            "median": float(np.quantile(values, 0.50)),
            "q75": float(np.quantile(values, 0.75)),
            "q90_typical_high": float(np.quantile(values, 0.90)),
            "q95_deviation_high": float(np.quantile(values, 0.95)),
            "reference_status": "usable_exploratory" if n >= 20 else ("small_sample" if n >= 10 else "insufficient"),
            "label_rule_ko": "q10~q90=typical candidate, q05~q10/q90~q95=borderline, q05 미만·q95 초과=deviation review; good/bad 임상 판정 아님",
        })
    reference = pd.DataFrame(refs).sort_values(["speed_m_s", "phase", "metric_code"]).reset_index(drop=True)

    lookup = reference.set_index(["speed_code", "metric_code"])
    statuses = []
    for row in participant.itertuples(index=False):
        ref = lookup.loc[(row.speed_code, row.metric_code)]
        value = float(row.value)
        if int(ref["n_subjects"]) < 10:
            status = "insufficient_reference"
            direction = ""
        elif value < float(ref["q05_deviation_low"]):
            status, direction = "deviation_review", "low"
        elif value < float(ref["q10_typical_low"]):
            status, direction = "borderline", "low"
        elif value <= float(ref["q90_typical_high"]):
            status, direction = "typical_candidate", "within"
        elif value <= float(ref["q95_deviation_high"]):
            status, direction = "borderline", "high"
        else:
            status, direction = "deviation_review", "high"
        statuses.append({
            **row._asdict(),
            "reference_band_status": status,
            "direction": direction,
            "typical_low": ref["q10_typical_low"],
            "typical_high": ref["q90_typical_high"],
            "deviation_low": ref["q05_deviation_low"],
            "deviation_high": ref["q95_deviation_high"],
            "good_bad_interpretation_ko": "typical은 good 판정이 아니고 deviation은 bad 판정이 아님; 검토 우선순위용",
        })
    participant_labeled = pd.DataFrame(statuses).sort_values(["subject_number", "speed_m_s", "phase", "metric_code"]).reset_index(drop=True)
    return reference, participant_labeled


def make_case_examples(events: pd.DataFrame, participant: pd.DataFrame) -> pd.DataFrame:
    rows = []
    good = events[events["qc_label"] == "good_extraction_case"].head(8)
    review = events[events["qc_label"] == "review_required"].copy()
    review["reason_count"] = review["qc_reasons"].fillna("").str.count(";") + (review["qc_reasons"].fillna("") != "").astype(int)
    review = review.sort_values(["reason_count", "subject_number", "speed_m_s"], ascending=[False, True, True]).head(8)
    for label, frame in [("good_event_extraction", good), ("review_event_extraction", review)]:
        for row in frame.itertuples(index=False):
            rows.append({
                "case_category": label,
                "subject_id": row.subject_id,
                "speed_code": row.speed_code,
                "side": row.foot_side,
                "metric_or_contact": f"contact_{row.contact_index}",
                "value": row.stance_duration_s,
                "unit": "s stance",
                "why_selected": row.qc_reasons if row.qc_reasons else "all event QC checks passed",
                "interpretation": "data extraction quality example; not running-form good/bad",
            })
    deviations = participant[participant["reference_band_status"] == "deviation_review"].copy()
    if not deviations.empty:
        deviations["distance_from_typical"] = np.where(
            deviations["direction"] == "low",
            deviations["typical_low"] - deviations["value"],
            deviations["value"] - deviations["typical_high"],
        )
        deviations = deviations.sort_values("distance_from_typical", ascending=False).head(12)
        for row in deviations.itertuples(index=False):
            rows.append({
                "case_category": "biomechanical_deviation_review",
                "subject_id": row.subject_id,
                "speed_code": row.speed_code,
                "side": "participant mean",
                "metric_or_contact": row.metric_code,
                "value": row.value,
                "unit": row.unit,
                "why_selected": f"outside q05–q95 ({row.direction})",
                "interpretation": "statistical deviation requiring review; not a bad-form or injury diagnosis",
            })
    return pd.DataFrame(rows)


def write_outputs(manifest: pd.DataFrame, events: pd.DataFrame, file_qc: pd.DataFrame,
                  subject_metrics: pd.DataFrame, reference: pd.DataFrame,
                  participant: pd.DataFrame, cases: pd.DataFrame) -> None:
    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "subject_manifest.csv": manifest,
        "gait_events.csv": events,
        "file_qc.csv": file_qc,
        "subject_metrics.csv": subject_metrics,
        "reference_metrics.csv": reference,
        "participant_metric_labels.csv": participant,
        "case_examples.csv": cases,
    }
    for name, frame in outputs.items():
        frame.to_csv(DERIVED_ROOT / name, index=False, quoting=csv.QUOTE_MINIMAL, na_rep="")

    split_counts = manifest.drop_duplicates("subject_id")["split"].value_counts().to_dict()
    summary = {
        "dataset": DATASET,
        "source_doi": DOI,
        "raw_root": str(RAW_ROOT),
        "metadata_file": METADATA_FILE.name,
        "raw_file_count": sum(1 for p in RAW_ROOT.iterdir() if p.is_file()),
        "subjects": int(manifest["subject_id"].nunique()),
        "primary_conditions": int(manifest["analysis_eligible"].sum()),
        "auxiliary_c3d_only_conditions": int((~manifest["analysis_eligible"]).sum()),
        "split_subject_counts": split_counts,
        "detected_contact_events": int(len(events)),
        "good_extraction_events": int((events["qc_label"] == "good_extraction_case").sum()),
        "review_required_events": int((events["qc_label"] == "review_required").sum()),
        "valid_cycles": int(events["cycle_valid"].sum()),
        "cross_speed_duplicate_conditions": int(manifest["cross_speed_duplicate_txt"].sum()),
        "reference_metric_rows": int(len(reference)),
        "participant_metric_rows": int(len(participant)),
        "short_recordings": file_qc[file_qc["short_recording"]][["subject_id", "speed_code", "recording_duration_s"]].to_dict("records"),
        "limitations": [
            "No video is included; this package validates event timing and reference distributions, not the camera model directly.",
            "Injury is historical metadata and is not a good/bad running-form label.",
            "Typical/deviation bands are exploratory statistical review bands, not clinical thresholds.",
            "Trunk lean is unavailable because upper-body markers are not present.",
            "Processed left kinetics for RBDS036–039 are invalid; the delivered reference metrics use raw forces and joint angles, not those corrupted kinetic columns.",
        ],
    }
    (DERIVED_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    _, subject_rows, declared = load_metadata()
    file_map = actual_file_map()
    split_map = assign_subject_splits(subject_rows, file_map)
    duplicate_conditions = cross_speed_duplicate_conditions(file_map)
    manifest = build_manifest(subject_rows, declared, file_map, split_map, duplicate_conditions)
    events, file_qc = extract_events(manifest)
    manifest = manifest.merge(
        file_qc[[
            "subject_id", "speed_code", "force_rows", "marker_rows", "marker_columns",
            "recording_duration_s", "short_recording", "marker_core_missing_fraction",
            "vertical_force_missing_count", "detected_contacts",
        ]],
        on=["subject_id", "speed_code"], how="left",
    )
    metric_rows = aggregate_force_metrics(events)
    metric_rows.extend(processed_kinematic_metrics(manifest, events))
    subject_metrics = pd.DataFrame(metric_rows).sort_values(["subject_number", "speed_m_s", "side", "phase", "metric_code"]).reset_index(drop=True)
    reference, participant = build_reference_metrics(subject_metrics)
    cases = make_case_examples(events, participant)
    write_outputs(manifest, events, file_qc, subject_metrics, reference, participant, cases)
    print(json.dumps(json.loads((DERIVED_ROOT / "summary.json").read_text(encoding="utf-8")), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
