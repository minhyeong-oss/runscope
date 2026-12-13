from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, find_peaks, savgol_filter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transfer_four_stage import TCN_BASE, boundary, read_trial, riglet, load_strides


OUT = riglet.EXPERIMENT / "reports/candidate_offset_audit_v1"
ARCHIVE = riglet.ROOT / "data/riglet_2024/Data_Run_Walk.zip"
PLOT_DIR = OUT / "riglet_panels"
SEED = "riglet-offset-audit-2026-11-27"
MATCH_LIMIT_S = 0.120
FORCE_COLORS = {"raw": "#007b8f", "post": "#8c3bb1", "label": "#d65043", "peak": "#be861c"}


def describe(values) -> dict:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return {"n": len(a), "p10": float(np.quantile(a, 0.10)), "median": float(np.median(a)),
            "p90": float(np.quantile(a, 0.90)), "min": float(np.min(a)), "max": float(np.max(a))} if len(a) else {"n": 0}


def nearest(reference: float, items: np.ndarray, limit: float = MATCH_LIMIT_S) -> float:
    if not len(items):
        return np.nan
    value = float(items[np.abs(items - reference).argmin()])
    return value if abs(value - reference) <= limit + 1e-9 else np.nan


def contacts(pose: pd.DataFrame, side: str, window: int) -> tuple[np.ndarray, np.ndarray]:
    col = lambda name: boundary.interpolate_column(pose, name)
    hip_center = (col("left_hip_x") + col("right_hip_x")) / 2
    sign = np.sign(np.median(col("nose_x") - hip_center)) or 1
    z = boundary.robust_z
    score = (0.62 * z(sign * (col(f"{side}_heel_x") - hip_center))
             + 0.25 * z(col(f"{side}_heel_y") - col(f"{side}_hip_y"))
             + 0.13 * z(col(f"{side}_foot_index_y") - col(f"{side}_hip_y")))
    smoothed = savgol_filter(score, window, 2)
    return find_peaks(smoothed, distance=round(0.55 * pose.fps.iloc[0]), prominence=0.35)[0], smoothed


def resampled_pose(pose: pd.DataFrame, time: np.ndarray, fps: float) -> tuple[pd.DataFrame, np.ndarray]:
    new_time = time[0] + np.arange(int(np.floor((time[-1] - time[0]) * fps)) + 1) / fps
    columns = {name: np.interp(new_time, time, boundary.interpolate_column(pose, name))
               for name in pose if name.endswith(("_x", "_y"))}
    return pd.DataFrame({**columns, "fps": fps}), new_time


def filter_pose(pose: pd.DataFrame, rate: float) -> pd.DataFrame:
    # Historical candidate detector still applies its own Savitzky-Golay step.
    prefixes = {f"{side}_{joint}_{axis}" for side in ("left", "right")
                for joint in ("heel", "foot_index", "hip") for axis in ("x", "y")}
    filt = butter(4, 6, fs=rate, output="sos")
    output = pose.copy()
    for name in sorted(prefixes):
        output[name] = sosfiltfilt(filt, boundary.interpolate_column(pose, name))
    return output


def twente_training_audit() -> tuple[pd.DataFrame, dict]:
    split = json.loads((riglet.ROOT / "data/twente_sensor/SPLIT_LOCK_v1.json").read_text())
    subjects = set(split["development_subjects"])
    paths = boundary.EXPERIMENT / "artifacts/development_matched_strides.csv"
    rows = pd.read_csv(paths)
    if set(rows.subject) != subjects or subjects & set(split["test_subjects"]):
        raise RuntimeError("Twente audit may only read development participants")
    outputs = []
    for (subject, run), group in rows.groupby(["subject", "run"]):
        pose = pd.read_csv(boundary.POSE_ROOT / f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv")
        fps = float(pose.fps.iloc[0])
        time = pose.source_time_s.to_numpy()
        filtered = filter_pose(pose, fps)
        resampled, higher_time = resampled_pose(pose, time, 100)
        for side, strides in group.groupby("side"):
            baseline, _, _ = boundary.detect_contacts(pose, side)
            filtered_peaks, _, _ = boundary.detect_contacts(filtered, side)
            shorter, _ = contacts(resampled, side, 9)
            same_span, _ = contacts(resampled, side, 27)
            for row in strides.itertuples(index=False):
                start = row.detected_start_source_time_s
                if not np.any(np.isclose(time[baseline], start, atol=1e-8, rtol=0)):
                    raise RuntimeError("Failed to reproduce archived Twente candidate")
                force = start + row.target_ic_offset_s
                changes = {"6hz_33hz_sg9": nearest(start, time[filtered_peaks]),
                           "100hz_sg9": nearest(start, higher_time[shorter]),
                           "100hz_sg27": nearest(start, higher_time[same_span])}
                outputs.append({"subject": subject, "run": run, "side": side,
                                "baseline_candidate_video_s": start, "force_ic_video_s": force,
                                "baseline_gap_ms": (force - start) * 1000,
                                **{f"{name}_candidate_video_s": p for name, p in changes.items()},
                                **{f"{name}_gap_ms": (force - p) * 1000 for name, p in changes.items()},
                                **{f"{name}_delta_ms": (start - p) * 1000 for name, p in changes.items()}})
    output = pd.DataFrame(outputs)
    paired = output[output["6hz_33hz_sg9_gap_ms"].notna()]
    summary = {"subjects": sorted(subjects), "trials": int(rows.groupby(["subject", "run"]).ngroups),
               "baseline_gap_ms": describe(output["baseline_gap_ms"]),
               "baseline_gap_ms_6hz_pairs_only": describe(paired["baseline_gap_ms"]),
               "variants": {name: {"gap_ms": describe(output[f"{name}_gap_ms"]), "paired_change_ms": describe(output[f"{name}_delta_ms"]),
                                     "unpaired": int(output[f"{name}_gap_ms"].isna().sum())}
                            for name in ("6hz_33hz_sg9", "100hz_sg9", "100hz_sg27")}}
    return output, summary


def header_and_post(path: Path, side: str) -> tuple[dict, np.ndarray]:
    skip, count, mapping = riglet.read_layout(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        lines = [next(reader) for _ in range(skip)]
    info = {row[0]: row[1] for row in lines[:4]}
    info["force_csv_unit"] = lines[skip - 2][mapping[(side[0].upper() + "GroundReactionForce", "Z")]]
    return info, np.array([float(v) for row in lines if row and row[0] == side.title() + "_Foot_Strike" for v in row[1:] if v])


def read_raw(archive: ZipFile, member: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    with archive.open(member) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        info = {row[0]: row[1] for row in (next(reader) for _ in range(4))}
        for header in reader:
            if "Force_Fz1" in header and "Force_Fz2" in header:
                break
        else:
            raise ValueError("No original analog channels")
        cols = [header.index(name) for name in ("Time", "Force_Fz1", "Force_Fz2")]
        units = next(reader)
        if [units[i] for i in cols] != ["s", "N", "N"]:
            raise ValueError("Unexpected raw force units")
        analog = np.array([[float(row[i]) for i in cols] for row in reader if row])
    rate = float(info["AnalogFrequency"])
    if rate != 1000 or abs(np.median(np.diff(analog[:, 0])) * rate - 1.0) > 0.002:
        raise ValueError("Unexpected original analog timing")
    first_frame = int(info["FirstFrame"])
    position = (first_frame - 1) / float(info["PointFrequency"]) + np.arange(len(analog)) / rate
    return position, analog[:, 0], np.abs(analog[:, 1:]), rate, first_frame


def edges(values: np.ndarray, threshold: float, consecutive: int) -> np.ndarray:
    above = np.nan_to_num(np.abs(values)) >= threshold
    candidates = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    return np.array([i for i in candidates if i + consecutive <= len(above) and above[i:i+consecutive].all()], dtype=int)


def audit_raw_contact(archive: ZipFile, row, time: np.ndarray, vertical: np.ndarray, metadata: dict) -> tuple[dict, tuple] | None:
    trial = Path(row.trial)
    condition = trial.parent.parent
    member = (Path("Data_Run_Walk") / condition / "Raw" / f"{condition.name}_raw.csv").as_posix()
    rt, csv_time, raw_force, raw_hz, raw_start = read_raw(archive, member)
    landing = row.start_time + row.targets[0]
    options = []
    for plate, signal in enumerate(raw_force.T, start=1):
        starts = edges(signal, 20.0, 5)
        for idx in starts[np.abs(rt[starts] - landing) <= 0.10]:
            options.append((plate, int(idx)))
    if len(options) != 1:
        return None
    plate, raw_idx = options[0]
    raw = raw_force[:, plate - 1]
    raw_ic = rt[raw_idx]
    peak = float(np.max(raw[(rt >= raw_ic) & (rt <= min(row.start_time + row.targets[2] + .02, raw_ic + .40))]))
    raw_relative = nearest(raw_ic, rt[edges(raw, max(0.05 * peak, 20.0), 5)])
    post_threshold = max(0.05 * float(np.max(np.abs(vertical))), 0.5)
    raw_relative_threshold = max(0.05 * peak, 20.0)
    start_check_ms = (time[0] - (int(metadata["FirstFrame"]) - 1) / float(metadata["PointFrequency"])) * 1000
    contact_index = np.flatnonzero(np.isclose(time, landing, atol=1e-8, rtol=0))
    if len(contact_index) != 1 or contact_index[0] not in riglet.force_events(vertical):
        raise RuntimeError("Audit did not reproduce the transfer-training target")
    sampled = np.interp(time, rt, raw)
    raw_resampled_ic = nearest(raw_ic, time[edges(sampled, 20.0, 1)])
    post_1 = nearest(landing, time[edges(vertical, 0.5, 3)])
    post_10 = nearest(landing, time[edges(vertical, 0.10 * float(np.max(np.abs(vertical))), 3)])
    return ({"raw_zip_member": member, "plate": plate, "source_first_frame": int(metadata["FirstFrame"]), "raw_first_frame": raw_start,
             "row_index_100hz": int(contact_index[0]), "post_first_time_s": float(time[0]), "post_crop_clock_error_ms": start_check_ms,
             "analog_hz": raw_hz, "point_hz": float(metadata["PointFrequency"]), "post_csv_force_unit": metadata["force_csv_unit"],
             "post_force_interpreted_unit": "N/kg", "post_threshold_n_per_kg": post_threshold,
             "raw_20n_s": float(raw_ic), "raw_relative_s": raw_relative, "raw_relative_threshold_n": raw_relative_threshold,
             "raw_100hz_20n_s": raw_resampled_ic, "post_fixed_0_5_s": post_1, "post_relative_10pc_s": post_10,
             "label_minus_raw_20n_ms": (landing - raw_ic) * 1000,
             "label_minus_raw_relative_ms": (landing - raw_relative) * 1000,
             "raw_100hz_minus_raw_1000hz_ms": (raw_resampled_ic - raw_ic) * 1000,
             "raw_header_clock_minus_csv_analog_time_ms": (raw_ic - float(csv_time[raw_idx])) * 1000,
             "post_0_5_minus_label_ms": (post_1 - landing) * 1000,
             "post_10pc_minus_label_ms": (post_10 - landing) * 1000}, (rt, raw))


def load_frames(avi: Path, center: float) -> tuple[float, list[tuple[int, float, np.ndarray]]]:
    cap = cv2.VideoCapture(str(avi))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    try:
        if fps != 50:
            raise ValueError("Expected 50 Hz Riglet video")
        for milliseconds in (-120, -60, 0, 60, 120):
            index = int(np.floor((center + milliseconds / 1000) * fps + 0.5000001))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                return fps, []
            frames.append((index, index / fps, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return fps, frames


def video_coverage(frames: list[tuple[int, float, np.ndarray]]) -> bool:
    if len(frames) != 5 or min(float(np.std(frame)) for _, _, frame in frames) < 8.0:
        return False
    images = []
    for _, _, frame in frames[1:4]:
        h, w = frame.shape[:2]
        central = frame[round(.08 * h):round(.86 * h), round(.14 * w):round(.82 * w)]
        images.append(cv2.cvtColor(central, cv2.COLOR_RGB2GRAY).astype(float))
    return min(float(np.mean(np.abs(images[index + 1] - images[index]) > 22)) for index in (0, 1)) >= .012


def plot_panel(index: int, row, pose, grf, time, result, raw, frames, score, marker_ic) -> None:
    ic = result["learning_label_s"]
    relative = lambda t: (np.asarray(t) - ic) * 1000
    fig, (force, trajectory, detector, video) = plt.subplots(4, 1, figsize=(13.0, 9.6), sharex=True,
                                                            gridspec_kw={"height_ratios": [2.2, 1.7, 1.2, 1.7]})
    fig.subplots_adjust(left=.08, right=.92, top=.91, bottom=.09, hspace=.30)
    fig.suptitle(f"Riglet landing timing audit · {index:02d} · {row.trial.split('/')[0]} · {Path(row.trial).stem} · {row.side}", fontsize=16)
    fig.text(.5, .934, f"CSV first frame {result['source_first_frame']} at {time[0]:.3f} s   |   candidate → label {result['candidate_to_label_ms']:+.0f} ms   |   raw 20 N → label {result['label_minus_raw_20n_ms']:+.1f} ms", ha="center")
    vertical = np.abs(grf[row.side][1])
    nearby_raw = (relative(raw[0]) >= -230) & (relative(raw[0]) <= 230)
    force.plot(relative(raw[0][nearby_raw]), raw[1][nearby_raw], color=FORCE_COLORS["raw"], label=f"Raw Fz · plate {result['plate']} · 1000 Hz")
    force.axhline(20, color=FORCE_COLORS["raw"], linestyle=":", linewidth=1, label="Raw threshold 20 N")
    force.set_ylabel("Raw |Fz| (N)")
    post = force.twinx()
    post.plot(relative(time), vertical, ".-", markersize=3, color=FORCE_COLORS["post"], label="Post Fz · side channel · 100 Hz")
    post.axhline(result["post_threshold_n_per_kg"], color=FORCE_COLORS["post"], linestyle=":", linewidth=1, label="Training threshold")
    post.set_ylabel("Post |Fz| (N/kg)")
    h1, l1 = force.get_legend_handles_labels()
    h2, l2 = post.get_legend_handles_labels()
    force.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=2)
    for joint, label, color in (("heel", "Heel", "#267076"), ("foot_index", "Toe", "#b33c71")):
        trajectory.plot(relative(time), -pose[f"{row.side}_{joint}_y"], label=f"{label} vertical", color=color)
    trajectory.set_ylabel("Marker Z (mm)")
    horizontal = trajectory.twinx()
    hip = (pose.left_hip_x + pose.right_hip_x) / 2
    for joint, label, color in (("heel", "Heel", "#267076"), ("foot_index", "Toe", "#b33c71")):
        horizontal.plot(relative(time), np.sign(pose.attrs["travel_speed"]) * (pose[f"{row.side}_{joint}_x"] - hip),
                        label=f"{label} forward from pelvis", color=color, linestyle="--", alpha=.66)
    horizontal.set_ylabel("Forward rel. pelvis (mm)")
    h1, l1 = trajectory.get_legend_handles_labels()
    h2, l2 = horizontal.get_legend_handles_labels()
    trajectory.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=2)
    detector.plot(relative(time), score, color="#35577a", label="Pose candidate score (9 samples, 100 Hz)")
    detector.axvspan(0, 30, color=FORCE_COLORS["label"], alpha=.12, label="Training Landing label (30 ms)")
    detector.axvline(relative(result["first_64_sample_landing_s"]), color="#9a5158", linestyle=":", label="First Landing sample in 64-point grid")
    detector.set_ylabel("Candidate score")
    detector.legend(loc="upper left", fontsize=8, ncol=2)
    xlim = (-205, 205)
    for ax in (force, trajectory, detector, video):
        ax.set_xlim(*xlim)
        ax.grid(axis="x", color="#dfe3e8", linewidth=.75)
        for x, color, ls in [(0, FORCE_COLORS["label"], "-"), (relative(row.start_time), FORCE_COLORS["peak"], "--"),
                              (relative(result["raw_20n_s"]), FORCE_COLORS["raw"], ":"), (relative(marker_ic), "#737c89", "-.")]:
            if np.isfinite(x):
                ax.axvline(x, linewidth=1.35, color=color, linestyle=ls, zorder=1)
    video.set_ylim(0, 1)
    video.set_yticks([])
    video.set_ylabel("AVI", rotation=0, labelpad=18)
    for frame, timestamp, image in frames:
        center = (float(relative(timestamp)) - xlim[0]) / (xlim[1] - xlim[0])
        tile = video.inset_axes([center - .06, .13, .12, .74])
        tile.imshow(image)
        tile.axis("off")
        video.text(center, .01, f"#{frame}\n{relative(timestamp):+.0f} ms", transform=video.transAxes,
                   ha="center", va="bottom", fontsize=7)
    video.set_xlabel("Time relative to the actual training label (ms); AVI shown on its nominal frame clock")
    fig.text(.5, .025, "Gold dashed: pose candidate  |  Red: training label  |  Teal dotted: raw 20 N IC  |  Gray dash-dot: dataset marker-based foot strike", ha="center", fontsize=9)
    fig.savefig(PLOT_DIR / f"riglet_stride_{index:02d}.png", dpi=145)
    plt.close(fig)


def riglet_audit() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    protocol = riglet.load_protocol()
    header = torch.load(TCN_BASE, map_location="cpu", weights_only=True)
    strides, inventory = load_strides(protocol["train_subjects"], header["feature_names"], "riglet_training_only")
    all_rows = []
    for row in strides:
        pose, _, time, _ = read_trial(riglet.DATA_ROOT / row.trial)
        peak9, _ = contacts(pose, row.side, 9)
        if not np.any(np.isclose(time[peak9], row.start_time, atol=1e-8, rtol=0)):
            raise RuntimeError("Failed to reproduce Riglet candidate")
        peak27, _ = contacts(pose, row.side, 27)
        slow, slow_time = resampled_pose(pose, time, 33)
        peak33, _ = contacts(slow, row.side, 9)
        ic = row.start_time + row.targets[0]
        near = np.abs(time - row.start_time) <= .12
        hip = (pose.left_hip_x + pose.right_hip_x) / 2
        forward = (pose[f"{row.side}_heel_x"] - hip).to_numpy() * np.sign(pose.attrs["travel_speed"])
        reach = time[near][np.argmax(forward[near])]
        point_27 = nearest(row.start_time, time[peak27])
        point_33 = nearest(row.start_time, slow_time[peak33])
        all_rows.append({"trial": row.trial, "side": row.side, "candidate_s": row.start_time, "learning_label_s": ic,
                         "forward_heel_peak_s": reach, "candidate_minus_forward_heel_peak_ms": (row.start_time - reach) * 1000,
                         "label_minus_forward_heel_peak_ms": (ic - reach) * 1000,
                         "baseline_gap_ms": (ic - row.start_time) * 1000,
                         "100hz_sg27_gap_ms": (ic - point_27) * 1000, "33hz_sg9_gap_ms": (ic - point_33) * 1000,
                         "100hz_sg27_delta_ms": (row.start_time - point_27) * 1000, "33hz_sg9_delta_ms": (row.start_time - point_33) * 1000})
    all_data = pd.DataFrame(all_rows)
    selected = []
    used_subjects = set()
    exclusions = []
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    order = sorted(strides, key=lambda row: hashlib.sha256(f"{SEED}|{row.trial}|{row.side}".encode()).hexdigest())
    with ZipFile(ARCHIVE) as archive:
        for condition in ("Run_Comfortable", "Run_Fast"):
            available = [r for r in order if condition in Path(r.trial).parts]
            for row in available:
                if row.subject in used_subjects:
                    continue
                path = riglet.DATA_ROOT / row.trial
                avi = path.parent.parent / "Video" / f"{condition}.avi"
                if not avi.exists():
                    exclusions.append([row.trial, "missing AVI"])
                    continue
                ic = row.start_time + row.targets[0]
                fps, frames = load_frames(avi, ic)
                if not video_coverage(frames):
                    exclusions.append([row.trial, "missing, black or insufficient moving runner in central AVI frames"])
                    continue
                pose, grf, time, _ = read_trial(path)
                meta, recorded_strikes = header_and_post(path, row.side)
                result = audit_raw_contact(archive, row, time, grf[row.side][1], meta)
                if result is None:
                    exclusions.append([row.trial, "raw force-plate contact absent or ambiguous within 100 ms"])
                    continue
                result, raw = result
                marker_ic = nearest(ic, recorded_strikes)
                _, score = contacts(pose, row.side, 9)
                labels64 = row.sample_times + row.start_time
                index = len(selected) + 1
                selected.append({"plot_id": index, "participant": row.subject, "condition": condition, "trial": row.trial, "side": row.side,
                                 "candidate_s": row.start_time, "learning_label_s": ic, "learning_window_start_s": labels64[0],
                                 "first_64_sample_landing_s": float(labels64[labels64 >= ic - 1e-8][0]),
                                 "candidate_to_label_ms": (ic - row.start_time) * 1000,
                                 "raw_20n_minus_candidate_ms": (result["raw_20n_s"] - row.start_time) * 1000,
                                 "marker_foot_strike_s": marker_ic, "video_fps": fps,
                                 "nearest_video_frame": frames[2][0], "nearest_video_nominal_s": frames[2][1],
                                 "nearest_video_minus_label_ms": (frames[2][1] - ic) * 1000, **result})
                plot_panel(index, row, pose, grf, time, selected[-1], raw, frames, score, marker_ic)
                used_subjects.add(row.subject)
                if len(selected) in (5, 10):
                    break
    if len(selected) != 10 or len(used_subjects) != 10:
        raise RuntimeError(f"Expected ten documented clips, obtained {len(selected)}")
    sample = pd.DataFrame(selected)
    sample["first_64_sample_minus_label_ms"] = (sample.first_64_sample_landing_s - sample.learning_label_s) * 1000
    stats = {"match_window_ms": MATCH_LIMIT_S * 1000, "training_inventory": inventory,
             "sampling": "SHA-256 ordered over matched training rows; five per speed, distinct participants, require nonblack AVI frames with motion in the central region and a uniquely attributable plate contact",
             "exclusions": exclusions, "baseline_gap_ms": describe(all_data["baseline_gap_ms"]),
             "forward_heel_peak": {"within_10ms_of_candidate": int((all_data.candidate_minus_forward_heel_peak_ms.abs() <= 10.00001).sum()),
                                   "label_minus_peak_ms": describe(all_data.label_minus_forward_heel_peak_ms)},
             "expanded_controls": {name: {"gap_ms": describe(all_data[f"{name}_gap_ms"]), "paired_change_ms": describe(all_data[f"{name}_delta_ms"]),
                                          "unpaired": int(all_data[f"{name}_gap_ms"].isna().sum())} for name in ("100hz_sg27", "33hz_sg9")},
             "sample_ms": {key: describe(sample[key]) for key in sample.columns if key.endswith("_ms")}}
    return sample, all_data, stats


def write_gallery(sample: pd.DataFrame, twente: pd.DataFrame) -> None:
    paired = twente[twente["6hz_33hz_sg9_gap_ms"].notna()]
    fig, (first, second) = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
    first.boxplot([paired.baseline_gap_ms, paired["6hz_33hz_sg9_gap_ms"]], tick_labels=["Original", "Pose + 6 Hz"], showfliers=False)
    first.axhline(60, color="#d65043", linestyle="--", label="Riglet median +60 ms")
    first.axhline(0, color="#b0b7c2", linewidth=1)
    first.set_ylabel("Force initial contact − candidate (ms)")
    first.set_title(f"Twente · same {len(paired)} matched strides")
    first.legend(loc="lower right")
    frame_delta = np.round(paired["6hz_33hz_sg9_delta_ms"] / (1000 / 33)).astype(int)
    counts = frame_delta.value_counts().sort_index()
    second.bar(counts.index, counts.values, color="#376e91", width=.62)
    for frame, total in counts.items():
        second.text(frame, total + 6, str(total), ha="center")
    second.set_xticks(counts.index)
    second.set_ylim(0, counts.max() * 1.18)
    second.set_xlabel("Change in candidate-to-contact gap (33 Hz frames)")
    second.set_ylabel("Paired strides")
    second.set_title("Shift after zero-phase 6 Hz pose filter")
    fig.savefig(OUT / "twente_6hz_comparison.png", dpi=150)
    plt.close(fig)

    entries = []
    for row in sample.itertuples(index=False):
        path = f"riglet_panels/riglet_stride_{row.plot_id:02d}.png"
        title = html.escape(f"{row.plot_id:02d}. {row.participant}, {row.condition.removeprefix('Run_')}, {row.side} · candidate to label {row.candidate_to_label_ms:+.0f} ms")
        entries.append(f'<details><summary>{title} <a href="{path}">원본 PNG</a></summary><img src="{path}" alt="{title}" loading="lazy"></details>')
    (OUT / "index.html").write_text('''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RunScope 착지 오프셋 감사</title>
<style>body{max-width:1050px;margin:2rem auto;padding:0 1rem;font-family:system-ui,sans-serif;line-height:1.55} img{max-width:100%;height:auto} summary{padding:.45rem;cursor:pointer} a{margin-left:.4rem}</style>
<h1>RunScope 착지 오프셋 감사</h1>
<p>Riglet 학습군 10보폭. 참가자 10명에서 편안한 러닝 5개와 빠른 러닝 5개를 선택했습니다. 시간축 0 ms는 실제 학습 라벨입니다.</p>
<p>금색 점선은 포즈 후보, 빨간 실선은 학습 라벨, 청록색 점선은 원본 힘 20 N 접지, 회색 점쇄선은 데이터셋의 마커 기반 접지입니다. AVI는 50 fps 명목 프레임 시각으로 배치했습니다.</p>
''' + "\n".join(entries) + '''<h2>Twente 학습군 6 Hz 비교</h2>
<img src="twente_6hz_comparison.png" alt="Twente 6 Hz 필터 전후 착지 간격 비교">
<p><a href="riglet_ten_stride_timing.csv">Riglet 10보폭 시각표</a> <a href="twente_development_filter_comparison.csv">Twente 포즈 필터 비교 표</a> <a href="AUDIT_SUMMARY.json">감사 요약</a></p></html>''', encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    twente, twente_summary = twente_training_audit()
    print("Twente development filtering:", json.dumps(twente_summary), flush=True)
    sample, all_riglet, riglet_summary = riglet_audit()
    twente.to_csv(OUT / "twente_development_filter_comparison.csv", index=False)
    sample.to_csv(OUT / "riglet_ten_stride_timing.csv", index=False)
    all_riglet.to_csv(OUT / "riglet_training_samplerate_controls.csv", index=False)
    summary = {"purpose": "diagnostics only", "trained_models": False, "test_inputs_used": False,
               "source_paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11139954/",
               "timing_convention": "positive candidate-to-label means the input proposal is early",
               "twente": twente_summary, "riglet": riglet_summary}
    (OUT / "AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    write_gallery(sample, twente)
    print("Riglet:", json.dumps(riglet_summary), flush=True)


if __name__ == "__main__":
    main()
