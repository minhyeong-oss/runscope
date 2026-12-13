from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat
from scipy.signal import savgol_filter

from audit_candidate_offset import OUT as RIGLET_AUDIT, boundary, describe, read_trial, riglet

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = riglet.EXPERIMENT / "reports/twente_candidate_timing_audit_v1"
BLIND = OUT / "blind_frames"
VIDEO_ROOT = riglet.ROOT / "data/twente_rgb/side_running/Videos_anonymized"
WINDOW = .120
SEED = "twente-ic-blind-v1-2026-11-27"
WEIGHTS = np.array([.62, .25, .13])
TERMS = ("heel_forward", "heel_down", "toe_down")
TIMING = ("candidate_minus_heel_peak_ms", "force_minus_heel_peak_ms", "force_minus_candidate_ms")


def get_components(pose: pd.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray, int]:
    def col(name: str) -> np.ndarray:
        return boundary.interpolate_column(pose, name)

    pelvis_x = (col("left_hip_x") + col("right_hip_x")) / 2
    direction = int(np.sign(np.median(col("nose_x") - pelvis_x)) or 1)
    hip_y = col(f"{side}_hip_y")
    raw = np.array([direction * (col(f"{side}_heel_x") - pelvis_x),
                    col(f"{side}_heel_y") - hip_y, col(f"{side}_foot_index_y") - hip_y])
    contributions = savgol_filter(np.array([boundary.robust_z(x) for x in raw]) * WEIGHTS[:, None], 9, 2, axis=1)
    return raw, contributions, direction


def peak_in_window(t: np.ndarray, signal: np.ndarray, center: float) -> tuple[float, bool]:
    window = np.flatnonzero((abs(t - center) <= WINDOW + 1e-9) & np.isfinite(signal))
    if len(window) < 3:
        return np.nan, True
    k = window[np.argmax(signal[window])]
    return float(t[k]), bool(k in (window[0], window[-1]))


def row_analysis(time: np.ndarray, raw: np.ndarray, terms: np.ndarray, candidate: float, force: float) -> dict:
    heel_time, edge = peak_in_window(time, raw[0], candidate)
    raw_weighted = np.array([boundary.robust_z(signal) for signal in raw]) * WEIGHTS[:, None]
    raw_sum_peak, raw_sum_edge = peak_in_window(time, raw_weighted.sum(axis=0), candidate)
    smoothed_forward_peak, smoothed_forward_edge = peak_in_window(time, terms[0], candidate)
    peak_times = {f"{name}_term_peak_minus_force_ms": (peak_in_window(time, component, candidate)[0] - force) * 1000
                  for name, component in zip(TERMS, terms)}
    at_candidate = np.array([np.interp(candidate, time, x) for x in terms])
    at_force = np.array([np.interp(force, time, x) for x in terms])
    at_heel = np.array([np.interp(heel_time, time, x) for x in terms])
    return {"candidate_s": candidate, "force_video_or_marker_clock_s": force, "heel_forward_peak_s": heel_time,
            "heel_peak_at_search_edge": edge,
            "candidate_minus_heel_peak_ms": (candidate - heel_time) * 1000,
            "force_minus_heel_peak_ms": (force - heel_time) * 1000,
            "force_minus_candidate_ms": (force - candidate) * 1000,
            "unsmoothed_full_minus_heel_peak_ms": (raw_sum_peak - heel_time) * 1000,
            "smoothed_forward_minus_heel_peak_ms": (smoothed_forward_peak - heel_time) * 1000,
            "candidate_minus_smoothed_forward_ms": (candidate - smoothed_forward_peak) * 1000,
            "unsmoothed_full_at_search_edge": raw_sum_edge, "smoothed_forward_at_search_edge": smoothed_forward_edge,
            **peak_times,
            **{f"{name}_at_{event}": float(vals[i]) for i, name in enumerate(TERMS) for event, vals in
               (("heel_peak", at_heel), ("candidate", at_candidate), ("force", at_force))},
            **{f"{name}_candidate_minus_force": float(at_candidate[i] - at_force[i]) for i, name in enumerate(TERMS)}}


def clean(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).interpolate(limit_direction="both").to_numpy()


def mocap_axes(markers: dict, center: float) -> tuple[dict, np.ndarray, int, int]:
    data = dict(zip(markers["DataLabel"], markers["MarkerData"]))
    time = np.arange(markers["MarkerData"].shape[-1]) / float(markers["FrameRate"])
    in_clip = (time >= center) & (time < center + 12)
    feet = [data[s+m] - data[s+"CAL"] for s in "LR" for m in ("1MT", "5MT") if s+m in data and s+"CAL" in data]
    forefoot_x = np.nanmedian(np.concatenate([foot[0, in_clip] for foot in feet])) if feet else np.nan
    if not np.isfinite(forefoot_x) and {"CLAV", "C7"} <= data.keys():
        forefoot_x = np.nanmedian((data["CLAV"] - data["C7"])[0, in_clip])
    upward_y = np.nanmedian((data["CLAV"] - data["SACR"])[1, in_clip]) if {"CLAV", "SACR"} <= data.keys() else np.nan
    if not np.isfinite(upward_y) and "SACR" in data:
        heels = [(data["SACR"] - data[s+"CAL"])[1, in_clip] for s in "LR" if s+"CAL" in data]
        upward_y = np.nanmedian(np.concatenate(heels)) if heels else np.nan
    forefoot_x = forefoot_x if np.isfinite(forefoot_x) else 0
    upward_y = upward_y if np.isfinite(upward_y) else 0
    return data, time, int(np.sign(forefoot_x)), int(np.sign(upward_y))


def knee_only_offset(pose: pd.DataFrame, video_time: np.ndarray, data: dict,
                     sensor_time: np.ndarray, marker_sign: int, video_sign: int) -> tuple[float, float]:
    # An alternate synchronization reference without heel/toe trajectories. It
    # still depends on measured marker and estimated pose trajectories.
    hips = (boundary.interpolate_column(pose, "left_hip_x") + boundary.interpolate_column(pose, "right_hip_x")) / 2
    channels = []
    for name, prefix in (("left", "L"), ("right", "R")):
        if not marker_sign or not {prefix+"MFE", prefix+"LFE", "SACR"} <= data.keys():
            continue
        video = video_sign * (boundary.interpolate_column(pose, f"{name}_knee_x") - hips)
        knee = (data[prefix+"MFE"][0] + data[prefix+"LFE"][0]) / 2
        marker = marker_sign * clean(knee - data["SACR"][0])
        if np.isfinite(video).all() and np.isfinite(marker).all():
            channels.append((video, marker))
    if not channels:
        return np.nan, np.nan
    shifts = np.arange(-.120, .12001, .0005)
    scores = [np.mean([np.corrcoef(video, np.interp(video_time + dt, sensor_time, marker))[0,1]
                       for video, marker in channels]) for dt in shifts]
    index = int(np.argmax(scores))
    return float(shifts[index]), float(scores[index])


def training_trials(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    measurements, axes = [], []
    for (subject, run), group in rows.groupby(["subject", "run"]):
        pose_path = boundary.POSE_ROOT / f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv"
        pose = pd.read_csv(pose_path)
        time = pose.source_time_s.to_numpy()
        offset = float(group.sync_offset_s.iloc[0])
        trial = loadmat(boundary.mat_path(subject, run), simplify_cells=True, variable_names=["Datastr"])["Datastr"]
        markers = trial["Marker"]
        coords, sensor_time, marker_sign, upward = mocap_axes(markers, time[0] + offset)
        _, _, video_sign = get_components(pose, "left")
        knee_offset, knee_corr = knee_only_offset(pose, time, coords, sensor_time, marker_sign, video_sign)
        cap = cv2.VideoCapture(str(VIDEO_ROOT / subject / f"run_{run}_side_anonymized.avi"))
        w, h, fps = [float(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)]
        cap.release()
        if not (w > 0 and h > 0 and abs(fps - pose.fps.iloc[0]) < 1e-7):
            raise RuntimeError(f"Video and pose mismatch for {subject}/{run}")
        pixels = pose.copy()
        for name in pixels.columns:
            if name.endswith("_x"):
                pixels[name] *= w
            elif name.endswith("_y"):
                pixels[name] *= h
        scale_errors = []
        for side, strides in group.groupby("side"):
            raw, terms, direction = get_components(pose, side)
            _, pixel_terms, _ = get_components(pixels, side)
            scale_errors.append(float(np.max(np.abs(terms - pixel_terms))))
            peaks, reference, _ = boundary.detect_contacts(pose, side)
            if not np.allclose(reference, terms.sum(axis=0), atol=1e-11):
                raise RuntimeError("Candidate score decomposition fails to reproduce archived detector")
            prefix = side[0].upper()
            marker_sacrum = np.full_like(sensor_time, np.nan)
            marker_asis = np.full_like(sensor_time, np.nan)
            if marker_sign and {prefix+"CAL", "SACR"} <= coords.keys():
                marker_sacrum = marker_sign * clean(coords[prefix+"CAL"][0] - coords["SACR"][0])
            if marker_sign and {prefix+"CAL", "LASI", "RASI"} <= coords.keys():
                marker_asis = marker_sign * clean(coords[prefix+"CAL"][0] - (coords["LASI"][0]+coords["RASI"][0])/2)
            for row in strides.itertuples(index=False):
                candidate = row.detected_start_source_time_s
                if not np.any(np.isclose(time[peaks], candidate, rtol=0, atol=1e-8)):
                    raise RuntimeError("Archived Twente candidate cannot be reproduced")
                force = candidate + row.target_ic_offset_s
                samples = row_analysis(time, raw, terms, candidate, force)
                marker, mark_edge = peak_in_window(sensor_time, marker_sacrum, candidate + offset)
                asis_peak, asis_edge = peak_in_window(sensor_time, marker_asis, candidate + offset)
                v = samples["heel_forward_peak_s"]
                measurements.append({"dataset": "Twente MediaPipe", "subject": subject, "run": int(run), "speed_m_s": row.speed_m_s,
                                     "side": side, "source_frame": int(round(candidate * fps)), "fps": fps,
                                     "facing_sign": direction, "sync_offset_s": offset, "sync_correlation": row.sync_correlation,
                                     "knee_only_sync_offset_s": knee_offset, "knee_only_sync_correlation": knee_corr,
                                     "force_minus_candidate_knee_sync_ms": (force + offset - candidate - knee_offset)*1000,
                                     "force_minus_candidate_zero_sync_ms": (force + offset - candidate)*1000,
                                     "marker_peak_sensor_s": marker, "marker_peak_at_search_edge": mark_edge,
                                     "marker_asis_peak_sensor_s": asis_peak, "marker_asis_peak_at_search_edge": asis_edge,
                                     "marker_minus_video_heel_peak_ms": (marker-(v+offset))*1000,
                                     "marker_minus_video_heel_peak_knee_sync_ms": (marker-(v+knee_offset))*1000,
                                     "marker_asis_minus_video_heel_peak_ms": (asis_peak-(v+offset))*1000,
                                     "force_minus_marker_heel_peak_ms": (force+offset-marker)*1000,
                                     **samples})
        axes.append({"subject": subject, "run": int(run), "speed_m_s": float(group.speed_m_s.iloc[0]),
                     "video_width": w, "video_height": h, "video_hz": fps, "video_forward_x_sign": video_sign,
                     "mocap_forward_x_sign": marker_sign, "mocap_up_y_sign": upward, "mocap_hz": float(markers["FrameRate"]),
                     "mocap_unit": markers["units"], "force_hz": float(trial["Force"]["FrameRate"]),
                     "twente_pixel_vs_normalized_max_abs_score_term_error": max(scale_errors),
                     "archived_sync_ms": offset*1000, "knee_only_sync_ms": knee_offset*1000, "knee_only_sync_corr": knee_corr})
    return pd.DataFrame(measurements), pd.DataFrame(axes)


def riglet_comparison() -> pd.DataFrame:
    previous = pd.read_csv(RIGLET_AUDIT / "riglet_training_samplerate_controls.csv")
    subjects = set(riglet.load_protocol()["train_subjects"])
    terms_table = []
    for row in previous.itertuples(index=False):
        person = Path(row.trial).parts[0]
        if person not in subjects:
            raise RuntimeError("Riglet comparison may only read training participant files")
        pose, _, t, _ = read_trial(riglet.DATA_ROOT / row.trial)
        raw, terms, sign = get_components(pose, row.side)
        terms_table.append({"dataset": "Riglet markers", "subject": person, "trial": row.trial,
                            "side": row.side, "fps": 100.0, "facing_sign": sign,
                            **row_analysis(t, raw, terms, row.candidate_s, row.learning_label_s)})
    return pd.DataFrame(terms_table)


def marker_table(twente: pd.DataFrame) -> pd.DataFrame:
    keys = ("marker_minus_video_heel_peak_ms", "marker_asis_minus_video_heel_peak_ms",
            "marker_minus_video_heel_peak_knee_sync_ms", "force_minus_marker_heel_peak_ms")
    data = []
    for (subject, run, speed), group in twente.groupby(["subject", "run", "speed_m_s"]):
        interior = group[~group.heel_peak_at_search_edge & ~group.marker_peak_at_search_edge]
        row = {"subject": subject, "run": int(run), "speed_m_s": speed, "strides": len(group),
               "available_marker_video_pairs": int(group.marker_minus_video_heel_peak_ms.notna().sum()),
               "both_peaks_interior": len(interior), "sync_correlation": group.sync_correlation.iloc[0]}
        for field in keys:
            description = describe(group[field])
            for key in ("p10", "median", "p90"):
                row[f"{field}_{key}"] = description.get(key, np.nan)
        row["interior_marker_minus_video_median_ms"] = float(interior.marker_minus_video_heel_peak_ms.median())
        data.append(row)
    return pd.DataFrame(data)


def plot_audit(twente: pd.DataFrame, riglet_rows: pd.DataFrame, marker: pd.DataFrame) -> None:
    colors = ("#367eaa", "#ca754c")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.75), layout="constrained", sharey=True)
    titles = ("Candidate − forward heel peak", "Force IC − forward heel peak", "Force IC − candidate")
    for ax, key, title in zip(axes, TIMING, titles):
        rows = [twente[key], riglet_rows[key]]
        boxes = ax.boxplot(rows, tick_labels=["Twente RGB", "Riglet markers"], showfliers=False, patch_artist=True)
        for patch, color in zip(boxes['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(.48)
        for i, series in enumerate(rows, 1):
            ax.text(i, .95, f"{series.median():+.1f} ms", fontsize=9, transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.axhline(0, color="#838f9d", linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Time difference (ms)")
    fig.savefig(OUT / "candidate_heel_force_distributions.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.65), layout="constrained", sharey=True)
    for ax, term, title in zip(axes, TERMS, ("Heel forward × 0.62", "Heel down × 0.25", "Toe down × 0.13")):
        for j, (dataset, table) in enumerate((("Twente RGB", twente), ("Riglet markers", riglet_rows))):
            array = table[[f"{term}_at_{point}" for point in ("heel_peak", "candidate", "force")]].to_numpy()
            p10, p50, p90 = np.quantile(array, [.1,.5,.9], axis=0)
            x = np.arange(3) + (-.04 if j == 0 else .04)
            ax.plot(x, p50, "o-", color=colors[j], label=dataset)
            ax.fill_between(x, p10, p90, color=colors[j], alpha=.15)
        ax.set_xticks(range(3), ("Heel peak", "Candidate", "Force IC"))
        ax.set_title(title)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("Smoothed weighted robust z-score")
    axes[2].legend(loc="lower left", fontsize=8)
    fig.savefig(OUT / "candidate_score_terms.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6.7), layout="constrained")
    columns = [f"marker_minus_video_heel_peak_ms_{stat}" for stat in ("p10", "median", "p90")]
    for position, values in enumerate(marker[columns].to_numpy()):
        lo, center, hi = values
        ax.plot([lo, hi], [position, position], color=colors[position%2], alpha=.7)
        ax.scatter([center], [position], color=colors[position%2], s=23)
    ax.set_yticks(range(len(marker)), [f"{r.subject} · {r.speed_m_s:.2f} m/s · n={r.strides}" for r in marker.itertuples()])
    ax.invert_yaxis()
    ax.axvline(0, color="#838f9d", linestyle="--", linewidth=1)
    ax.set_xlabel("Marker heel peak − video heel peak after archived sync (ms), p10 / median / p90")
    ax.set_title("Twente training group · sagittal heel peak")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(OUT / "twente_marker_vs_video_by_subject_speed.png", dpi=150)
    plt.close(fig)


def contact_sheet(clip_id: str, frames: list[np.ndarray], side: str, path: Path) -> None:
    tile_w, tile_h, gap = 340, 224, 10
    height = 57 + 4*(tile_h+gap)
    sheet = Image.new("RGB", (4*(tile_w+gap)+gap, height), "#101620")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    draw.text((12,16), f"{clip_id}   ·   {side.upper()} FOOT   ·   Find the first frame showing belt contact", fill="white", font=font)
    for index, pixels in enumerate(frames):
        x, y = gap+(index%4)*(tile_w+gap), 52+(index//4)*(tile_h+gap)
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        image.thumbnail((tile_w, tile_h-28), Image.Resampling.LANCZOS)
        sheet.paste(image, (x+(tile_w-image.width)//2, y))
        draw.text((x+7,y+tile_h-26), f"F{index+1:02d}", fill="#f0f4f7", font=font)
    sheet.save(path, quality=92)


def lower_body_crop(pose: pd.DataFrame, first: int, width: int, height: int) -> tuple[int,int,int,int]:
    window = pose[pose.source_frame_index.between(first, first + 12)]
    joints = [f"{side}_{joint}" for side in ("left", "right") for joint in ("hip", "knee", "ankle", "heel", "foot_index")]
    x = window[[name+"_x" for name in joints]].to_numpy()
    hips = window[["left_hip_y", "right_hip_y"]].to_numpy()
    y = window[[name+"_y" for name in joints]].to_numpy()
    if not (np.isfinite(x).any() and np.isfinite(hips).any() and np.isfinite(y).any()):
        return 0, 0, width, height
    return (max(0, round((np.nanpercentile(x,1)-.11)*width)), max(0, round((np.nanpercentile(hips,5)-.10)*height)),
            min(width, round((np.nanpercentile(x,99)+.11)*width)), min(height, round((np.nanpercentile(y,99)+.10)*height)))


def blind_frames(twente: pd.DataFrame) -> None:
    BLIND.mkdir(parents=True, exist_ok=True)
    choices = []
    for _, group in twente.groupby(["subject", "run"]):
        eligible = group[(group.source_frame >= 338) & (group.source_frame <= 716)].copy()
        if not len(eligible):
            raise RuntimeError("No complete blind image window")
        eligible["seeded_order"] = [hashlib.sha256(f"{SEED}|{r.subject}|{r.run}|{r.side}|{r.source_frame}".encode()).hexdigest()
                                    for r in eligible.itertuples()]
        choices.append(eligible.sort_values("seeded_order").iloc[0])
    chosen = sorted(choices, key=lambda row: row.seeded_order)
    cards, keys = [], []
    for number, row in enumerate(chosen, 1):
        code = f"T{number:02d}"
        avi = VIDEO_ROOT / row.subject / f"run_{row.run}_side_anonymized.avi"
        cap = cv2.VideoCapture(str(avi))
        # Jitter the center from the pose candidate with a fixed seed. The force
        # timestamp is written to the separate answer key only after rendering.
        jitter = int(row.seeded_order[-3:], 16)%3 - 1
        first = int(row.source_frame) - 6 + jitter
        pose = pd.read_csv(boundary.POSE_ROOT / f"{row.subject}_run{row.run}_side_10s_to_22s_mediapipe.csv")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        x0,y0,x1,y1 = lower_body_crop(pose, first, width, height)
        frames = []
        try:
            if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise RuntimeError(f"Could not seek to blind clip {code}")
            for _ in range(13):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not read blind frame in {code}")
                frames.append(frame[y0:y1,x0:x1])
        finally:
            cap.release()
        file = f"{code}.jpg"
        contact_sheet(code, frames, row.side, BLIND/file)
        side = "왼발" if row.side == "left" else "오른발"
        cards.append(f'<details><summary>{code} · {side} <a href="{file}">원본 크기로 보기</a></summary><img src="{file}" alt="{code} 연속 13프레임" loading="lazy"></details>')
        keys.append({"clip": code, "subject": row.subject, "run": int(row.run), "side": row.side,
                     "first_source_frame": first, "last_source_frame": first + 12, "fps": row.fps,
                     "force_ic_video_s": row.force_video_or_marker_clock_s, "pose_candidate_video_s": row.candidate_s,
                     "nearest_force_f_index": int(np.floor(row.force_video_or_marker_clock_s*row.fps+.5))-first+1,
                     "first_video_frame_at_or_after_force_f_index": int(np.ceil(row.force_video_or_marker_clock_s*row.fps-1e-8))-first+1})
    if len(keys) != 21 or any(not 1 <= r["first_video_frame_at_or_after_force_f_index"] <= 13 for r in keys):
        raise RuntimeError("Blind sample coverage invalid")
    pd.DataFrame(keys).to_csv(OUT / "blind_answer_key_for_later_comparison.csv", index=False)
    (BLIND / "index.html").write_text('''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Twente 첫 접지 프레임 고르기</title>
<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font-family:system-ui,sans-serif;line-height:1.55} img{max-width:100%;height:auto} summary{padding:.45rem;cursor:pointer} a{margin-left:.4rem}</style>
<h1>Twente 첫 접지 프레임 고르기</h1>
<p>각 영상에서 지정된 발의 신발이 러닝머신 벨트에 처음 닿아 보이는 프레임을 하나 고르세요. F01부터 F13까지 시간순이며, 원본 프레임 간격은 약 30.3 ms입니다. 발이 가려져 판단하기 어려우면 ?로 답하세요.</p>
<p>예시 답변 <code>T01=F06, T02=F08, T03=?</code>. 일부만 보내도 비교할 수 있습니다.</p>
''' + "\n".join(cards) + '</html>', encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((riglet.ROOT / "data/twente_sensor/SPLIT_LOCK_v1.json").read_text())
    rows = pd.read_csv(boundary.EXPERIMENT / "artifacts/development_matched_strides.csv")
    if set(rows.subject) != set(split["development_subjects"]) or set(rows.subject) & set(split["test_subjects"]):
        raise RuntimeError("Found a subject outside Twente training group")
    twente, axes = training_trials(rows)
    print("Twente rows",len(twente),"trials",len(axes),flush=True)
    riglet_rows = riglet_comparison()
    marker = marker_table(twente)
    blind_frames(twente)
    plot_audit(twente, riglet_rows, marker)
    twente.to_csv(OUT / "twente_development_timing.csv", index=False)
    riglet_rows.to_csv(OUT / "riglet_candidate_decomposition.csv", index=False)
    axes.to_csv(OUT / "coordinate_and_sync_checks.csv", index=False)
    marker.to_csv(OUT / "marker_vs_video_by_subject_speed.csv", index=False)
    compare = {}
    for table in (twente, riglet_rows):
        terms = {key: describe(table[key]) for key in table if any(key.startswith(t+"_") for t in TERMS)}
        compare[table.dataset.iloc[0]] = {"all": {key: describe(table[key]) for key in TIMING},
                                        "interior": {key: describe(table.loc[~table.heel_peak_at_search_edge,key]) for key in TIMING},
                                        "score_terms": terms,
                                        "local_score_peak_checks": {key: describe(table[key]) for key in
                                            ("unsmoothed_full_minus_heel_peak_ms", "smoothed_forward_minus_heel_peak_ms", "candidate_minus_smoothed_forward_ms")}}
    summary = {"trained_models": False, "training_data_only": True, "heel_peak_search_radius_ms": 120,
               "comparison": compare, "twente_marker": {key: describe(twente[key]) for key in
                ("marker_minus_video_heel_peak_ms", "force_minus_marker_heel_peak_ms", "marker_asis_minus_video_heel_peak_ms",
                 "marker_minus_video_heel_peak_knee_sync_ms", "force_minus_candidate_knee_sync_ms", "force_minus_candidate_zero_sync_ms")},
               "marker_and_video_interior": int((~twente.marker_peak_at_search_edge & ~twente.heel_peak_at_search_edge).sum()),
               "twente_pairs_within_one_video_frame": int((twente.force_minus_candidate_ms.abs() <= 1000/twente.fps + 1e-8).sum()),
               "maximum_pixel_conversion_score_term_change": float(axes.twente_pixel_vs_normalized_max_abs_score_term_error.max())}
    (OUT / "AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"gaps": {k:v["all"] for k,v in compare.items()}, "twente_marker": summary["twente_marker"],
                      "pixel_change": summary["maximum_pixel_conversion_score_term_change"]}, indent=2),flush=True)


if __name__ == "__main__":
    main()
