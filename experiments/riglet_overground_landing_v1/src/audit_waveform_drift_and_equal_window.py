from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import find_peaks, savgol_filter

from audit_candidate_offset import nearest
from audit_twente_candidate_gap import OUT as PREVIOUS, WEIGHTS, boundary, describe, get_components, mocap_axes, read_trial, riglet

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = riglet.EXPERIMENT / "reports/twente_waveform_drift_equal_window_v1"
JOINTS = ("hip", "knee", "ankle", "heel", "foot_index")
MARKERS = {"hip": ("ASI",), "knee": ("MFE", "LFE"), "ankle": ("LM", "MM"),
           "heel": ("CAL",), "foot_index": ("1MT", "5MT")}
WINDOWS = ("whole", "early", "late")
LAGS_MS = np.arange(-200, 201)
FRAME_MS = 1000 / 33
MIN_CORRELATION = .55
MAX_PEAK_WIDTH_MS = 100


def video_channels(pose: pd.DataFrame, direction: int) -> dict:
    if direction not in (-1, 1):
        raise ValueError("Unknown video direction")
    def series(side, joint):
        return pose[[f"{side}_{joint}_x", f"{side}_{joint}_y"]].to_numpy().T
    center = (series("left", "hip") + series("right", "hip")) / 2
    observed = pose.pose_detected.astype(bool).to_numpy()
    channels = {}
    for side in ("left", "right"):
        for joint in JOINTS:
            position = series(side, joint)
            relative = position if joint == "hip" else position - center
            visibility = pose[f"{side}_{joint}_visibility"].to_numpy()
            hip_visibility = pose[["left_hip_visibility", "right_hip_visibility"]].min(axis=1).to_numpy()
            valid = observed & (visibility >= .5)
            if joint != "hip":
                valid &= (hip_visibility >= .5)
            channels[side, joint] = np.where(valid, relative * np.array([[direction], [-1]]), np.nan)
    return channels


def marker_channels(data: dict, fore: int, up: int) -> dict:
    if not fore or not up or not {"LASI", "RASI"} <= data.keys():
        raise ValueError("Missing marker pelvis or known marker orientation")
    center = (data["LASI"][:2] + data["RASI"][:2]) / 2
    channels = {}
    names = {}
    for side, prefix in (("left", "L"), ("right", "R")):
        for joint in JOINTS:
            found = [prefix+m for m in MARKERS[joint] if prefix+m in data]
            if not found:
                continue
            point = np.mean([data[name][:2] for name in found], axis=0)
            relative = point if joint == "hip" else point - center
            channels[side, joint] = relative * np.array([[fore], [up]])
            names[side, joint] = "+".join(found)
    return channels, names


def correlation_curve(t_video: np.ndarray, video: np.ndarray, t_marker: np.ndarray, marker: np.ndarray) -> np.ndarray | None:
    valid = np.isfinite(video)
    if valid.sum() < max(45, .55*len(video)):
        return None
    t, video = t_video[valid], video[valid]
    # Positive lag means the same waveform occurs later on the video clock.
    query = t[None, :] - LAGS_MS[:, None] / 1000
    marker_grid = np.interp(query, t_marker, marker, left=np.nan, right=np.nan)
    valid_marker = np.isfinite(marker_grid).all(axis=0)
    if valid_marker.sum() < max(45, .55*len(t_video)):
        return None
    x, y = video[valid_marker], marker_grid[:, valid_marker]
    x = x - x.mean()
    y = y - y.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(x)*np.linalg.norm(y, axis=1)
    if min(denom) < 1e-8:
        return None
    return (y @ x)/denom


def peak_result(curves: list[np.ndarray]) -> dict:
    if not curves:
        return {"lag_ms": np.nan, "correlation": np.nan, "channels": 0, "near_peak_width_ms": np.nan, "usable": False}
    score = np.mean(curves, axis=0)
    i = int(score.argmax())
    threshold = score[i] - .01
    allowed = LAGS_MS[score >= threshold]
    width = int(allowed[-1] - allowed[0])
    lag = int(LAGS_MS[i])
    at_bound = abs(lag) >= 190 or allowed[0] == LAGS_MS[0] or allowed[-1] == LAGS_MS[-1]
    return {"lag_ms": lag, "correlation": float(score[i]), "channels": len(curves),
            "near_peak_width_ms": width, "usable": bool(score[i] >= MIN_CORRELATION and width <= MAX_PEAK_WIDTH_MS and not at_bound)}


def waveform_trials(axes: pd.DataFrame) -> pd.DataFrame:
    findings = []
    for trial in axes.itertuples(index=False):
        path = boundary.POSE_ROOT / f"{trial.subject}_run{trial.run}_side_10s_to_22s_mediapipe.csv"
        pose = pd.read_csv(path)
        local = pose.source_time_s.to_numpy()
        fps = float(pose.fps.iloc[0])
        split = (local[0] + local[-1] + 1/fps)/2
        main = (local >= local[0]+.24) & (local < local[-1]+1/fps-.24)
        windows = dict(whole=main, early=main & (local < split), late=main & (local >= split))
        sensors = loadmat(boundary.mat_path(trial.subject, trial.run), simplify_cells=True, variable_names=["Datastr"])["Datastr"]
        data, t_marker, fore, up = mocap_axes(sensors["Marker"], local[0])
        if fore != trial.mocap_forward_x_sign or up != trial.mocap_up_y_sign:
            raise RuntimeError("Marker direction no longer matches the coordinate audit")
        v = video_channels(pose, int(trial.video_forward_x_sign))
        m, markers_used = marker_channels(data, fore, up)
        for key, window in windows.items():
            for joint in JOINTS:
                grouped = [[], []]
                for side in ("left", "right"):
                    if (side, joint) not in m:
                        continue
                    for axis in (0, 1):
                        curve = correlation_curve(local[window], v[side, joint][axis, window], t_marker, m[side, joint][axis])
                        if curve is not None:
                            grouped[axis].append(curve)
                result = peak_result(grouped[0] + grouped[1])
                horizontal = peak_result(grouped[0])
                vertical = peak_result(grouped[1])
                findings.append({"subject": trial.subject, "run": trial.run, "speed_m_s": trial.speed_m_s, "window": key,
                                 "fps": fps, "joint": joint, **result,
                                 "marker_left": markers_used.get(("left", joint), ""), "marker_right": markers_used.get(("right", joint), ""),
                                 "whole_window_video_start_s": float(local[window][0]), "whole_window_video_end_s": float(local[window][-1]),
                                 "horizontal_lag_ms": horizontal["lag_ms"], "horizontal_r": horizontal["correlation"],
                                 "vertical_lag_ms": vertical["lag_ms"], "vertical_r": vertical["correlation"],
                                 "archived_video_minus_marker_ms": -trial.archived_sync_ms})
        print(trial.subject, trial.run, "waveform windows complete", flush=True)
    return pd.DataFrame(findings)


def trial_drift(lags: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fields = ["subject", "run", "speed_m_s", "joint"]
    early = lags[lags.window == "early"][fields+["lag_ms","correlation","usable"]]
    late = lags[lags.window == "late"][fields+["lag_ms","correlation","usable"]]
    paired = early.merge(late, on=fields, validate="one_to_one", suffixes=("_early", "_late"))
    paired["late_minus_early_ms"] = paired.lag_ms_late - paired.lag_ms_early
    paired["both_usable"] = paired.usable_early & paired.usable_late
    trials = []
    for (subject, run, speed), group in lags[lags.window == "whole"].groupby(fields[:3]):
        whole = group.loc[group.usable,"lag_ms"].to_numpy()
        p = paired[(paired.subject==subject)&(paired.run==run)&paired.both_usable]
        changes = p.late_minus_early_ms.to_numpy()
        spread = float(np.ptp(whole)) if len(whole) else np.nan
        coherent = max(int((changes >= FRAME_MS).sum()), int((changes <= -FRAME_MS).sum()))
        tag = "insufficient joint evidence" if len(whole) < 3 else ("joint lags agree within one frame" if spread <= FRAME_MS else "joint lags differ by more than one frame")
        drift = "insufficient paired joints" if len(changes) < 3 else ("shared drift candidate" if coherent >= 3 else "no shared drift above one frame under this rule")
        trials.append({"subject": subject,"run":run,"speed_m_s":speed,"credible_full_joints":len(whole),
                       "credible_early_late_joints":len(changes),"within_trial_joint_lag_range_ms":spread,
                       "median_whole_lag_ms":float(np.median(whole)) if len(whole) else np.nan,
                       "median_late_minus_early_ms":float(np.median(changes)) if len(changes) else np.nan,
                       "min_late_minus_early_ms":float(min(changes)) if len(changes) else np.nan,
                       "max_late_minus_early_ms":float(max(changes)) if len(changes) else np.nan,
                       "same_direction_joint_count_above_one_frame":coherent,"joint_agreement":tag,"drift_screen":drift})
    return paired, pd.DataFrame(trials)


def fixed_window_peak(pose: pd.DataFrame, time: np.ndarray, side: str, sample_count: int, order: int) -> np.ndarray:
    raw, _, _ = get_components(pose, side)
    signal = np.array([boundary.robust_z(x) for x in raw]).T @ WEIGHTS
    score = savgol_filter(signal, sample_count, order)
    fps = float(pose.fps.iloc[0])
    peaks = find_peaks(score, distance=round(.55*fps), prominence=.35)[0]
    return time[peaks]


def smoothing_trials(twente: pd.DataFrame, riglet_rows: pd.DataFrame, riglet_train: set[str]) -> pd.DataFrame:
    output = []
    for (subject, run), group in twente.groupby(["subject", "run"]):
        pose = pd.read_csv(boundary.POSE_ROOT / f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv")
        time = pose.source_time_s.to_numpy()
        for side, rows in group.groupby("side"):
            for data in ((pose, time, side, 3, 33, 33, rows),):
                output.extend(smoothing_rows(*data))
    for path, group in riglet_rows.groupby("trial"):
        if Path(path).parts[0] not in riglet_train:
            raise RuntimeError("Participant outside Riglet training scope")
        pose, _, time, _ = read_trial(riglet.DATA_ROOT/path)
        for side, rows in group.groupby("side"):
            output.extend(smoothing_rows(pose, time, side, 9, 100, 50, rows))
    return pd.DataFrame(output)


def smoothing_rows(pose, time, side, taps, input_hz, video_hz, rows) -> list[dict]:
    peaks = {"same_90ms_linear": fixed_window_peak(pose,time,side,taps,1),
             "same_90ms_quadratic": fixed_window_peak(pose,time,side,taps,2),
             "original_sg9_quadratic": fixed_window_peak(pose,time,side,9,2)}
    values = []
    for row in rows.itertuples(index=False):
        if not np.isclose(nearest(row.candidate_s, peaks["original_sg9_quadratic"]), row.candidate_s, atol=1e-8, rtol=0):
            raise RuntimeError("Original peak failed verification")
        for name in peaks:
            candidate = nearest(row.candidate_s, peaks[name])
            values.append({"dataset": row.dataset,"subject":row.subject,"side": side,
                           "original_candidate_s": row.candidate_s,"force_s":row.force_video_or_marker_clock_s,
                           "variant": name,"taps": 9 if name.startswith("original") else taps,
                           "candidate_s":candidate, "input_hz":input_hz,"video_hz":video_hz,
                           "candidate_minus_force_ms": (candidate-row.force_video_or_marker_clock_s)*1000,
                           "original_candidate_minus_force_ms": (row.candidate_s-row.force_video_or_marker_clock_s)*1000,
                           "candidate_change_ms": (candidate-row.candidate_s)*1000})
    return values


def summarize_smoothing(table: pd.DataFrame) -> list[dict]:
    output = []
    for (dataset, variant), group in table.groupby(["dataset", "variant"], sort=False):
        video_tol = 1000/group.video_hz.iloc[0]
        signal_tol = 1000/group.input_hz.iloc[0]
        delta = group.candidate_minus_force_ms
        paired = group[delta.notna()]
        n = len(group)
        count = lambda vals, limit: int((vals.abs() <= limit+1e-7).sum())
        output.append({"dataset":dataset,"variant":variant,"taps":int(group.taps.iloc[0]),"input_hz":float(group.input_hz.iloc[0]),
                       "total":n,"paired":len(paired),"unmatched":n-len(paired),
                       "candidate_minus_force_ms":describe(delta),"paired_baseline_ms":describe(paired.original_candidate_minus_force_ms),
                       "paired_candidate_change_ms":describe(paired.candidate_change_ms),
                       "video_tolerance_ms":video_tol,"video_one_frame_hits":count(delta,video_tol),
                       "video_one_frame_fraction_all":count(delta,video_tol)/n,
                       "input_tolerance_ms":signal_tol,"input_one_frame_fraction_all":count(delta,signal_tol)/n,
                       "common_30ms_fraction_all":count(delta,30)/n})
    return output


def plot_tables(lags: pd.DataFrame, drift: pd.DataFrame) -> None:
    panels = (lags[lags.window=="whole"], drift)
    fig, axes = plt.subplots(1,2,figsize=(11,8),layout="constrained",sharey=True)
    ids = sorted({(s,r) for s,r in zip(lags.subject,lags.run)})
    for ax, table, field, quality, title in zip(axes,panels,("lag_ms","late_minus_early_ms"),("usable","both_usable"),
                                                ("Whole waveform: video minus marker (ms)", "Drift: late minus early (ms)")):
        values=table.pivot(index=["subject","run"],columns="joint",values=field).reindex(index=ids,columns=JOINTS)
        usable=table.pivot(index=["subject","run"],columns="joint",values=quality).reindex(index=ids,columns=JOINTS)
        ax.imshow(values.where(usable).to_numpy(),aspect="auto",cmap="RdBu_r",vmin=-100,vmax=100)
        for y, row in enumerate(values.to_numpy()):
            for x, value in enumerate(row):
                if np.isfinite(value):
                    mark = "" if usable.iloc[y,x] else "*"
                    color = "white" if not mark and abs(value)>65 else "black"
                    ax.text(x,y,f"{value:.0f}{mark}",ha="center",va="center",fontsize=8,color=color)
        ax.set_xticks(range(len(JOINTS)),("Hip","Knee","Ankle","Heel","Toe"))
        ax.set_yticks(range(len(ids)),[f"{subject} · {boundary.SPEEDS[run]:.2f}" for subject,run in ids])
        ax.set_title(title,fontsize=11)
        ax.set_xlabel("* low-correlation, broad or boundary optimum")
    fig.savefig(OUT/"joint_lag_and_drift_by_trial.png",dpi=155)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((riglet.ROOT/"data/twente_sensor/SPLIT_LOCK_v1.json").read_text())
    subjects = set(split["development_subjects"])
    axes = pd.read_csv(PREVIOUS/"coordinate_and_sync_checks.csv")
    twente = pd.read_csv(PREVIOUS/"twente_development_timing.csv")
    if set(axes.subject)!=subjects or set(twente.subject)!=subjects or subjects & set(split["test_subjects"]):
        raise RuntimeError("Twente training scope check failed")
    lags = waveform_trials(axes)
    drift, trial_summary = trial_drift(lags)
    lags.to_csv(OUT/"joint_waveform_lags.csv",index=False)
    drift.to_csv(OUT/"joint_early_late_change.csv",index=False)
    trial_summary.to_csv(OUT/"trial_joint_sync_and_drift.csv",index=False)
    riglet_rows = pd.read_csv(PREVIOUS/"riglet_candidate_decomposition.csv")
    riglet_train = set(riglet.load_protocol()["train_subjects"])
    smoothing = smoothing_trials(twente,riglet_rows,riglet_train)
    smoothing.to_csv(OUT/"equal_90ms_smoothing_pairs.csv",index=False)
    plot_tables(lags,drift)
    summary = {"train_only":True,"refit":False,"blind_rater_comparison":"Awaiting real frame selections; placeholders are not measurements",
               "lag_positive_means":"video signal later than marker signal at nominal source clocks",
               "waveform_gate":{"min_correlation":MIN_CORRELATION,"max_peak_width_ms":MAX_PEAK_WIDTH_MS,"near_search_edge_ms":190},
               "whole_lag_trial_counts":trial_summary.joint_agreement.value_counts().to_dict(),
               "drift_trial_counts":trial_summary.drift_screen.value_counts().to_dict(),
               "reliable_joint_count_by_window":lags.groupby("window").usable.sum().to_dict(),
               "equal_smoothing":summarize_smoothing(smoothing)}
    (OUT/"AUDIT_SUMMARY.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
