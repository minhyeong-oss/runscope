from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

from audit_twente_candidate_gap import OUT as TIMING, VIDEO_ROOT, boundary, describe, mocap_axes, riglet
from audit_waveform_drift_and_equal_window import OUT as WAVE, marker_channels, video_channels


OUT = riglet.EXPERIMENT / "reports/twente_candidate_coverage_diagnostics_v1"
FOCUS = {"Subj09", "Subj10"}
JOINTS = ("knee", "ankle", "heel", "foot_index")
LAG_GRID = np.arange(-400, 401)
WINDOWS = (1, 3, 5)


def matched_summary(group: pd.DataFrame) -> dict:
    delta = -group.force_minus_candidate_ms
    result = {"matched_strides": len(group), **{k+"_ms": v for k,v in describe(delta).items() if k != "n"}}
    for n in WINDOWS:
        count = int((delta.abs() <= n*1000/group.fps + 1e-7).sum())
        result[f"hits_{n}frame"] = count
        result[f"rate_{n}frame"] = count / len(group)
    return result


def coverage_summary(group: pd.DataFrame) -> dict:
    result = {"eligible_force_strides": len(group)}
    for n in WINDOWS:
        hit = group.same_side_gap_ms.abs() <= n*1000/group.fps + 1e-7
        wrong = group.opposite_side_gap_ms.abs() <= n*1000/group.fps + 1e-7
        result[f"hits_{n}frame"] = int(hit.sum())
        result[f"rate_{n}frame"] = float(hit.mean())
        result[f"opposite_only_{n}frame"] = int((wrong & ~hit).sum())
    return result


def full_force_events(pose: pd.DataFrame, sensors: dict, offset: float, subject: str, run: int) -> list[dict]:
    fps = float(pose.fps.iloc[0])
    time = pose.source_time_s.to_numpy()
    rate = float(sensors["Force"]["FrameRate"])
    mass = float(sensors["Info"]["subjMass"])
    candidates = {}
    for side in ("left", "right"):
        p, _, _ = boundary.detect_contacts(pose, side)
        duration = np.diff(p)/fps
        candidates[side] = time[p[:-1][(duration >= .45) & (duration <= 1.20)]] + offset
    rows = []
    for side in ("left", "right"):
        events = boundary.force_strides(sensors["Force"][side.capitalize()+"ForceData"],rate,mass)
        for event in events:
            ic, following = event["initial_contact_s"], event["next_contact_s"]
            if not .45 <= following-ic <= 1.20 or ic < time[0]+offset or following > time[-1]+offset:
                continue
            nearest_gaps = []
            for leg in (side, "left" if side == "right" else "right"):
                possibilities = candidates[leg] - ic
                nearest_gaps.append(float(possibilities[np.abs(possibilities).argmin()]*1000) if len(possibilities) else np.nan)
            rows.append(dict(subject=subject,run=run,side=side,fps=fps,same_side_gap_ms=nearest_gaps[0],opposite_side_gap_ms=nearest_gaps[1]))
    return rows


def decode_integrity(clip: Path, pose: pd.DataFrame) -> dict:
    fps = float(pose.fps.iloc[0])
    first, last = round(10*fps), round(22*fps)
    expected = np.arange(first,last)
    source = pose.source_frame_index.to_numpy()
    cap = cv2.VideoCapture(str(clip))
    count, duplicate, black, bad_position = 0,0,0,0
    previous = None
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,first):
            raise RuntimeError(f"Could not open training AVI {clip.name}")
        for frame_id in expected:
            if abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-frame_id) > .01:
                bad_position += 1
            ok,frame = cap.read()
            if not ok:
                break
            thumb = cv2.resize(frame,(192,108),interpolation=cv2.INTER_AREA)
            if previous is not None and np.array_equal(thumb,previous):
                duplicate += 1
            black += int(np.std(thumb)<3)
            count += 1
            previous = thumb
    finally:
        cap.release()
    time=pose.source_time_s.to_numpy()
    return {"expected_native_frames":len(expected),"decoded_native_frames":count,"pose_csv_rows":len(source),
            "pose_csv_missing_native_indices":len(set(expected)-set(source)),"pose_csv_duplicate_native_indices":len(source)-len(set(source)),
            "decoded_position_mismatches":bad_position,"decoded_consecutive_identical_downscaled_images":duplicate,
            "decoded_near_black_images":black,"pose_csv_timestamp_step_deviations":int((abs(np.diff(time)-1/fps)>1e-6).sum())}


def pose_integrity(pose: pd.DataFrame, width: float, height: float) -> dict:
    detected = pose.pose_detected.astype(bool).to_numpy()
    def point(side, joint):
        return pose[[f"{side}_{joint}_x",f"{side}_{joint}_y"]].to_numpy() * [width,height]
    center = (point("left","hip")+point("right","hip"))/2
    shoulders = (point("left","shoulder")+point("right","shoulder"))/2
    trunk = np.linalg.norm(shoulders-center,axis=1)
    legs = np.stack([np.stack([(point(side,j)-center)/trunk[:,None] for j in JOINTS],axis=1) for side in ("left","right")],axis=1)
    vis = np.stack([pose[[f"{side}_{j}_visibility" for j in JOINTS]].to_numpy() for side in ("left","right")],axis=1)
    valid = np.isfinite(legs).all(axis=(1,2,3)) & (trunk>1)
    adjacent = detected[:-1]&detected[1:]&valid[:-1]&valid[1:]
    keep_parts=np.linalg.norm(legs[1:]-legs[:-1],axis=-1)
    flip_parts=np.linalg.norm(legs[1:]-legs[:-1,::-1],axis=-1)
    keep=keep_parts.mean(axis=(1,2));flip=flip_parts.mean(axis=(1,2))
    vis_usable=(np.minimum(vis[1:],vis[:-1])>=.45).all(axis=(1,2))
    likely_swap=adjacent&vis_usable&(flip<=.65*keep)&(keep-flip>=.18)
    jump=adjacent&((keep_parts>.45).sum(axis=(1,2))>=3)
    return {"pose_not_detected_frames":int((~detected).sum()),"nonfinite_required_pose_frames":int((~valid).sum()),
            "left_heel_or_toe_visibility_below_0_5_frames":int((np.min(vis[:,0,2:],axis=1)<.5).sum()),
            "right_heel_or_toe_visibility_below_0_5_frames":int((np.min(vis[:,1,2:],axis=1)<.5).sum()),
            "left_mean_heel_toe_visibility":float(np.nanmean(vis[:,0,2:])),"right_mean_heel_toe_visibility":float(np.nanmean(vis[:,1,2:])),
            "visible_adjacent_pairs":int((adjacent&vis_usable).sum()),
            "abrupt_multijoint_jump_pairs":int(jump.sum()),"swap_like_adjacent_pairs":int(likely_swap.sum()),
            "swap_like_source_frames":json.dumps(pose.source_frame_index.to_numpy()[1:][likely_swap].tolist())}


def curve(t_video: np.ndarray, v: np.ndarray, t_marker: np.ndarray, m: np.ndarray) -> np.ndarray | None:
    valid_v=np.isfinite(v)
    if valid_v.sum()<max(45,.55*len(v)):
        return None
    v=v[valid_v];t_video=t_video[valid_v]
    grid=np.interp(t_video[None,:]-LAG_GRID[:,None]/1000,t_marker,m,left=np.nan,right=np.nan)
    valid_m=np.isfinite(grid).all(axis=0)
    if valid_m.sum()<max(45,.55*len(valid_v)):
        return None
    x=v[valid_m]-v[valid_m].mean();y=grid[:,valid_m]-grid[:,valid_m].mean(axis=1,keepdims=True)
    denom=np.linalg.norm(x)*np.linalg.norm(y,axis=1)
    return (y@x)/denom if min(denom)>1e-8 else None


def describe_peak(values: np.ndarray, bound: int) -> dict:
    allowed = abs(LAG_GRID)<=bound
    series=values[allowed];lags=LAG_GRID[allowed]; k=int(np.argmax(series))
    near=lags[series>=series[k]-.01]
    return {"lag_ms":int(lags[k]),"r":float(series[k]),
            "near_search_boundary":bool(abs(lags[k])>=bound-10 or abs(near[0])==bound or abs(near[-1])==bound),
            "near_peak_width_ms":int(near[-1]-near[0])}


def lag_diagnostic(pose, sensors, metadata) -> list[dict]:
    time=pose.source_time_s.to_numpy(); mid=(time[0]+time[-1])/2
    main=(time>=time[0]+.24)&(time<=time[-1]-.24)
    data, t_marker, fore, up=mocap_axes(sensors["Marker"],time[0])
    v=video_channels(pose,int(metadata.video_forward_x_sign));m,_=marker_channels(data,fore,up)
    rows=[]
    for window, mask in (("whole",main),("early",main&(time<=mid)),("late",main&(time>mid))):
        for mapping in ("as_stored","swap_all_left_right"):
            channels=[]
            for joint in JOINTS:
                terms=[]
                for leg in ("left","right"):
                    target = leg if mapping=="as_stored" else ("left" if leg=="right" else "right")
                    for i in (0,1):
                        if (target,joint) not in m:
                            continue
                        response=curve(time[mask],v[leg,joint][i,mask],t_marker,m[target,joint][i])
                        if response is not None:
                            terms.append(response)
                if terms:
                    channels.extend(terms)
                    for bound in (120,200,400):
                        rows.append(dict(window=window,mapping=mapping,joint=joint,search_bound_ms=bound,channels=len(terms),
                                         **describe_peak(np.mean(terms,axis=0),bound)))
            if channels:
                for bound in (120,200,400):
                    rows.append(dict(window=window,mapping=mapping,joint="four_lower_joints",search_bound_ms=bound,channels=len(channels),
                                     **describe_peak(np.mean(channels,axis=0),bound)))
    return rows


def summarize(table: pd.DataFrame, summarize_group) -> pd.DataFrame:
    rows = [{"group_type":"all","group":"all","trials":table[["subject","run"]].drop_duplicates().shape[0],**summarize_group(table)}]
    for column in ("subject","joint_agreement"):
        for key,group in table.groupby(column):
            rows.append({"group_type":column,"group":key,"trials":group[["subject","run"]].drop_duplicates().shape[0],**summarize_group(group)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    split = json.loads((riglet.ROOT/"data/twente_sensor/SPLIT_LOCK_v1.json").read_text())
    training_subjects=set(split["development_subjects"])
    matches=pd.read_csv(TIMING/"twente_development_timing.csv")
    axes=pd.read_csv(TIMING/"coordinate_and_sync_checks.csv")
    trial_groups=pd.read_csv(WAVE/"trial_joint_sync_and_drift.csv")[["subject","run","joint_agreement"]]
    if any(set(t.subject)!=training_subjects for t in (matches, axes, trial_groups)) or training_subjects & set(split["test_subjects"]):
        raise RuntimeError("Twente training scope check failed")
    matched=matches.merge(trial_groups,on=["subject","run"],validate="many_to_one")
    force_rows, focused, lag_rows = [], [], []
    for trial in axes.itertuples(index=False):
        subject,run=trial.subject,int(trial.run)
        pose=pd.read_csv(boundary.POSE_ROOT/f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv")
        sensors=loadmat(boundary.mat_path(subject,run),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        force_rows.extend(full_force_events(pose,sensors,trial.archived_sync_ms/1000,subject,run))
        if subject not in FOCUS:
            continue
        video=VIDEO_ROOT/subject/f"run_{run}_side_anonymized.avi"
        focused.append(dict(subject=subject,run=run,speed_m_s=trial.speed_m_s,
                            **decode_integrity(video,pose),**pose_integrity(pose,trial.video_width,trial.video_height)))
        lag_rows.extend(dict(subject=subject,run=run,**row) for row in lag_diagnostic(pose,sensors,trial))
        print(f"{subject} {run} reconstructed frame and lag diagnostics",flush=True)
    full=pd.DataFrame(force_rows).merge(trial_groups,on=["subject","run"],validate="many_to_one")
    matched_summary_table=summarize(matched,matched_summary)
    full_summary_table=summarize(full,coverage_summary)
    matched_summary_table.to_csv(OUT/"matched_candidate_by_participant_and_joint_agreement.csv",index=False)
    full_summary_table.to_csv(OUT/"all_force_event_coverage_by_participant_and_joint_agreement.csv",index=False)
    trial_coverage=pd.DataFrame([dict(subject=subject,run=run,**coverage_summary(group)) for (subject,run),group in full.groupby(["subject","run"])])
    trial_coverage.to_csv(OUT/"full_force_coverage_by_trial.csv",index=False)
    focused=pd.DataFrame(focused)
    focused.to_csv(OUT/"subj09_10_frame_and_pose_integrity.csv",index=False)
    diagnostics=pd.DataFrame(lag_rows)
    diagnostics.to_csv(OUT/"subj09_10_lag_search_and_side_mapping.csv",index=False)
    report={"training_only":True,"fit_or_tuning":False,"tolerance_ms":{"one":1000/33,"three":3000/33,"five":5000/33},
            "matched":matched_summary_table.to_dict(orient="records"),"full_force_coverage":full_summary_table.to_dict(orient="records"),
            "focus_frame_pose":focused.to_dict(orient="records"),
            "coverage_definition":"Any valid same-foot candidate start within the tolerance; full set includes eligible force-confirmed strides with no matching candidate",
            "lag_sign":"Positive means video waveform occurs later than marker waveform on the nominal time axes"}
    (OUT/"AUDIT_SUMMARY.json").write_text(json.dumps(report,indent=2))
    print(matched_summary_table.round(4).to_string(index=False),flush=True)
    print(full_summary_table.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
