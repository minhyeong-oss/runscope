from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import find_peaks

from audit_twente_candidate_gap import clean, mocap_axes
from audit_twente_video_continuity import FOCUS, FPS, avi_path, boundary, pose_path, read_video, riglet, sensor_path, trial_inputs


OUT = riglet.EXPERIMENT / "reports/twente_multistride_clock_audit_v1"
PAIRING = riglet.EXPERIMENT / "reports/twente_video_continuity_audit_v1/subj09_10_pairing_period_and_quality.csv"


def longest_consecutive(s: np.ndarray, period: float, time_s: np.ndarray) -> np.ndarray:
    # Exclude runs interrupted by a missing or duplicate recurrence. The period
    # anchor is acquired independently within the same stream.
    splits = np.where(abs(np.diff(time_s[s])-period) > period*.20)[0]+1
    return max(np.split(s,splits),key=len)


def count_video_cycles(images: list[np.ndarray], expected_period_ms: float) -> tuple[np.ndarray,float]:
    matrix=np.stack([cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(72,48),interpolation=cv2.INTER_AREA) for f in images]).reshape(len(images),-1).astype(float)
    matrix-=matrix.mean(axis=0)
    matrix/=np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-8)
    time=np.arange(len(images))/FPS
    period=expected_period_ms/1000
    traces=[]
    for template in range(12,12+round(period*FPS)):
        trace=matrix@matrix[template]
        peaks,properties=find_peaks(trace,distance=round(FPS*.71*period),prominence=.12,height=.15)
        if len(peaks)>2:
            seq=longest_consecutive(peaks,period,time)
            traces.append((len(seq),float(np.median(trace[seq])),seq))
    if not traces:
        return np.empty(0,dtype=int),float("nan")
    _, quality, sequence=max(traces,key=lambda item:(item[0],item[1]))
    return sequence,quality


def count_marker_cycles(data,times,side,fore) -> np.ndarray:
    x=fore*clean(data[side+"CAL"][0]-data["SACR"][0]);clip=(times>=10)&(times<22)
    t,x=times[clip],x[clip];hz=1/np.median(np.diff(t))
    amplitude=np.quantile(x,.90)-np.quantile(x,.10)
    peaks,_=find_peaks(x,distance=round(.45*hz),prominence=.3*amplitude)
    nominal=np.median(np.diff(t[peaks]))
    return t[longest_consecutive(peaks,nominal,t)]


def aggregate_contact_period(sensors,offset:float,side:str) -> np.ndarray:
    events=boundary.force_strides(sensors["Force"][side.capitalize()+"ForceData"],float(sensors["Force"]["FrameRate"]),float(sensors["Info"]["subjMass"]))
    values=np.asarray([r["initial_contact_s"] for r in events if 10+offset<=r["initial_contact_s"]<22+offset])
    return values


def span(values: np.ndarray, prefix: str) -> dict:
    n=max(0,len(values)-1);duration=float(values[-1]-values[0]) if n else 0.
    return {prefix+"_cycles":n,prefix+"_total_s":duration,prefix+"_mean_ms":duration/n*1000 if n else None}


def run() -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    references=pd.read_csv(PAIRING).set_index(["subject","run"])
    rows=[];checks=[]
    for trial in trial_inputs().itertuples(index=False):
        if trial.subject not in FOCUS:
            continue
        pose=pd.read_csv(pose_path(trial));meta,_,_,images=read_video(trial,pose,True)
        sensors=loadmat(sensor_path(trial),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        data,m_time,fore,_=mocap_axes(sensors["Marker"],10)
        seq,image_quality=count_video_cycles(images,float(references.loc[(trial.subject,trial.run),"raw_video_period_ms"]))
        visual=seq/FPS
        axis=pose.source_frame_index.to_numpy()/FPS
        pose_clock=pose.source_time_s.to_numpy()
        existing_sync,r=boundary.synchronization_offset(sensors["Marker"],pose)
        delta_pts=meta["pts_origin_minus_frame_index_median_ms"]/1000
        # Both synchronization and grading in the existing code use frame index / fps.
        # A conversion to container PTS would require translating the offset by -delta_pts.
        clock_error=max(abs((axis+existing_sync)-((axis+delta_pts)+(existing_sync-delta_pts))))
        id_s=str(sensors["Info"]["SubjRoot"]).replace("\\","/").rstrip("/").split("/")[-1]
        id_t=str(sensors["Info"]["Trial"])
        check={"subject":trial.subject,"run":trial.run,"paths_match_mat_id":id_s==trial.subject and id_t==f"run_{trial.run}",
               "clock_error_ms":clock_error*1000,"pose_source_time_minus_index_max_ms":max(abs(pose_clock-axis))*1000,
               "archived_sync_reproduced_ms":abs(existing_sync*1000-trial.archived_sync_ms),"archived_sync_correlation":r,
               "video_image_template_recurrence":image_quality,**meta}
        for code,side in (("L","left"),("R","right")):
            optical=count_marker_cycles(data,m_time,code,fore)
            ground=aggregate_contact_period(sensors,existing_sync,side)
            all_spans={**span(visual,"video"),**span(optical,"marker"),**span(ground,"force")}
            common=min(len(visual),len(optical),len(ground))-1
            if common<8:
                ok=False
                optical_diff=force_diff=span_tolerance=None
            else:
                # Use the same number of complete intervals for the clock screen.
                # Two frame intervals over the complete span cover endpoint quantization.
                video_mean=(visual[common]-visual[0])/common*1000
                optical_diff=video_mean-(optical[common]-optical[0])/common*1000
                force_diff=video_mean-(ground[common]-ground[0])/common*1000
                span_tolerance=2000/FPS/common
                ok=abs(optical_diff)<=span_tolerance and abs(force_diff)<=span_tolerance
            rows.append({"subject":trial.subject,"run":trial.run,"sensor_side":side,"image_phase_may_not_identify_anatomical_side":True,
                         **all_spans,"common_cycles":common,"video_minus_marker_same_count_ms":optical_diff,"video_minus_force_same_count_ms":force_diff,
                         "mean_tolerance_ms":span_tolerance,"duration_clock_screen_pass":ok})
        checks.append(check)
    data=pd.DataFrame(rows); clocks=pd.DataFrame(checks)
    passed=bool(len(clocks)==6 and len(data)==12 and clocks.paths_match_mat_id.all() and clocks.frame_index_matches.all()
                and clocks.pts_step_max_error_ms.max()<.1 and clocks.pts_origin_spread_ms.max()<.1
                and clocks.pose_source_time_minus_index_max_ms.max()<.01 and clocks.archived_sync_reproduced_ms.max()<.01
                and data.duration_clock_screen_pass.all())
    data.to_csv(OUT/"multistride_period.csv",index=False)
    clocks.to_csv(OUT/"clock_checks.csv",index=False)
    (OUT/"CLOCK_GATE.json").write_text(json.dumps({"passed":passed,"force_timestamp_exported":False,"training_started":False,
        "rule":"match IDs and native cadence; same timestamp basis for alignment and scoring; at least eight complete common cycles per comparison and <= two video frames difference in total duration"},indent=2))
    print(data.round(3).to_string(index=False),flush=True)
    print("CLOCK_GATE",passed,"worst CSV clock mismatch ms",float(clocks.pose_source_time_minus_index_max_ms.max()),
          "PTS origin median",float(clocks.pts_origin_minus_frame_index_median_ms.median()),flush=True)


if __name__=="__main__":
    run()
