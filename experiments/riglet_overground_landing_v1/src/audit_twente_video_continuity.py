from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.io import loadmat
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from audit_twente_candidate_coverage import FOCUS, LAG_GRID, curve, describe_peak
from audit_twente_candidate_gap import OUT as TIMING, VIDEO_ROOT, boundary, mocap_axes, riglet
from audit_waveform_drift_and_equal_window import marker_channels, video_channels


OUT = riglet.EXPERIMENT / "reports/twente_video_continuity_audit_v1"
LEGS = ("hip", "knee", "ankle", "heel", "foot_index")
FPS = 33.0
WINDOWS = (1, 3, 5)
SETTINGS = {
    "blur_threshold_relative_to_median": .35,
    "swap_transition_penalty_in_leg_lengths": .16,
    "per_frame_swap_prior": .025,
    "minimum_clean_fragment_frames": 8,
    "clean_correlation_minimum_frames": 60,
    "correlation_search_ms": 200,
}


def optional_median(x) -> float | None:
    x = np.array(x, dtype=float)
    return float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else None


def trial_inputs():
    split=json.loads((riglet.ROOT/"data/twente_sensor/SPLIT_LOCK_v1.json").read_text())
    axes=pd.read_csv(TIMING/"coordinate_and_sync_checks.csv")
    if set(axes.subject)!=set(split["development_subjects"]) or set(axes.subject)&set(split["test_subjects"]):
        raise RuntimeError("Twente development-only scope check failed")
    return axes


def pose_path(trial) -> Path:
    return boundary.POSE_ROOT/f"{trial.subject}_run{trial.run}_side_10s_to_22s_mediapipe.csv"


def sensor_path(trial) -> Path:
    return boundary.mat_path(trial.subject,trial.run)


def avi_path(trial) -> Path:
    return VIDEO_ROOT/trial.subject/f"run_{trial.run}_side_anonymized.avi"


def coords(pose: pd.DataFrame, w: float, h: float, joints=LEGS) -> np.ndarray:
    return np.stack([pose[[f"{side}_{j}_{axis}" for j in joints for axis in ("x","y")]].to_numpy().reshape(len(pose),len(joints),2)
                     for side in ("left","right")],axis=1)*np.array([w,h])


def sharpness(gray: np.ndarray, points: np.ndarray, scale: float) -> float:
    if not np.isfinite(points).all() or not np.isfinite(scale):
        return np.nan
    margin=max(12,round(.08*scale))
    w,h=gray.shape[1],gray.shape[0]
    low=np.maximum([0,0],np.floor(points.min(axis=0)-margin)).astype(int)
    hi=np.minimum([w,h],np.ceil(points.max(axis=0)+margin)).astype(int)
    if min(hi-low)<12:
        return np.nan
    patch=gray[low[1]:hi[1],low[0]:hi[0]]
    patch=cv2.resize(patch,(80,56),interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(patch,cv2.CV_32F).var())


def read_video(trial, p: pd.DataFrame, need_image_period: bool) -> tuple[dict,np.ndarray,np.ndarray,list[np.ndarray]]:
    cap=cv2.VideoCapture(str(avi_path(trial))); positions=p.source_frame_index.to_numpy()
    fps=float(cap.get(cv2.CAP_PROP_FPS)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracks=coords(p,w,h)
    sizes=np.linalg.norm(coords(p,w,h,("shoulder",)).mean(axis=1)[:,0]-tracks[:,:,0,:].mean(axis=1),axis=-1)
    allx=tracks[...,0]; ally=tracks[...,1]; x0=max(0,round(np.nanpercentile(allx,1)-.075*w)); x1=min(w,round(np.nanpercentile(allx,99)+.075*w))
    y0=max(0,round(np.nanmedian(tracks[:,:,0,1])-.04*h)); y1=min(h,round(np.nanpercentile(ally,99)+.06*h))
    pts=[]; stamps=[]; feet=[]; roi=[]
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,int(positions[0])):
            raise RuntimeError("Cannot open training video")
        for i in range(len(p)):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("A training frame is not decodable")
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            pts.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            stamps.append(round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1)
            feet.append([[sharpness(gray,tracks[i,leg,sub],sizes[i]) for sub in (slice(0,3),slice(2,5))] for leg in (0,1)])
            if need_image_period:
                roi.append(cv2.resize(frame[y0:y1,x0:x1],(144,96),interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    interval=1000/fps
    pts=np.asarray(pts); origin=pts-positions*interval
    meta={"avi_fps":fps,"pose_frames":len(p),"decoded_frames":len(pts),
          "frame_index_matches":bool(np.array_equal(stamps,positions)),"pts_step_median_ms":float(np.median(np.diff(pts))),
          "pts_step_max_error_ms":float(np.max(abs(np.diff(pts)-interval))),"pts_origin_minus_frame_index_median_ms":float(np.median(origin)),
          "pts_origin_spread_ms":float(np.ptp(origin)),"pose_time_step_max_error_ms":float(np.max(abs(1000*np.diff(p.source_time_s)-interval)))}
    return meta,tracks,np.asarray(feet),roi


def quality_flags(p: pd.DataFrame, tracks: np.ndarray, sharp: np.ndarray) -> tuple[dict,np.ndarray,np.ndarray]:
    visible=p[[f"{s}_{j}_visibility" for s in ("left","right") for j in LEGS]].to_numpy().reshape(len(p),2,-1)
    observed=p.pose_detected.astype(bool).to_numpy()
    sizes=np.linalg.norm(tracks[:,:,0]-tracks[:,:,-1],axis=-1)
    # Leg length only provides a pixel scale for frame-to-frame quality checks.
    scale=np.nanmedian(sizes)
    relative=(tracks-tracks[:,:,0:1].mean(axis=1,keepdims=True))/scale
    valid=observed & np.isfinite(relative).all(axis=(1,2,3))
    dim=np.linalg.norm(relative[1:]-relative[:-1],axis=-1)
    cross=np.linalg.norm(relative[1:]-relative[:-1,::-1],axis=-1)
    d,c=dim.mean(axis=(1,2)),cross.mean(axis=(1,2))
    possible_swap=valid[1:]&valid[:-1]&(c<.65*d)&(d-c>.12)
    jumps=valid[1:]&valid[:-1]&((dim>.30).sum(axis=(1,2))>=3)
    blur=(sharp < SETTINGS["blur_threshold_relative_to_median"]*np.nanmedian(sharp,axis=0)).any(axis=(1,2))
    low_vis=(visible[:,:,2:]<.50).any(axis=(1,2))
    bad=~valid|blur|low_vis
    around=np.zeros(len(p),dtype=bool)
    around[:-1]=possible_swap|jumps
    around[1:] |= possible_swap|jumps
    usable=~binary_dilation(bad|around,structure=np.ones(3))
    # Drop isolated tiny fragments so correlation uses several observations per leg cycle.
    transitions=np.flatnonzero(np.diff(np.r_[False,usable,False]))
    for first,last in zip(transitions[::2],transitions[1::2]):
        if last-first<SETTINGS["minimum_clean_fragment_frames"]:
            usable[first:last]=False
    changes=np.flatnonzero(np.diff(np.r_[False,usable,False])); fragments=changes[1::2]-changes[::2]
    stats={"pose_invalid_frames":int((~valid).sum()),"blur_flagged_frames":int(blur.sum()),"low_foot_visibility_frames":int(low_vis.sum()),
           "swap_like_transitions":int(possible_swap.sum()),"jump_like_transitions":int(jumps.sum()),
           "clean_frames":int(usable.sum()),"excluded_frames":int((~usable).sum()),
           "clean_fragments":len(fragments),"longest_clean_fragment_frames":int(max(fragments,default=0))}
    return stats,usable,relative


def autocorrelation_period(matrix: np.ndarray, hz: float) -> dict:
    matrix=np.asarray(matrix,dtype=float)
    if matrix.ndim==1:
        matrix=matrix[:,None]
    centered=matrix-np.nanmean(matrix,axis=0)
    centered=np.nan_to_num(centered)
    energy=np.linalg.norm(centered,axis=1)
    lags=np.arange(round(.38*hz),round(1.30*hz)+1)
    scores=[]
    for lag in lags:
        x,y=centered[:-lag],centered[lag:]
        denom=np.linalg.norm(x)*np.linalg.norm(y)
        scores.append(float((x*y).sum()/denom) if denom else 0)
    r=np.asarray(scores)
    peaks=find_peaks(r,prominence=.015)[0]
    if not len(peaks):
        return {"period_ms":None,"acf":None,"alternative_period_ms":None,"alternative_acf":None}
    peaks=peaks[np.argsort(r[peaks])[::-1]]
    best=peaks[0]; other=peaks[1] if len(peaks)>1 else None
    return {"period_ms":float(lags[best]/hz*1000),"acf":float(r[best]),
            "alternative_period_ms":float(lags[other]/hz*1000) if other is not None else None,
            "alternative_acf":float(r[other]) if other is not None else None}


def kinematic_diagnostic(t, pose, sensors, roi, clean) -> tuple[dict,list[dict]]:
    time=pose.source_time_s.to_numpy(); data,mt,fore,up=mocap_axes(sensors["Marker"],time[0]); vh=video_channels(pose,int(t.video_forward_x_sign)); mh,_=marker_channels(data,fore,up)
    hz=float(sensors["Marker"]["FrameRate"])
    marker_clip=(mt>=time[0])&(mt<=time[-1]); r={}
    for side in ("left","right"):
        video=vh[side,"heel"][0]
        marker=mh[side,"heel"][0,marker_clip]
        r.update({f"video_pose_{side}_{k}":v for k,v in autocorrelation_period(video,FPS).items()})
        r.update({f"marker_{side}_{k}":v for k,v in autocorrelation_period(marker,hz).items()})
    # Raw video cadence uses the lower-body appearance, with no pose-side labels.
    image=np.stack([cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(48,32),interpolation=cv2.INTER_AREA) for f in roi]).reshape(len(roi),-1)
    r.update({f"raw_video_{k}":v for k,v in autocorrelation_period(image,FPS).items()})
    curves=[]
    for scope,selected in (("all_video_frames",np.ones(len(time),dtype=bool)),("video_quality_screened",clean)):
        result=[]
        for joint in ("knee","ankle","heel","foot_index"):
            for side in ("left","right"):
                for axis in (0,1):
                    if selected.sum()<SETTINGS["clean_correlation_minimum_frames"] or (side,joint) not in mh:
                        continue
                    a=curve(time[selected],vh[side,joint][axis,selected],mt,mh[side,joint][axis]);
                    if a is not None:
                        result.append((joint,a))
        for joint in ("lower_limb_joint_average","heel","foot_index"):
            selected_curves=[a for name,a in result if joint=="lower_limb_joint_average" or joint==name]
            stats=describe_peak(np.mean(selected_curves,axis=0),SETTINGS["correlation_search_ms"]) if selected_curves else {}
            curves.append(dict(subject=t.subject,run=t.run,scope=scope,joint=joint,selected_frames=int(selected.sum()),channels=len(selected_curves),**stats))
    return r,curves


def continuity(p: pd.DataFrame, relative: np.ndarray) -> tuple[pd.DataFrame,np.ndarray]:
    targets=p.copy()
    accepted=p.pose_detected.astype(bool).to_numpy()&np.isfinite(relative).all(axis=(1,2,3))
    states=np.zeros(len(p),dtype=int)
    breakpoints=np.flatnonzero(np.diff(np.r_[False,accepted,False]))
    for first,last in zip(breakpoints[::2],breakpoints[1::2]):
        n=last-first
        score=np.zeros((n,2));back=np.zeros((n,2),dtype=int)
        score[0]=[0,.18]
        for i in range(1,n):
            frame=first+i
            now,previous=relative[frame],relative[frame-1]
            identical=np.linalg.norm(now-previous,axis=-1).mean()
            swapped=np.linalg.norm(now-previous[::-1],axis=-1).mean()+SETTINGS["swap_transition_penalty_in_leg_lengths"]
            transitions=score[i-1,:,None]+np.array([[identical,swapped],[swapped,identical]])
            back[i]=np.argmin(transitions,axis=0)
            score[i]=transitions[back[i],np.arange(2)]+[0,SETTINGS["per_frame_swap_prior"]]
        state=int(np.argmin(score[-1]))
        for i in range(n-1,-1,-1):
            states[first+i]=state
            state=back[i,state]
    swapped=states.astype(bool)
    for joint in LEGS:
        for suffix in ("x","y","z","visibility","presence"):
            lhs,rhs=f"left_{joint}_{suffix}",f"right_{joint}_{suffix}"
            if lhs in p and rhs in p:
                targets.loc[swapped,[lhs,rhs]]=p.loc[swapped,[rhs,lhs]].to_numpy()
    return targets,swapped


def detect(p: pd.DataFrame) -> dict:
    result={}
    for side in ("left","right"):
        peaks,_,_=boundary.detect_contacts(p,side)
        d=np.diff(peaks)/FPS
        result[side]=peaks[:-1][(d>=.45)&(d<=1.20)]
    return result


def eligible_truth(sensors: dict, time: np.ndarray, offset: float) -> dict:
    result={}
    for side in ("left","right"):
        events=boundary.force_strides(sensors["Force"][side.capitalize()+"ForceData"],float(sensors["Force"]["FrameRate"]),float(sensors["Info"]["subjMass"]))
        result[side]=np.asarray([e["initial_contact_s"]-offset for e in events if .45<=e["next_contact_s"]-e["initial_contact_s"]<=1.20
                                 and e["initial_contact_s"]>=time[0]+offset and e["next_contact_s"]<=time[-1]+offset])
    return result


def score_candidates(time, candidate, truth, clean, masked) -> list[dict]:
    scores=[]
    for n in WINDOWS:
        out=dict(tolerance_frames=n,candidates=0,force_contacts=0,excluded_force_frames=0,tp=0,fp=0,fn=0,tp_in_clean=0)
        for side in ("left","right"):
            ix=candidate[side]
            if masked:
                ix=ix[clean[ix]]
            p=time[ix];y=truth[side]
            nearest=np.abs(time[:,None]-y[None,:]).argmin(axis=0)
            excluded=~clean[nearest]
            # Keep all force contacts in the primary denominator, including
            # where the video abstains. Report a separate clean-only recall.
            delta=abs(p[:,None]-y[None,:]);in_range=delta<=n/FPS+1e-9
            rows,cols=linear_sum_assignment(np.where(in_range,delta,1000.))
            matched=in_range[rows,cols]; tp=int(matched.sum())
            out["candidates"]+=len(p);out["force_contacts"]+=len(y);out["excluded_force_frames"]+=int(excluded.sum());out["tp"]+=tp
            out["fp"]+=len(p)-tp;out["fn"]+=len(y)-tp;out["tp_in_clean"]+=int((~excluded[cols[matched]]).sum())
        scores.append(out)
    return scores


def photo_strip(t, roi, clean) -> None:
    bounds=np.flatnonzero(np.diff(np.r_[False,clean,False]))
    spans=sorted(zip(bounds[::2],bounds[1::2]),key=lambda p:p[1]-p[0],reverse=True)[:4]
    if not spans:
        return
    dest=OUT/"clean_video_examples";dest.mkdir(exist_ok=True)
    board=Image.new("RGB",(770,140*len(spans)),"#151923");d=ImageDraw.Draw(board)
    for row,(first,last) in enumerate(spans):
        d.text((5,row*140+3),f"{t.subject} {t.run} | video-only quality screen, {last-first} native frames",fill="white")
        for column,index in enumerate(np.linspace(first,last-1,4).round().astype(int)):
            f=Image.fromarray(cv2.cvtColor(roi[index],cv2.COLOR_BGR2RGB));f.thumbnail((184,111));board.paste(f,(column*192+5,row*140+18))
    board.save(dest/f"{t.subject}_run{t.run}.jpg",quality=92)


def pairing() -> None:
    details=[]; quality=[]
    for t in trial_inputs().itertuples(index=False):
        if t.subject not in FOCUS:
            continue
        p=pd.read_csv(pose_path(t));video,tracks,sh,roi=read_video(t,p,True); stats,clean,_=quality_flags(p,tracks,sh)
        s=loadmat(sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        subject=str(s["Info"]["SubjRoot"]).replace("\\","/").rstrip("/").split("/")[-1];run=str(s["Info"]["Trial"])
        cadence,curves=kinematic_diagnostic(t,p,s,roi,clean)
        pair=subject==t.subject and run==f"run_{t.run}" and avi_path(t).stem==f"run_{t.run}_side_anonymized"
        details.append(dict(subject=t.subject,run=t.run,matched_mat_metadata=pair,marker_hz=float(s["Marker"]["FrameRate"]),**video,**stats,**cadence))
        quality.extend(curves)
        photo_strip(t,roi,clean)
        print(t.subject,t.run,"pairing and clean-only checks complete",flush=True)
    pd.DataFrame(details).to_csv(OUT/"subj09_10_pairing_period_and_quality.csv",index=False)
    pd.DataFrame(quality).to_csv(OUT/"subj09_10_clean_waveform_recovery.csv",index=False)


def evaluate() -> None:
    pairs=pd.read_csv(OUT/"subj09_10_pairing_period_and_quality.csv")
    if len(pairs)!=6 or not pairs.matched_mat_metadata.all() or not pairs.frame_index_matches.all() or (pairs.pts_step_max_error_ms>.1).any():
        raise RuntimeError("Nominal pairing or frame timebase failed")
    records=[]; video_quality=[]
    for trial in trial_inputs().itertuples(index=False):
        pose=pd.read_csv(pose_path(trial));meta,tracks,sharp,_=read_video(trial,pose,False)
        if not meta["frame_index_matches"] or meta["pts_step_max_error_ms"]>.1:
            raise RuntimeError("Invalid development clip frame grid")
        quality,clean,relative=quality_flags(pose,tracks,sharp)
        corrected,swaps=continuity(pose,relative)
        candidates={"original":detect(pose),"continuity_corrected":detect(corrected)}
        # The video-only correction, quality mask, and all candidate timings
        # are defined before the force data are loaded for scoring.
        time=pose.source_time_s.to_numpy()
        s=loadmat(sensor_path(trial),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        truth=eligible_truth(s,time,trial.archived_sync_ms/1000)
        video_quality.append(dict(subject=trial.subject,run=trial.run,frames=len(pose),corrected_frames=int(swaps.sum()),**quality))
        for variant,cand in candidates.items():
            for mask in (False,True):
                for result in score_candidates(time,cand,truth,clean,mask):
                    records.append(dict(subject=trial.subject,run=trial.run,variant=variant,apply_quality_mask=mask,**result))
        print(trial.subject,trial.run,"force scoring complete after video-only processing",flush=True)
    table=pd.DataFrame(records); cols=["candidates","force_contacts","excluded_force_frames","tp","fp","fn","tp_in_clean"]
    by_subject=table.groupby(["subject","variant","apply_quality_mask","tolerance_frames"],as_index=False)[cols].sum()
    overall=table.groupby(["variant","apply_quality_mask","tolerance_frames"],as_index=False)[cols].sum()
    for frame in (table,by_subject,overall):
        frame["force_event_coverage"]=frame.tp/frame.force_contacts
        frame["candidate_false_positive_fraction"]=frame.fp/frame.candidates
        frame["coverage_for_clean_force_contacts"]=frame.tp_in_clean/(frame.force_contacts-frame.excluded_force_frames)
    table.to_csv(OUT/"candidate_scores_by_trial.csv",index=False)
    by_subject.to_csv(OUT/"candidate_scores_by_participant.csv",index=False)
    overall.to_csv(OUT/"candidate_scores_overall.csv",index=False)
    pd.DataFrame(video_quality).to_csv(OUT/"video_frame_quality_by_trial.csv",index=False)
    summary={"train_only":True,"refit":False,"force_usage":"Scoring only; archived video-to-sensor shift left fixed", "video_only_settings":SETTINGS,
             "overall":json.loads(overall.to_json(orient="records")),"excluded_frames":sum(x["excluded_frames"] for x in video_quality),
             "total_video_frames":sum(x["frames"] for x in video_quality)}
    (OUT/"AUDIT_SUMMARY.json").write_text(json.dumps(summary,indent=2))
    print(overall.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parse=argparse.ArgumentParser();parse.add_argument("stage",choices=("pairing","evaluate")); a=parse.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    {"pairing":pairing,"evaluate":evaluate}[a.stage]()
