from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_twente_force_labels import OUT as AUDIT_OUT, SIDES, between, duration_rule, truth_seconds
from audit_twente_video_continuity import FOCUS, FPS, avi_path, boundary, detect, pose_path, riglet, sensor_path, trial_inputs


OUT = riglet.EXPERIMENT / "reports/twente_audited_abc_loso_v1"
ARTIFACTS = riglet.EXPERIMENT / "artifacts/twente_audited_abc_loso_v1"
THRESHOLDS = (.15,.25,.35,.45,.55,.65,.75,.85)
DISTANCES = (13,16,18)
PREPARED = {}


@dataclass
class Trial:
    subject: str
    run: int
    time: np.ndarray
    inputs: np.ndarray
    valid: np.ndarray
    candidates: dict
    truth: dict


def fill(pose, columns):
    return pose[columns].interpolate(limit_direction="both").to_numpy(dtype=float)


def video_features(t,pose) -> np.ndarray:
    cap=cv2.VideoCapture(str(avi_path(t)));w=cap.get(cv2.CAP_PROP_FRAME_WIDTH);h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    coord=np.stack([fill(pose,[f"{s}_{j}_{k}" for j in ("heel","foot_index") for k in ("x","y")]).reshape(len(pose),2,2)
                    for s in SIDES],axis=1)*[w,h]
    hips=np.mean([fill(pose,[f"{s}_hip_x",f"{s}_hip_y"])*[w,h] for s in SIDES],axis=0)
    shoulders=np.mean([fill(pose,[f"{s}_shoulder_x",f"{s}_shoulder_y"])*[w,h] for s in SIDES],axis=0)
    scale=np.maximum(40,np.linalg.norm(shoulders-hips,axis=1));
    direction=int(np.sign(np.median(fill(pose,["nose_x"])[:,0]*w-hips[:,0])) or 1)
    pos=((coord-hips[:,None,None,:])/scale[:,None,None,None]*[direction,1]).reshape(len(pose),2,4)
    velocity=np.gradient(pos,1/FPS,axis=0)
    vis=np.nan_to_num(np.stack([pose[[f"{s}_heel_visibility",f"{s}_foot_index_visibility"]].to_numpy() for s in SIDES],axis=1))
    patches=np.empty((len(pose),2,12*8),dtype=np.float32)
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,int(pose.source_frame_index.iloc[0])):
            raise RuntimeError("Cannot open Twente development clip")
        for i in range(len(pose)):
            ok,frame=cap.read()
            if not ok: raise RuntimeError("Video is shorter than the pose export")
            for j in (0,1):
                mid=coord[i,j].mean(axis=0)+[0,.04*scale[i]]
                if not np.isfinite(mid).all():
                    patches[i,j]=0;continue
                rx=.27*scale[i];ry=.23*scale[i]
                x0,x1=np.clip(np.rint([mid[0]-rx,mid[0]+rx]).astype(int),0,int(w))
                y0,y1=np.clip(np.rint([mid[1]-ry,mid[1]+ry]).astype(int),0,int(h))
                if x1-x0<8 or y1-y0<8:
                    patches[i,j]=0;continue
                local=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
                small=cv2.resize(local,(12,8),interpolation=cv2.INTER_AREA).astype(np.float32)
                if direction<0:small=small[:,::-1]
                patches[i,j]=((small-small.mean())/max(small.std(),12)).ravel()
    finally:
        cap.release()
    base=np.nan_to_num(np.concatenate((pos,velocity,vis),axis=2),nan=0).astype(np.float32)
    n=np.arange(len(pose)); nearby=[base[np.clip(n+d,0,len(n)-1)] for d in (-2,-1,0,1,2)]
    return np.concatenate((*nearby,patches,patches-patches[np.maximum(0,n-1)]),axis=2)


def prepare(t) -> Trial:
    pose=pd.read_csv(pose_path(t)); time=pose.source_time_s.to_numpy()
    features=video_features(t,pose); candidates=detect(pose)
    s=loadmat(sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
    audit,*_=duration_rule(s);offset=t.archived_sync_ms/1000
    truth=truth_seconds(audit,time,offset,True)
    valid=~between(time+offset,audit.excluded)
    candidates={side:v[valid[v]] for side,v in candidates.items()}
    print(t.subject,t.run,"audited feature inputs prepared",flush=True)
    return Trial(t.subject,int(t.run),time,features,valid,candidates,truth)


def windows(t: Trial,side: str) -> list[np.ndarray]:
    result=[]
    for i in t.candidates[side]:
        ix=np.arange(max(0,i-5),min(len(t.time),i+6));result.append(ix[t.valid[ix]])
    return result


def training_arrays(subjects: tuple[str,...], method: str):
    inputs,labels=[],[]
    for subject in subjects:
        for t in PREPARED[subject]:
            for i,side in enumerate(SIDES):
                y=np.zeros(len(t.time),dtype=int)
                frame=np.abs(t.time[:,None]-t.truth[side][None,:]).argmin(axis=0)
                y[frame]=1
                if method=="B":
                    candidate_windows=windows(t,side)
                    ix=np.unique(np.concatenate(candidate_windows)) if candidate_windows else np.empty(0,dtype=int)
                else:
                    ix=np.flatnonzero(t.valid)
                inputs.append(t.inputs[ix,i]);labels.append(y[ix])
    return np.concatenate(inputs),np.concatenate(labels)


@lru_cache(maxsize=None)
def fit(subjects: tuple[str,...], method: str):
    if tuple(sorted(subjects))!=subjects or set(subjects)&FOCUS:
        raise RuntimeError("An external diagnostic participant reached training")
    x,y=training_arrays(subjects,method)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.20,class_weight="balanced",solver="liblinear",max_iter=1000,random_state=20261127))
    return model.fit(x,y)


def output(t: Trial, values: np.ndarray, method: str, threshold: float, spacing: int) -> dict:
    out={}
    for i,side in enumerate(SIDES):
        p=values[:,i]
        if method=="B":
            eligible=[ix[int(p[ix].argmax())] for ix in windows(t,side) if len(ix) and float(p[ix].max())>=threshold]
            keep=[]
            for index in sorted(set(eligible),key=lambda k:(-p[k],k)):
                if all(abs(index-previous)>=spacing for previous in keep):keep.append(index)
            out[side]=np.asarray(sorted(keep),dtype=int)
        else:
            # Include source boundary frames by padding with -inf.
            incl=find_peaks(np.r_[-np.inf,np.where(t.valid,p,-np.inf),-np.inf],height=threshold,distance=spacing)[0]-1
            out[side]=incl.astype(int)
    return out


def score(t: Trial, predictions: dict) -> tuple[int,int,int]:
    counts=np.zeros(3,dtype=int)
    for side in SIDES:
        p=t.time[predictions[side]];y=t.truth[side];error=abs(p[:,None]-y[None,:]);ok=error<=1/FPS+1e-9
        a,b=linear_sum_assignment(np.where(ok,error,1000.));hit=int(ok[a,b].sum())
        counts += [hit,len(p)-hit,len(y)-hit]
    return tuple(map(int,counts))


def metrics(counts) -> dict:
    tp,fp,fn=map(int,counts)
    return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/(tp+fp) if tp+fp else 0.,
            "recall":tp/(tp+fn) if tp+fn else 0.,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def prob(model,t: Trial) -> np.ndarray:
    return model.predict_proba(t.inputs.reshape(-1,t.inputs.shape[-1]))[:,1].reshape(len(t.time),2)


def totals(trials,probs,method,config) -> np.ndarray:
    counts=[score(t,t.candidates if method=="A" else output(t,p,method,*config)) for t,p in zip(trials,probs)]
    return np.sum(counts,axis=0)


def tune(inner_subjects: tuple[str,...],method: str) -> tuple[float,int]:
    heldout={}
    for validation in inner_subjects:
        rest=tuple(s for s in inner_subjects if s!=validation)
        model=fit(rest,method);heldout[validation]=[prob(model,t) for t in PREPARED[validation]]
    decisions=[]
    for threshold in THRESHOLDS:
        for spacing in DISTANCES:
            config=(threshold,spacing)
            validation=[totals(PREPARED[s],heldout[s],method,config) for s in inner_subjects]
            decisions.append((float(np.mean([metrics(v)["f1"] for v in validation])),metrics(np.sum(validation,axis=0))["f1"],config))
    return max(decisions,key=lambda x:(x[0],x[1],x[2][0],x[2][1]))[2]


def main() -> None:
    gate=json.loads((AUDIT_OUT/"AUDIT_SUMMARY.json").read_text());
    if not gate["proceed_to_nested_loso"] or not gate["five_exclusion_fraction"]<.05 or gate["figures_written"]!=2:
        raise RuntimeError("Force/marker label audit has not cleared the requested gate")
    axes=trial_inputs();allowed=tuple(sorted(set(axes.subject)-FOCUS));external=tuple(sorted(FOCUS))
    OUT.mkdir(parents=True,exist_ok=True);ARTIFACTS.mkdir(parents=True,exist_ok=True)
    freezes=[];table=[]
    for subject in allowed:
        PREPARED[subject]=[prepare(t) for t in axes[axes.subject==subject].itertuples(index=False)]
    for heldout in allowed:
        development=tuple(s for s in allowed if s!=heldout);trials=PREPARED[heldout]
        table.append({"subject":heldout,"evaluation":"five_LOSO","model":"A",**metrics(totals(trials,[None]*len(trials),"A",None))})
        for method in ("B","C"):
            config=tune(development,method);model=fit(development,method)
            freezes.append({"held_out":heldout,"method":method,"fit_subjects":development,"threshold":config[0],"minimum_distance_in_frames":config[1]})
            table.append({"subject":heldout,"evaluation":"five_LOSO","model":method,**metrics(totals(trials,[prob(model,t) for t in trials],method,config))})
        print("outer LOSO complete",heldout,flush=True)
    final={}
    for method in ("B","C"):
        config=tune(allowed,method);model=fit(allowed,method)
        final[method]=(model,config)
        artifact=ARTIFACTS/f"{method}_trained_on_five.joblib"
        joblib.dump(model,artifact,compress=3)
        freezes.append({"held_out":list(external),"method":method,"fit_subjects":allowed,"threshold":config[0],"minimum_distance_in_frames":config[1],"artifact_sha256":riglet.sha256(artifact)})
    (ARTIFACTS/"FREEZE.json").write_text(json.dumps({"audit_sha256":riglet.sha256(AUDIT_OUT/"AUDIT_SUMMARY.json"),"fits":freezes,
        "input":"same side heel/toe coordinates and velocity, visibility, grayscale foot patch and short temporal context", "point_frequency":FPS,
        "event_match":"same foot, one to one, ±1 native frame; no candidate counted inside any unresolved sensor exclusion"},indent=2))
    for subject in external:
        trials=[prepare(t) for t in axes[axes.subject==subject].itertuples(index=False)]
        table.append({"subject":subject,"evaluation":"external_diagnostic","model":"A",**metrics(totals(trials,[None]*len(trials),"A",None))})
        for method,(model,config) in final.items():
            table.append({"subject":subject,"evaluation":"external_diagnostic","model":method,**metrics(totals(trials,[prob(model,t) for t in trials],method,config))})
    per=pd.DataFrame(table);per.to_csv(OUT/"participant_precision_recall_f1.csv",index=False)
    combined=[]
    for scope,people in (("five_LOSO",allowed),("external_diagnostic",external),("all_seven",allowed+external)):
        for name,block in per[per.subject.isin(people)].groupby("model"):
            combined.append({"group":scope,"model":name,**metrics(block[["tp","fp","fn"]].sum()),"participant_macro_f1":float(block.f1.mean())})
    agg=pd.DataFrame(combined);agg.to_csv(OUT/"pooled_and_macro_precision_recall_f1.csv",index=False)
    print(per.round(4).to_string(index=False),flush=True);print(agg.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
