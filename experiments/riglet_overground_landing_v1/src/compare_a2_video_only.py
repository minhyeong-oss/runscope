"""Frozen video-only candidate generation and separate development scoring for A2."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, savgol_filter

from audit_twente_video_continuity import LEGS, boundary, continuity, coords, detect, pose_path, sensor_path, trial_inputs
from audit_twente_force_labels import between, duration_rule, truth_seconds
from landing_reader_protocol import PRIVATE, ROOT, SIDES, TRUTH, sha, to_ms, write_once

OUT = PRIVATE/"a2_development_v1"
OFFICIAL = PRIVATE/"a_original_path_run/a_final_score"
MEDIA = PRIVATE/"video_manifest.json"
WEIGHTS = np.array([.62,.25,.13])
PROMINENCE = .35
STEP_SPACING_S = .275
REGRESSION_LIMIT = .05


@dataclass
class CandidateTrack:
    corrected: pd.DataFrame
    swapped: np.ndarray
    front: np.ndarray
    separation: np.ndarray
    signal: np.ndarray
    foot_visibility: np.ndarray


def track(pose, w, h):
    xy = coords(pose,w,h)
    scale = float(np.nanmedian(np.linalg.norm(xy[:,:,0]-xy[:,:,-1],axis=-1)))
    relative = (xy-xy[:,:,0:1].mean(axis=1,keepdims=True))/scale
    corrected,swapped = continuity(pose,relative)
    cols = boundary.interpolate_column
    hips = np.column_stack([cols(corrected,f"{s}_hip_x") for s in SIDES])
    midhip = hips.mean(axis=1)
    facing = float(np.sign(np.nanmedian(cols(pose,"nose_x")-midhip)) or 1.)
    heel_x = np.column_stack([cols(corrected,f"{s}_heel_x") for s in SIDES])
    heel_y = np.column_stack([cols(corrected,f"{s}_heel_y") for s in SIDES])
    hip_y = np.column_stack([cols(corrected,f"{s}_hip_y") for s in SIDES])
    toe_y = np.column_stack([cols(corrected,f"{s}_foot_index_y") for s in SIDES])
    front_coord = facing*(heel_x-midhip[:,None])
    front = np.argmax(front_coord,axis=1)
    indices = np.arange(len(pose)),front
    features = [front_coord[indices],(heel_y-hip_y)[indices],(toe_y-hip_y)[indices]]
    signals = np.stack([boundary.robust_z(x) for x in features],axis=-1)
    signal = savgol_filter(signals@WEIGHTS,9,2)
    visibility = np.column_stack([corrected[[f"{s}_heel_visibility",f"{s}_foot_index_visibility"]].min(axis=1) for s in SIDES])
    return CandidateTrack(corrected,swapped,front,np.abs(np.diff(front_coord,axis=1)[:,0]),signal,visibility)


def a2_candidates(data, time):
    local, properties = find_peaks(data.signal,prominence=0.)
    # NMS uses source timestamps so rounding cannot permit steps under 275 ms.
    # As in the frozen A rule, resolve peak spacing before prominence.
    priority = sorted(range(len(local)),key=lambda i:(data.signal[local[i]],local[i]),reverse=True)
    retained = []
    for i in priority:
        if all(abs(time[local[i]]-time[local[j]])>=STEP_SPACING_S-1e-9 for j in retained):
            retained.append(i)
    peaks = np.asarray(sorted(local[i] for i in retained if properties["prominences"][i]>=PROMINENCE),dtype=int)
    if not len(peaks):
        return {s:[] for s in SIDES},[]
    stable = (~data.swapped)&(data.separation>=.02)&(np.min(data.foot_visibility,axis=1)>=.55)
    anchors = np.full(len(peaks),-1,dtype=int)
    for i,p in enumerate(peaks):
        win = np.arange(max(0,p-2),min(len(time),p+3))
        ok = win[stable[win]]
        votes = np.bincount(data.front[ok],minlength=2)
        if votes.max()>=4:
            anchors[i] = int(votes.argmax())
    gaps = np.diff(time[peaks])
    step_period = np.median(gaps) if len(gaps) else .35
    step_counts = np.where(gaps>1.5*step_period,np.maximum(2,np.rint(gaps/step_period)),1).astype(int)
    # Respect stable visual anchors. Alternation and gap parity connect them.
    costs = np.zeros((len(peaks),2))
    parents = np.zeros_like(costs,dtype=int)
    choices = np.arange(2)
    for i,p in enumerate(peaks):
        evidence = np.where(choices==data.front[p],0.,.2)
        if anchors[i]>=0:
            evidence += np.where(choices==anchors[i],0.,100.)
        if not i:
            costs[i] = evidence
            continue
        expected = (choices+step_counts[i-1])%2
        mismatch = expected[:,None]!=choices[None,:]
        transitions = costs[i-1,:,None] + mismatch*(1.5 if step_counts[i-1]>1 else 3.)
        parents[i] = transitions.argmin(axis=0)
        costs[i] = transitions[parents[i],choices]+evidence
    selected = np.empty(len(peaks),dtype=int)
    selected[-1] = np.argmin(costs[-1])
    for i in range(len(peaks)-1,0,-1):
        selected[i-1] = parents[i,selected[i]]
    events = [dict(index=int(f),side=SIDES[s],anchor=None if a<0 else SIDES[a],
                   estimated_steps_since_prior=int(step_counts[i-1]) if i else None,
                   parity_rechecked=bool(i and (step_counts[i-1]>1 or s!=(selected[i-1]+step_counts[i-1])%2)))
              for i,(f,s,a) in enumerate(zip(peaks,selected,anchors))]
    return {s:[e["index"] for e in events if e["side"]==s] for s in SIDES},events


def personal_a(pose,time):
    result = {}
    for side in SIDES:
        peaks,*_ = boundary.detect_contacts(pose,side)
        interval = np.diff(time[peaks])
        result[side] = peaks[:-1][(interval>=.450)&(interval<=1.20)].tolist()
    return result


def predictions():
    result = []
    meta = json.loads(MEDIA.read_text())
    for t in trial_inputs().itertuples(index=False):
        pose = pd.read_csv(pose_path(t))
        time = pose.source_time_s.to_numpy()
        tracks = track(pose,t.video_width,t.video_height)
        a2,events = a2_candidates(tracks,time)
        result.append(dict(dataset="Twente development",subject=t.subject,trial=int(t.run),frames=len(time),
                           a={s:v.tolist() for s,v in detect(pose).items()},
                           a2={s:positions[:-1] for s,positions in a2.items()},assignment_trace=events,
                           swap_frames=np.flatnonzero(tracks.swapped).tolist()))
    for video in ("test2","test3"):
        detail = meta["videos"][video]
        posefile = ROOT/f"case_studies/user_{video}_frozen_ml_dl_20261115/artifacts/pose/{video}_mediapipe_33_landmarks.csv"
        pose = pd.read_csv(posefile)
        pose["fps"] = 1/pose.time_s.iloc[1]
        assert len(pose)==len(detail["ticks"]) and list(pose.frame_index)==list(range(len(pose)))
        time = np.array([to_ms(meta,video,i)/1000 for i in range(1,len(pose)+1)])
        tracks = track(pose,detail["width"],detail["height"])
        a2,events = a2_candidates(tracks,time)
        frozen = json.loads((OFFICIAL/f"{video}_predictions.json").read_text())
        entry = dict(dataset="personal development",subject=video,trial=0,frames=len(time),
                     a={s:[x-1 for x in values] for s,values in frozen.items()},
                     a2=a2,assignment_trace=events,swap_frames=np.flatnonzero(tracks.swapped).tolist())
        if video=="test3":
            entry["diagnostic_a_corrected"] = personal_a(tracks.corrected,time)
        result.append(entry)
    path = OUT/"video_only_candidates.json"
    write_once(path,result)
    write_once(OUT/"PRE_SCORE_LOCK.json",{"predictions_sha256":sha(path),"protocol_sha256":sha(OUT/"PROTOCOL.md"),
        "code_sha256":sha(Path(__file__)),"personal_truth_loaded":False,"sensor_truth_loaded":False,
        "selection":{"combined_side_f1_must_improve":True,"max_drop":REGRESSION_LIMIT,
                     "groups":["Twente participant","Twente participant and foot","personal video","personal video and foot"]}})
    print(f"Locked video-only candidates for {len(result)} inputs",flush=True)


def pair_records(truth, pred, tolerance, side_aware):
    if not truth or not pred:
        return []
    distance = abs(np.asarray([t[0] for t in truth])[:,None]-np.asarray([p[0] for p in pred])[None,:])
    eligible = distance<=tolerance+1e-9
    if side_aware:
        eligible &= np.asarray([t[1] for t in truth])[:,None]==np.asarray([p[1] for p in pred])[None,:]
    row,col = linear_sum_assignment(np.where(eligible,distance,1000.))
    return [(truth[i],pred[j]) for i,j in zip(row,col) if eligible[i,j]]


def result_counts(truth, pred, tolerance):
    blind = pair_records(truth,pred,tolerance,False)
    sided = pair_records(truth,pred,tolerance,True)
    def row(which):
        gr=[q for q in truth if which=="both" or q[1]==which]
        pr=[q for q in pred if which=="both" or q[1]==which]
        b=[(x,y) for x,y in blind if which=="both" or x[1]==which]
        return dict(truth=len(gr),predictions=len(pr),timing_tp=len(b),
                    correct_side=sum(x[1]==y[1] for x,y in b),
                    side_tp=sum(which=="both" or x[1]==which for x,y in sided))
    return [(s,row(s)) for s in (*SIDES,"both")]


def score():
    path = OUT/"video_only_candidates.json"
    lock = json.loads((OUT/"PRE_SCORE_LOCK.json").read_text())
    assert lock["predictions_sha256"]==sha(path) and lock["protocol_sha256"]==sha(OUT/"PROTOCOL.md")
    assert lock["code_sha256"]==sha(Path(__file__))
    personal_truth={(x["video"],x["side"]):x for x in json.loads(TRUTH.read_text())["truth"]}
    receipt=json.loads((PRIVATE/"a_original_path_run/a_scoring_started.json").read_text())
    assert receipt["truth_sha256"]==sha(TRUTH)
    rows = []
    axes = {(t.subject,int(t.run)):t for t in trial_inputs().itertuples(index=False)}
    for r in json.loads(path.read_text()):
        key = r["subject"],r["trial"]
        twente = key in axes
        if twente:
            t = axes[key]
            time = pd.read_csv(pose_path(t),usecols=["source_time_s"]).source_time_s.to_numpy()
            sensor=loadmat(sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
            audit,*_ = duration_rule(sensor)
            offset = t.archived_sync_ms/1000
            valid = ~between(time+offset,audit.excluded)
            force = truth_seconds(audit,time,offset,True)
            truth = [(x,s) for s,v in force.items() for x in v]
            tolerance = 1/33
        else:
            assert key[0] in ("test2","test3") and key[1]==0
            last = 450 if key[0]=="test2" else 451
            time = np.arange(1,r["frames"]+1)
            tolerance = 1.
            truth = [(x,s) for s in SIDES for x in personal_truth[key[0],s]["contacts"]]
        for method in ("a","a2","diagnostic_a_corrected"):
            if method not in r:
                continue
            pred = [(time[i],s) for s in SIDES for i in r[method][s]
                    if (valid[i] if twente else time[i]<=last and not any(
                        a<=time[i]<=b for a,b in personal_truth[key[0],s]["ignore_intervals"]))]
            for foot,counts in result_counts(truth,pred,tolerance):
                rows.append(dict(dataset=r["dataset"],subject=key[0],trial=key[1],method=method,side=foot,**counts))
        if twente:
            print("Scored Twente development",*key,flush=True)
    table = pd.DataFrame(rows)
    cols = ["truth","predictions","timing_tp","correct_side","side_tp"]
    def metrics(d):
        d = d.copy()
        d["timing_f1"] = np.where(d.side=="both",2*d.timing_tp/(d.truth+d.predictions),np.nan)
        d["timing_recall"] = d.timing_tp/d.truth
        d["side_assignment_accuracy"] = d.correct_side/d.timing_tp
        d["side_f1"] = 2*d.side_tp/(d.truth+d.predictions)
        return d
    detail = metrics(table.groupby(["dataset","subject","method","side"],as_index=False)[cols].sum())
    aggregate = metrics(table.groupby(["dataset","method","side"],as_index=False)[cols].sum())
    overall = metrics(table[table.method.isin(["a","a2"])].groupby(["method","side"],as_index=False)[cols].sum())
    # Reproduce the official comparison denominators before applying the gate.
    check = detail[(detail.method=="a")&(detail.side=="both")].set_index("subject")
    assert (check.loc["test2","side_tp"],check.loc["test3","side_tp"])==(39,22)
    assert abs(aggregate.query("dataset == 'Twente development' and method == 'a' and side == 'both'").side_f1.iloc[0]-.3877715205)<1e-8
    delta = detail[detail.method.isin(["a","a2"])].pivot(index=["dataset","subject","side"],columns="method",values="side_f1").reset_index()
    delta["delta_f1"] = delta.a2-delta.a
    bad = delta[delta.delta_f1<-REGRESSION_LIMIT-1e-12]
    total = overall[overall.side=="both"].set_index("method").side_f1
    accepted = bool(total.a2>total.a and bad.empty)
    for name,data in (("by_participant_video_and_foot.csv",detail),("by_dataset_and_foot.csv",aggregate),
                      ("combined.csv",overall),("f1_changes.csv",delta)):
        data.to_csv(OUT/name,index=False)
    write_once(OUT/"DECISION.json",{"accepted":accepted,"combined":{k:float(total[k]) for k in ("a","a2")},
        "regressions_beyond_limit":json.loads(bad.to_json(orient="records")),
        "official_original_score":.7349397590361446,"no_twente_test_access":True})
    print(aggregate[aggregate.side=="both"].round(4).to_string(index=False),flush=True)
    print("Combined",total.to_dict(),"accepted",accepted,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["predict","score"])
    {"predict":predictions,"score":score}[parser.parse_args().stage]()
