"""Reproduce the frozen development-only runs and inspect timing and model errors."""
from __future__ import annotations

import json

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_twente_abc_audited as abc
from audit_twente_candidate_gap import OUT as TIMING

OUT = abc.riglet.EXPERIMENT / "reports/twente_blind_and_abc_diagnostics_v1"
WAVE = abc.riglet.EXPERIMENT / "reports/twente_waveform_drift_equal_window_v1"
ANSWERS = ([7], [6], [1], [8], [8], [8], [4], [1], [8], [7], [], [7, 8],
           [5], [4], [4], [5], [5], [2], [4], [5], [4])
PAIR_RADIUS = 6
EPS = 1e-9
NAMES = ("A", "B", "C")


def alignment(trial, data, pose):
    # Reconstruct static patch inputs for sampled rows via independent AVI seeks.
    source = pose.source_frame_index.to_numpy()
    cap = cv2.VideoCapture(str(abc.avi_path(trial)))
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    hip = np.mean([abc.fill(pose, [f"{s}_hip_x", f"{s}_hip_y"])*[w,h] for s in abc.SIDES], axis=0)
    shoulder = np.mean([abc.fill(pose, [f"{s}_shoulder_x", f"{s}_shoulder_y"])*[w,h] for s in abc.SIDES], axis=0)
    scale = np.maximum(40, np.linalg.norm(shoulder-hip,axis=1))
    direction = int(np.sign(np.median(abc.fill(pose,["nose_x"])[:,0]*w-hip[:,0])) or 1)
    patches, geometry, indexes, origins = [], [], [], []
    truth = np.concatenate(list(data.truth.values()))
    reference = int(np.abs(data.time-np.median(truth)).argmin())
    try:
        for i in [0, len(source)//3, reference, len(source)-1]:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,int(source[i])):
                raise RuntimeError("Independent AVI seek failed")
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("Independent AVI decode failed")
            indexes.append(int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1 == source[i])
            origins.append(cap.get(cv2.CAP_PROP_POS_MSEC)-1000*data.time[i])
            for j,side in enumerate(abc.SIDES):
                cols = [f"{side}_{joint}_{ax}" for joint in ("heel","foot_index") for ax in ("x","y")]
                points = abc.fill(pose,cols)[i].reshape(2,2)*[w,h]
                if not np.isfinite(points).all():
                    continue
                expected = (points-hip[i])/scale[i]*[direction,1]
                geometry.append(np.max(abs(expected.ravel()-data.inputs[i,j,20:24])))
                x,y = points.mean(axis=0)+[0,.04*scale[i]]
                rx,ry = .27*scale[i],.23*scale[i]
                l,r = np.clip(np.rint([x-rx,x+rx]).astype(int),0,int(w))
                t,b = np.clip(np.rint([y-ry,y+ry]).astype(int),0,int(h))
                patch = np.zeros((8,12))
                if r-l>=8 and b-t>=8:
                    grey = cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
                    patch = cv2.resize(grey,(12,8),interpolation=cv2.INTER_AREA).astype(np.float32)
                    if direction<0:
                        patch = patch[:,::-1]
                    patch = (patch-patch.mean())/max(patch.std(),12)
                patches.append(np.max(abs(patch.ravel()-data.inputs[i,j,50:146])))
    finally:
        cap.release()
    frames = np.floor(truth*fps+.5).astype(int)
    rows = np.abs(data.time[:,None]-truth).argmin(axis=0)
    return dict(subject=trial.subject,run=trial.run, pose_frames=len(source),fps=fps,
                consecutive_frame_ids=bool(np.all(np.diff(source)==1)),
                pose_index_clock_max_ms=float(max(abs(data.time-source/fps))*1000),
                sampled_seek_indexes_match=all(indexes),patch_checks=len(patches),
                patch_max_abs_diff=max(patches),pose_coordinates_max_abs_diff=max(geometry),
                sampled_pts_origin_ms=float(np.median(origins)),sampled_pts_origin_span_ms=float(np.ptp(origins)),
                force_labels=len(truth),force_nearest_frame_index_matches=bool(np.array_equal(source[rows],frames)),
                nearest_labels_valid=bool(data.valid[rows].all()),
                force_to_nearest_frame_max_ms=float(max(abs(data.time[rows]-truth))*1000),
                force_to_ceil_frame_min_ms=float(np.min(np.ceil(truth*fps-EPS)/fps-truth)*1000),
                force_to_ceil_frame_max_ms=float(np.max(np.ceil(truth*fps-EPS)/fps-truth)*1000))


def matching(data, predictions):
    """Match at most one event per side inside a broader diagnostic window."""
    records = []
    for side in abc.SIDES:
        truth, guess = data.truth[side], data.time[predictions[side]]
        gap = (guess[:,None]-truth[None,:])*abc.FPS
        distance = np.abs(gap)
        allowed = distance<=PAIR_RADIUS+EPS
        r,c = linear_sum_assignment(np.where(allowed,distance,1000.))
        matches = {j: i for i,j in zip(r,c) if allowed[i,j]}
        for j,label in enumerate(truth):
            i = matches.get(j)
            if i is None:
                records.append((side,label,None,None))
            else:
                ref = int(np.floor(label*abc.FPS+.5))
                observed = int(round(guess[i]*abc.FPS))
                records.append((side,label,observed-ref,(guess[i]-label)*1000))
        records.extend((side,None,None,None) for i in range(len(guess)) if i not in matches.values())
    return records


def restricted_b(data, probs, threshold, spacing):
    found = {}
    for j,side in enumerate(abc.SIDES):
        keep = []
        by_anchor = {int(i):float(probs[w,j].max()) for i,w in zip(data.candidates[side],abc.windows(data,side))}
        for i in sorted(by_anchor,key=lambda k:(-by_anchor[k],k)):
            if by_anchor[i]>=threshold and all(abs(i-other)>=spacing for other in keep):
                keep.append(i)
        found[side] = np.array(sorted(keep),dtype=int)
    return found


def overfit_diagnostic(fit_subjects):
    # Choose one pre-defined eligible window from the first trial of each subject.
    # No score, prediction, or held-out participant is used for sample selection.
    blocks, targets, sample = [], [], []
    for subject in fit_subjects[:4]:
        trial = abc.PREPARED[subject][0]
        side = "left"
        values = trial.truth[side]
        order = sorted(range(len(values)),key=lambda k:abs(k-(len(values)-1)/2))
        for k in order:
            frame = int(np.abs(trial.time-values[k]).argmin())
            ix = np.arange(frame-5,frame+6)
            if ix.min()<0 or ix.max()>=len(trial.time) or not trial.valid[ix].all():
                continue
            if not any(frame in w for w in abc.windows(trial,side)):
                continue
            y = (ix==frame).astype(int)
            blocks.append(trial.inputs[ix,0]);targets.append(y)
            sample.append((subject,trial.run,frame,values[k],trial.time[ix]))
            break
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.20,class_weight="balanced",solver="liblinear",max_iter=1000,random_state=20261127))
    model.fit(np.concatenate(blocks),np.concatenate(targets))
    result = []
    for x, info in zip(blocks,sample):
        p = model.predict_proba(x)[:,1]
        subject,run,frame,truth,times = info
        winner = int(np.argmax(p))
        result.append(dict(subject=subject,run=run,frames=len(p),top_frame_error=winner-5,
                           top_error_ms=(times[winner]-truth)*1000,
                           score_on_label=p[5],highest_negative=np.max(np.delete(p,5))))
    return pd.DataFrame(result)


def anchor_diagnostic(data, probabilities, config, a, b):
    frozen = restricted_b(data,probabilities,*config)
    rows = []
    for mode,prediction in (("A",a),("B",b),("B_at_anchor_keep_B_gates",frozen)):
        tp,fp,fn = abc.score(data,prediction)
        rows.append(dict(subject=data.subject,run=data.run,mode=mode,tp=tp,fp=fp,fn=fn,
                         vs_a_same_frames=all(np.array_equal(a[s],prediction[s]) for s in abc.SIDES),
                         removed_from_a=sum(len(set(a[s])-set(prediction[s])) for s in abc.SIDES),
                         added_to_a=sum(len(set(prediction[s])-set(a[s])) for s in abc.SIDES)))
    return rows


def blind_comparison(keys, axes, prepared, matched, audits):
    periods = pd.read_csv(WAVE/"trial_joint_sync_and_drift.csv").set_index(["subject","run"])
    joints = pd.read_csv(WAVE/"joint_waveform_lags.csv").query("window == 'whole' and joint == 'heel'").set_index(["subject","run"])
    rows, window_checks = [], []
    for key,selections in zip(keys.itertuples(index=False),ANSWERS):
        identifier = (key.subject,key.run)
        trial = axes[identifier]
        data = prepared[identifier]
        audit = audits[identifier]
        aligned = trial.archived_sync_ms/1000
        visible_start = key.first_source_frame/key.fps+aligned
        visible_end = key.last_source_frame/key.fps+aligned
        visible_notes = [n for n in audit.notes if visible_start<=n["at"]<=visible_end]
        window_checks.append(dict(clip=key.clip,
            repaired_in_display_window=sum(n["kind"].startswith("restored") for n in visible_notes),
            false_belt_labels_removed_in_display_window=sum(n["kind"].startswith("removed") for n in visible_notes),
            exclusion_mask_overlaps_display_window=any(lo<=visible_end and hi>=visible_start for lo,hi in audit.excluded)))
        original = key.force_ic_video_s+aligned
        original_sample = int(round(original*audit.rate))
        legacy = {c.start for c in audit.original[key.side]}
        if original_sample not in legacy or abs(original-original_sample/audit.rate)>.00001:
            raise RuntimeError(f"Cannot tie {key.clip} to its original pulse")
        # Same physical rising edge only. Never substitute the next stride.
        retain = [c for c in audit.reconciled[key.side] if abs(c.start-original_sample)/audit.rate<=.025]
        if len(retain)>1:
            raise RuntimeError(f"Ambiguous identity of underlying pulse in {key.clip}")
        if abc.between(np.array([original]),audit.excluded)[0]:
            retain=[];status="excluded_unresolved"
        elif not retain:
            status="removed_false_belt_assignment"
        else:
            status="unchanged" if retain[0].start==original_sample else "onset_changed"
        lag = periods.loc[identifier]; heel = joints.loc[identifier]
        ref = retain[0].start/audit.rate-aligned if retain else None
        eligible = ref is not None and np.any(abs(data.truth[key.side]-ref)<EPS)
        nearest = np.floor(ref*key.fps+.5)-key.first_source_frame+1 if ref is not None else None
        first_after = np.ceil(ref*key.fps-EPS)-key.first_source_frame+1 if ref is not None else None
        match_by_method = {}
        for model in NAMES:
            hit = next((v for side,label,*v in matched[identifier,model] if eligible and side==key.side and label is not None and abs(label-ref)<EPS),[None,None])
            match_by_method[f"{model}_error_frames"],match_by_method[f"{model}_error_ms"] = hit
        for pick in selections or [None]:
            score = pick is not None and ref is not None
            rows.append(dict(clip=key.clip,subject=key.subject,run=key.run,side=key.side,
                 read_f=pick,at_window_start=key.clip in ("T03","T08"),audit_status=status,
                 mark_nearest_f=nearest,mark_first_at_or_after_f=first_after,abc_eligible=eligible,
                 read_minus_nearest_frames=pick-nearest if score else None,
                 read_minus_at_or_after_frames=pick-first_after if score else None,
                 read_minus_force_ms=((key.first_source_frame+pick-1)/key.fps-ref)*1000 if score else None,
                 video_minus_marker_trial_median_ms=lag.median_whole_lag_ms,
                 usable_joints=lag.credible_full_joints,trial_joint_agreement=lag.joint_agreement,
                 heel_lag_ms=heel.lag_ms,heel_r=heel.correlation,heel_lag_usable=heel.usable,
                 **match_by_method))
    return pd.DataFrame(rows), pd.DataFrame(window_checks)


def blind_counts(table):
    rows, force_clock = [], []
    for scheme in ("nearest","at_or_after"):
        field=f"read_minus_{scheme}_frames"
        for keep_start in (True,False):
            for t12 in (7,8):
                t = table[(table["clip"].ne("T12")|table.read_f.eq(t12)) & (keep_start|~table.at_window_start)].dropna(subset=[field])
                rows.append(dict(reference=scheme,include_start=keep_start,t12_f=t12,answered=len(t),
                                 exact=int(t[field].eq(0).sum()),within_1=int(t[field].abs().le(1).sum()),
                                 within_3=int(t[field].abs().le(3).sum())))
                if scheme=="nearest":
                    tolerance = 1000/abc.FPS
                    error = t.read_minus_force_ms.abs()
                    force_clock.append(dict(include_start=keep_start,t12_f=t12,answered=len(t),
                        human_within_one_frame=int(error.le(tolerance).sum()),
                        human_within_three_frames=int(error.le(3*tolerance).sum()),
                        human_early_ms=int(t.read_minus_force_ms.lt(0).sum()),
                        **{m+"_within_one_frame":int(t[m+"_error_ms"].abs().le(tolerance).sum()) for m in NAMES}))
    return pd.DataFrame(rows), pd.DataFrame(force_clock)


def distributions(events):
    palette = {"A":"#305682","B":"#bb592f","C":"#298466"}
    summaries=[]
    fig,axes = plt.subplots(4,2,figsize=(11,11),sharex=True,layout="constrained")
    for (subject, group),ax in zip(events.groupby("subject"),axes.flat):
        for j,name in enumerate(NAMES):
            g = group[group.method==name]
            e = g.error_frames.dropna()
            freq = e.value_counts()
            frames = np.arange(-PAIR_RADIUS,PAIR_RADIUS+1)
            ax.bar(frames+(j-1)*.24,[freq.get(k,0) for k in frames],width=.23,color=palette[name],label=name)
            summaries.append(dict(subject=subject,method=name,matched=len(e),
                 unmatched_labels=int(g.status.eq("unmatched_label").sum()),
                 unpaired_predictions=int(g.status.eq("unpaired_prediction").sum()),
                 median_signed_frames=e.median(),q10_frames=e.quantile(.1),q90_frames=e.quantile(.9),
                 median_signed_ms=g.error_ms.median()))
        ax.axvspan(-1.45,1.45,color="#888888",alpha=.09)
        ax.axvline(0,color="#808080",lw=.5)
        ax.set_title(subject)
        ax.set_xticks(range(-6,7))
    axes[-1,-1].axis("off")
    axes[0,0].legend(frameon=False,ncol=3)
    fig.supxlabel("Predicted frame − nearest force frame (negative is early)")
    fig.supylabel("Matched contacts")
    fig.suptitle("Twente development · signed Landing timing error · pairing ±6 frames")
    fig.savefig(OUT/"abc_signed_error_distributions.png",dpi=150)
    plt.close(fig)
    return pd.DataFrame(summaries)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    freeze = json.loads((abc.ARTIFACTS/"FREEZE.json").read_text())
    if freeze["audit_sha256"]!=abc.riglet.sha256(abc.AUDIT_OUT/"AUDIT_SUMMARY.json"):
        raise RuntimeError("The frozen audit and the current audit differ")
    trials = {(r.subject,r.run):r for r in abc.trial_inputs().itertuples(index=False)}
    keys = pd.read_csv(TIMING/"blind_answer_key_for_later_comparison.csv").sort_values("clip")
    assert keys["clip"].tolist()==[f"T{i:02d}" for i in range(1,22)]
    assert set(zip(keys.subject,keys.run))==trials.keys()
    prepared, audited, checks = {},{},[]
    for ix,t in trials.items():
        data = abc.prepare(t)
        prepared[ix] = data
        abc.PREPARED.setdefault(t.subject,[]).append(data)
        sensor = loadmat(abc.sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        audited[ix] = abc.duration_rule(sensor)[0]
        checks.append(alignment(t,data,pd.read_csv(abc.pose_path(t))))
    pd.DataFrame(checks).to_csv(OUT/"frame_alignment_checks.csv",index=False)
    predictions = {(key,"A"):t.candidates for key,t in prepared.items()}
    folds, shifts = [],[]
    for f in freeze["fits"]:
        name = f["method"]
        fit_subjects = tuple(f["fit_subjects"])
        config = (f["threshold"],f["minimum_distance_in_frames"])
        external = isinstance(f["held_out"],list)
        hold = f["held_out"] if external else [f["held_out"]]
        assert not (set(hold)|abc.FOCUS).intersection(fit_subjects)
        if external:
            artifact = abc.ARTIFACTS/f"{name}_trained_on_five.joblib"
            if abc.riglet.sha256(artifact)!=f["artifact_sha256"]:
                raise RuntimeError("The frozen model hash differs")
            model = joblib.load(artifact)
        else:
            model = abc.fit(fit_subjects,name)
        fit_data = [t for s in fit_subjects for t in abc.PREPARED[s]]
        val_data = [t for s in hold for t in abc.PREPARED[s]]
        train = abc.metrics(abc.totals(fit_data,[abc.prob(model,t) for t in fit_data],name,config))
        val = abc.metrics(abc.totals(val_data,[abc.prob(model,t) for t in val_data],name,config))
        folds.append(dict(held_out="/".join(hold),fit_subjects="/".join(fit_subjects),method=name,
                          train_f1=train["f1"],heldout_f1=val["f1"],gap=train["f1"]-val["f1"],
                          train_tp=train["tp"],val_tp=val["tp"],train_fp=train["fp"],val_fp=val["fp"],
                          train_fn=train["fn"],val_fn=val["fn"]))
        for t in val_data:
            probabilities = abc.prob(model,t)
            result = abc.output(t,probabilities,name,*config)
            key = (t.subject,t.run)
            predictions[key,name] = result
            if name=="B":
                shifts.extend(anchor_diagnostic(t,probabilities,config,t.candidates,result))
    # Verify every held-out event count reproduces the published result.
    old = pd.read_csv(abc.OUT/"participant_precision_recall_f1.csv").set_index(["subject","model"])
    for (subject,name),row in old.iterrows():
        counts = np.sum([abc.score(t,predictions[(subject,t.run),name]) for t in abc.PREPARED[subject]],axis=0)
        if not np.array_equal(counts,row[["tp","fp","fn"]].to_numpy(dtype=int)):
            raise RuntimeError(f"Frozen-run replication differs: {subject} {name} {counts}")
    matched = {(key,name):matching(prepared[key],p) for (key,name),p in predictions.items()}
    events = pd.DataFrame(dict(subject=key[0],run=key[1],method=name,error_frames=frames,error_ms=ms,
                               status="unpaired_prediction" if label is None else ("unmatched_label" if ms is None else "matched"))
                          for (key,name),group in matched.items() for _,label,frames,ms in group)
    events.to_csv(OUT/"offsets_no_absolute_timestamps.csv",index=False)
    distributions(events).to_csv(OUT/"signed_error_by_participant.csv",index=False)
    results, window_checks = blind_comparison(keys,trials,prepared,matched,audited)
    results.to_csv(OUT/"blind_readings_and_frozen_comparison.csv",index=False)
    window_checks.to_csv(OUT/"blind_audit_changes_within_display_windows.csv",index=False)
    frame_counts, force_clock_counts = blind_counts(results)
    frame_counts.to_csv(OUT/"blind_counts.csv",index=False)
    force_clock_counts.to_csv(OUT/"blind_force_clock_counts.csv",index=False)
    pd.DataFrame(folds).to_csv(OUT/"frozen_fold_train_vs_validation.csv",index=False)
    pd.DataFrame(shifts).to_csv(OUT/"candidate_no_move_ablation.csv",index=False)
    overfit_diagnostic(tuple(sorted(set(abc.PREPARED)-abc.FOCUS))).to_csv(OUT/"four_stride_memorization.csv",index=False)
    print("Reports written; all 21 original participant-method scores reproduced.",flush=True)


if __name__=="__main__":
    main()
