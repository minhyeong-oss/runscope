from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import matplotlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, sosfiltfilt

from audit_twente_candidate_gap import OUT as TIMING, clean, mocap_axes, riglet
from audit_twente_video_continuity import FOCUS, FPS, detect, pose_path, score_candidates, sensor_path, trial_inputs

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = riglet.EXPERIMENT / "reports/twente_force_label_audit_v1"
SIDES = ("left", "right")
EXCLUDE_PADDING = 5/FPS


@dataclass(frozen=True)
class Contact:
    start: int
    end: int
    peak: float
    side: str


@dataclass
class Audit:
    rate: float
    original: dict
    reconciled: dict
    excluded: list
    notes: list
    summary: dict = field(default_factory=dict)


def intervals(signal: np.ndarray, threshold: float, side: str) -> list[Contact]:
    edges=np.flatnonzero(np.diff(np.r_[False,signal>threshold,False]))
    return [Contact(int(a),int(b),float(signal[a:b].max()),side) for a,b in zip(edges[::2],edges[1::2])]


def qualifies(event: Contact, rate: float, bw: float) -> bool:
    return .15<=(event.end-event.start)/rate<=.50 and event.peak>=.5*bw


def between(times: np.ndarray, regions: list[tuple[float,float]]) -> np.ndarray:
    inside=np.zeros(len(times),dtype=bool)
    for low,high in regions:
        inside|=(times>=low)&(times<=high)
    return inside


def foot_markers(sensor: dict) -> tuple[np.ndarray,dict]:
    data,mt,fore,_=mocap_axes(sensor["Marker"],10)
    output={}
    hz=float(sensor["Marker"]["FrameRate"])
    for side,code in zip(SIDES,"LR"):
        signals=np.stack([data[code+key] for key in ("CAL","1MT","5MT") if code+key in data])
        z=signals[:,2]; y=signals[:,1]; floor=np.nanquantile(y,.10,axis=1)
        relative=np.nanmin(y-floor[:,None],axis=0)
        forward=fore*clean(data[code+"CAL"][0]-data["SACR"][0]);indices=find_peaks(forward,distance=round(.36*hz),prominence=.06)[0]
        output[side]=dict(z=z,relative=relative,forward=forward,peaks=mt[indices])
    return mt,output


def seam_bounds(sensor: dict) -> tuple[float,float]:
    # Plate corners are in mm and marker positions are in metres in these files.
    return float(np.max(sensor["Force"]["LeftPlateLocation"][:,2])/1000),float(np.min(sensor["Force"]["RightPlateLocation"][:,2])/1000)


def duration_rule(sensor: dict) -> tuple[Audit, np.ndarray,dict,dict,tuple]:
    rate=float(sensor["Force"]["FrameRate"]);bw=9.81*float(sensor["Info"]["subjMass"])
    mt,feet=foot_markers(sensor); seam=seam_bounds(sensor)
    raw={side: sensor["Force"][side.capitalize()+"ForceData"][:,1] for side in SIDES}
    filtered={side:sosfiltfilt(butter(4,30,fs=rate,output="sos"),raw[side]) for side in SIDES}
    low={side:intervals(filtered[side],20,side) for side in SIDES}
    high={side:[c for c in intervals(filtered[side],40,side) if (c.end-c.start)/rate>=.10 and c.peak>=.30*bw] for side in SIDES}
    original={side:[c for c in low[side] if qualifies(c,rate,bw)] for side in SIDES}
    reconciled={s: list(original[s]) for s in SIDES}; regions=[];notes=[]
    for side in SIDES:
        other=SIDES[1-SIDES.index(side)]
        for pulse in high[side]:
            if not qualifies(pulse,rate,bw) or pulse.peak < .70*bw:
                continue
            surrounding=[c for c in low[side] if c.start<=pulse.start<c.end]
            if len(surrounding)!=1:
                continue
            base=surrounding[0]
            if qualifies(base,rate,bw):
                continue
            # A different threshold may separate a real, sharp load pulse from
            # a low-force tail. Use the measured 20 N onset only if raw data
            # substantiate it near the independently accepted 40 N rise.
            foot_time=np.argmin(abs(mt-(pulse.start/rate+.10)))
            z=feet[side]["z"][:,foot_time]; side_location=np.median(z)
            correct_belt=(side_location<seam[0] if side=="left" else side_location>seam[1])
            within_peak=np.any(abs(feet[side]["peaks"]-base.start/rate)<=.10)
            sample=raw[side][max(0,pulse.start-round(.025*rate)):pulse.start+round(.065*rate)]
            measured_rise=bool(np.convolve((sample>40).astype(int),np.ones(round(.018*rate),dtype=int),mode="valid").max()==round(.018*rate))
            grounded=feet[side]["relative"][foot_time]<.045
            airborne=feet[other]["relative"][foot_time]>.065
            near_start=(pulse.start-base.start)/rate<=.030
            distinct=[x for x in reconciled[side] if abs(x.start-base.start)/rate<.14]
            if distinct:
                continue
            if correct_belt and within_peak and measured_rise and grounded and airborne and near_start:
                repaired=Contact(base.start,pulse.end,pulse.peak,side)
                reconciled[side].append(repaired)
                notes.append(dict(kind="restored_measured_rise_duration_gate",at=base.start/rate,side=side,
                                  old_duration_ms=(base.end-base.start)/rate*1000,high_duration_ms=(pulse.end-pulse.start)/rate*1000))
            elif (within_peak and grounded and correct_belt and measured_rise and airborne
                  and not any(abs(pulse.start-c.start)/rate<.16 for c in original[other])):
                regions.append((pulse.start/rate-EXCLUDE_PADDING,pulse.start/rate+EXCLUDE_PADDING))
                notes.append(dict(kind="unresolved_strong_pulse_without_stable_onset",at=pulse.start/rate,side=side))

    removed=set()
    # A crossing is assigned to a single anatomical supporting foot only if
    # that foot spans the calibrated seam and the other foot remains elevated.
    for l in high["left"]:
        for r in high["right"]:
            a,b=max(l.start,r.start),min(l.end,r.end)
            if b-a<.095*rate or b-a<.45*min(l.end-l.start,r.end-r.start) or abs(l.start-r.start)>.09*rate:
                continue
            window=(mt>=(a+(b-a)*.20)/rate)&(mt<=(b-(b-a)*.20)/rate)
            if window.sum()<4:
                continue
            by_side={"left":l,"right":r}
            heights={s:float(np.nanmedian(feet[s]["relative"][window])) for s in SIDES}
            near=[s for s in SIDES if heights[s]<.042]
            if len(near)==2:
                # Keep genuine bilateral support; simultaneous load alone is not an error.
                continue
            if len(near)==1:
                support=near[0];opposite=SIDES[1-SIDES.index(support)]
                z=feet[support]["z"][:,window]
                straddles=(np.nanmin(z,axis=0)<seam[0]-.003)&(np.nanmax(z,axis=0)>seam[1]+.003)
                early=(mt>=(a/rate+.025))&(mt<=min(b/rate,a/rate+.120))
                early_height=float(np.nanmedian(feet[opposite]["relative"][early])) if early.any() else float("nan")
                # The other foot can descend later in the overlap. Establish its
                # absence at the shared load onset and require clearance over
                # the longer interval as a separate safeguard.
                far=heights[opposite]>.075 or (heights[opposite]>.050 and early_height>.100)
                own=[c for c in reconciled[support] if c.start<=by_side[support].start<c.end]
                extra=[c for c in reconciled[opposite] if c.start<=by_side[opposite].start<c.end]
                if far and np.mean(straddles)>=.55 and len(own)==1 and len(extra)==1 and abs(own[0].start-extra[0].start)/rate<=.05:
                    removed.add(extra[0]);notes.append(dict(kind="removed_false_belt_assignment",at=extra[0].start/rate,side=opposite,
                                                          support=support,left_height_m=heights["left"],right_height_m=heights["right"]))
                    continue
            # Only sustained high loading plus disagreement from the foot
            # markers triggers exclusion. Short force overlap remains a flag.
            events=[c for c in original["left"]+original["right"] if c.start<max(l.end,r.end) and c.end>min(l.start,r.start)]
            if len(events)>=2 and (len(near)==0 or (len(near)==1 and max(heights.values())>.050)):
                starts=[c.start/rate for c in events]
                regions.append((min(starts)-EXCLUDE_PADDING,max(starts)+EXCLUDE_PADDING))
                notes.append(dict(kind="unresolved_bilateral_force_assignment",at=min(starts)))

    for side in SIDES:
        reconciled[side]=sorted([c for c in reconciled[side] if c not in removed],key=lambda c:c.start)
    return Audit(rate,original,reconciled,regions,notes),mt,feet,raw,filtered


def stats(audit: Audit, period: dict, filtered: dict, start_s: float, end_s: float, after: bool) -> tuple[dict,dict]:
    rate=audit.rate
    contacts=audit.reconciled if after else audit.original
    local={s:[c for c in contacts[s] if start_s<=c.start/rate<=end_s and (not after or not between(np.array([c.start/rate]),audit.excluded)[0])] for s in SIDES}
    intervals_ms=[];stance=[];height_gap=[];abnormal=0
    for side in SIDES:
        current=np.array([c.start/rate for c in local[side]]);delta=np.diff(current)
        cadence=np.median(delta) if len(delta) else np.nan
        abnormal+=int(((delta<.65*cadence)|(delta>1.45*cadence)).sum())
        intervals_ms.extend(delta*1000)
        stance.extend((c.end-c.start)/rate*1000 for c in local[side])
        for value in current:
            peaks=period[side]["peaks"]
            if len(peaks):
                height_gap.append(float((value-peaks[np.argmin(abs(peaks-value))])*1000))
    all_contacts=sorted([(c.start,c.side) for s in SIDES for c in local[s]])
    order=[s for _,s in all_contacts];dupes=sum(a==b for a,b in zip(order,order[1:]))
    il,ir=0,0;overlaps=[];l,r=local["left"],local["right"]
    while il<len(l) and ir<len(r):
        a,b=l[il],r[ir];samples=min(a.end,b.end)-max(a.start,b.start)
        if samples>0:overlaps.append(samples/rate*1000)
        if a.end<b.end:il+=1
        else:ir+=1
    q=lambda a,k: float(np.quantile(a,k)) if len(a) else None
    out={"all_contacts":len(all_contacts),"left_contacts":len(l),"right_contacts":len(r),"same_foot_spacing_outliers":abnormal,
         "consecutive_same_side_contacts":dupes,"duration_outside_150_500_ms":sum(not 150<=x<=500 for x in stance),
         "bilateral_overlap_gt_60ms":sum(x>60 for x in overlaps),"overlap_max_ms":max(overlaps,default=0),
         "abs_heel_peak_to_force_gt_80ms":sum(abs(x)>80 for x in height_gap)}
    for name,values in (("spacing",intervals_ms),("stance",stance),("heel_peak_to_force",height_gap)):
        for k,p in (("p10",.1),("median",.5),("p90",.9)):
            out[f"{name}_{k}_ms"]=q(values,p)
    return out,local


def truth_seconds(audit: Audit,time: np.ndarray,offset: float,after: bool) -> dict:
    truth={}; contacts=audit.reconciled if after else audit.original
    for side in SIDES:
        values=np.asarray([c.start/audit.rate-offset for c in contacts[side]],dtype=float)
        # Preserve the prior scoring definition for complete same-foot strides.
        d=np.diff(values);ok=(d>=.45)&(d<=1.20)&(values[:-1]>=time[0])&(values[1:]<=time[-1])
        picked=values[:-1][ok]
        if after:picked=picked[~between(picked+offset,audit.excluded)]
        truth[side]=picked
    return truth


def blind_regions(subject: str,run: int,offset: float) -> list:
    # Read only the image-window metadata. No landing reference column is read.
    fields=["subject","run","first_source_frame","last_source_frame","fps"]
    table=pd.read_csv(TIMING/"blind_answer_key_for_later_comparison.csv",usecols=fields)
    return [((r.first_source_frame-1)/r.fps+offset,(r.last_source_frame+1)/r.fps+offset)
            for r in table[(table.subject==subject)&(table.run==run)].itertuples(index=False)]


def plot_anomalies(t,metadata,mt,feet,raw,filtered,sensors) -> int:
    required={63:"restored_measured_rise_duration_gate",81:"removed_false_belt_assignment"}
    if t.subject!="Subj09" or t.run not in required: return 0
    # Select from sensor-only repairs by the anomaly durations previously observed.
    hits=[n for n in metadata.notes if n["kind"]==required[t.run] and n.get("side")=="right" and 10<=n["at"]<=22]
    if not hits:return 0
    if t.run==63:
        note=min(hits,key=lambda n:abs(n.get("old_duration_ms",0)-572))
    else:
        note=min(hits,key=lambda n:abs(n.get("right_height_m",0)-.25))
    loc=note["at"]; hidden=blind_regions(t.subject,t.run,t.archived_sync_ms/1000)
    if between(np.array([loc]),hidden)[0]:
        return 0
    # Use a local plotting origin unrelated to the contact time displayed.
    origin=loc-.34; low,high=origin,loc+.58; time=np.arange(len(raw["left"]))/metadata.rate
    force_window=(time>=low)&(time<=high);marker_window=(mt>=low)&(mt<=high)
    fig,(a,b,c)=plt.subplots(3,1,figsize=(11.4,6.7),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[2,1.35,1]})
    colors={"left":"#147e89","right":"#b54b65"}
    for s in SIDES:
        tf=time[force_window];rf=raw[s][force_window].copy();ff=filtered[s][force_window].copy();rf[between(tf,hidden)]=np.nan;ff[between(tf,hidden)]=np.nan
        a.plot((tf-origin)*1000,rf,color=colors[s],alpha=.42,linewidth=.7,label=f"{s} stored vertical force (2048 Hz)")
        a.plot((tf-origin)*1000,ff,color=colors[s],linewidth=1,label=f"{s} 30 Hz filter")
        m=mt[marker_window]
        for j,z in enumerate(feet[s]["z"]):
            zv=z[marker_window].copy();zv[between(m,hidden)]=np.nan
            b.plot((m-origin)*1000,zv*1000,color=colors[s],alpha=1 if j==0 else .35,label=f"{s} heel and forefoot" if j==0 else None)
        for y,name,events in ((0,"legacy",metadata.original[s]),(1,"audited",metadata.reconciled[s])):
            local=np.array([e.start/metadata.rate for e in events if low<=e.start/metadata.rate<=high]); local=local[~between(local,hidden)]
            c.scatter((local-origin)*1000,np.full(len(local),y+(.10 if s=="right" else -.10)),marker="|",linewidths=2,s=150,color=colors[s])
    a.axhline(20,color="#777777",linewidth=.85,linestyle="--");a.axhline(40,color="#aaaaaa",linewidth=.85,linestyle=":")
    a.set_ylabel("Vertical force (N)");a.legend(loc="upper right",ncol=2,fontsize=7)
    lower,upper=seam_bounds(sensors); b.axhspan(lower*1000,upper*1000,color="#999999",alpha=.4,label="split-belt seam")
    b.set_ylabel("Lateral marker Z (mm)");b.legend(loc="upper right",fontsize=8)
    c.set_yticks([0,1],["Legacy labels","Audited labels"]);c.set_ylim(-.35,1.35)
    c.set_xlabel("Relative time within the plotted window (ms)")
    for lo,hi in hidden:
        if hi>=low and lo<=high:
            for ax in (a,b,c):ax.axvspan(max(lo,low)*1000-origin*1000,min(hi,high)*1000-origin*1000,color="#888888",alpha=.22)
    c.set_xlim(0,(high-origin)*1000)
    fig.suptitle(f"Twente Subj09 · {t.speed_m_s:.2f} m/s · {'duration gate' if t.run==63 else 'split-belt loading'}")
    fig.savefig(OUT/f"Subj09_run{t.run}_force_marker_audit.png",dpi=155);plt.close(fig)
    return 1


def audit_all() -> dict:
    OUT.mkdir(parents=True,exist_ok=True)
    evidence=[];comparisons=[];plots=0
    for t in trial_inputs().itertuples(index=False):
        sensor=loadmat(sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        result,mt,feet,raw,filtered=duration_rule(sensor)
        time=np.arange(round(10*FPS),round(22*FPS))/FPS;offset=t.archived_sync_ms/1000
        original=truth_seconds(result,time,offset,False);cleaned=truth_seconds(result,time,offset,True)
        excluded_old=sum(int(between(x+offset,result.excluded).sum()) for x in original.values())
        event_notes=[n for n in result.notes if time[0]+offset<=n["at"]<=time[-1]+offset]
        evidence.append(dict(subject=t.subject,run=t.run,original_eligible=sum(map(len,original.values())),audited_eligible=sum(map(len,cleaned.values())),
                             unresolved_excluded_old_events=excluded_old,restored_clear_rises=sum(n["kind"].startswith("restored") for n in event_notes),
                             removed_clear_belt_assignments=sum(n["kind"].startswith("removed") for n in event_notes),
                             unresolved_windows=sum(n["kind"].startswith("unresolved") for n in event_notes),
                             **{f"full_before_{k}":v for k,v in stats(result,feet,filtered,0,len(raw["left"])/result.rate,False)[0].items()},
                             **{f"full_after_{k}":v for k,v in stats(result,feet,filtered,0,len(raw["left"])/result.rate,True)[0].items()}))
        plots+=plot_anomalies(t,result,mt,feet,raw,filtered,sensor)
    # Rules, repairs and exclusions above used only force and marker samples.
    results=pd.DataFrame(evidence);results.to_csv(OUT/"force_marker_label_audit_by_trial.csv",index=False)
    # Recreate the frozen rules for baseline scoring; no video/pose can alter them.
    for t in trial_inputs().itertuples(index=False):
        sensor=loadmat(sensor_path(t),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        result,*_=duration_rule(sensor);pose=pd.read_csv(pose_path(t)); time=pose.source_time_s.to_numpy();offset=t.archived_sync_ms/1000
        candidates=detect(pose)
        for name,after in (("before",False),("after",True)):
            truth=truth_seconds(result,time,offset,after)
            valid=~between(time+offset,result.excluded) if after else np.ones(len(time),dtype=bool)
            for row in score_candidates(time,candidates,truth,valid,masked=after):
                comparisons.append(dict(subject=t.subject,run=t.run,variant=name,**row))
    comparison=pd.DataFrame(comparisons)
    columns=["candidates","force_contacts","tp","fp","fn"]
    aggregates=comparison.groupby(["subject","variant","tolerance_frames"],as_index=False)[columns].sum()
    overall=comparison.groupby(["variant","tolerance_frames"],as_index=False)[columns].sum()
    for tab in (aggregates,overall):
        tab["precision"]=tab.tp/tab.candidates
        tab["recall"]=tab.tp/tab.force_contacts
        tab["f1"]=2*tab.tp/(tab.candidates+tab.force_contacts)
    aggregates.to_csv(OUT/"baseline_before_after_by_subject.csv",index=False)
    overall.to_csv(OUT/"baseline_before_after_overall.csv",index=False)
    by_subject=results.groupby("subject",as_index=False)[["original_eligible","audited_eligible","unresolved_excluded_old_events","restored_clear_rises","removed_clear_belt_assignments","unresolved_windows"]].sum()
    by_subject["excluded_fraction"]=by_subject.unresolved_excluded_old_events/by_subject.original_eligible
    by_subject.to_csv(OUT/"contact_counts_by_subject.csv",index=False)
    five=by_subject[~by_subject.subject.isin(FOCUS)]
    denom=int(five.original_eligible.sum());excluded=int(five.unresolved_excluded_old_events.sum())
    summary={"training_scope_only":True,"source_rules":"force and markers only; never insert contacts from stride periodicity",
             "five_original_eligible":denom,"five_excluded_unresolved":excluded,"five_exclusion_fraction":excluded/denom,
             "proceed_to_nested_loso":excluded/denom<.05,"figures_written":plots,
             "by_subject":json.loads(by_subject.to_json(orient="records")),"baseline_scores":json.loads(overall.to_json(orient="records"))}
    (OUT/"AUDIT_SUMMARY.json").write_text(json.dumps(summary,indent=2))
    print(by_subject.round(4).to_string(index=False));print(overall.round(4).to_string(index=False));print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__=="__main__":
    audit_all()
