"""Paired circular-shift reference on eligible Twente development trial/feet."""
import csv
from itertools import islice
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from saved_diagnostic import OUT, ROOT, REPORT, A21, DEV, RUNS, SIDES, BANDS, SEED, REPS


def read_candidates():
    path = A21 / "video_only_a21_candidates.json"
    expected = json.loads((A21/"PRE_SCORE_LOCK.json").read_text())["a21_candidates_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    records = {(r["subject"],r["trial"]): r for r in json.loads(path.read_text())
               if r["dataset"]=="Twente development" and r["subject"] in DEV}
    assert set(records) == {(s,r) for s in DEV for r in RUNS}
    return records


def original_development_prefix(audit):
    # The writer appended all development rows before historical references.
    # Limit the read to the exact archived development row count.
    n = int(audit.original_eligible.sum())
    path = ROOT / "experiments/landing_failure_audit_v1/reports/force_event_failure_audit.csv"
    with path.open(encoding="utf-8-sig") as stream:
        table = pd.DataFrame(list(islice(csv.DictReader(stream), n)))
    assert set(table.split) == {"development_oof"} and set(table.subject) == set(DEV)
    table["run"] = table.run.astype(int)
    counts = table.groupby(["subject","run"]).size()
    assert counts.equals(audit.original_eligible)
    table["time"] = table.force_initial_contact_s.astype(float)-table.sync_offset_s.astype(float)
    return table


def unchanged_truths(audit, candidates):
    labels = original_development_prefix(audit)
    out = {}
    for key, row in audit.iterrows():
        if (row.original_eligible != row.audited_eligible or row.unresolved_windows or
            row.restored_clear_rises or row.removed_clear_belt_assignments):
            continue
        s, run = key
        times = pose_times(s, run, candidates[key]["frames"])
        selected = labels[(labels.subject==s)&(labels.run==run)]
        out[key] = (times, np.ones(len(times),dtype=bool),
                    {side:selected[selected.side==side].time.to_numpy() for side in SIDES})
    return out


def pose_times(subject, run, size):
    assert subject in DEV and run in RUNS
    path = ROOT / "experiments/boundary_regression_v1/artifacts/raw_pose" / f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv"
    times = pd.read_csv(path,usecols=["source_time_s"]).source_time_s.to_numpy()
    assert len(times)==size and np.allclose(np.diff(times),1/33,atol=1e-10,rtol=0)
    return times


def reference(candidates, trials, full):
    # Physical wrap on original frame grid. Condition only on the fixed audit mask;
    # no contact information is used to select rotations. Prediction counts and all
    # cyclic inter-event intervals stay fixed. Sampling includes the identity.
    rng = np.random.default_rng(SEED)
    totals = defaultdict(lambda:[0,0,0,np.zeros(REPS,dtype=int)])
    observed_by_trial = []
    for key in sorted(candidates):
        subject,run = key
        for side in SIDES:
            uniform = rng.random(REPS)
            if key not in trials:
                continue
            times, admitted, truth = trials[key]
            target = truth[side]
            assert np.all(np.diff(target) > 12/33 + 1e-9)
            for method in ("a","a21"):
                index = np.array(candidates[key][method][side],dtype=int)
                index = index[admitted[index]]
                assert len(index)==len(np.unique(index))
                shifts = (index[None,:] + np.arange(len(times))[:,None]) % len(times)
                shifts = shifts[admitted[shifts].all(axis=1)]
                assert np.array_equal(index,shifts[0])
                sample = (uniform*len(shifts)).astype(int)
                # At ±6 or less the eligible true-contact windows do not overlap;
                # count each true contact once, regardless of nearby candidate count.
                distance = (abs(times[shifts][:,:,None]-target[None,None,:]).min(axis=1)
                            if len(index) else np.full((len(shifts),len(target)),np.inf))
                for band in BANDS:
                    tp = (distance <= band/33 + 1e-9).sum(axis=1)
                    observed_by_trial.append(dict(subject=subject,run=run,side=side,model=method,frames=band,
                                                  gt=len(target),pred=len(index),tp=int(tp[0]),eligible_shifts=len(shifts)))
                    for s,foot in ((subject,side),(subject,"both"),("all",side),("all","both")):
                        group = totals[s,foot,method,band]
                        group[0] += len(target)
                        group[1] += len(index)
                        group[2] += tp[0]
                        group[3] += tp[sample]
    rows = []
    for (s,side,m,k),(gt,pred,tp,sim) in totals.items():
        observed = 2*tp/(gt+pred)
        baseline = 2*sim/(gt+pred)
        rows.append(dict(subject=s,side=side,model=m,frames=k,gt=gt,pred=pred,tp=tp,f1=observed,
                         random_mean=baseline.mean(),random_p025=np.quantile(baseline,.025),
                         random_p975=np.quantile(baseline,.975),difference=observed-baseline.mean(),
                         reps=REPS))
    result=pd.DataFrame(rows).sort_values(["subject","side","model","frames"])
    unit=pd.DataFrame(observed_by_trial)
    if full:
        old=pd.read_csv(A21/"by_participant_video_and_foot.csv").query("dataset == 'Twente development'")
        for r in old.itertuples():
            d=result[(result.subject==r.subject)&(result.side==r.side)&(result.model==r.method)&(result.frames==1)].iloc[0]
            assert [d["gt"],d.pred,d.tp] == [r.truth,r.predictions,r.side_tp]
        both=pd.read_csv(OUT/"a_both_feet_by_subject.csv")
        for r in both.itertuples():
            d=result[(result.subject==r.subject)&(result.side=="both")&(result.model=="a")&(result.frames==r.frames)].iloc[0]
            assert [d["gt"],d.pred,d.tp]==[r.truth,r.candidates,r.tp]
    suffix = "" if full else "_unchanged_trials_only"
    result.to_csv(OUT/f"f1_and_circular_baseline{suffix}.csv",index=False)
    unit.to_csv(OUT/f"trial_counts{suffix}.csv",index=False)
    print(len(trials),"trials")
    print(result[(result.subject=="all")&(result.side=="both")].round(4).to_string(index=False))


if __name__=="__main__":
    candidates=read_candidates()
    audit=pd.read_csv(REPORT/"twente_force_label_audit_v1/force_marker_label_audit_by_trial.csv").set_index(["subject","run"])
    reference(candidates,unchanged_truths(audit,candidates),False)
