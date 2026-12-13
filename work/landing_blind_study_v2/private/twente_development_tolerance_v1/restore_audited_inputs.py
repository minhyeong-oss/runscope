"""Optional restoration for six changed trials; run only with authorization for saved sensor files."""
import sys
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.io import loadmat

from circular_baseline import pose_times, read_candidates, reference, unchanged_truths
from saved_diagnostic import DEV, ROOT, OUT, REPORT, RUNS, SIDES


def main():
    experiment=REPORT.parent
    freeze=json.loads((experiment/"artifacts/twente_audited_abc_loso_v1/FREEZE.json").read_text())
    assert hashlib.sha256((REPORT/"twente_force_label_audit_v1/AUDIT_SUMMARY.json").read_bytes()).hexdigest()==freeze["audit_sha256"]
    sys.path.insert(0,str(experiment/"src"))
    from audit_twente_force_labels import between, duration_rule, truth_seconds
    from audit_twente_video_continuity import sensor_path, trial_inputs

    candidates=read_candidates()
    audit=pd.read_csv(REPORT/"twente_force_label_audit_v1/force_marker_label_audit_by_trial.csv").set_index(["subject","run"])
    trials=unchanged_truths(audit,candidates)
    assert len(trials)==15
    unchanged=set(trials)
    for t in trial_inputs().itertuples(index=False):
        key=(t.subject,int(t.run))
        assert t.subject in DEV and t.run in RUNS
        if key in trials:
            continue
        time=pose_times(*key,candidates[key]["frames"])
        data=loadmat(sensor_path(t),variable_names=["Datastr"],simplify_cells=True)["Datastr"]
        result=duration_rule(data)[0]
        offset=t.archived_sync_ms/1000
        truth=truth_seconds(result,time,offset,True)
        assert sum(map(len,truth.values()))==audit.loc[key,"audited_eligible"]
        trials[key]=(time,~between(time+offset,result.excluded),truth)
    assert len(trials)==21
    reference(candidates,trials,True)
    contacts=[]
    excluded=[]
    for (subject,run),(time,valid,truth) in sorted(trials.items()):
        source="archived_unchanged" if (subject,run) in unchanged else "restored_with_frozen_audit"
        for side in SIDES:
            for onset in truth[side]:
                contacts.append(dict(subject=subject,run=run,side=side,video_clock_s=onset,source=source))
        if not valid.all():
            path=ROOT/"experiments/boundary_regression_v1/artifacts/raw_pose"/f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv"
            source_ids=pd.read_csv(path,usecols=["source_frame_index"]).source_frame_index.to_numpy()
            for i in np.flatnonzero(~valid):
                excluded.append(dict(subject=subject,run=run,window_index_0based=i,source_frame_index=source_ids[i],video_clock_s=time[i]))
    pd.DataFrame(contacts).to_csv(OUT/"private_development_contacts.csv",index=False)
    pd.DataFrame(excluded,columns=["subject","run","window_index_0based","source_frame_index","video_clock_s"]).to_csv(OUT/"private_excluded_frames.csv",index=False)


if __name__=="__main__":
    main()
