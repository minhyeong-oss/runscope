"""Recover A's per-foot tolerance counts from the frozen residual sequence."""
import numpy as np
import pandas as pd
from circular_baseline import read_candidates
from saved_diagnostic import A21, REPORT, OUT, DEV, SIDES, RUNS, BANDS


def main():
    candidates=read_candidates()
    counts=pd.read_csv(A21/"by_participant_video_and_foot.csv").query("dataset == 'Twente development' and method == 'a'").set_index(["subject","side"])
    events=pd.read_csv(REPORT/"twente_blind_and_abc_diagnostics_v1/offsets_no_absolute_timestamps.csv").query("method == 'A'")
    masks=pd.read_csv(REPORT/"twente_force_label_audit_v1/force_marker_label_audit_by_trial.csv").set_index(["subject","run"])
    out=[]
    for s in DEV:
        raw_totals={foot:sum(len(candidates[s,r]["a"][foot]) for r in RUNS) for foot in SIDES}
        masked_runs=[r for r in RUNS if masks.loc[(s,r),"unresolved_windows"]]
        assert len(masked_runs)<=1
        records={foot:[] for foot in SIDES}
        for r in RUNS:
            # In the archive, extra predictions and matched predictions each use one row.
            # In this subsequence there are exactly as many left rows as scored left candidates.
            pred=events[(events.subject==s)&(events.run==r)&(events.status!="unmatched_label")]
            lengths=[len(candidates[s,r]["a"][f]) for f in SIDES]
            if r in masked_runs:
                lengths=[n-(raw_totals[f]-int(counts.loc[(s,f),"predictions"])) for f,n in zip(SIDES,lengths)]
            assert sum(lengths)==len(pred)
            for foot, v in zip(SIDES,np.split(pred.error_ms.abs().to_numpy(),[lengths[0]])):
                records[foot].extend(v.tolist())
        for foot in SIDES:
            ref=counts.loc[(s,foot)]
            err=np.array(records[foot])
            assert len(err)==ref.predictions
            for k in BANDS:
                hits=int((err<=1000*k/33+1e-6).sum())
                if k==1:
                    assert hits==ref.side_tp
                out.append(dict(subject=s,side=foot,frames=k,tp=hits,truth=int(ref.truth),pred=len(err)))
    table=pd.DataFrame(out)
    check=pd.read_csv(OUT/"a_both_feet_by_subject.csv").query("subject != 'all'").set_index(["subject","frames"])
    summed=table.groupby(["subject","frames"]).sum(numeric_only=True)
    assert summed.tp.equals(check.tp)
    table["f1"]=2*table.tp/(table.truth+table.pred)
    table.to_csv(OUT/"a_by_subject_and_foot.csv",index=False)


if __name__=="__main__":
    main()
