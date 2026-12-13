"""Read-only analyses of archived Twente development outputs. No model is imported."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
REPORT = ROOT / "experiments/riglet_overground_landing_v1/reports"
A21 = OUT.parent / "a21_development_v1"
DEV = ["Subj05", "Subj06", "Subj07", "Subj08", "Subj09", "Subj10", "Subj12"]
RUNS = [63, 81, 99]
SIDES = ["left", "right"]
BANDS = [1, 2, 4, 6]
SEED = 20261129
REPS = 1000


def compute_b():
    archive = pd.read_csv(REPORT / "twente_blind_and_abc_diagnostics_v1/offsets_no_absolute_timestamps.csv")
    historical = pd.read_csv(REPORT / "twente_audited_abc_loso_v1/participant_precision_recall_f1.csv").set_index(["subject", "model"])
    audited = pd.read_csv(REPORT / "twente_force_label_audit_v1/force_marker_label_audit_by_trial.csv").set_index(["subject","run"])
    counts = []
    wide_a = []
    for subj in DEV:
        for run in RUNS:
            rows = archive[(archive.subject == subj) & (archive.run == run)]
            # Archived matching wrote left then right, one row per sorted label in each
            # foot before extra prediction rows. Removing extras preserves label identity.
            hit = {}
            for name in ("A", "B"):
                model = rows[rows.method == name]
                labels = model[model.status != "unpaired_prediction"]
                assert len(labels) == audited.loc[(subj,run),"audited_eligible"]
                assert np.array_equal(labels.status == "matched", labels.error_ms.notna())
                error = labels.error_ms.abs().to_numpy()
                hit[name] = error <= 1000 / 33 + 1e-6
                if name == "A":
                    for band in [1,2,3,4,5,6]:
                        # The archive paired at ±6 with minimum total distance. Same-foot
                        # eligible contacts are at least 0.45 s apart (over 12 frames).
                        wide_a.append(dict(subject=subj, run=run, frames=band, truth=len(labels),
                                           candidates=int((model.status != "unmatched_label").sum()),
                                           tp=int((error <= band * 1000 / 33 + 1e-6).sum())))
            a, b = hit["A"], hit["B"]
            counts.append(dict(subject=subj, run=run, truth=len(a), retained=int((a&b).sum()),
                               lost=int((a&~b).sum()), recovered=int((~a&b).sum()),
                               missed_by_both=int((~a&~b).sum())))
    out = pd.DataFrame(counts).groupby("subject").sum().drop(columns="run")
    out["A_tp"] = out.retained + out.lost
    out["B_tp"] = out.retained + out.recovered
    for subject in DEV:
        for name in ("A","B"):
            assert out.loc[subject,name+"_tp"] == historical.loc[(subject,name),"tp"]
    out.loc["all"] = out.sum()
    out.to_csv(OUT / "b_transitions_by_subject.csv")
    a = pd.DataFrame(wide_a).groupby(["subject","frames"])[["truth","candidates","tp"]].sum().reset_index()
    pooled = a.groupby("frames")[["truth","candidates","tp"]].sum().reset_index().assign(subject="all")
    a = pd.concat([a, pooled], ignore_index=True)
    a["f1"] = 2*a.tp/(a.truth+a.candidates)
    old = pd.read_csv(REPORT / "twente_force_label_audit_v1/baseline_before_after_by_subject.csv")
    for r in old[old.variant == "after"].itertuples():
        z = a[(a.subject == r.subject)&(a.frames == r.tolerance_frames)].iloc[0]
        assert [z.tp,z.truth,z.candidates] == [r.tp,r.force_contacts,r.candidates]
    a[a.frames.isin(BANDS)].to_csv(OUT / "a_both_feet_by_subject.csv",index=False)
    print(out.to_string())
    print(a[a.subject=="all"].to_string(index=False))


if __name__ == "__main__":
    compute_b()
