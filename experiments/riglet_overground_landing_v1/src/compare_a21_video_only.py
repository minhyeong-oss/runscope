"""Relabel the frozen A2 candidate timestamps and score the sealed A2.1 variant once."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

import compare_a2_video_only as a2
from landing_reader_protocol import PRIVATE, SIDES, TRUTH, sha, write_once

OLD = PRIVATE / "a2_development_v1"
OUT = PRIVATE / "a21_development_v1"


def relabel(trace, eligible):
    """Retain A2's segment boundaries and scored-candidate set."""
    epoch = 0
    selected = []
    for event in trace:
        if (event["estimated_steps_since_prior"] or 0) > 1:
            epoch += 1
        if event["index"] in eligible:
            selected.append((epoch, event))
    if {e["index"] for _, e in selected} != eligible or len(selected) != len(eligible):
        raise ValueError("The candidate set differs from the locked A2 trace.")

    output = []
    for segment, members in groupby(selected, key=lambda pair: pair[0]):
        events = [item[1] for item in members]
        votes = [SIDES.index(e["anchor"]) ^ (i % 2) for i, e in enumerate(events) if e["anchor"]]
        if votes:
            counts = Counter(votes)
            start = max((0, 1), key=lambda side: (counts[side], side == votes[0]))
            rule = "earliest_anchor_tie" if counts[0] == counts[1] else "anchor_majority"
        else:
            start = SIDES.index(events[0]["side"])
            rule = "first_a2_side_no_anchors"
        output.extend(
            dict(e, side=SIDES[start ^ (i % 2)], segment=segment, start_rule=rule)
            for i, e in enumerate(events)
        )
    return output


def synthetic_examples():
    def check(frames, steps, anchors, old_sides, expected, eligible=None):
        trace = [dict(index=f, side=s, anchor=a, estimated_steps_since_prior=d)
                 for f, d, a, s in zip(frames, steps, anchors, old_sides, strict=True)]
        keep = set(frames) if eligible is None else set(eligible)
        result = relabel(trace, keep)
        actual = [r["side"] for r in result]
        assert [r["index"] for r in result] == [f for f in frames if f in keep]
        assert actual == expected
        assert all(a["segment"] != b["segment"] or a["side"] != b["side"]
                   for a, b in zip(result, result[1:]))
        return dict(frames=frames, anchors=anchors, steps=steps, retained_frames=sorted(keep),
                    assigned=actual, segments=[r["segment"] for r in result],
                    start_rules=list(dict.fromkeys(r["start_rule"] for r in result)))

    l, r = SIDES
    return {
        "anchor_conflict": check([0, 10, 20], [None, 1, 1], [r, r, l], [r, r, l], [l, r, l]),
        "missing_contact_with_long_gap": check([0, 10, 30, 40], [None, 1, 2, 1], [l, r, r, l],
                                                [l, r, r, l], [l, r, r, l]),
        "false_peak_inside_segment": check([0, 10, 15, 20, 30], [None, 1, 1, 1, 1],
                                           [l, r, None, l, r], [l, r, r, l, r], [l, r, l, r, l]),
        "tie": check([0, 10], [None, 1], [r, r], [r, r], [r, l]),
        "no_anchors": check([0, 10, 20], [None, 1, 1], [None, None, None], [r, r, r], [r, l, r]),
        "existing_mask_kept": check([0, 10, 20, 30], [None, 1, 2, 1], [l, r, r, l], [l, r, r, l],
                                    [l, l], eligible=[0, 30]),
    }


def prepare():
    lock = json.loads((OLD / "PRE_SCORE_LOCK.json").read_text())
    source = OLD / "video_only_candidates.json"
    assert lock["predictions_sha256"] == sha(source)
    assert lock["protocol_sha256"] == sha(OLD / "PROTOCOL.md")
    assert lock["code_sha256"] == sha(Path(a2.__file__))
    synthetic = synthetic_examples()
    records = []
    same_run = changed_labels = 0
    for item in json.loads(source.read_text()):
        original = sorted(i for side in SIDES for i in item["a2"][side])
        assert len(set(original)) == len(original)
        trace = relabel(item["assignment_trace"], set(original))
        assert [e["index"] for e in trace] == original
        same_run += sum(a["segment"] == b["segment"] and a["side"] == b["side"]
                        for a, b in zip(trace, trace[1:]))
        changed_labels += sum(e["index"] not in item["a2"][e["side"]] for e in trace)
        records.append(dict(dataset=item["dataset"], subject=item["subject"], trial=item["trial"],
                            frames=item["frames"], a=item["a"], baseline_candidate_count=len(original),
                            a21={side:[e["index"] for e in trace if e["side"] == side] for side in SIDES},
                            relabel_trace=trace))
    assert same_run == 0
    path = OUT / "video_only_a21_candidates.json"
    write_once(path, records)
    write_once(OUT / "synthetic_checks.json", synthetic)
    write_once(OUT / "PRE_SCORE_LOCK.json", dict(
        original_candidates_sha256=sha(source), a21_candidates_sha256=sha(path),
        base_code_sha256=sha(Path(a2.__file__)), code_sha256=sha(Path(__file__)),
        protocol_sha256=sha(OUT / "PROTOCOL.md"), synthetic_sha256=sha(OUT / "synthetic_checks.json"),
        candidate_count=sum(r["baseline_candidate_count"] for r in records), changed_labels=changed_labels,
        same_side_consecutive_within_segment=same_run, truth_read=False,
    ))


def score():
    path = OUT / "video_only_a21_candidates.json"
    lock = json.loads((OUT / "PRE_SCORE_LOCK.json").read_text())
    checks = {
        "original_candidates_sha256": OLD / "video_only_candidates.json",
        "a21_candidates_sha256": path,
        "base_code_sha256": Path(a2.__file__),
        "code_sha256": Path(__file__),
        "protocol_sha256": OUT / "PROTOCOL.md",
        "synthetic_sha256": OUT / "synthetic_checks.json",
    }
    assert all(sha(file) == lock[key] for key, file in checks.items())
    assert lock["same_side_consecutive_within_segment"] == 0
    axes = {(t.subject, int(t.run)): t for t in a2.trial_inputs().itertuples(index=False)}
    receipt = json.loads((PRIVATE / "a_original_path_run/a_scoring_started.json").read_text())
    assert receipt["truth_sha256"] == sha(TRUTH)
    truth_map = {(x["video"], x["side"]): x for x in json.loads(TRUTH.read_text())["truth"]}
    write_once(OUT / "SCORE_STARTED.json", {"candidate_sha256": sha(path), "truth_sha256": sha(TRUTH)})
    rows = []
    for record in json.loads(path.read_text()):
        subject, run = record["subject"], record["trial"]
        if (subject, run) in axes:
            t = axes[subject, run]
            time = pd.read_csv(a2.pose_path(t), usecols=["source_time_s"]).source_time_s.to_numpy()
            sensor = loadmat(a2.sensor_path(t), simplify_cells=True, variable_names=["Datastr"])["Datastr"]
            force, *_ = a2.duration_rule(sensor)
            offset = t.archived_sync_ms / 1000
            mask = a2.between(time + offset, force.excluded)
            truth = [(value, side) for side, values in a2.truth_seconds(force, time, offset, True).items()
                     for value in values]
            admitted = {s:~mask for s in SIDES}
            tolerance = 1 / 33
        else:
            if subject not in ("test2", "test3") or run != 0:
                raise ValueError("Only development data may be scored.")
            time = np.arange(1, record["frames"] + 1)
            last = 450 if subject == "test2" else 451
            admitted = {s: (time <= last) & ~a2.between(time, truth_map[subject, s]["ignore_intervals"])
                        for s in SIDES}
            truth = [(frame, s) for s in SIDES for frame in truth_map[subject, s]["contacts"]]
            tolerance = 1.
        for method in ("a", "a21"):
            events = [(time[i], s) for s in SIDES for i in record[method][s] if admitted[s][i]]
            for foot, counts in a2.result_counts(truth, events, tolerance):
                rows.append(dict(dataset=record["dataset"], subject=subject, method=method, side=foot, **counts))
    raw = pd.DataFrame(rows)
    counts = ["truth", "predictions", "timing_tp", "correct_side", "side_tp"]
    def metrics(groups):
        d = raw.groupby(groups, as_index=False)[counts].sum()
        d["side_f1"] = 2 * d.side_tp / (d.truth + d.predictions)
        d["timing_f1"] = np.where(d.side == "both", 2 * d.timing_tp / (d.truth + d.predictions), np.nan)
        d["side_assignment_accuracy"] = d.correct_side / d.timing_tp
        return d

    by = metrics(["dataset", "subject", "method", "side"])
    ds = metrics(["dataset", "method", "side"])
    totals = metrics(["method", "side"])
    original = pd.read_csv(OLD / "by_participant_video_and_foot.csv")
    a = by[by.method == "a"].sort_values(["dataset", "subject", "side"])
    old_a = original[original.method == "a"].sort_values(["dataset", "subject", "side"])
    assert np.array_equal(a[counts].to_numpy(), old_a[counts].to_numpy())
    changes = by.pivot(index=["dataset", "subject", "side"], columns="method", values="side_f1").reset_index()
    changes["delta_f1"] = changes.a21 - changes.a
    worse = changes[changes.delta_f1 < -a2.REGRESSION_LIMIT - 1e-12]
    cmp = totals[totals.side == "both"].set_index("method").side_f1
    accepted = bool(cmp.a21 > cmp.a and worse.empty)
    for file, table in (("by_participant_video_and_foot.csv", by),("by_dataset_and_foot.csv", ds),
                        ("combined.csv", totals),("f1_changes.csv", changes)):
        table.to_csv(OUT / file, index=False)
    write_once(OUT / "DECISION.json", dict(accepted=accepted, combined=dict(cmp),
               regressions_beyond_limit=json.loads(worse.to_json(orient="records")),
               official_original_score=.7349397590361446, no_twente_test_access=True))
    print(ds[ds.side == "both"].round(4).to_string(index=False), flush=True)
    print("Combined", cmp.to_dict(), "accepted", accepted, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    {"prepare": prepare, "score": score}[parser.parse_args().stage]()
