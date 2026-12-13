"""Freeze A's dependencies before review and score only against locked visual truth."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sys
from pathlib import Path

from landing_reader_protocol import CONTACT_PROTOCOL, MEDIA, PRIVATE, READER_IDS, ROOT, SIDES, STUDY, TRUTH, masked, pairs, sha, summary, to_ms, write_once, write_table

CODE = Path(__file__).resolve().parent
A_CODE = ROOT/"experiments/boundary_regression_v1/src"
POSE_ASSET = ROOT/"experiments/pose_foot_keypoints_v1/models/pose_landmarker_full.task"
ABC_ARTIFACTS = CODE.parent/"artifacts/twente_audited_abc_loso_v1"
FROZEN = PRIVATE/"detector_freeze.json"
FULL_MEDIA = PRIVATE/"video_manifest.json"
AUXILIARY_TIMING = PRIVATE/"twente_force_comparison/a_auxiliary_timing_offset.json"
RUN_STARTED = PRIVATE/"a_scoring_started.json"
RESULTS = PRIVATE/"a_final_score"


def record():
    files = [
        CODE/"score_frozen_a_on_visual_truth.py",
        CODE/"landing_reader_protocol.py",
        CODE/"audit_twente_video_continuity.py",
        A_CODE/"extract_development_pose.py",
        A_CODE/"train_boundary_regression.py",
        POSE_ASSET,
        ABC_ARTIFACTS/"FREEZE.json",
        ABC_ARTIFACTS/"B_trained_on_five.joblib",
        ABC_ARTIFACTS/"C_trained_on_five.joblib",
        FULL_MEDIA,MEDIA,STUDY/"PROTOCOL.md",CODE/"landing_multi_reader.py",AUXILIARY_TIMING,
    ]
    return dict(files={str(p.relative_to(ROOT)):sha(p) for p in files},
                versions={n:importlib.metadata.version(n) for n in ("av","mediapipe","numpy","pandas","scipy")},
                prominence=.35,minimum_peak_spacing_s=.55,savgol_window_frames=9,savgol_order=2,
                weights={"heel_forward":.62,"heel_down":.25,"toe_down":.13},
                next_same_side_duration_s=[.45,1.20],scored_a=False)


def predict(source, media, expected):
    # Imports and inference occur only after both the truth and dependency guards pass.
    import av
    import mediapipe as mp
    import numpy as np
    import pandas as pd
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    sys.path.insert(0,str(A_CODE))
    from extract_development_pose import LANDMARK_NAMES
    from train_boundary_regression import detect_contacts

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_ASSET)),
        running_mode=vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,
        min_tracking_confidence=.5,output_segmentation_masks=False,
    )
    fps = media["videos"][expected]["average_fps"]
    rows = []
    previous = -1
    with av.open(str(source)) as clip,vision.PoseLandmarker.create_from_options(options) as landmarker:
        stream = clip.streams.video[0]
        for n,frame in enumerate(clip.decode(stream),1):
            if frame.pts!=media["videos"][expected]["ticks"][n-1] or frame.rotation:
                raise ValueError("A's frame presentation differs from the annotation media")
            stamp = max(previous+1,round(to_ms(media,expected,n)))
            previous=stamp
            pic = mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(frame.to_ndarray(format="rgb24")))
            found = landmarker.detect_for_video(pic,stamp)
            row = {f"{name}_{axis}":math.nan for name in LANDMARK_NAMES for axis in ("x","y")}
            row["fps"]=fps
            if found.pose_landmarks:
                for name,point in zip(LANDMARK_NAMES,found.pose_landmarks[0]):
                    row[f"{name}_x"],row[f"{name}_y"]=point.x,point.y
            rows.append(row)
    if len(rows)!=len(media["videos"][expected]["ticks"]):
        raise ValueError("A did not process the same number of frames as the annotation media")
    pose = pd.DataFrame(rows)
    for side in SIDES:
        needed = ["nose_x","left_hip_x","right_hip_x",f"{side}_heel_x",f"{side}_heel_y",f"{side}_hip_y",f"{side}_foot_index_y"]
        if pose[needed].isna().all().any():
            raise ValueError(f"A has no usable pose sequence for {expected}/{side}")
    result = {}
    for side in SIDES:
        peaks,_,_ = detect_contacts(pose,side)
        indices = [int(p)+1 for p in peaks]
        stamped = np.array([to_ms(media,expected,p) for p in indices])
        keep = (np.diff(stamped)>=450)&(np.diff(stamped)<=1200)
        result[side]=[p for p,ok in zip(indices[:-1],keep) if ok]
    return result


def final_score(expected_sha):
    if not TRUTH.exists():
        raise SystemExit("Awaiting all four complete CSVs and locked adjudication. A was not run.")
    if sha(TRUTH)!=expected_sha:
        raise SystemExit("Final visual truth SHA-256 differs. A was not run.")
    if json.loads(FROZEN.read_text())!=record():
        raise SystemExit("A's dependency/protocol freeze differs. A was not run.")
    media=json.loads(MEDIA.read_text())
    full_media=json.loads(FULL_MEDIA.read_text())
    truth=json.loads(TRUTH.read_text())
    if truth["study_id"]!=media["study_id"] or truth["protocol_sha256"]!=sha(STUDY/"PROTOCOL.md"):
        raise SystemExit("Visual truth and study manifest differ. A was not run.")
    if (truth.get("protocol_revision")!=CONTACT_PROTOCOL or tuple(truth.get("raters",[]))!=READER_IDS
            or len(set(truth.get("annotation_sha256",[])))!=len(READER_IDS)):
        raise SystemExit("All four reader submissions must be part of the frozen truth. A was not run.")
    refs={(r["video"],r["side"]):r for r in truth["truth"]}
    if set(refs)!={(v,s) for v in media["videos"] for s in SIDES}:
        raise SystemExit("The frozen visual truth is incomplete. A was not run.")
    if any(len(r["contacts"])!=len(r.get("contact_median_times_ms",[])) for r in refs.values()):
        raise SystemExit("The frozen visual truth lacks median contact timestamps. A was not run.")
    sources={name:Path.home()/"Downloads"/f"{name}.MOV" for name in media["videos"]}
    if any(sha(p)!=media["videos"][name]["source_sha256"] or
           media["videos"][name]["source_sha256"]!=full_media["videos"][name]["source_sha256"] for name,p in sources.items()):
        raise SystemExit("A source clip differs from the annotated media. A was not run.")
    for name,data in media["videos"].items():
        first = data["first_source_frame"]-1
        if data["ticks"]!=full_media["videos"][name]["ticks"][first:first+len(data["ticks"])]:
            raise SystemExit("The displayed frame mapping differs from the original. A was not run.")
    write_once(RUN_STARTED,dict(truth_sha256=expected_sha,detector_sha256=sha(FROZEN)))
    RESULTS.mkdir(exist_ok=False)
    counts, offsets = [], []
    for name,path in sources.items():
        guesses=predict(path,full_media,name)
        write_once(RESULTS/f"{name}_predictions.json",guesses)
        first = media["videos"][name]["first_source_frame"]
        last = first+len(media["videos"][name]["ticks"])-1
        for side in SIDES:
            rule=refs[name,side]
            actual=rule["contacts"]
            actual_ms=dict(zip(actual,rule["contact_median_times_ms"],strict=True))
            scope = [p-first+1 for p in guesses[side] if first<=p<=last]
            predicted=[p for p in scope if not masked(p,rule["ignore_intervals"])]
            for tolerance in (0,1,2):
                matched=pairs(actual,predicted,tolerance)
                counts.append(dict(video=name,side=side,tolerance_frames=tolerance,tp=len(matched),
                    fp=len(predicted)-len(matched),fn=len(actual)-len(matched),
                    excluded_predictions=len(scope)-len(predicted)))
                if tolerance==2:
                    offsets.extend(dict(video=name,side=side,truth_frame=t,predicted_frame=p,
                        signed_frames=p-t,signed_ms=to_ms(media,name,p)-actual_ms[t]) for t,p in matched)
    aggregate=[]
    for name in (*media["videos"],"all"):
        for tolerance in (0,1,2):
            rows=[r for r in counts if (name=="all" or r["video"]==name) and r["tolerance_frames"]==tolerance]
            aggregate.append(dict(video=name,side="both",tolerance_frames=tolerance,
                **{k:sum(r[k] for r in rows) for k in ("tp","fp","fn","excluded_predictions")}))
    for row in counts+aggregate:
        tp,fp,fn=(row[k] for k in ("tp","fp","fn"))
        row["precision"]=tp/(tp+fp) if tp+fp else None
        row["recall"]=tp/(tp+fn) if tp+fn else None
        row["f1"]=summary(tp+fp,tp+fn,tp)["f1"]
    write_table(RESULTS/"visually_annotated_a_scores.csv",list(counts[0]),counts+aggregate)
    write_table(RESULTS/"a_signed_differences.csv",("video","side","truth_frame","predicted_frame","signed_frames","signed_ms"),offsets)
    print(json.dumps(aggregate,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","score"))
    parser.add_argument("--truth-sha256")
    args=parser.parse_args()
    if args.action=="freeze":
        write_once(FROZEN,record())
        print("A/B/C dependencies frozen. A was not run.")
    elif args.truth_sha256:
        final_score(args.truth_sha256)
    else:
        parser.error("--truth-sha256 is required to score")


if __name__=="__main__":
    main()
