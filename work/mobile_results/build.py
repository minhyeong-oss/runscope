"""Package the first 15 seconds of the two saved hybrid results for offline viewing."""
from pathlib import Path
import base64
import json
from fractions import Fraction

import cv2
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[1]
study = root / "work/landing_blind_study_v2"
manifest = json.loads((study / "private/distribution_video_manifest.json").read_text())
videos = {}
for name, meta in manifest["videos"].items():
    case = root / f"case_studies/user_{name}_frozen_ml_dl_20261115"
    n = len(meta["ticks"])
    assert meta["first_source_frame"] == 1
    t = [float(Fraction(meta["time_base"]) * tick) for tick in meta["ticks"]]
    pose = pd.read_csv(case / f"artifacts/pose/{name}_mediapipe_33_landmarks.csv").set_index("frame_index")
    images = []
    for idx in range(n):
        path = study / f"test_review/frames/{name}/{idx+1:05d}.jpg"
        im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        assert im is not None and idx in pose.index
        im = cv2.resize(im, (270, 480), interpolation=cv2.INTER_AREA)
        row = pose.loc[idx]
        for side, color in (("left", (180, 229, 27)), ("right", (67, 168, 255))):
            joints = {}
            for joint in ("shoulder", "hip", "knee", "ankle", "heel", "foot_index"):
                key = f"{side}_{joint}_"
                if row[key+"visibility"] >= 0.5 and pd.notna(row[key+"x"]) and pd.notna(row[key+"y"]):
                    joints[joint] = (round(row[key+"x"]*270), round(row[key+"y"]*480))
            for a,b in (("shoulder","hip"),("hip","knee"),("knee","ankle"),("ankle","heel"),("heel","foot_index")):
                if a in joints and b in joints:
                    cv2.line(im,joints[a],joints[b],color,2,cv2.LINE_AA)
            for point in joints.values():
                cv2.circle(im,point,2,(255,255,255),-1,cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 64])
        assert ok
        images.append(base64.b64encode(jpg).decode())
    reports = case / "reports"
    bounds = pd.read_csv(reports / "predicted_stage_boundaries.csv").query("model == 'hybrid'")
    labels = pd.read_csv(reports / "per_stride_frame_predictions.csv").query("model == 'hybrid'")
    strides = []
    for (sid,side), g in bounds.groupby(["stride_id","side"]):
        frames = {int(r.stage):int(r.source_frame) for r in g.itertuples()}
        if 1 not in frames or not 0 <= frames[1] < n:
            continue
        rows = labels[(labels.stride_id == sid) & labels.source_frame.between(0,n-1)]
        strides.append(dict(id=sid,side=side,frames=[frames.get(s) if 0<=frames.get(s,-1)<n else None for s in range(1,5)],labels=dict(zip(rows.source_frame.astype(int),rows.predicted_stage.astype(int)))))
    videos[name] = dict(t=t,images=images,strides=strides)
template=(here/"viewer.template.html").read_text()
dest=root/"work/mobile_results_private_derived"
dest.mkdir(exist_ok=True)
(dest/"index.html").write_text(template.replace("/*DATA*/null",json.dumps(videos,separators=(",",":"))))
print([(k,len(v["images"]),len(v["strides"])) for k,v in videos.items()])
