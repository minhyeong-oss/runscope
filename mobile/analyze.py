import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from checklist import observed_points, representatives, checklist, score_scene, rank_sets
from frozen import ROOT, base, prepare, tcn_probabilities, torch

ASSETS = Path(os.environ.get("RUNSCOPE_ASSET_ROOT", ROOT))
RIDGE = "experiments/boundary_regression_v1/artifacts/boundary_regression_v1.joblib"
TCN = "experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt"
POSE = "experiments/pose_foot_keypoints_v1/models/pose_landmarker_full.task"
HYBRID = "experiments/hybrid_v1/artifacts/hybrid_v1.json"


class VideoRejected(ValueError):
    pass


def clip_video(source, dest):
    """Sample the first 15 seconds on a 30-Hz grid; retain original frame IDs."""
    cap = cv2.VideoCapture(str(source))
    writer = None
    mapping = []
    previous = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < 20:
            raise VideoRejected("20 fps 이상의 측면 달리기 영상을 선택하세요.")
        for idx in range(math.ceil(fps*16)+2):
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(timestamp) or (previous and timestamp <= previous[0]):
                raise VideoRejected("영상 프레임의 시간 정보를 읽지 못했습니다.")
            if previous is None:
                start = timestamp
                h,w = frame.shape[:2]
                scale = min(1,960/max(w,h))
                size = tuple(max(2,round(k*scale/2)*2) for k in (w,h))
                writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),30,size)
                if not writer.isOpened():
                    raise VideoRejected("분석용 영상을 준비하지 못했습니다.")
            while len(mapping)<450 and start+len(mapping)/30 <= timestamp+1e-8:
                target=start+len(mapping)/30
                selected=(timestamp,idx,frame)
                if previous and target-previous[0] < timestamp-target:
                    selected=previous
                writer.write(cv2.resize(selected[2],size,interpolation=cv2.INTER_AREA))
                mapping.append((selected[1]+1,round((selected[0]-start)*1000)))
            previous=(timestamp,idx,frame)
            if len(mapping)==450:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if len(mapping)<90:
        raise VideoRejected("3초 이상 연속으로 달리는 영상을 선택하세요.")
    return mapping


def analyze(source, speed, temp):
    for name in (POSE,TCN,RIDGE):
        if not (ASSETS/name).is_file():
            raise RuntimeError("모델 파일을 찾지 못했습니다. RUNSCOPE_ASSET_ROOT 설정을 확인하세요.")
    hashes=json.loads((Path(__file__).parent/"asset_hashes.json").read_text(encoding="utf8"))
    for path in (ASSETS/POSE,ASSETS/TCN,ASSETS/RIDGE,ROOT/HYBRID):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[path.name]:
            raise RuntimeError("동결 모델 파일 버전이 다릅니다.")
    clip=temp/"clip.mp4"
    mapping=clip_video(source,clip)
    extractor=ROOT/"experiments/pose_foot_keypoints_v1/src/extract_mediapipe_feet.py"
    run=subprocess.run([sys.executable,str(extractor),str(clip),str(ASSETS/POSE),str(temp)],capture_output=True,timeout=360)
    if run.returncode:
        raise RuntimeError("포즈를 추출하지 못했습니다. 한 사람의 전신과 양발이 보이는 측면 영상을 사용하세요.")
    pose,strides,fps=prepare(clip,temp/"clip_mediapipe_33_landmarks.csv")
    torch.set_num_threads(2)
    reg=joblib.load(ASSETS/RIDGE)
    features=base.boundary_features(pose,strides,speed/3.6)
    bounds=reg["model"].predict(features[reg["feature_names"]].to_numpy())
    _,prob,artifact=tcn_probabilities(ASSETS/TCN,pose,strides,fps)
    bp=base.boundary_probabilities(strides,bounds,artifact["sequence_length"])
    w=np.array(json.loads((ROOT/HYBRID).read_text(encoding="utf8"))["classwise_tcn_weights"])
    mix=prob*w+bp*(1-w)
    decoded=base.decode_probabilities(mix/mix.sum(axis=-1,keepdims=True))
    result=[]
    tilts=[]
    cap=cv2.VideoCapture(str(clip))
    raw=pd.read_csv(temp/"clip_mediapipe_33_landmarks.csv")
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracked={side:[observed_points(obs,side,width,height) for _,obs in raw.iterrows()] for side in ("left","right")}
    try:
        for row,labels in zip(strides.itertuples(),decoded,strict=True):
            grid=np.linspace(-0.12,row.detected_stride_duration_s,len(labels))+row.detected_start_source_time_s
            scenes=[]
            transitions=base.transition_indices(labels)
            series=tracked[row.side]
            selected=representatives(grid,fps,series,transitions)
            recovery_start=int(np.ceil(grid[transitions[4]]*fps))
            for phase,idx in selected.items():
                cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok,img=cap.read()
                if not ok:
                    continue
                points={k:tuple(np.rint(v).astype(int)) for k,v in series[idx].items()}
                anchor={1:idx-1,2:selected.get(1,-1),3:selected.get(2,-1),4:recovery_start}[phase]
                previous=series[anchor] if 0<=anchor<idx and mapping[anchor][0]<mapping[idx][0] else {}
                items=checklist(phase,series[idx],previous,row.direction,width,height)
                for a,b in zip(("shoulder","hip","knee","ankle","heel"),("hip","knee","ankle","heel","foot_index")):
                    if a in points and b in points:
                        cv2.line(img,points[a],points[b],(90,227,205),3,cv2.LINE_AA)
                tilt=None
                if phase==1 and "knee" in points and "ankle" in points:
                    dx,dy=np.subtract(points["ankle"],points["knee"])
                    if dx or dy:
                        tilt=round(math.degrees(math.atan2(abs(dx),abs(dy))),1)
                        tilts.append(tilt)
                img=cv2.resize(img,None,fx=400/max(img.shape[:2]),fy=400/max(img.shape[:2]))
                ok,jpg=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,70])
                if ok:
                    scenes.append(dict(checks=items,scene_score=score_scene(items),stage=phase,frame=mapping[idx][0],ms=mapping[idx][1],tibia=tilt,jpg=base64.b64encode(jpg).decode()))
            if scenes:
                result.append(dict(id=row.stride_id,side=row.side,scenes=scenes))
    finally:
        cap.release()
    if not result:
        raise VideoRejected("표시할 수 있는 보폭이 없습니다.")
    passed=sum(t<=8 for t in tilts)
    best,eligible=rank_sets(result)
    return dict(best_id=best,eligible=eligible,strides=result,valid=len(tilts),passed=passed,score=round(100*passed/len(tilts)) if len(tilts)>=5 else None)
