from pathlib import Path
import json,hashlib,av,numpy as np,mediapipe as mp
from mediapipe.tasks.python import vision,BaseOptions
O=Path(__file__).resolve().parent
root=O.parents[1]
study=root/'work/landing_blind_study_v2/private/landing_drive_20261203'
cache=study/'pose_cfr_domain_audit';cache.mkdir(exist_ok=True)
train={x['file']:x['sha256'] for x in json.loads((study/'runner_split_v1.json').read_text())['splits']['train']['clips']}
options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(root/'experiments/pose_foot_keypoints_v1/models/pose_landmarker_full.task')),running_mode=vision.RunningMode.VIDEO)
for cid in ['IMG_0415_001','IMG_0418_001','IMG_0421_001']:
 path=study.parent/'downloads/20261203_test2'/(cid+'.mp4')
 with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==train[path.name]
 for hz in [33,30]:
    dst=cache/f'{cid}_{hz}.npz'
    if dst.exists():continue
    times=[];tracks=[];pts=[]
    with av.open(str(path)) as c,vision.PoseLandmarker.create_from_options(options) as model:
        stream=c.streams.video[0];it=c.decode(stream);prev=next(it);origin=float(prev.pts*stream.time_base)
        for frame in it:
            a=float(prev.pts*stream.time_base);b=float(frame.pts*stream.time_base)
            while origin+len(times)/hz<=b:
                tick=origin+len(times)/hz;chosen=prev if tick-a<=b-tick else frame
                rgb=chosen.reformat(width=360,height=640,format='rgb24').to_ndarray()
                result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)),round(tick*1000))
                tracks.append([[p.x,p.y,p.visibility] for p in result.pose_landmarks[0]] if result.pose_landmarks else np.full((33,3),np.nan))
                times.append(tick);pts.append(float(chosen.pts*stream.time_base))
            prev=frame
    np.savez_compressed(dst,t=times,source_t=pts,pose=np.array(tracks,np.float32));print(cid,hz,len(times),flush=True)
