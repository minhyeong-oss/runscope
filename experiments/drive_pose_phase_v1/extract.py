"""Extract timed joint tracks from the locked smartphone training split only."""
import hashlib
import json
from pathlib import Path
import av
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
STUDY = ROOT/'work/landing_blind_study_v2/private/landing_drive_20261203'
CACHE = STUDY/'training_pose_30hz_v1'
def main():
    splitfile = STUDY/'runner_split_v1.json'
    assert hashlib.sha256(splitfile.read_bytes()).hexdigest() == (STUDY/'runner_split_v1.sha256').read_text().split()[0]
    groups = json.loads(splitfile.read_text())['splits']
    assert len({s['runner'] for s in groups.values()}) == 3
    all_names = [c['file'] for s in groups.values() for c in s['clips']]
    assert len(set(all_names)) == len(all_names)
    CACHE.mkdir(exist_ok=True)
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/'experiments/pose_foot_keypoints_v1/models/pose_landmarker_full.task')),running_mode=vision.RunningMode.VIDEO)
    for clip in groups['train']['clips']:
        path = STUDY.parent/'downloads/20261203_test2'/clip['file']
        dst = CACHE/(path.stem+'.npz')
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == clip['sha256']
        if dst.exists():
            continue
        times, tracks = [], []
        with av.open(str(path)) as container, vision.PoseLandmarker.create_from_options(options) as model:
            stream = container.streams.video[0]
            last_bin = -1
            for frame in container.decode(stream):
                time = float(frame.pts*stream.time_base)
                tick = round(time*30)
                if tick <= last_bin:
                    continue
                last_bin = tick
                rgb = frame.reformat(width=360,height=640,format='rgb24').to_ndarray()
                result = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)),round(time*1000))
                points = np.full((33,3),np.nan)
                if result.pose_landmarks:
                    points = [[p.x,p.y,p.visibility] for p in result.pose_landmarks[0]]
                times.append(time)
                tracks.append(points)
        np.savez_compressed(dst,t=times,pose=np.array(tracks,dtype=np.float32))
        print(path.stem,len(times),flush=True)

if __name__ == '__main__':
    main()
