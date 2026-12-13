"""Export one JPEG per displayed source frame, retaining duplicate presentation times."""
import hashlib
import json
from pathlib import Path
import av
import cv2
import numpy as np

out = Path(__file__).resolve().parent
study = out.parent
source = study.parent/'downloads/20261203_test2'
split_path = study/'runner_split_v1.json'
assert hashlib.sha256(split_path.read_bytes()).hexdigest() == (study/'runner_split_v1.sha256').read_text().split()[0]
split = json.loads(split_path.read_text())['splits']
clips = split['train']['clips']
inventory = {a['file']:a for a in json.loads((study/'inventory.json').read_text())}
assert len(clips)==26 and not ({c['file'] for c in clips} & {c['file'] for k,v in split.items() if k!='train' for c in v['clips']})
manifest = []
for clip in clips:
    name = Path(clip['file']).stem
    folder = out/'frames'/name
    folder.mkdir(parents=True,exist_ok=True)
    source_file = source/clip['file']
    with source_file.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==clip['sha256']
    with av.open(str(source_file)) as container:
        s=container.streams.video[0]
        pts=[]
        for i,frame in enumerate(container.decode(s),1):
            assert frame.pts is not None and frame.rotation==0
            image = frame.reformat(width=720,height=1280,format='bgr24').to_ndarray()
            if not cv2.imwrite(str(folder/f'{i:05}.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,89]):
                raise OSError(folder)
            pts.append(frame.pts)
        assert len(pts)==inventory[clip['file']]['frames'] and np.all(np.diff(pts)>=0)
        manifest.append(dict(id=name,pts=pts,num=s.time_base.numerator,den=s.time_base.denominator,sha=clip['sha256']))
        print(name,len(pts),flush=True)
(out/'manifest.js').write_text('const CLIPS = '+json.dumps(manifest,separators=(',',':'))+';')
