"""Run the unmodified app with read-only taps for its decoded grid and frame map."""
import json,os,sys,tempfile
from pathlib import Path
import numpy as np
from unittest.mock import patch
out=Path(__file__).resolve().parent
root=out.parents[1]
os.environ['RUNSCOPE_ASSET_ROOT']=str(root)
sys.path.insert(0,str(root.parents[1]/'runscope-mobile-analysis/mobile'))
import analyze as app
for subj,run in [('04',81),('04',99),('11',63),('11',81)]:
    video=root/f'test_videos/twente_locked_test/Subj{subj}_run{run}_side_10s_to_22s.mp4'
    captured={}
    def tap(name,fn):
        def call(*args,**kwargs):
            v=fn(*args,**kwargs)
            captured[name]=v
            return v
        return call
    with tempfile.TemporaryDirectory() as temp, patch.object(app,'prepare',tap('prepared',app.prepare)),patch.object(app,'clip_video',tap('map',app.clip_video)),patch.object(app.base,'decode_probabilities',tap('decoded',app.base.decode_probabilities)):
        report=app.analyze(video,run/10,Path(temp))
    pose,rows,fps=captured['prepared']; labels=captured['decoded']
    assert len(rows)==len(labels)==len(report['strides']) and fps==30
    records=[]
    for row,y,shown in zip(rows.itertuples(),labels,report['strides'],strict=True):
        assert row.stride_id==shown['id']
        landing=next(v for v in shown['scenes'] if v['stage']==1)
        grid=np.linspace(-.12,row.detected_stride_duration_s,len(y))+row.detected_start_source_time_s
        records.append(dict(id=row.stride_id,side=row.side,start=row.detected_start_source_time_s,source_landing_frame=landing['frame'],grid=grid.tolist(),labels=y.tolist()))
    (out/f'Subj{subj}_{run}.json').write_text(json.dumps(dict(strides=records,mapping=captured['map'])))
    print(subj,run,len(records),flush=True)
