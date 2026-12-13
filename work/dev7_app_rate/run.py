"""Frozen production model diagnostic on development subjects only. No fitting."""
import inspect,json,os,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
d=Path(__file__).resolve().parent
root=d.parents[1]
os.environ['RUNSCOPE_ASSET_ROOT']=str(root)
sys.path.insert(0,str(root.parents[1]/'runscope-mobile-analysis/mobile'))
import analyze as app
SUBJECTS=('05','06','07','08','09','10','12')
def run(s,r,hz):
    assert s in SUBJECTS and r in (63,81,99) and hz in (30,33)
    output=d/f'{s}_{r}_{hz}.json'
    path=root/f'data/twente_rgb/side_running/Videos_anonymized/Subj{s}/run_{r}_side_anonymized.avi'
    # The same exact video frames 330..725 are fed to both app runs.
    code=inspect.getsource(app.clip_video)
    assert 'for idx in range(math.ceil(fps*16)+2):' in code
    code=code.replace('for idx in range(math.ceil(fps*16)+2):','assert fps == 33\n        cap.set(cv2.CAP_PROP_POS_FRAMES,330)\n        for idx in range(396):')
    code=code.replace('),30,size)',f'),{hz},size)').replace('/30',f'/{hz}').replace('450',str(12*hz))
    namespace=dict(vars(app));exec(code,namespace)
    captured={}
    def tap(name,fn):
        def call(*args,**kwargs):
            value=fn(*args,**kwargs);captured[name]=value;return value
        return call
    with tempfile.TemporaryDirectory() as tmp,patch.object(app,'clip_video',tap('map',namespace['clip_video'])),patch.object(app,'prepare',tap('prep',app.prepare)),patch.object(app.base,'decode_probabilities',tap('decode',app.base.decode_probabilities)):
        report=app.analyze(path,r/10,Path(tmp))
    _,rows,fps=captured['prep'];assert fps==hz
    mapping=np.array(captured['map']);assert mapping[0,0]==1 and np.all(np.diff(mapping[:,0])>0)
    assert np.max(abs(mapping[:,1]/1000-(mapping[:,0]-1)/33))<.00051
    strides=[]
    for row,y,shown in zip(rows.itertuples(),captured['decode'],report['strides'],strict=True):
        assert shown['id']==row.stride_id
        grid=np.linspace(-.12,row.detected_stride_duration_s,len(y))+row.detected_start_source_time_s
        frame=next((v['frame'] for v in shown['scenes'] if v['stage']==1),None)
        strides.append(dict(side=row.side,id=row.stride_id,anchor=(mapping[round(row.detected_start_source_time_s*fps),0]-1)/33,grid=grid.tolist(),labels=y.tolist(),frame=frame))
    output.write_text(json.dumps(dict(mapping=mapping.tolist(),strides=strides)))
    print(output.name,len(rows),flush=True)
if __name__=='__main__':
    for s in SUBJECTS:
        for r in (63,81,99):
            for hz in (30,33):
                if not (d/f'{s}_{r}_{hz}.json').exists():run(s,r,hz)
