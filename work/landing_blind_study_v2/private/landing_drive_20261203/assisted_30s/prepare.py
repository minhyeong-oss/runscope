from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import joblib
out=Path(__file__).resolve().parent
study=out.parent
exp=next(p/'experiments' for p in out.parents if (p/'experiments/temporal_tcn_v1').is_dir())
for folder in ['temporal_tcn_v1/src','boundary_regression_v1/src','four_phase_dual_window_v1']:
    sys.path.insert(0,str(exp/folder))
from train_boundary_regression import detect_contacts
from prepare_sequences import trial_features
from train import features,predict

splitpath=study/'runner_split_v1.json'
assert hashlib.sha256(splitpath.read_bytes()).hexdigest()==(study/'runner_split_v1.sha256').read_text().split()[0]
train=json.loads(splitpath.read_text())['splits']['train']
manifest=json.loads((study/'four_event_reader/manifest.js').read_text().removeprefix('const CLIPS = ').removesuffix(';'))
modeldir=exp/'four_phase_dual_window_v1'
boundary=joblib.load(modeldir/'four_phase.joblib')
onset=joblib.load(modeldir/'fusion_contact.joblib')
results=[]
for recording in train['recordings']:
    cid=recording+'_001'
    meta=next(c for c in manifest if c['id']==cid)
    assert any(c['file']==cid+'.mp4' and c['sha256']==meta['sha'] for c in train['clips'])
    ts=np.array(meta['pts'])*meta['num']/meta['den']
    window=(ts-ts[0]>=2)&(ts-ts[0]<12)
    indices=np.flatnonzero(window)
    track=np.load(study/'training_pose_30hz_v1'/(cid+'.npz'))
    t,p=track['t'],track['pose']
    table=pd.DataFrame({'fps':np.full(len(t),1/np.median(np.diff(t)))})
    for j,name in {0:'nose',11:'left_shoulder',12:'right_shoulder',23:'left_hip',24:'right_hip',25:'left_knee',26:'right_knee',27:'left_ankle',28:'right_ankle',29:'left_heel',30:'right_heel',31:'left_foot_index',32:'right_foot_index'}.items():
        for k,key in enumerate(['x','y','visibility']):
            table[name+'_'+key]=p[:,j,k]
    events=[]
    for side in ['left','right']:
        peaks,_,_=detect_contacts(table,side)
        signals,_=trial_features(table,side)
        assert list(signals)==boundary['feature_names']
        def sample(a,b):
            ticks=np.linspace(a,b,64)
            return np.column_stack([np.interp(ticks,t,s) for s in signals.values()])[None,:,:]
        for a,b in zip(peaks,peaks[1:]):
            start=t[a];dur=t[b]-start
            if start-.19<t[0] or start+.29>t[-1]:continue
            local=sample(start-.19,start+.29)
            stride=sample(start-.12,t[b])
            bounds=predict(boundary['models'],features(stride,local,[dur]))[boundary['config'][0]][0]
            ic=onset.predict(local[:,::4,:].reshape(1,-1))[0]
            for kind,off in [('landing',ic),('toe_off',bounds[2])]:
                at=start+off
                if not ts[0]+2<=at<ts[0]+12:continue
                f=int(indices[np.argmin(abs(ts[indices]-at))])+1
                events.append(dict(side=side,type=kind,start=f,end=f,original=f))
    events.sort(key=lambda e:e['start'])
    assert len({(e['side'],e['type'],e['start']) for e in events})==len(events)
    for i,e in enumerate(events): e['uid']=f'{cid}-{i+1}'
    results.append(dict(**meta,first=int(indices[0])+1,last=int(indices[-1])+1,events=events))
    print(cid,len(indices),len(events),{f'{s}/{k}':sum(e['side']==s and e['type']==k for e in events) for s in ['left','right'] for k in ['landing','toe_off']})
(out/'manifest.js').write_text('const CLIPS = '+json.dumps(results,separators=(',',':'))+';')
