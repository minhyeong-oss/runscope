"""Fixed pilot. Match by clip, anatomical side and event. Hold each recording out once."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from functools import lru_cache
from collections import Counter

out=Path(__file__).resolve().parent
study=out.parents[1]
manifest=json.loads((out.parent/'manifest.js').read_text().removeprefix('const CLIPS = ').removesuffix(';'))
labels=list(csv.DictReader((out/'labels.csv').open(encoding='utf-8-sig')))
assert len(manifest)==3 and {r['clip_id'] for r in labels}=={c['id'] for c in manifest}
assert all(r['status']=='complete' and r['rater_id']=='rater01' for r in labels)
def match(a,b,limit):
    @lru_cache(None)
    def best(i,j):
        if i==len(a) or j==len(b):return (0,0,())
        opts=[best(i+1,j),best(i,j+1)]
        err=abs(a[i]-b[j])
        if err<=limit:
            n,v,p=best(i+1,j+1)
            opts.append((n+1,v-err,((i,j),)+p))
        return max(opts,key=lambda x:x[:2])
    return best(0,0)[2]

def pose_features(p,t,at,side):
    hip=p[:,[23,24],:2].mean(1)
    size=np.maximum(.01,np.linalg.norm(p[:,[11,12],:2].mean(1)-hip,axis=1))
    direction=np.sign(np.nanmedian(p[:,0,0]-hip[:,0])) or 1
    joints=[29,31,27] if side=='left' else [30,32,28]
    coords=(p[:,joints,:2]-hip[:,None,:])/size[:,None,None]
    coords[:,:,0]*=direction
    feats=[float(side=='left')]
    for trace in coords.reshape(len(t),6).T:
        ok=np.isfinite(trace)
        vals=np.interp(at+np.array([-.06,0,.06]),t[ok],trace[ok])
        feats.extend([vals[1],vals[2]-vals[0]])
    return feats

data=[]
for c in manifest:
    rows=[r for r in labels if r['clip_id']==c['id']]
    assert sum(r['event']=='clip_status' for r in rows)==1
    ids={e['uid']:e for e in c['events']}
    assert sorted(r['candidate_id'] for r in rows if r['model_frame'])==sorted(ids)
    clock=np.array(c['pts'])*c['num']/c['den']
    for r in rows:
        assert r['clip_sha256']==c['sha'] and (int(r['window_first']),int(r['window_last']))==(c['first'],c['last'])
        if r['model_frame']:
            e=ids[r['candidate_id']]
            assert (r['side'],r['event'],int(r['model_frame']))==(e['side'],e['type'],e['original'])
        if r['start_frame_1based']:
            f=int(r['start_frame_1based'])
            assert c['first']<=f<=c['last'] and int(r['start_pts'])==c['pts'][f-1] and r['event'] in ['landing','toe_off']
    pose=np.load(study/'training_pose_30hz_v1'/(c['id']+'.npz'))
    for side in ['left','right']:
        active=sorted((int(r['start_frame_1based']),r['event']) for r in rows if r['side']==side and r['start_frame_1based'])
        assert len(set(active))==len(active) and all(a[1]!=b[1] for a,b in zip(active,active[1:]))
        for event in ['landing','toe_off']:
            pred=np.array(sorted(e['original'] for e in ids.values() if (e['side'],e['type'])==(side,event)))
            truth=np.array([f for f,k in active if k==event])
            x=np.array([pose_features(pose['pose'],pose['t'],clock[f-1],side) for f in pred])
            pairs=match(clock[pred-1],clock[truth-1],.120)
            idx=[i for i,j in pairs]
            target=np.array([(clock[truth[j]-1]-clock[pred[i]-1])*1000 for i,j in pairs])
            data.append(dict(clip=c['id'],side=side,event=event,p=pred,y=truth,x=x,xt=x[idx],yt=target,t=clock,lo=c['first'],hi=c['last']))
def fit(rows):
    return make_pipeline(StandardScaler(),Ridge(alpha=100.)).fit(np.vstack([r['xt'] for r in rows]),np.concatenate([r['yt'] for r in rows]))
def adjust(r,model):
    grid=np.arange(r['lo'],r['hi']+1)
    at=r['t'][r['p']-1]+model.predict(r['x']).clip(-120,120)/1000
    return grid[np.argmin(abs(at[:,None]-r['t'][grid-1]),axis=1)]
report=[]
for r in data:
    train=[a for a in data if a['clip']!=r['clip'] and a['event']==r['event']]
    new=adjust(r,fit(train))
    for name,frames in [('original',r['p']),('calibrated',new)]:
        tp=len(match(sorted(frames),r['y'],1))
        report.append(dict(clip=r['clip'],side=r['side'],event=r['event'],model=name,tp=tp,fp=len(frames)-tp,fn=len(r['y'])-tp))
with (out/'scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
models={k:fit([r for r in data if r['event']==k]) for k in ['landing','toe_off']}
joblib.dump(models,out/'calibrators.joblib')
for k in models:np.testing.assert_allclose(models[k].predict(data[0]['x']),joblib.load(out/'calibrators.joblib')[k].predict(data[0]['x']))
for k in models:
    for name in ['original','calibrated']:
        rows=[q for q in report if q['event']==k and q['model']==name];tp,fp,fn=[sum(q[a] for q in rows) for a in ['tp','fp','fn']]
        print(k,name,tp,fp,fn,2*tp/(2*tp+fp+fn))
print('labels sha256',hashlib.sha256((out/'labels.csv').read_bytes()).hexdigest())
