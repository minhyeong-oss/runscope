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

out=Path(__file__).resolve().parents[2]/'work/landing_blind_study_v2/private/landing_drive_20261203/assisted_30s/calibration_rater01_v1'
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
import pandas as pd
from collections import defaultdict
from itertools import groupby
outdir=Path(__file__).resolve().parent
frames=pd.read_csv(study/'frozen_four_stage_30s/per_frame.csv')
events=defaultdict(list); contacts=defaultdict(list); stride=defaultdict(lambda:[0,0]); ratios=[]
for (cid,side),pair in groupby(data,key=lambda r:(r['clip'],r['side'])):
    rs=list(pair); f=frames[frames.clip_id==cid] if 'clip_id' in frames else frames[frames['clip']==cid]
    lab=f[side+'_stage'].to_numpy();nums=f.frame_1based.to_numpy();clk=rs[0]['t']
    bounds={k:nums[1:][(lab[1:]==k)&(lab[:-1]!=k)] for k in ['착지','제동','추진','회복']}
    for a,b in zip(bounds['착지'],bounds['착지'][1:]):
        e=[arr[(arr>a)&(arr<b)] for arr in [bounds[k] for k in ['제동','추진','회복']]]
        if all(len(i)==1 for i in e):
            le,bp,to=[i[0] for i in e];ratios.append((clk[bp-1]-clk[le-1])/(clk[to-1]-clk[a-1]))
    for name in ['candidate','calibrated','frozen_four_stage']:
        pairs={}
        for r in rs:
            event=r['event']; truth=r['y']; model=None
            if name=='calibrated': model=fit([d for d in data if d['clip']!=cid and d['event']==event])
            pred=sorted(r['p'] if name=='candidate' else adjust(r,model) if model else bounds['착지' if event=='landing' else '회복'])
            pred=np.array(pred,dtype=int)
            m=match(clk[pred-1],clk[truth-1],.120)
            err=[1000*(clk[pred[i]-1]-clk[truth[j]-1]) for i,j in m]
            cnt=[len(match(pred,truth,k)) for k in [0,1,2,3]]
            events[name,event].append((err,cnt,len(pred),len(truth)))
            pairs[event]=(pred,truth,{j:i for i,j in m})
        a,gt,ic=pairs['landing']; b,tt,to=pairs['toe_off']
        for j,(v,w) in enumerate(zip(gt,gt[1:])):
            stride[name][1]+=1
            if j in ic and j+1 in ic and ic[j+1]==ic[j]+1:stride[name][0]+=1
        for j,v in enumerate(gt):
            k=tt.searchsorted(v)
            if k>=len(tt) or (j+1<len(gt) and tt[k]>=gt[j+1]):continue
            if j in ic and k in to and b.searchsorted(a[ic[j]])==to[k]:
                contacts[name].append(1000*((clk[b[to[k]]-1]-clk[a[ic[j]]-1])-(clk[tt[k]-1]-clk[v-1])))
rows=[]
for (name,event),gr in events.items():
    er=np.concatenate([x[0] for x in gr]);cnt=np.sum([x[1] for x in gr],axis=0);npred=sum(x[2] for x in gr);ngt=sum(x[3] for x in gr)
    rows.append([name,event,ngt,npred,len(er),er.mean(),np.abs(er).mean(),*(2*cnt/(npred+ngt)),len(contacts[name]),np.mean(contacts[name]),np.abs(contacts[name]).mean(),*stride[name]])
report=pd.DataFrame(rows,columns=['model','event','truth','pred','matched120','signed_ms','mae_ms','F0','F1','F2','F3','stance_n','stance_signed','stance_mae','stride_hit','stride_total']);report.to_csv(outdir/'personal_results.csv',index=False)
print(report.round(3).to_string(index=False));print('ratio',len(ratios),np.percentile(ratios,[10,50,90]))
