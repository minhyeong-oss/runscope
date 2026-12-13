from pathlib import Path
import sys,json
from itertools import combinations
from functools import lru_cache
import numpy as np,pandas as pd,cv2,joblib
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'riglet_rgb_contact_refiner_v1'))
from run import ROOT,DEV,D,HZ,features,crop,riglet,detect
from threadpoolctl import threadpool_limits
def prepare():
    gt=pd.read_csv(D/'private_development_contacts.csv');ex=pd.read_csv(D/'private_excluded_frames.csv')
    assert set(gt.subject)==set(DEV) and len(gt)==647
    data=[]
    for (s,n),block in gt.groupby(['subject','run']):
        assert s in DEV and n in (63,81,99)
        p=pd.read_csv(ROOT/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{n}_side_10s_to_22s_mediapipe.csv')
        ids=p.source_frame_index.to_numpy();tm=p.source_time_s.to_numpy();assert np.all(np.diff(ids)==1) and np.allclose(np.diff(tm),1/HZ)
        valid=np.ones(len(p),bool);valid[ex.query('subject==@s and run==@n').window_index_0based.astype(int)]=False
        cam=cv2.VideoCapture(str(ROOT/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_{n}_side_anonymized.avi'))
        assert cam.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]))
        gray=[]
        for i in ids:
            ok,im=cam.read();assert ok and round(cam.get(cv2.CAP_PROP_POS_FRAMES))-1==i
            gray.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        cam.release();h,w=gray[0].shape
        a=detect(p)
        for side in ['left','right']:
            track=p[[f'{side}_{j}_{d}' for j in ('heel','foot_index') for d in ('x','y')]].replace([np.inf,-np.inf],np.nan).interpolate(limit_direction='both').to_numpy().reshape(-1,2,2)*[w,h]
            assert np.isfinite(track).all()
            center=track.mean(axis=1);width=np.linalg.norm(track[:,0]-track[:,1],axis=1)*1.7
            x=np.asarray([features(np.stack([crop(gray[j],*center[i],width[i]) for j in np.clip(np.arange(i-3,i+4),0,len(p)-1)])) for i in range(len(p))])
            truth=block[block.side==side].video_clock_s.to_numpy()
            y=np.zeros(len(p),int)
            if len(truth):y[np.abs(tm[:,None]-truth).argmin(axis=0)]=1
            data.append(dict(s=s,n=n,side=side,tm=tm,v=valid,y=y,x=x,gt=truth,a=a[side][valid[a[side]]]))
        print(s,n,flush=True)
    return data
def fit(domains):
    size=sum(len(y) for x,y in domains)
    weights=np.concatenate([(size/(2*len(domains)*np.bincount(y)))[y] for x,y in domains])
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1000,random_state=13))
    return m.fit(np.vstack([x for x,y in domains]),np.concatenate([y for x,y in domains]),standardscaler__sample_weight=weights,logisticregression__sample_weight=weights)
def hits(t,ix,k):
    dist=np.abs(t['tm'][ix,None]-t['gt'])
    ok=dist<=k/HZ+1e-9
    a,b=linear_sum_assignment(np.where(ok,dist,1e4))
    return set(b[ok[a,b]])
def decode(t,p,thr):
    scores=np.where(t['v'],p,-np.inf)
    return find_peaks(np.r_[-np.inf,scores,-np.inf],height=thr,distance=12)[0]-1
def main():
    data=prepare();r=riglet();assert r[1].sum()==142
    people=tuple(DEV);thresholds=(.25,.35,.45,.55,.65,.75)
    @lru_cache(None)
    def trained(who,mixed):
        use=[t for t in data if t['s'] in who]
        tw=(np.vstack([t['x'][t['v']] for t in use]),np.concatenate([t['y'][t['v']] for t in use]))
        return fit([tw,r] if mixed else [tw])
    rows=[];frozen=[];outputs=[]
    for hold in people:
        train=tuple(s for s in people if s!=hold)
        for mixed,name in [(False,'Twente'),(True,'Twente+Riglet')]:
            results=[]
            for inner in train:
                model=trained(tuple(s for s in train if s!=inner),mixed)
                counts=np.zeros((len(thresholds),2))
                for t in data:
                    if t['s']!=inner:continue
                    prob=model.predict_proba(t['x'])[:,1]
                    for i,thr in enumerate(thresholds):
                        ix=decode(t,prob,thr);counts[i]+=[2*len(hits(t,ix,1)),len(ix)+len(t['gt'])]
                results.append(counts[:,0]/counts[:,1])
            scores=np.mean(results,axis=0);threshold=max(zip(scores,thresholds))[1]
            model=trained(train,mixed);joblib.dump(dict(model=model,threshold=threshold,training=train),OUT/f'{hold}_{name}.joblib')
            frozen.append(dict(held_out=hold,model=name,threshold=threshold,inner_macro_f1=max(scores)))
            for t in data:
                if t['s']!=hold:continue
                prob=model.predict_proba(t['x'])[:,1];ix=decode(t,prob,threshold)
                outputs.append(dict(subject=hold,run=int(t['n']),side=t['side'],model=name,window_indices=ix.tolist()))
                for k in (1,3):
                    ref=hits(t,t['a'],k);matched=hits(t,ix,k)
                    for method,found,pred in [(name,matched,ix)]+([] if mixed else [('A',ref,t['a'])]):
                        rows.append(dict(subject=hold,run=t['n'],side=t['side'],model=method,frames=k,TP=len(found),FP=len(pred)-len(found),FN=len(t['gt'])-len(found),recovered=len(found-ref),lost=len(ref-found)))
    (OUT/'predictions.json').write_text(json.dumps(outputs));pd.DataFrame(frozen).to_csv(OUT/'fold_settings.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(OUT/'by_trial_foot.csv',index=False)
    def table(keys):
        t=df.groupby(keys)[['TP','FP','FN','recovered','lost']].sum();t['precision']=t.TP/(t.TP+t.FP);t['recall']=t.TP/(t.TP+t.FN);t['F1']=2*t.TP/(2*t.TP+t.FP+t.FN);return t
    per=table(['subject','model','frames']);total=table(['model','frames'])
    assert total.loc[('A',1),'TP']==241 and total.loc[('A',3),'TP']==425 and np.all(total.TP+total.FN==647)
    per.to_csv(OUT/'participants.csv');total.to_csv(OUT/'pooled.csv');print(total,flush=True)
    idx=np.random.default_rng(42).integers(0,7,(20000,7))
    stats=[]
    for k in (1,3):
        def boot(m):
            a=per.xs((m,k),level=('model','frames')).loc[list(people),['TP','FP','FN']].to_numpy()[idx].sum(axis=1)
            return 2*a[:,0]/(2*a[:,0]+a[:,1]+a[:,2])
        for ref in ('Twente','A'):
            delta=boot('Twente+Riglet')-boot(ref);lo,hi=np.quantile(delta,[.025,.975]);stats.append(dict(frames=k,reference=ref,lower=lo,upper=hi))
    print(stats);pd.DataFrame(stats).to_csv(OUT/'bootstrap.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
