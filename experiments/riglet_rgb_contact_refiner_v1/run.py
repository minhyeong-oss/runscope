from pathlib import Path
import io,json,sys,zipfile
import numpy as np,pandas as pd,cv2,av,joblib
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'experiments/riglet_overground_landing_v1/src'))
from audit_twente_video_continuity import detect
DEV=['Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12']
D=ROOT/'work/landing_blind_study_v2/private/twente_development_tolerance_v1'
R=ROOT/'work/riglet_sync_all'
HZ=33
def crop(gray,x,y,width):
    w=max(12,int(round(width)));h=max(8,round(w*.60))
    return cv2.resize(cv2.getRectSubPix(gray,(w,h),(float(x),float(y))),(24,14),interpolation=cv2.INTER_AREA).astype('float32')
def features(patches):
    # Use spatially pooled changes, robust to horizontal travel in either direction.
    raw=np.diff(patches.astype(float),axis=0)
    contrast=max(12,np.std(patches))
    out=[]
    for region in [raw,raw[:,7:,:],raw[:,:7,:]]:
        for series in [np.mean(abs(region),axis=(1,2))/contrast,np.mean(abs(region)>15,axis=(1,2))]:
            out.extend(series);out.extend(np.diff(series))
    return out
def riglet():
    ann=pd.read_csv(R/'training_allowlist.csv')
    original=json.loads((R/'video_candidates.json').read_text())
    xy={(a['key'],a['trial']):(a['x'],a['y']) for arr in original.values() for a in arr}
    xy.update({(a['key'],a['trial']):(a['x'],a['y']) for a in json.loads((R/'fallback_reads.json').read_text())})
    assert len(ann)==142 and ann.session.nunique()==36
    xs=[];ys=[]
    with zipfile.ZipFile(ROOT/'data/riglet_2024/Data_Run_Walk.zip') as z:
        for sess,group in ann.groupby('session'):
            sub,s=sess.split('_'); times=(group.force_s-group.offset_ms/1000).to_numpy()
            wanted={}
            for j,t in enumerate(times):
                for i in range(int(t*50)-17,int(t*50)+18):wanted.setdefault(i,[]).append(j)
            frames=[{} for _ in times]
            with av.open(io.BytesIO(z.read(f'Data_Run_Walk/{sub}/Session{s}/Overground_Run/Run_Comfortable/Video/Run_Comfortable.avi'))) as v:
                for i,f in enumerate(v.decode(video=0)):
                    if i>max(wanted):break
                    if i not in wanted:continue
                    assert abs(float(f.pts*f.time_base)-i/50)<1e-5
                    gray=cv2.cvtColor(f.to_ndarray(format='bgr24'),cv2.COLOR_BGR2GRAY)
                    for j in wanted[i]:
                        x,y=xy[sess,int(group.iloc[j].trial)];frames[j][i]=crop(gray,x,y-4,68)
            for t,fr in zip(times,frames):
                for offset in range(-3,4):
                    positions=(t+(offset+np.arange(-3,4))/HZ)*50
                    patches=[]
                    for pos in positions:
                        idx=int(np.floor(pos));alpha=pos-idx
                        patches.append((1-alpha)*fr[idx]+alpha*fr[idx+1])
                    xs.append(features(np.array(patches)));ys.append(int(offset==0))
    return np.asarray(xs),np.asarray(ys)
def twente():
    gt=pd.read_csv(D/'private_development_contacts.csv');ex=pd.read_csv(D/'private_excluded_frames.csv')
    assert set(gt.subject)==set(DEV)
    trials=[]
    for (sub,run),table in gt.groupby(['subject','run']):
        assert run in (63,81,99)
        p=pd.read_csv(ROOT/f'experiments/boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
        time=p.source_time_s.to_numpy();mask=np.ones(len(time),bool)
        mask[ex.query('subject==@sub and run==@run').window_index_0based.astype(int)]=False
        candidates=detect(p)
        cap=cv2.VideoCapture(str(ROOT/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
        ids=p.source_frame_index.to_numpy();assert np.all(np.diff(ids)==1) and np.allclose(np.diff(time),1/HZ)
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]))
        gray=[]
        for i in ids:
            ok,im=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1==i
            gray.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        cap.release();h,w=gray[0].shape
        for side in ['left','right']:
            truth=table[table.side==side].video_clock_s.to_numpy()
            def coords(j):
                return p[[side+'_'+j+'_x',side+'_'+j+'_y']].to_numpy()*[w,h]
            heel=coords('heel');toe=coords('foot_index');length=np.linalg.norm(toe-heel,axis=1)
            events=[]
            for a in candidates[side]:
                if not mask[a]:continue
                ix=np.arange(max(0,a-3),min(len(time),a+4));ix=ix[mask[ix]]
                center=(heel[a]+toe[a])/2
                if not np.isfinite(center).all() or not np.isfinite(length[a]) or length[a]<2:
                    events.append((a,np.array([a]),None));continue
                patches={i:crop(gray[i],*center,1.7*length[a]) for i in range(max(0,ix[0]-3),min(len(time),ix[-1]+4))}
                feat=np.array([features(np.array([patches[np.clip(i+d,0,len(time)-1)] for d in range(-3,4)])) for i in ix])
                events.append((a,ix,feat))
            trials.append((sub,run,side,time,truth,events))
    return trials
def training(trials):
    xs=[];ys=[]
    for sub,run,side,time,truth,events in trials:
        if not len(truth):continue
        for a,ix,feat in events:
            if feat is None:continue
            err=np.min(abs(time[ix,None]-truth),axis=1)
            if min(err)>.5/HZ:continue
            xs.extend(feat);ys.extend(np.arange(len(ix))==err.argmin())
    return np.array(xs),np.array(ys,int)
def fit(domains):
    weights=[];size=sum(len(y) for _,y in domains)
    for _,y in domains:
        weights.append(np.array([size/(len(domains)*2*(y==k).sum()) for k in y]))
    weight=np.concatenate(weights)
    m=Pipeline([('scale',StandardScaler()),('reg',LogisticRegression(C=.2,max_iter=500,random_state=13))])
    return m.fit(np.vstack([x for x,_ in domains]),np.concatenate([y for _,y in domains]),scale__sample_weight=weight,reg__sample_weight=weight)
def main():
    r=riglet();tr=twente();assert len(tr)==42
    model=fit([r]);joblib.dump(model,OUT/'riglet_only.joblib');rows=[]
    for sub in DEV:
        tx=training([t for t in tr if t[0]!=sub]);mix=fit([r,tx]);joblib.dump(mix,OUT/(sub+'_held_out.joblib'))
        for method,m in [('A',None),('Riglet',model),('Twente',fit([tx])),('Riglet+Twente',mix)]:
            for _,run,side,time,truth,events in [t for t in tr if t[0]==sub]:
                pred=[]
                for a,ix,x in events:
                    if m is None or x is None:pred.append(a)
                    else:
                        order=np.argsort(abs(ix-a),kind='stable');pred.append(ix[order[np.argmax(m.decision_function(x[order]))]])
                assert len(set(pred))==len(pred)
                dist=abs(time[np.array(pred,int),None]-truth)
                for k in (1,3):
                    valid=dist<=k/HZ+1e-9
                    j,l=linear_sum_assignment(np.where(valid,dist,1000));hits=valid[j,l].sum()
                    rows.append([sub,method,k,int(hits),len(pred)-hits,len(truth)-hits])
    df=pd.DataFrame(rows,columns=['subject','model','frames','TP','FP','FN'])
    def summarize(keys):
        s=df.groupby(keys)[['TP','FP','FN']].sum();s['F1']=2*s.TP/(2*s.TP+s.FP+s.FN);return s
    per=summarize(['subject','model','frames']);total=summarize(['model','frames'])
    ref=pd.read_csv(D/'a_both_feet_by_subject.csv').query('frames==1 and subject!="all"').set_index('subject')
    for sub in DEV:assert per.loc[(sub,'A',1),'TP']==ref.loc[sub,'tp'] and per.loc[(sub,'A',1),'FP']==ref.loc[sub,'candidates']-ref.loc[sub,'tp']
    per.to_csv(OUT/'participants.csv');total.to_csv(OUT/'pooled.csv');print(total);print(per.F1.unstack(['model','frames']).round(3))
if __name__=='__main__':main()
