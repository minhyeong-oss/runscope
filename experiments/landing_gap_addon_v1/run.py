from pathlib import Path
import json,sys
import pandas as pd,numpy as np
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(out.parent/'riglet_rgb_contact_refiner_v1'))
from run import DEV,D,detect,HZ
prev=out.parent/'riglet_full_frame_landing_v1'
def extra(a,ff,valid):
    intervals=[j-i for i,j in zip(a,a[1:]) if valid[i:j+1].all() and .45*HZ<=j-i<=1.20*HZ]
    if len(intervals)<3:return []
    period=np.median(intervals);result=[]
    for i,j in zip(a,a[1:]):
        d=j-i
        if not valid[i:j+1].all() or d<1.65*period:continue
        steps=int(np.floor(d/period+.5))
        for ideal in np.linspace(i,j,steps+1)[1:-1]:
            possible=[f for f in ff if i<f<j and abs(f-ideal)<=.25*period and f not in result]
            if possible:result.append(min(possible,key=lambda f:(abs(f-ideal),f)))
    return result
def matched(time,ix,gt,k):
    e=abs(time[np.array(ix,dtype=int),None]-gt);ok=e<=k/HZ+1e-9
    x,y=linear_sum_assignment(np.where(ok,e,10000))
    return set(y[ok[x,y]])
def main():
    pred=json.loads((prev/'predictions.json').read_text());ff={(r['subject'],r['run'],r['side']):r['window_indices'] for r in pred if r['model']=='Twente'}
    gt=pd.read_csv(D/'private_development_contacts.csv');ex=pd.read_csv(D/'private_excluded_frames.csv')
    assert len(ff)==42 and set(gt.subject)==set(DEV)
    rows=[];adds=[]
    for (s,n),g in gt.groupby(['subject','run']):
        assert s in DEV and n in (63,81,99)
        p=pd.read_csv(root/f'experiments/boundary_regression_v1/artifacts/raw_pose/{s}_run{n}_side_10s_to_22s_mediapipe.csv')
        tm=p.source_time_s.to_numpy();v=np.ones(len(tm),bool);v[ex.query('subject==@s and run==@n').window_index_0based.astype(int)]=False
        a=detect(p)
        for side in ('left','right'):
            old=a[side][v[a[side]]];new=extra(old,ff[s,n,side],v);all_ix=sorted([*old,*new]);assert len(all_ix)==len(set(all_ix))
            adds.extend(dict(subject=s,run=n,side=side,source_frame=int(p.source_frame_index.iloc[f])) for f in new)
            truth=g[g.side==side].video_clock_s.to_numpy()
            for k in (1,3):
                h=matched(tm,old,truth,k);h2=matched(tm,all_ix,truth,k)
                assert h<=h2
                for name,m,ix in [('A',h,old),('A+gap',h2,all_ix)]:
                    rows.append(dict(subject=s,run=n,side=side,model=name,k=k,tp=len(m),fp=len(ix)-len(m),fn=len(truth)-len(m),new_tp=len(m-h),new_fp=len(ix)-len(old)-len(m-h)))
    df=pd.DataFrame(rows)
    def summarize(keys):
        b=df.groupby(keys)[['tp','fp','fn','new_tp','new_fp']].sum()
        b['f1']=2*b.tp/(2*b.tp+b.fp+b.fn);return b
    per=summarize(['subject','model','k']);total=summarize(['model','k'])
    assert total.loc[('A',1),'tp']==241 and total.loc[('A',3),'tp']==425
    assert all(total.tp+total.fn==647)
    per.to_csv(out/'participants.csv');total.to_csv(out/'pooled.csv');pd.DataFrame(adds).to_csv(out/'added_events.csv',index=False)
    print(total);print(per.xs('A+gap',level='model')[['new_tp','new_fp']].T)
    idx=np.random.default_rng(42).integers(0,7,(20000,7))
    for k in (1,3):
        def boot(m):
            x=per.xs((m,k),level=('model','k')).loc[DEV,['tp','fp','fn']].to_numpy()[idx].sum(axis=1)
            return 2*x[:,0]/(2*x[:,0]+x[:,1]+x[:,2])
        print(k,np.quantile(boot('A+gap')-boot('A'),[.025,.975]))
if __name__=='__main__':main()
