from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent;E=O.parent
seq=np.load(E/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
df=pd.read_csv(E/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
y=seq['y'];s=seq['subjects'];subs=np.unique(s);N=len(s)
assert N==460 and np.array_equal(df.subject,s)
true=df[['target_ic_offset_s','target_ic_offset_s','target_propulsion_offset_s','target_recovery_offset_s']].to_numpy()*1000; true[:,1]+=30
errs=pd.read_csv(E/'phase_boundary_audit_v1/signed_errors_ms.csv')
assert np.array_equal(errs.subject,s)
names=['IC','LE','BP','TO'];est=true+errs[names].to_numpy()
drift=pd.read_csv(E/'twente_full_duration_sync_audit_v1/reports/trial_drift_summary_full.csv')
stable=df.merge(drift[['subject','run','classification']],how='left',validate='many_to_one').classification.eq('STABLE_CONSTANT').to_numpy()
a=np.load(O/'fold_offsets.npz');t=a['times']*1000
def decode(edges):
    A,B,C,D=edges.T[:,:,None]
    return np.where(t<A,4,np.where(t<B,1,np.where(t<C,2,np.where(t<D,3,4))))
assert np.array_equal(decode(true),y)
def score(pred,mask):
    vals=[]
    for sub in np.unique(s[mask]):
        v=mask&(s==sub)
        mat=np.bincount((4*(y[v]-1)+pred[v]-1).ravel(),minlength=16).reshape(4,4)
        vals.append(2*mat.diagonal()/(mat.sum(1)+mat.sum(0)))
    return np.mean(vals,axis=0)
both=np.ones(N,bool)
def line(model,group,mask,e):
    er=(e-true)[mask]; ph=score(decode(e),mask)
    row=dict(model=model,group=group,n=len(er),macro=ph.mean(),**dict(zip(['landing','braking','propulsion','recovery'],ph)))
    for k,col in zip(names+['stance'],[*er.T, er[:,3]-er[:,0]]):
        row.update({k+'_MAE':abs(col).mean(),k+'_MedAE':np.median(abs(col)),k+'_bias':col.mean(),k+'_in30':np.mean(abs(col)<=30)})
    return row
models={'frozen':est}
for correct in [False,True]:
    e=est.copy();e[:,0]=1000*(a['onset']+(a['correction'] if correct else 0));e[:,1]=e[:,0]+30
    print('order guard',correct,int((e[:,1]>=e[:,2]).sum()))
    e[:,0]=np.minimum(e[:,0],e[:,2]-30.001);e[:,1]=e[:,0]+30
    assert (np.diff(e,axis=1)>0).all()
    models['30ms_bias' if correct else '30ms']=e
rows=[]
for name,e in models.items():
    for group,v in [('all',both),('stable',stable),('other',~stable)]+[(p,s==p) for p in subs]:
        rows.append(line(name,group,v,e))
report=pd.DataFrame(rows);report.to_csv(O/'metrics.csv',index=False)
tails=[]
for (sub,run),g in df.groupby(['subject','run']):
    tail=np.abs((est-true)[g.index])>50
    tails.append(dict(subject=sub,run=run,n=len(g),any_tail=tail.any(1).sum(),**dict(zip(names,tail.sum(0)))))
pd.DataFrame(tails).sort_values('any_tail',ascending=False).to_csv(O/'tail_trials.csv',index=False)
signed_screen=[]
for (sub,run,side),g in df.groupby(['subject','run','side']):
    clk=pd.read_csv(E/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
    starts=g.detected_start_source_time_s.to_numpy();idx=g.index.to_numpy()
    for i,r in g.iterrows():
        target=r.detected_start_source_time_s+est[i,3]/1000
        j=np.searchsorted(clk,target)
        if j>=len(clk):continue
        nxt=np.flatnonzero(np.isclose(starts,r.detected_start_source_time_s+r.detected_stride_duration_s,atol=1e-6,rtol=0))
        supported=bool(len(nxt) and target < starts[nxt[0]]+est[idx[nxt[0]],0]/1000 and clk[j]<starts[nxt[0]]+est[idx[nxt[0]],0]/1000)
        signed_screen.append(dict(row=i,supported=supported,grid_err=est[i,3]-true[i,3],screen_err=1000*(clk[j]-r.detected_start_source_time_s)-true[i,3]))
ss=pd.DataFrame(signed_screen);ss.to_csv(O/'twente_screen.csv',index=False)
# Use only development rows from the existing mixed summary. No test files or signals.
with (E/'landing_failure_audit_v1/reports/force_event_failure_audit.csv').open(encoding='utf-8-sig') as f:
    import csv
    from itertools import chain, takewhile
    header=next(f)
    dev=pd.DataFrame(csv.DictReader(chain([header],takewhile(lambda line: line.startswith('development_oof,'),f))))
key=['subject','run','side','ic_us']
dev['run']=dev.run.astype(int);dev['ic_us']=(dev.force_initial_contact_s.astype(float)*1e6).round().astype(int)
df['ic_us']=((df.detected_start_source_time_s+df.sync_offset_s+df.target_ic_offset_s)*1e6).round().astype(int);df['row']=df.index
joined=dev.merge(df[key+['row']],on=key,how='outer',indicator=True,validate='one_to_one')
joined.to_csv(O/'coverage_join.csv',index=False)
valid=joined.query('_merge=="both"').row.astype(int).to_numpy()
assert len(dev)==639
print('join',joined._merge.value_counts().to_dict(),joined.query('_merge=="right_only"')[key+['row']].to_dict('records'))
for i in joined.query('_merge=="right_only"').row.astype(int):
 r=df.iloc[i];print('extra',r.subject,r.run,r.side,r.detected_start_source_time_s+r.target_ic_offset_s,r.detected_start_source_time_s+r.target_next_ic_offset_s)
for name,e in models.items():
 er=abs((e-true)[valid]);print('coverage',name,(er<=30).sum(0), 'all4',np.all(er<=30,axis=1).sum())
cur=[]
for k in np.linspace(0,1,1001):
    f=score(decode(true+k*(est-true)),both)
    cur.append([k,*f,f.mean()])
curve=pd.DataFrame(cur,columns=['k','landing','braking','propulsion','recovery','macro']);curve.to_csv(O/'empirical_k.csv',index=False)
print('k',curve[curve.macro>.85].iloc[-1].to_dict())
fig,ax=plt.subplots(figsize=(7,4),layout='constrained');ax.plot(curve.k,curve.macro);ax.axhline(.85,ls='--',color='gray');ax.set(xlabel='Fraction of empirical timing error retained (k)',ylabel='Participant-mean macro F1');fig.savefig(O/'empirical_k.png',dpi=150)
drv=pd.read_csv(E/'drive_pose_phase_v1/development_scores.csv').pivot(index='subject',columns='model',values='macro')
rng=np.random.default_rng(42);delta=drv.drive-drv.existing; print('drive delta CI',delta.mean(),np.percentile(rng.choice(delta,(100000,7)).mean(1),[2.5,97.5]))
for n in ['30ms','30ms_bias']:
 d=report[report.group.isin(subs)].pivot(index='group',columns='model',values='macro');delta=d[n]-d.frozen;print(n,'delta CI',delta.mean(),np.percentile(rng.choice(delta,(100000,7)).mean(1),[2.5,97.5]))
print('screen',ss[['grid_err','screen_err']].mean().to_dict(),ss.supported.sum(),ss[ss.supported][['grid_err','screen_err']].mean().to_dict())
