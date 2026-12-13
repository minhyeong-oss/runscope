from pathlib import Path
import sys,numpy as np,pandas as pd
O=Path(__file__).resolve().parent; E=O.parent
sys.path.insert(0,str(E/'temporal_tcn_v1/src'))
from train_tcn import monotonic_decode
seq=np.load(E/'temporal_tcn_v1/artifacts/development_sequences_64.npz');s=seq['subjects']
comp=np.load(E/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
assert np.array_equal(s,comp['subjects']) and set(s)==set('Subj'+i for i in ['05','06','07','08','09','10','12'])
raw=pd.read_csv(E/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
true=raw[['target_ic_offset_s','target_ic_offset_s','target_propulsion_offset_s','target_recovery_offset_s']].to_numpy()*1000;true[:,1]+=30
err=pd.read_csv(E/'phase_boundary_audit_v1/signed_errors_ms.csv')[['IC','LE','BP','TO']].to_numpy();est=true+err
t=np.load(E/'phase_boundary_audit_v2/fold_offsets.npz')['times']*1000
to={'Mix':est[:,3]}
for name,key in [('Ridge','boundary'),('TCN','tcn')]:
    ph=np.stack([monotonic_decode(np.log(np.maximum(p,1e-8))) for p in comp[key]])
    to[name]=np.array([((tt[:-1]+tt[1:])/2)[np.flatnonzero(row[1:]!=row[:-1])[-1]] for tt,row in zip(t,ph)])
def metrics(x,stance):
    return np.array([abs(x).mean(),np.median(abs(x)),x.mean(),100*np.mean(abs(x)<=30),np.nanmean(abs(stance))])
keys=['MAE','MedAE','bias','within30_pct','stance_MAE']
rows=[];per=[]
for name,edge in to.items():
    x=edge-true[:,3]
    rows.append(['Twente pooled',name,*metrics(x,x-err[:,0])])
    for sub in np.unique(s):
        m=s==sub
        per.append([sub,name,*metrics(x[m],(x-err[:,0])[m])])
per=pd.DataFrame(per,columns=['subject','model',*keys]);per.to_csv(O/'participants.csv',index=False)
gen=np.random.default_rng(20261204);draw=gen.integers(0,7,(100000,7))
intervals=[]
for name,g in per.groupby('model'):
    rows.append(['Twente equal',name,*g[keys].mean()])
    delta=g.sort_values('subject')[keys].to_numpy()-per[per.model=='Mix'].sort_values('subject')[keys].to_numpy()
    for j,key in enumerate(keys):intervals.append([name,key,delta[:,j].mean(),*np.percentile(delta[:,j][draw].mean(1),[2.5,97.5])])
personal=pd.read_csv(O/'personal_pairs.csv').dropna(subset=['label_to'])
assert len(personal)==71
for name,col in [('Mix','decode_to'),('TCN','TCN'),('Ridge','Ridge')]:
    x=(personal[col]-personal.label_to)*1000
    stance=(x-1000*(personal.IC-personal.label_ic)).where(personal.stance_valid==True)
    rows.append(['personal',name,*metrics(x,stance)])
print('paired stance',stance.count())
pd.DataFrame(intervals,columns=['model','metric','delta','low','high']).to_csv(O/'paired_intervals.csv',index=False)
out=pd.DataFrame(rows,columns=['dataset','model',*keys]);out.to_csv(O/'metrics.csv',index=False)
print(out.round(2).to_string(index=False));print(pd.DataFrame(intervals).round(2).to_string(index=False))
# Match display rounding to the original, unrounded source-frame clock.
rnd=[]
for (sub,run),g in raw.groupby(['subject','run']):
    clk=pd.read_csv(E/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
    for i,r in g.iterrows():
        for j,event in [(0,'IC'),(3,'TO')]:
            v=r.detected_start_source_time_s+est[i,j]/1000;gt=r.detected_start_source_time_s+true[i,j]/1000
            if not clk[0]<=v<=clk[-1]:continue
            rnd.append([event,(clk[np.searchsorted(clk,v)]-gt)*1000,(clk[np.argmin(abs(clk-v))]-gt)*1000])
rnd=pd.DataFrame(rnd,columns=['event','ceil','nearest']);print(rnd.groupby('event').agg(['count','mean']))
# Paired, participant-resampled differences in pooled MAE and equal-participant MAE.
prev=pd.read_csv(E/'phase_boundary_audit_v2/metrics.csv');ci=[]
for key in ['IC_MAE','stance_MAE']:
    q=prev[prev.group.str.startswith('Subj')].pivot(index='group',columns='model',values=key)
    delta=(q['30ms_bias']-q.frozen).to_numpy();n=np.array([(s==sub).sum() for sub in q.index])
    for weighting,w in [('equal',np.ones_like(n)),('stride',n)]:
        vals=(delta*w)[draw].sum(1)/w[draw].sum(1)
        ci.append([key,weighting,np.average(delta,weights=w),*np.percentile(vals,[2.5,97.5])])
print('structure',ci)
drift=pd.read_csv(E/'twente_full_duration_sync_audit_v1/reports/trial_drift_summary_full.csv')
stable=raw.merge(drift,on=['subject','run'],how='left').classification.eq('STABLE_CONSTANT').to_numpy()
y=seq['y']
cur=[]
for k in np.linspace(0,1,1001):
    a,b,c,d=(true+k*err).T[:,:,None]
    p=np.where(t<a,4,np.where(t<b,1,np.where(t<c,2,np.where(t<d,3,4))))
    fs=[]
    for sub in np.unique(s[stable]):
        z=stable&(s==sub);cm=np.bincount((4*(y[z]-1)+p[z]-1).ravel(),minlength=16).reshape(4,4);fs.append(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))))
    cur.append([k,np.mean(fs)])
cur=pd.DataFrame(cur,columns=['k','macro']);cur.to_csv(O/'stable_k.csv',index=False);print(cur[cur.macro>.85].tail(1),np.unique(s[stable]))
