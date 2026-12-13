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
import matplotlib.pyplot as plt
from matching import match
rows=[]
fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
for ax,(model,pred) in zip(axes,to.items()):
    for idx,sub in enumerate(sorted(set(s))):
        x=(pred-true[:,3])[s==sub]
        rows.append([sub,model,len(x),x.mean(),*np.percentile(x,[10,50,90])])
        ax.plot(np.sort(x),np.arange(1,len(x)+1)/len(x),label=sub)
    ax.axvline(0,c='gray',ls=':');ax.set(title=model,xlabel='Toe-off signed error (ms)')
axes[0].set_ylabel('Cumulative fraction');axes[-1].legend(fontsize=8);fig.savefig(O/'participants.png',dpi=155)
pd.DataFrame(rows,columns=['subject','model','n','mean','p10','p50','p90']).to_csv(O/'distribution.csv',index=False)
print('Speeds',raw.groupby('run').speed_m_s.unique())
a=np.load(E/'phase_boundary_audit_v2/fold_offsets.npz')
rounding=[]
for (sub,run),g in raw.groupby(['subject','run']):
    clk=pd.read_csv(E/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
    for i,r in g.iterrows():
        for variant,bias in [('30ms',0),('30ms_fold_bias',a['correction'][i])]:
            for name,ref,x in [('IC',true[i,0],min(1000*(a['onset'][i]+bias),est[i,2]-30.001)),('TO',true[i,3],est[i,3])]:
                v=r.detected_start_source_time_s+x/1000;gt=r.detected_start_source_time_s+ref/1000
                if clk[0]<=v<=clk[-1]:rounding.append([variant,name,1000*(clk[np.searchsorted(clk,v)]-gt),1000*(clk[np.argmin(abs(clk-v))]-gt)])
pd.DataFrame(rounding,columns=['variant','edge','ceil','nearest']).groupby(['variant','edge']).agg(['mean','count']).to_csv(O/'twente_rounding.csv')
sys.path.insert(0,str(E/'boundary_regression_v1/src'))
import train_boundary_regression as br
j=pd.read_csv(E/'phase_boundary_audit_v2/coverage_join.csv')
j=j[j.split=='development_oof'];assert len(j)==639
m=pd.read_csv(E/'toeoff_path_audit_v1/misses.csv')
print('far/near',m[m.primary=='opposite_only'].side.value_counts(),j.side.value_counts())
z=j[j.subject.isin(['Subj09','Subj10'])].copy()
z.groupby(['subject','side']).force_stride_duration_s.agg(n='size',min_s='min',p10=lambda x:x.quantile(.1),median='median',p90=lambda x:x.quantile(.9),within550=lambda x:(x<=.55).sum(),within580=lambda x:(x<=.58).sum()).to_csv(O/'stride_duration.csv')
low=m[m.flag_sync_low].copy();assert len(low)==109
bands=[]; recover=np.zeros(3,int)
for (sub,run,side),g in low.groupby(['subject','run','side']):
    p=pd.read_csv(E/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    peaks=br.detect_contacts(p,side)[0];dt=np.diff(peaks)/p.fps.iloc[0]
    candidates=p.source_time_s.to_numpy()[peaks[:-1][(dt>=.45)&(dt<=1.2)]]
    used=raw[(raw.subject==sub)&(raw.run==run)&(raw.side==side)].detected_start_source_time_s.to_numpy()
    free=np.array([v for v in candidates if not np.isclose(v,used,atol=1e-5,rtol=0).any()])
    refs=np.sort((g.force_initial_contact_s-g.sync_offset_s).to_numpy())
    for ref in refs:
        nearest=lambda arr: min(abs(arr-ref),default=np.inf)*1000
        bands.append([sub,run,side,nearest(candidates),nearest(free)])
    for i,lim in enumerate([.14,.17,.2]):recover[i]+=len(match(refs,free,lim+1e-9))
f=pd.DataFrame(bands,columns=['subject','run','side','any_ms','free_ms']);f.to_csv(O/'low_sync.csv',index=False)
print('bins any/free',[(k,np.histogram(f[k],[0,140.00001,170.00001,200.00001,280.00001,np.inf])[0]) for k in ['any_ms','free_ms']], 'unique rescued',recover)
