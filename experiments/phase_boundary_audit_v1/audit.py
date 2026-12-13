from pathlib import Path
from itertools import combinations,product
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
E=O.parent
seq=np.load(E/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
oof=np.load(E/'four_phase_dual_window_v1/fusion_development_oof.npz')
y=seq['y']; s=seq['subjects']; sub,si=np.unique(s,return_inverse=True)
assert np.array_equal(oof['subjects'],s) and np.array_equal(oof['source_rows'],seq['source_rows'])
df=pd.read_csv(E/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
edges=df[['target_ic_offset_s','target_ic_offset_s','target_propulsion_offset_s','target_recovery_offset_s']].to_numpy()*1000
edges[:,1]+=30
t=np.empty_like(y,dtype=float); rows=[]; fr=[]
for (subject,run),g in df.groupby(['subject','run']):
    p=pd.read_csv(E/f'boundary_regression_v1/artifacts/raw_pose/{subject}_run{run}_side_10s_to_22s_mediapipe.csv')
    clk=p.source_time_s.to_numpy();fr.extend(p.fps.unique())
    start=g.detected_start_source_time_s.to_numpy()
    grid=np.linspace(np.interp(start-.12,clk,np.arange(len(p))),np.interp(start+g.detected_stride_duration_s,clk,np.arange(len(p))),64).T
    t[g.index]=(np.interp(grid,np.arange(len(p)),clk)-start[:,None])*1000
    x=p[['left_hip_x','right_hip_x']].mean(axis=1).interpolate(limit_direction='both').to_numpy()
    direction=np.sign(np.nanmedian(p.nose_x-x));vel=savgol_filter(direction*x,7,2,deriv=1,delta=1/33)
    for i,r in g.iterrows():
        a=r.detected_start_source_time_s; ic,_,bp,to=edges[i]/1000
        win=np.flatnonzero((clk>=a+ic)&(clk<=a+to))
        if len(win)<3:continue
        dist=direction*(p[[r.side+'_heel_x',r.side+'_foot_index_x']].mean(axis=1).to_numpy()-x)
        crossings=[j for j in win[:-1] if dist[j]>=0 and dist[j+1]<0]
        cross=np.nan
        if len(crossings)==1:
            j=crossings[0];cross=clk[j]+(clk[j+1]-clk[j])*dist[j]/(dist[j]-dist[j+1])
        rows.append([subject,run,i,(clk[win[np.argmin(vel[win])]]-a-bp)*1000,(cross-a-bp)*1000])
pd.DataFrame(rows,columns=['subject','trial','row','velocity_min_err_ms','foot_pelvis_err_ms']).to_csv(O/'proxies.csv',index=False)
def decode(e):
    a,b,c,d=e.T[:,:,None]
    return np.where(t<a,4,np.where(t<b,1,np.where(t<c,2,np.where(t<d,3,4))))
assert np.array_equal(decode(edges),y)
pred=oof['predicted']
est=np.array([((tt[1:]+tt[:-1])/2)[pp[1:]!=pp[:-1]] for pp,tt in zip(pred,t)])
assert np.array_equal(decode(est),pred)
keys=['IC','LE','BP','TO']; phases=['landing','braking','propulsion','recovery']
def scores(p):
    cm=np.bincount(((si[:,None]*16+(y-1)*4+p-1).ravel()),minlength=112).reshape(7,4,4)
    return (2*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean(0)
def info(e):
    f=scores(decode(e))
    return np.r_[f,f.mean(),np.abs(e-edges).mean(0)]
cols=phases+['macro']+[k+'_mae_ms' for k in keys]
print('fps',set(fr),'n landing grid',np.mean((y==1).sum(1)), 'width',np.mean(est[:,1]-est[:,0]))
print('errors mean,mae,p10,median,p90',np.round(np.vstack([(est-edges).mean(0),np.abs(est-edges).mean(0),np.percentile(est-edges,[10,50,90],axis=0)]),2))
print('baseline',info(est));rng=np.random.default_rng(42)
fusion=pd.read_csv(E/'four_phase_dual_window_v1/fusion_loso.csv');delta=fusion.delta.to_numpy()
print('paired ci',np.percentile(rng.choice(delta,(100000,7)).mean(1),[2.5,97.5]))
signed=pd.DataFrame(est-edges,columns=keys);signed['subject']=s;signed.to_csv(O/'signed_errors_ms.csv',index=False)
axes={'IC':[0,1],'BP':[2],'TO':[3]};curves=[]
for n in [1,2,3]:
 for group in combinations(axes,n):
    for ms in np.unique(np.r_[np.arange(0,93,2),np.arange(1,4)*1000/33]):
        vals=[]
        for signs in product([-1,1],repeat=n):
            e=edges.copy()
            for k,sign in zip(group,signs):e[:,axes[k]]+=sign*ms
            # Project crossing boundaries in time order and retain every stride.
            vals.append(info(np.maximum.accumulate(e,axis=1)))
        curves.append(['+'.join(group),ms,*np.mean(vals,axis=0)])
curve=pd.DataFrame(curves,columns=['perturbed','amplitude_ms',*cols]);curve.to_csv(O/'sensitivity.csv',index=False)
print('cross threshold first',curve[curve.macro<=.85].groupby('perturbed').first().amplitude_ms)
print('one frame',curve[np.isclose(curve.amplitude_ms,1000/33)][['perturbed','macro']].values)
_,trial=np.unique(df.subject+'_'+df.run.astype(str),return_inverse=True)
sim=[]
for bound in [0,5,10,15,20,30,45,60]:
 vals=[]
 for _ in range(200):
    shift=rng.uniform(-bound,bound,21)[trial]+rng.uniform(-500/33,500/33,len(y))
    vals.append(info(edges+shift[:,None]))
 sim.append([bound,*np.mean(vals,axis=0)])
noise=pd.DataFrame(sim,columns=['sync_uniform_halfwidth_ms',*cols]);noise.to_csv(O/'noise.csv',index=False);print(noise.round(3).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for group,g in curve.groupby('perturbed'):
 ax[0].plot(g.amplitude_ms,g.macro,label=group)
ax[0].axhline(.85,color='k',ls='--');ax[0].set(xlabel='Imposed boundary displacement (ms)',ylabel='Participant-mean macro F1',title='Timing tolerance on 460 matched strides');ax[0].legend(fontsize=8,ncol=2)
ax[1].boxplot(est-edges,tick_labels=keys,showfliers=False);ax[1].axhline(0,color='k',ls='--');ax[1].set(ylabel='Prediction minus reference (ms)',title='Frozen baseline timing errors')
fig.savefig(O/'tolerance.png',dpi=155)
print('proxies',[(len(v.dropna()),round(v.abs().mean(),2)) for _,v in pd.read_csv(O/'proxies.csv').iloc[:,-2:].items()])
print('twente braking fraction',np.percentile((est[:,2]-est[:,1])/(est[:,3]-est[:,0]),[10,50,90]))
# Recover earlier Hybrid's held-out outputs from its saved components.
import sys
sys.path.insert(0,str(E/'hybrid_v1/src'))
import evaluate_hybrid as h
comp=np.load(E/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
assert np.array_equal(y,comp['truth']) and np.array_equal(s,comp['subjects'])
old=h.decoded_hybrid(comp['tcn'],comp['boundary'],h.CONFIGS['tcn_landing_equal_others'])
drive=np.load(E/'drive_pose_phase_v1/development_predictions.npz')
assert np.array_equal(drive['source_rows'],seq['source_rows'])
models=[]
for name,p in [('Hybrid',old),('Frozen',pred),('Drive',drive['predicted'])]:
    e=np.array([((tt[1:]+tt[:-1])/2)[pp[1:]!=pp[:-1]] for pp,tt in zip(p,t)])
    models.append([name,*info(e)])
pd.DataFrame(models,columns=['model',*cols]).to_csv(O/'models.csv',index=False)
