import csv,json,sys
from pathlib import Path
import cv2,joblib,numpy as np,pandas as pd,torch
out=Path(__file__).resolve().parent
study=out.parents[1]/'work/landing_blind_study_v2/private/landing_drive_20261203'
exp=next(p/'experiments' for p in out.parents if (p/'experiments/hybrid_v1').exists())
sys.path[:0]=[str(exp/'four_phase_dual_window_v1'),str(exp/'temporal_tcn_v1/src')]
from contact_fusion import hybrid, apply
from prepare_sequences import trial_features
torch.set_num_threads(2)
hconf=json.loads((exp/'hybrid_v1/artifacts/hybrid_v1.json').read_text())
for component in ['boundary_component','tcn_component']:
    item=hconf[component]
    assert hybrid.sha256(Path(item['path']))==item['sha256']
br=joblib.load(hconf['boundary_component']['path'])
ck=torch.load(hconf['tcn_component']['path'],map_location='cpu',weights_only=False)
tcn=hybrid.tcn.RunScopeTCN(26);tcn.load_state_dict(ck['model_state_dict']);tcn.eval()
contact=joblib.load(exp/'four_phase_dual_window_v1/fusion_contact.joblib')
speed=float(pd.read_csv(exp/'boundary_regression_v1/artifacts/development_matched_strides.csv',usecols=['speed_m_s']).speed_m_s.median())
from train import features,predict
dual=joblib.load(exp/'four_phase_dual_window_v1/four_phase.joblib')
trace=[]
curves={}
all_ic=[]
saved=pd.read_csv(study/'frozen_four_stage_30s/per_frame.csv')
labels=pd.read_csv(study/'assisted_30s/calibration_rater01_v1/labels.csv')

names=['미검출','착지','제동','추진','회복']
for c in json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1]):
    cid=c['id']; ts=np.array(c['pts'])*c['num']/c['den']; frames=np.arange(c['first'],c['last']+1);clock=ts[frames-1]
    cache=np.load(study/'training_pose_30hz_v1'/(cid+'.npz'));t,p=cache['t'],cache['pose']
    table=pd.DataFrame({'fps':np.full(len(t),1/np.median(np.diff(t)))})
    for j,name in {0:'nose',11:'left_shoulder',12:'right_shoulder',23:'left_hip',24:'right_hip',25:'left_knee',26:'right_knee',27:'left_ankle',28:'right_ankle',29:'left_heel',30:'right_heel',31:'left_foot_index',32:'right_foot_index'}.items():
        for k,key in enumerate(['x','y','visibility']):table[name+'_'+key]=p[:,j,k]
    stages={}
    for side in ['left','right']:
        peaks,_,direction=hybrid.br.detect_contacts(table,side);signals,_=trial_features(table,side)
        def sample(grid):
            return np.column_stack([np.interp(grid,t,s) for s in signals.values()])[None,:,:].astype('float32')
        strides=[]
        for a,b in zip(peaks,peaks[1:]):
            start=t[a];duration=t[b]-start
            grid=np.linspace(-.12,duration,64)
            full=sample(start+grid);local=sample(start+np.linspace(-.19,.29,64))
            feats=pd.DataFrame([hybrid.br.sample_features(table,int(a),int(b),side,direction,speed)])
            feats['detected_stride_duration_s']=duration
            bounds=br['model'].predict(feats[br['feature_names']].to_numpy())
            bp=hybrid.boundary_probabilities(feats,bounds,64)
            with torch.inference_mode(): logits=tcn((torch.from_numpy(full)-ck['normalization_mean'])/ck['normalization_std']).numpy()
            base=hybrid.decoded_hybrid(hybrid.softmax(logits),bp,np.array(hconf['classwise_tcn_weights']))
            phases=apply(contact,base,grid[None,:],local)[0]
            changes=np.where(phases[1:]!=phases[:-1])[0];assert list(phases[changes+1])==[1,2,3,4]

            midpoint=start+(grid[changes[-1]]+grid[changes[-1]+1])/2
            event_ic=start+(grid[changes[0]]+grid[changes[0]+1])/2
            if clock[0]<event_ic<clock[-1]:
                all_ic.append([cid,side,ts[np.searchsorted(ts,event_ic)],ts[np.argmin(abs(ts-event_ic))]])
            if not clock[0]<midpoint<clock[-1]:continue
            fr=int(np.searchsorted(ts,midpoint))
            ic=start+(grid[changes[0]]+grid[changes[0]+1])/2
            extra={}
            for name,pr in [('TCN',hybrid.softmax(logits)[0]),('Ridge',bp[0])]:
                dec=hybrid.tcn.monotonic_decode(np.log(np.clip(pr,1e-8,1)))
                j=np.flatnonzero(dec[1:]!=dec[:-1])[-1]
                extra[name]=start+(grid[j]+grid[j+1])/2
            near=lambda z:ts[np.argmin(abs(ts-z))]
            extra.update(IC=ic,IC_ceil=ts[np.searchsorted(ts,ic)],IC_near=near(ic),TO_near=near(midpoint))
            curves[cid,side,fr+1]=(start+grid,hybrid.softmax(logits)[0],t,p[:,29 if side=='left' else 30,2],p[:,31 if side=='left' else 32,2],p[:,27 if side=='left' else 28,2])
            original=predict(dual['models'],features(full,local,[duration]))[dual['config'][0]][0,2]+start
            constrained=hybrid.br.constrain(bounds)[0,2]+start
            assert base[0,changes[-1]]==3 and base[0,changes[-1]+1]==4
            phase=saved[(saved['clip']==cid)&(saved.frame_1based==fr+1)].iloc[0][side+'_stage']
            last=saved[(saved['clip']==cid)&(saved.frame_1based==fr)].iloc[0][side+'_stage']
            assert phase=='회복' and last=='추진'
            trace.append(dict(**extra,clip=cid,side=side,pose_ic_anchor=start,proposal_to=original,ridge_to=start+bounds[0,2],constrained_to=constrained,
                       blend_pre_viterbi_to=np.nan,decode_to=midpoint,screen_to=ts[fr],frame=fr+1,
                       anchored_ic_frame=int(a),grid_ms=1000*(grid[1]-grid[0])))
            mix=hybrid.softmax(logits)[0]*np.array(hconf['classwise_tcn_weights'])+bp[0]*(1-np.array(hconf['classwise_tcn_weights']))
            raw=mix.argmax(1)+1
            switches=np.flatnonzero((raw[1:]==4)&(raw[:-1]==3))
            if len(switches)==1:trace[-1]['blend_pre_viterbi_to']=start+(grid[switches[0]]+grid[switches[0]+1])/2

from functools import lru_cache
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


df=pd.DataFrame(trace);df['label_to']=np.nan
for (cid,side),g in df.groupby(['clip','side']):
    gt=labels[(labels.clip_id==cid)&(labels.side==side)&(labels.event=='toe_off')&labels.start_frame_1based.notna()].sort_values('start_frame_1based')
    v=gt.start_pts.to_numpy()*gt.time_base_num.to_numpy()/gt.time_base_den.to_numpy()
    for i,j in match(g.screen_to.to_numpy(),v,.120):df.loc[g.index[i],'label_to']=v[j]
    landing=labels[(labels.clip_id==cid)&(labels.side==side)&(labels.event=='landing')&labels.start_frame_1based.notna()].sort_values('start_frame_1based')
    times=landing.start_pts.to_numpy()*landing.time_base_num.to_numpy()/landing.time_base_den.to_numpy()
    for i,j in match(g.IC_ceil.to_numpy(),times,.120):df.loc[g.index[i],'label_ic']=times[j]
    for i,r in df.loc[g.index].dropna(subset=['label_ic','label_to']).iterrows():
        # Both annotations must belong to the same uninterrupted stance.
        if not np.isclose(v[np.searchsorted(v,r.label_ic):][:1],r.label_to).any():
            df.loc[i,'stance_valid']=False
        else:df.loc[i,'stance_valid']=True
df.to_csv(out/'personal_pairs.csv',index=False)
common=df.dropna(subset=['label_to']).copy()
assert len(common)==71
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,1,figsize=(9,8),layout='constrained')
for ax,(cid,g) in zip(axes,common.groupby('clip')):
    r=g.loc[(g.TCN-g.label_to).idxmax()]
    ticks,pr,pt,hv,tv,av=curves[cid,r.side,r.frame]
    x=(ticks-r.label_to)*1000
    for i,name in enumerate(['landing','braking','propulsion','recovery']):
        ax.plot(x,pr[:,i],label=name)
    for vis,n in [(hv,'heel vis.'),(tv,'toe vis.'),(av,'ankle vis.')]:
        ax.plot((pt-r.label_to)*1000,vis,ls=':',alpha=.7,label=n)
    for v,col,title in [(r.label_to,'k','label'),(r.Ridge,'#bf5b00','ridge'),(r.TCN,'#6b2ab7','TCN')]:
        ax.axvline((v-r.label_to)*1000,color=col,ls='--',label=title)
    ax.set(xlim=(-180,max(220,1000*(r.TCN-r.label_to)+40)),ylim=(-.05,1.05),title=f'{cid}, {r.side}, F{r.frame}: TCN {1000*(r.TCN-r.label_to):+.0f} ms, Ridge {1000*(r.Ridge-r.label_to):+.0f} ms')
    win=abs(pt-r.label_to)<.075
    print('example',cid,r.side,r.frame, (r.TCN-r.label_to)*1000,(r.Ridge-r.label_to)*1000, np.median(hv[win]),np.median(tv[win]))
axes[0].legend(ncol=5,fontsize=8);axes[-1].set_xlabel('Time relative to annotated toe-off (ms)')
fig.savefig(out/'personal_probabilities.png',dpi=155)
for kind,a,b in [('IC','IC_ceil','IC_near'),('TO','screen_to','TO_near')]:
    ref=df['label_'+kind.lower()]
    print('mapping personal',kind,ref.notna().sum(),1000*(df[a]-ref).mean(),1000*(df[b]-ref).mean())

icmap=[]
for (cid,side),g in pd.DataFrame(all_ic,columns=['clip','side','ceil','near']).groupby(['clip','side']):
    gt=labels[(labels.clip_id==cid)&(labels.side==side)&(labels.event=='landing')&labels.start_frame_1based.notna()].sort_values('start_frame_1based')
    ref=(gt.start_pts*gt.time_base_num/gt.time_base_den).to_numpy()
    for i,j in match(g.ceil.to_numpy(),ref,.120):
        icmap.append([(g.iloc[i][k]-ref[j])*1000 for k in ['ceil','near']])
print('ALL personal IC',len(icmap),np.mean(icmap,axis=0))
