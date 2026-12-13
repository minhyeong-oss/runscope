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
            if not clock[0]<midpoint<clock[-1]:continue
            fr=int(np.searchsorted(ts,midpoint))
            original=predict(dual['models'],features(full,local,[duration]))[dual['config'][0]][0,2]+start
            constrained=hybrid.br.constrain(bounds)[0,2]+start
            assert base[0,changes[-1]]==3 and base[0,changes[-1]+1]==4
            phase=saved[(saved['clip']==cid)&(saved.frame_1based==fr+1)].iloc[0][side+'_stage']
            last=saved[(saved['clip']==cid)&(saved.frame_1based==fr)].iloc[0][side+'_stage']
            assert phase=='회복' and last=='추진'
            trace.append(dict(clip=cid,side=side,pose_ic_anchor=start,proposal_to=original,ridge_to=start+bounds[0,2],constrained_to=constrained,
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
df.to_csv(out/'personal_trace.csv',index=False)
common=df.dropna(subset=['label_to'])
for a in ['proposal_to','ridge_to','constrained_to','blend_pre_viterbi_to','decode_to','screen_to']:
    print(a,(1000*(common[a]-common.label_to)).mean(),common[a].notna().sum())
print('all max mapping',((df.screen_to-df.decode_to)*1000).max(),'decode minus constrained',((df.decode_to-df.constrained_to)*1000).describe())
print(common.groupby(['clip','side']).head(1).round(4).to_string(index=False))
