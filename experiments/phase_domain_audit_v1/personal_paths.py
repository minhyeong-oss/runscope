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
result=[]
for mode,kph in [('legacy', 7), ('legacy', 8.1), ('legacy', 9), ('legacy', 10), ('legacy', 12), ('30', 8.1), ('33', 8.1)]:
    for c in json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1]):
        cid=c['id']; ts=np.array(c['pts'])*c['num']/c['den']; frames=np.arange(c['first'],c['last']+1);clock=ts[frames-1]
        cache=np.load((study/'training_pose_30hz_v1'/(cid+'.npz') if mode=='legacy' else study/'pose_cfr_domain_audit'/f'{cid}_{mode}.npz'));t,p=cache['t'],cache['pose']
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
                feats=pd.DataFrame([hybrid.br.sample_features(table,int(a),int(b),side,direction,kph/3.6)])
                feats['detected_stride_duration_s']=duration
                bounds=br['model'].predict(feats[br['feature_names']].to_numpy())
                bp=hybrid.boundary_probabilities(feats,bounds,64)
                with torch.inference_mode(): logits=tcn((torch.from_numpy(full)-ck['normalization_mean'])/ck['normalization_std']).numpy()
                base=hybrid.decoded_hybrid(hybrid.softmax(logits),bp,np.array(hconf['classwise_tcn_weights']))
                phases=apply(contact,base,grid[None,:],local)[0]
                changes=np.where(phases[1:]!=phases[:-1])[0];assert list(phases[changes+1])==[1,2,3,4]
    
                edges=start+(grid[changes]+grid[changes+1])/2
                center=(grid[base[0]==1].mean()+contact.predict(local[:,::4,:].reshape(1,-1))[0]+.015)/2
                row=dict(clip=cid,side=side,anchor=start,IC=edges[0],LE=edges[1],BP=edges[2],IC30=min(start+center-.015,edges[2]-.030001),Mix=edges[3],mode=mode,kph=kph)
                for name,pr in [('TCN',hybrid.softmax(logits)[0]),('Ridge',bp[0])]:
                    dec=hybrid.tcn.monotonic_decode(np.log(np.clip(pr,1e-8,1)))
                    j=np.flatnonzero(dec[1:]!=dec[:-1])[-1]
                    row[name]=start+(grid[j]+grid[j+1])/2
                result.append(row)
pd.DataFrame(result).to_csv(out/'personal_events.csv',index=False)
