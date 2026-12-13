from pathlib import Path
import sys,json
import pandas as pd,numpy as np,torch,joblib
from sklearn.metrics import f1_score
from scipy.optimize import linear_sum_assignment
d=Path(__file__).resolve().parent;root=d.parents[1];archive=root/'experiments/twente_reference_109_baselines'
sys.path.insert(0,str(root/'experiments/riglet_overground_landing_v1/src'))
import evaluate_twente_transfer as ref
torch.set_num_threads(2)
h=torch.load(ref.TCN_BASE,map_location='cpu',weights_only=True)
assert not set(h['development_subjects'])&{'Subj04','Subj11'} and set(s for s,r in ref.historical.TRIALS)=={'Subj04','Subj11'}
c,x,_=ref.prepare_candidates(h);ridge=joblib.load(ref.RIDGE_BASE)
bp=ref.hybrid.boundary_probabilities(c,ridge['model'].predict(c[ridge['feature_names']].to_numpy()),64)
net=ref.tcn.RunScopeTCN(h['input_features']).eval();net.load_state_dict(h['model_state_dict'])
with torch.inference_mode():
 logits=net(torch.from_numpy((x-h['normalization_mean'].numpy())/h['normalization_std'].numpy())).numpy()
w=np.array(json.loads(ref.HYBRID_BASE.read_text())['classwise_tcn_weights'])
base=ref.hybrid.decoded_hybrid(ref.hybrid.softmax(logits),bp,w)
pred={s:base.copy() for s in ('hybrid','rhythm','five')}
for _,g in c.groupby(ref.KEYS):
 g=g.sort_values('start_s')
 conn=np.abs((g.start_s+g.detected_stride_duration_s).values[:-1]-g.start_s.values[1:])<=1/33+1e-9
 H=np.array([c.at[i,'sample_times'][np.where(base[i]==1)[0][0]] for i in g.index])
 for j,i in enumerate(g.index):
  if not (0<j<len(g)-1 and conn[j-1:j+1].all()):continue
  grid=c.at[i,'sample_times'];target=(H[j]+(H[j-1]+H[j+1])/2)/2
  width=np.sum(base[i]==1);end=np.where(base[i]==3)[0][0];k=int(np.clip(np.argmin(abs(grid-target)),1,end-width-1))
  v=pred['rhythm'][i];v[:k]=4;v[k:k+width]=1;v[k+width:end]=2
  if 2<=j<len(g)-2 and conn[j-2:j+2].all():pred['five'][i]=v
keys=[*ref.KEYS,'candidate_frame'];c=c.rename(columns={'start':'candidate_frame'})
ev=c[keys].copy()
for name,v in pred.items():ev[name]=[s[np.where(l==1)[0][0]] for s,l in zip(c.sample_times,v)]
ev.to_csv(d/'predictions.csv',index=False)
fr=pd.read_csv(archive/'frame_predictions.csv.gz').query("model=='twente_hybrid'").copy();ev0=pd.read_csv(archive/'landing_events.csv').query("model=='twente_hybrid'")
paired=ev0.merge(ev,on=keys,validate='one_to_one');assert len(paired)==109 and np.allclose(paired.hybrid,paired.predicted_ic_video_s)
ix=c.reset_index().set_index(keys)['index']
for key,g in fr.groupby(keys):
 i=ix.loc[key];grid=c.at[i,'sample_times'];idx=np.abs(g.native_video_time_s.to_numpy()[:,None]-grid).argmin(axis=1)
 for name,v in pred.items():fr.loc[g.index,name]=v[i,idx]
assert len(fr)==2661 and (fr.hybrid==fr.prediction).all()
gt=pd.read_csv(ref.AUDIT).query("split=='historical_reference'").copy();gt['force']=gt.force_initial_contact_s-gt.sync_offset_s
assert len(gt)==147
rows=[]
for sub in ['Subj04','Subj11','pooled']:
 f=fr if sub=='pooled' else fr[fr.subject==sub];p=paired if sub=='pooled' else paired[paired.subject==sub];a=gt if sub=='pooled' else gt[gt.subject==sub];e=ev if sub=='pooled' else ev[ev.subject==sub]
 for name in pred:
  stages=f1_score(f.truth,f[name],labels=[1,2,3,4],average=None);err=p[name]-p.force_ic_video_s
  tp=0
  for key,g in a.groupby(ref.KEYS):
   q=e.set_index(ref.KEYS).sort_index();z=q.loc[[key],name].to_numpy() if key in q.index else np.array([])
   dist=abs(z[:,None]-g.force.to_numpy());ok=dist<=1/33+1e-9;i,j=linear_sum_assignment(np.where(ok,dist,10000));tp+=int(ok[i,j].sum())
  rows.append([sub,name,len(p),len(f),*stages,stages.mean(),(abs(err)<=1/33+1e-9).sum(),len(e),len(a),tp,2*tp/(len(e)+len(a))])
tab=pd.DataFrame(rows,columns='subject model strides frames landing braking propulsion recovery macro matched_hits predictions force_events tp event_f1'.split())
tab.to_csv(d/'summary.csv',index=False);print(tab.round(4).to_string(index=False))
