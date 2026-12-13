from pathlib import Path
from itertools import combinations
import hashlib,json,sys
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent
E=next(p/'experiments' for p in O.parents if (p/'experiments/phase_domain_audit_v1').exists())
sys.path.insert(0,str(E/'phase_domain_audit_v1'));from matching import match
src=O.parent/'independent_blind_subset_v1'
clips={c['id']:c for c in json.loads((src/'manifest.js').read_text()[14:-1])}
times={c:np.array(z['pts'])*z['num']/z['den'] for c,z in clips.items()}
records=[];hs={}
for i in range(1,5):
 name=f'rater0{i}';p=Path.home()/'Downloads'/f'runscope_blind_subset_{name}.csv'
 hs[name]=hashlib.sha256(p.read_bytes()).hexdigest();d=pd.read_csv(p)
 assert set(d.rater_id)=={name} and set(d.status)=={'complete'} and set(d.clip_id)==set(clips)
 for c,z in clips.items():
  g=d[d.clip_id==c];assert g.clip_sha256.eq(z['sha']).all() and (g.event=='clip_status').sum()==1
  for r in g[g.event!='clip_status'].itertuples():
   assert r.side in ('left','right') and r.event in ('landing','toe_off') and r.time_base_num==z['num'] and r.time_base_den==z['den']
   f=int(r.start_frame_1based);assert 1<=f<=len(z['pts']) and r.end_frame_1based==f and r.start_pts==r.end_pts==z['pts'][f-1]
   assert abs(r.start_ms_from_first_frame-(times[c][f-1]-times[c][0])*1000)<.001
   records.append([name,c,r.side,r.event,f,times[c][f-1]])
cols=['id','clip','side','event','f','t'];df=pd.DataFrame(records,columns=cols)
assert not df.duplicated().any()
ev=pd.read_csv(E/'phase_domain_audit_v1/personal_events.csv');ev=ev[(ev['mode']=='legacy')&(ev.kph==8.1)]
groups=['clip','side','event']
for m in json.loads((src/'frame_map.json').read_text()):
 c=m['id'];ts=times[c]
 for r in ev[ev['clip']==m['clip']].itertuples():
  for k,t in [('landing',r.IC),('toe_off',r.Mix)]:
   if ts[0]<=t<=ts[-1]:records.append(['model',c,r.side,k,1+abs(ts-t).argmin(),t])
v=pd.DataFrame(records,columns=cols)
# Descriptive alignment of marks on same event: max 120 ms, never used for strict F1.
ids=sorted(df.id.unique());details=[];summary=[]
for a,b in [*combinations(ids,2),*(('model',n) for n in ids)]:
 for event in ['landing','toe_off']:
  sub=v[v.event==event]
  for (c,side),g in sub.groupby(['clip','side']):
   x=g[g.id==a].sort_values('t');y=g[g.id==b].sort_values('t')
   hits=[len(match(x.f.to_numpy(),y.f.to_numpy(),tol)) for tol in range(4)]
   pairs=match(x.t.to_numpy(),y.t.to_numpy(),.120)
   signed=[1000*(x.iloc[i].t-y.iloc[j].t) for i,j in pairs]
   details.append([a,b,event,c,side,len(x),len(y),*hits,signed])
  parts=[p for p in details if p[:3]==[a,b,event]]
  nx,ny,h0,h1,h2,h3=np.sum([p[5:11] for p in parts],axis=0);dt=sum([p[-1] for p in parts],[])
  summary.append([a,b,event,nx,ny,h1,*[2*n/(nx+ny) for n in (h0,h1,h2,h3)],len(dt),np.mean(dt),np.median(dt),np.mean(np.abs(dt))])
tab=pd.DataFrame(summary,columns=['a','b','event','N_a','N_b','hits1','F0','F1','F2','F3','matched120','mean_ms','median_ms','MAE_ms'])
tab.to_csv(O/'agreement.csv',index=False)
pd.DataFrame(details,columns=['a','b','event','clip','side','N_a','N_b','hits0','hits1','hits2','hits3','signed_ms']).to_csv(O/'by_clip_side.csv',index=False)
print(tab.round(3).to_string(index=False))
# Flag consensus discrepancies without seeing model scores in the grouping logic.
cross=[]
for (c,side,et),g in df.groupby(groups):
 # 120 ms correspondence gate is diagnostic; require max 2-frame distance to median and 3+ raters for agreement.
 for _,q in g.sort_values('t').groupby(g.sort_values('t').t.diff().gt(.120).cumsum()):
  q=q.sort_values('f');med=q.f.median()
  good=q.id.nunique()==len(q) and len(q)>=3 and q.f.max()-q.f.min()<=4 and max(abs(q.f-med))<=2 and q.f.diff().dropna().le(2).all()
  cross.append([c,side,et,*[','.join(map(str,q[q.id==s].f)) for s in ids],med if good else None,'agreement' if good else 'review'])
cr=pd.DataFrame(cross,columns=[*groups,*ids,'median_frame','status']);cr.to_csv(O/'review.csv',index=False)
print(pd.crosstab(cr.event,cr.status));print(cr[cr.status=='review'].to_string(index=False))
print('identical pair',[(a,b) for a,b in combinations(ids,2) if set(map(tuple,df[df.id==a].iloc[:,1:].values))==set(map(tuple,df[df.id==b].iloc[:,1:].values))])
(O/'input_hashes.json').write_text(json.dumps(hs,indent=2))
