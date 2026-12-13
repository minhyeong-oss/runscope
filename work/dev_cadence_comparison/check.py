from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
out=Path(__file__).resolve().parent
root=out.parents[1]
d=pd.read_csv(root/'work/dev_landing_delay_gate/decisions_before_scoring.csv',usecols=['subject','run','side','source_row','H','R','T'])
assert set(d.subject)=={'Subj'+s for s in ['05','06','07','08','09','10','12']} and len(d)==460 and d.source_row.is_unique
meta=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/development_matched_strides.csv',usecols=['subject','run','side','detected_start_source_time_s','detected_stride_duration_s']).rename_axis('source_row').reset_index().rename(columns={'detected_start_source_time_s':'start','detected_stride_duration_s':'duration'})
keys=['subject','run','side','source_row']
d=d.merge(meta,on=keys,validate='one_to_one')
d['component_mid']=(d.R+d['T'])/2
d['rhythm']=d.H; d['offset']=d.H; d['neighbors']=False
for _,g in d.groupby(['subject','run','side']):
    g=g.sort_values('start')
    for j in range(1,len(g)-1):
        a,r,b=[g.iloc[k] for k in [j-1,j,j+1]]
        if max(abs(a.start+a.duration-r.start),abs(r.start+r.duration-b.start))>1/33+1e-9: continue
        i=g.index[j]
        d.loc[i,'neighbors']=True
        d.loc[i,'rhythm']=(r.H+(a.H+b.H)/2)/2
        d.loc[i,'offset']=(r.H+r.start+((a.H-a.start)+(b.H-b.start))/2)/2
d.to_csv(out/'prescore.csv',index=False)
scores=pd.read_csv(root/'work/dev_shift_direction/swap_fallback/scored.csv',usecols=keys+['Herr','Rerr'])
d=d.merge(scores,on=keys,validate='one_to_one')
assert len(d)==460
gt=d.H-d.Herr/1000;assert np.allclose(gt,d.R-d.Rerr/1000,rtol=0,atol=1e-9)
rows=[]
for m in ['H','component_mid','rhythm','offset','R','T']:
    err=(d[m]-gt)*1000; hit=abs(err)<=1000/33+1e-9
    if m=='H': base=hit
    d[m+'_hit']=hit
    for s,g in [('전체',d),*d.groupby('subject')]:
        ix=g.index
        rows.append(dict(model=m,subject=s,n=len(ix),hit=hit[ix].sum(),gain=(hit[ix]&~base[ix]).sum(),loss=(~hit[ix]&base[ix]).sum(),mae=abs(err[ix]).mean(),ae_delta_sum=(abs(err[ix])-abs(d.Herr[ix])).sum()))
s=pd.DataFrame(rows);s.to_csv(out/'results.csv',index=False)
print('neighbors',sum(d.neighbors));print(s[s.subject=='전체'].round(2).to_string(index=False))
print(s.pivot(index='subject',columns='model',values='hit'))
oracle=d[['H_hit','T_hit','R_hit']].any(axis=1)
print('single model oracle',sum(oracle))
f=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if f.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=f).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
rng=np.random.default_rng(20261205);ix=rng.integers(7,size=(50000,7))
for dx,(m,label) in zip([-.23,0,.23],[('component_mid','Ridge·TCN 중점'),('rhythm','연속 착지 간격'),('offset','이웃 보폭 오프셋')]):
    g=s[(s.subject!='전체')&(s.model==m)]
    net=(g.gain-g.loss).to_numpy();ci=np.quantile(100*net[ix].sum(axis=1)/g.n.to_numpy()[ix].sum(axis=1),[.025,.975]);print(m,'CI',ci)
    ax.bar(np.arange(7)+dx,net,width=.22,label=label)
ax.axhline(0,color='#444',lw=.8);ax.set(xticks=range(7),xticklabels=[s[-2:] for s in g.subject],xlabel='개발 참가자',ylabel='기존 하이브리드 대비 순증 보폭 수',title='착지 ±1프레임 · 복구한 보폭 수에서 새로 놓친 보폭 수를 뺀 값');ax.legend()
fig.savefig(out/'net_hits.png',dpi=150)
