from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
a=d.parents[1]/'experiments/twente_reference_109_baselines'
e=pd.read_csv(a/'landing_events.csv'); f=pd.read_csv(a/'frame_predictions.csv.gz')
keys=['subject','run','side','candidate_frame']
models={'timing':'시간 규칙','ridge':'Ridge','random_forest':'Random Forest','extra_trees':'Extra Trees','twente_tcn':'TCN','twente_hybrid':'우리 하이브리드'}
def truth(df,cols):
 return df[cols].sort_values(cols).reset_index(drop=True)
assert set(e.model)==set(f.model)==set(models)
rows=[]
for model in models:
 v=e[e.model==model];p=f[f.model==model]
 for df,sub,cols in [(e,v,keys+['force_ic_video_s']),(f,p,keys+['native_video_time_s','truth'])]:
  assert truth(sub,cols).equals(truth(df[df.model=='twente_hybrid'],cols))
 assert len(v)==109 and len(p)==2661 and not v.duplicated(keys).any() and not p.duplicated(keys+['native_video_time_s']).any()
 for subject,n in [('Subj04',59),('Subj11',50),('합산',109)]:
  ev=v if n==109 else v[v.subject==subject];fr=p if n==109 else p[p.subject==subject];assert len(ev)==n
  hits=(abs(ev.predicted_ic_video_s-ev.force_ic_video_s)<=1/33+1e-9).sum()
  stage=f1_score(fr.truth,fr.prediction,labels=[1,2,3,4],average=None)
  rows.append([subject,model,n,hits,hits/n,(hits/n+sum(stage[1:]))/4,stage.mean()])
t=pd.DataFrame(rows,columns=['subject','model','strides','hits','rate','mixed','macro'])
t.to_csv(d/'baselines_one_frame.csv',index=False)
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(3,3,figsize=(13,9),sharex=True,sharey=True,layout='constrained');y=np.arange(6)
for i,(s,title) in enumerate([('Subj04','04번 · 59보폭'),('Subj11','11번 · 50보폭'),('합산','합산 · 109보폭')]):
 g=t[t.subject==s].set_index('model').loc[list(models)]
 for j,(col,lab) in enumerate([('rate','착지 적중률 (±1프레임)'),('mixed','4단계 혼합 평균'),('macro','기존 프레임 Macro F1')]):
  ax=axs[i,j];ax.barh(y,g[col],height=.57,color=['#9aaec1']*5+['#00786f']);ax.set_yticks(y,list(models.values()));ax.set(xlim=(0,1.04),xticks=[0,.25,.5,.75,1],title=f'{title}  |  {lab}');ax.tick_params(labelsize=9);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
  for k,r in enumerate(g.itertuples()):ax.text(getattr(r,col)+.012,k,(f'{r.hits}/{r.strides} · ' if j==0 else '')+f'{getattr(r,col):.3f}',va='center',fontsize=8)
axs[0,0].invert_yaxis();fig.savefig(d/'baselines_one_frame.png',dpi=170)
print(t.round(4).to_string(index=False))
