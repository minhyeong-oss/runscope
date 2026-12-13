from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
dest=Path(__file__).resolve().parent;out=dest.parent
t=pd.read_csv(dest/'video_calls.csv')
g=pd.read_csv(out/'multi_open_event_scores.csv').query("subject=='Subj06' and run==99 and side=='right'").video_clock_s.to_numpy()*33+1
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv').query("subject=='Subj06' and run==99").window_index_0based.to_numpy()+331
edges=np.r_[354,(t.start.values[1:]+t.start.values[:-1])/2,718.5]
g=g[(g>=edges[0])&(g<=edges[-1])&~np.isin(np.rint(g),ex)]
print('gt',g,'ex',ex)
groups=[g[(g>=a)&(g<b)] for a,b in zip(edges,edges[1:])]
assert all(len(x)<=1 for x in groups)
t['force']=[x[0] if len(x) else np.nan for x in groups]
for key in ['fixed','toe','pose_toe']:
 t.loc[t[key].isin(ex),key]=np.nan
 t[key+'_err']=t[key]-t.force
 print(key,'hits',t[key+'_err'].abs().le(1+1e-8).sum(),'preds',t[key].count())
print(t[['start','force','fixed_err','toe_err','pose_toe_err']].round(3).to_string(index=False))
t.to_csv(dest/'scored.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,2,figsize=(10,7),layout='constrained')
for ax,sel,cols,title in [(axes[0],t,['fixed','toe'],'신발 앞코 영상 판독 · 전체 15보폭'),(axes[1],t[t.pose_toe.notna()&(t.fixed!=t.pose_toe)],['fixed','pose_toe'],'포즈 발끝 보조 분석 · 선택이 다른 보폭')]:
 y=np.arange(len(sel))
 ax.axvspan(-1,1,color='#dbf0df');ax.axvline(0,color='gray',lw=.7)
 for i,(c,name) in enumerate(zip(cols,['유사 장면 +1','앞코 첫 감속' if ax==axes[0] else '포즈 발끝 첫 감속'])):
  e=sel[c+'_err'];ax.scatter(e,y+(i-.5)*.21,label=name,s=46,marker=['o','D'][i],color=['#346bb2','#ba5527'][i]); 
  for yy in y[e.isna() & sel.force.notna()]:ax.text(2,yy+.1,'판독 불가',fontsize=8,color='#555')
 for yy in y[sel.force.isna()]:ax.text(-2,yy,'힘판 이벤트 없음',fontsize=8)
 ax.set(yticks=y,yticklabels=['F%d'%n for n in sel.start],xlim=(-6,5),xlabel='예측 − 힘판 접지 (프레임)',title=title);ax.invert_yaxis();ax.grid(axis='y',alpha=.18);ax.legend(loc='lower right',fontsize=8)
fig.suptitle('Twente 개발군 06번 · run99 오른발    |    녹색 영역은 ±1프레임 적중')
fig.savefig(dest/'comparison.png',dpi=165)
