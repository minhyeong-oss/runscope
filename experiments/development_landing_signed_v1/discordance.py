from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'per_stride.csv')
meta=pd.read_csv(out.parent/'boundary_regression_v1/artifacts/development_matched_strides.csv').rename_axis('source_row').reset_index()
w=d.pivot(index=['subject','source_row'],columns='model',values='error_ms').reset_index().merge(meta,on=['subject','source_row'],validate='one_to_one')
assert set(w.subject)=={'Subj'+x for x in ('05','06','07','08','09','10','12')} and len(w)==460
tol=1000/33
r=w.Ridge.abs()<=tol+1e-9;h=w.Hybrid.abs()<=tol+1e-9
w=w.loc[r^h].copy()
w['winner']=np.where(r[w.index],'Ridge','Hybrid')
w['shift']=w.Hybrid-w.Ridge
w['same_tcn']=np.isclose(w.Hybrid,w.TCN,atol=.001)
w['toward_tcn']=(w.Hybrid-w.TCN).abs()<(w.Ridge-w.TCN).abs()-.001
w['miss_margin']=np.maximum(w.Ridge.abs(),w.Hybrid.abs())-tol
w['near5']=w.miss_margin<=5+1e-9
w['force_on_video_s']=w.detected_start_source_time_s+w.target_ic_offset_s
for m in ['Ridge','Hybrid','TCN']:w[m+'_on_video_s']=w.force_on_video_s+w[m]/1000
cols=['subject','source_row','run','side','winner','force_on_video_s','Ridge_on_video_s','Hybrid_on_video_s','TCN_on_video_s','Ridge','Hybrid','TCN','shift','same_tcn','toward_tcn','miss_margin','near5','sync_correlation','mean_tracked_foot_visibility']
w[cols].to_csv(out/'discordant_72.csv',index=False)
assert w.winner.value_counts().to_dict()=={'Hybrid':51,'Ridge':21}
for key,g in list(w.groupby('winner'))+list(w.groupby(['subject','winner'])):
 print(key,len(g),'R/H/T med',g[['Ridge','Hybrid','TCN']].median().round(1).tolist(),'shift med',round(g['shift'].median(),1),'later',sum(g['shift']>0),'close/same/border',g[['toward_tcn','same_tcn','near5']].sum().tolist(),'run',g.run.value_counts().to_dict(),'side',g.side.value_counts().to_dict())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
 font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
for name,subjects in [('focus',['Subj05','Subj10','Subj07','Subj12']),('other',['Subj06','Subj08','Subj09'])]:
 fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained',sharex=True)
 lim=np.ceil(w[['Ridge','Hybrid','TCN']].abs().to_numpy().max()/20)*20
 for ax,s in zip(axes.flat,subjects):
  g=w[w.subject==s].sort_values(['winner','run','side','source_row']); yy=np.arange(len(g))
  ax.axvspan(-tol,tol,color='#deeee9');ax.axvline(0,color='#294842',lw=1.6)
  ax.hlines(yy,g.Ridge,g.Hybrid,color='#9ba6a7',lw=1.4)
  for m,mk,col in [('TCN','|','#986919'),('Ridge','o','#1c69a1'),('Hybrid','x','#b13d29')]:
   ax.scatter(g[m],yy,marker=mk,color=col,s=39,zorder=4)
  ax.set(yticks=yy,yticklabels=[f'{r.run} {r.side[0].upper()}  #{r.source_row}' for r in g.itertuples()],xlim=(-lim,lim),ylim=(len(g)-.4,-.6),xlabel='힘판보다 빠름  ←  오차(ms)  →  늦음',title=f'{s}  ·  {len(g)}보폭')
  ax.tick_params(axis='y',labelsize=8)
 for ax in list(axes.flat)[len(subjects):]:ax.set_visible(False)
 handles=[Line2D([],[],marker=mk,color=c,linestyle='none',label=k) for k,mk,c in [('Ridge','o','#1c69a1'),('하이브리드','x','#b13d29'),('TCN','|','#986919')]]
 fig.legend(handles=handles,loc='outside lower center',ncol=3)
 fig.suptitle('같은 보폭의 착지 예측  |  힘판 접지 = 0 ms, 음영 = ±1프레임')
 fig.savefig(out/f'discordant_{name}.png',dpi=145);plt.close(fig)
