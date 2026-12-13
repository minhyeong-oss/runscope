from pathlib import Path
import pandas as pd,numpy as np, matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
d=Path(__file__).resolve().parent
p=pd.read_csv(d/'locked.csv')
g=pd.read_csv(d.parent/'s10_slow_other/scored.csv',usecols=['force_frame']).sort_values('force_frame')
excluded=pd.read_csv(d.parents[1]/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv').query("subject=='Subj10' and run==99").window_index_0based.to_numpy()+331
s=np.sort(p['clip'].unique())
edges=np.r_[(350+s[0])/2,(s[:-1]+s[1:])/2,s[-1]+(s[-1]-s[-2])/2]
ix=np.digitize(g.force_frame,edges)-1
assert len(set(ix))==len(g) and np.all((ix>=0)&(ix<len(s)))
p['force']=p['clip'].map(dict(zip(s[ix],g.force_frame)))
assert not p.candidate.isin(excluded).any()
p['err']=p.candidate-p.force;p['hit']=p.err.abs().le(1)
p.to_csv(d/'scored.csv',index=False)
print(p[p.candidate.notna()].to_string(index=False))
print(p.groupby('px').agg(pred=('candidate','count'),TP=('hit','sum')))
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8,7.5),layout='constrained')
ax.axvspan(-1,1,color='#d9f1e4');ax.axvline(0,color='#648c77',lw=.6)
miss=8.5
for j,(px,t) in enumerate(p.groupby('px')):
 t=t.sort_values('clip');ax.scatter(np.where(t.candidate.isna(),miss,t.err.fillna(10)),np.arange(len(t))+(j-.5)*.24,label=f'{px} px',c=['#526378','#d66722'][j],marker=['s','o'][j])
ax.axvline(7.6,ls=':',color='gray');ax.grid(axis='y',alpha=.22);ax.set(xticks=[-1,0,1,2,3,4,5,6,7,miss,10],xticklabels=['-1','0','+1','+2','+3','+4','+5','+6','+7','미검출','대응 정답 없음'],yticks=np.arange(len(s)),yticklabels=['F%d'%v for v in s],title='10번 run99 오른발 · 뒤축 간격 3 px와 5 px 비교',xlabel='후보 - 힘판 접지 (프레임)',ylabel='보폭 (유사 장면 시작 프레임)');ax.tick_params(axis='x',labelsize=8);ax.invert_yaxis();fig.legend(loc='outside lower center',ncol=2)
fig.savefig(d/'strides.png',dpi=160)
