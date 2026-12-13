from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
s=pd.read_csv(out/'dev_one_frame_motion_prescore.csv').query('censored==0').dropna(subset=['motion'])
pairs=[]
for _,g in s.groupby(['subject','run','side']):
    for i,j in combinations(g.index,2):
        a,b=sorted([i,j],key=lambda k:s.at[k,'motion'])
        if s.at[a,'motion']<s.at[b,'motion'] and s.at[a,'onset']>s.at[b,'onset']:
            pairs.append((a,b))
assert len(pairs)==62
s=s.loc[sorted(set(i for pair in pairs for i in pair))].copy()
idx=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')['source_rows']
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
bundle=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
assert np.array_equal(bundle['subjects'],d.subject)
for (sub,run,side),g in s.groupby(['subject','run','side']):
    assert sub in ['Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12']
    p=pd.read_csv(exp/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
    t=p.source_time_s
    for k,v in g.iterrows():
        times=[v.early,v.old]; frames=np.rint(np.array(times)*33).astype(int)
        assert np.allclose(t.loc[frames],times)
        r=d[(d.subject==sub)&(d.run==run)&(d.side==side)&(np.rint(d.start*33)==frames[1])]
        assert len(r)==1
        r=r.iloc[0];grid=np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
        pp=np.interp(times,grid,bundle['tcn'][r.name,:,0],left=np.nan,right=np.nan)
        s.loc[k,'rise']=pp[1]-pp[0]
        s.loc[k,'toe']=100*np.diff(p.loc[frames,f'{side}_foot_index_y'])[0]
        s.loc[k,'frame']=frames[1]+1
feat=['onset','rise','toe']
s.to_csv(out/'dev_22_signals_prescore.csv',index_label='id')
pd.DataFrame(pairs,columns=['a','b']).to_csv(out/'dev_62_pairs_prescore.csv',index=False)
keys=['subject','run','side','i','j']
score=s.reset_index().merge(pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['old_abs','new_abs']),validate='one_to_one',on=keys).set_index('index')
delta=score.new_abs-score.old_abs
records=[]
for a,b in pairs:
    if delta[a]*delta[b]>=0:continue
    v=s.loc[a]
    records.append(dict(sub=v.subject,run=v.run,foot=v.side,a=a,b=b,fa=int(v.frame),fb=int(s.at[b,'frame']),reverse=delta[a]<0,**{f'{m}_{q}':s.at[k,m] for m in feat for q,k in [('A',a),('B',b)]}))
tab=pd.DataFrame(records).sort_values(['sub','run','foot','reverse','fa','fb']).reset_index(drop=True)
assert len(tab)==22 and tab.reverse.sum()==3
print(tab.to_string(index=False));print("unique",len(set(tab.a)|set(tab.b)))
tab.to_csv(out/'dev_22_paired_features.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,3,figsize=(13,9),sharey=True,layout='constrained')
for ax,m,label in zip(axs,feat,['상승 시작 (전방 후보 기준 ms)','두 후보 사이 TCN 확률 변화','발끝 수직 이동 (화면 높이 %, 아래 +)']):
    for i,r in tab.iterrows():
        color='#b74920' if r.reverse else '#216d85'
        aa,bb=r[m+'_A'],r[m+'_B']
        ax.plot([aa,bb],[i,i],lw=1.5,color=color)
        ax.scatter(bb,i,s=43,facecolor='white',edgecolor=color,zorder=3);ax.scatter(aa,i,s=24,color=color,zorder=4)
        if i and (tab.loc[i-1,['sub','run','foot']]!=r[['sub','run','foot']]).any():ax.axhline(i-.5,color='#c0c5cc',lw=.9)
    ax.axvline(0,color='#888',ls=':',lw=.8);ax.set_xlabel(label);ax.grid(axis='x',alpha=.13)
axs[0].set_yticks(tab.index,[f"{r.sub[-2:]} · {r.run} {r.foot[0].upper()}   F{r.fa} / F{r.fb}" for r in tab.itertuples()]);axs[0].invert_yaxis()
fig.suptitle('개발군 22쌍  |  ● 수평 이동이 작고 상승이 늦은 보폭(A)   ○ 짝 보폭(B)\n파랑: A를 앞당기면 더 멀어짐   주황: A를 앞당기면 더 가까워짐')
fig.savefig(out/'dev_22_paired_features.png',dpi=160)
