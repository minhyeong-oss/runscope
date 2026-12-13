from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
subjects=['Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12']
pairs=pd.read_csv(out/'dev_peak_choice_prescore.csv')
assert set(pairs.subject)==set(subjects)
pairs=pairs[np.isclose(33*(pairs.old-pairs.early),1)].copy()
idx=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')['source_rows']
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
bundle=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
assert np.array_equal(bundle['subjects'],d.subject)
prob=bundle['tcn']
for (sub,run),group in pairs.groupby(['subject','run']):
    pose=pd.read_csv(exp/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv').set_index('source_frame_index')
    t=pose.source_time_s
    for k,v in group.iterrows():
        f=np.rint(np.array([v.early,v.old])*33).astype(int)
        assert np.allclose(t.loc[f],[v.early,v.old])
        xy=pose.loc[f,[f'{v.side}_{j}_x' for j in ['heel','foot_index']]].to_numpy()
        pairs.loc[k,'motion']=100*np.abs(np.diff(xy,axis=0)).mean()
        r=d[(d.subject==sub)&(d.run==run)&(d.side==v.side)&(np.rint(d.start*33)==f[1])]
        assert len(r)==1
        r=r.iloc[0]
        grid=np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
        y=prob[r.name,:,0]
        a=np.abs(grid-v.peak).argmin()
        assert np.isclose(grid[a],v.peak)
        while a and y[a-1]<=y[a]: a-=1
        pairs.loc[k,'onset']=round((grid[a]-v.early)*1000,6)
        pairs.loc[k,'censored']=int(a==0)
assert pairs.onset.notna().all();print('missing motion',pairs.loc[pairs.motion.isna(),['subject','run','side','old']])
pairs.to_csv(out/'dev_one_frame_motion_prescore.csv',index=False)
keys=['subject','run','side','i','j']
s=pairs.merge(pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['new_abs','old_abs']),on=keys,validate='one_to_one')
assert len(s)==len(pairs) and s[['new_abs','old_abs']].notna().all().all()
s['delta']=s.new_abs-s.old_abs
s.to_csv(out/'dev_one_frame_motion_scored.csv',index=False)
print('all',len(s),'censored',s.censored.sum(),'farther',(s.delta>0).sum(),'tie',sum(s.delta==0))
print(s.groupby(s.delta>0)[['motion','onset','delta']].median())
def compare(z):
    counts=[0,0,0]
    for _,g in z[z.censored==0].groupby(['subject','run','side']):
        for a,b in combinations(g.itertuples(),2):
            a,b=sorted((a,b),key=lambda r:r.motion)
            if a.motion<b.motion and a.onset>b.onset:
                counts[2 if abs(a.delta-b.delta)<1e-6 else int(a.delta<b.delta)]+=1
    return counts
print('concordant discordant tied',compare(s))
print('without 05 run99 right',compare(s[~((s.subject=='Subj05')&(s.run==99)&(s.side=='right'))]))
for name,z in [('all',s),('excluding05run99R',s[~((s.subject=='Subj05')&(s.run==99)&(s.side=='right'))])]:
    comp=[]
    for key,g in z[(z.censored==0)&z.motion.notna()].groupby(['subject','run','side']):
        for x,y in combinations(g.itertuples(),2):
            a,b=sorted((x,y),key=lambda r:r.motion)
            if a.motion<b.motion and a.onset>b.onset and (a.delta>0)!=(b.delta>0):comp.append(a.delta>0)
    print(name,'opposite outcomes',sum(comp),len(comp))
print('complete exact onset medians',s[(s.censored==0)&s.motion.notna()].groupby(s.delta>0)[['motion','onset']].agg(['count','median']))
fig,axes=plt.subplots(2,7,figsize=(17,6),sharex=True,sharey=True,layout='constrained')
plt.rcParams['axes.unicode_minus']=False
font=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc')
norm=colors.Normalize(-1000/33,1000/33)
for col,sub in enumerate(subjects):
    for row,side in enumerate(['left','right']):
        ax=axes[row,col]
        g=s[(s.subject==sub)&(s.side==side)]
        print(sub,side,len(g),sum(g.delta>0),compare(g))
        ax.set_title(f'{sub[-2:]} {"L" if row==0 else "R"}   n={len(g)}')
        for flag,marker in [(0,'o'),(1,'v')]:
            h=g[g.censored==flag]
            sc=ax.scatter(h.motion,h.onset,c=h.delta,marker=marker,cmap='RdBu_r',norm=norm,edgecolor='#303030',linewidth=.4,s=42,alpha=.9)
        ax.grid(alpha=.18)
        if sub=='Subj05' and side=='right':
            v=g[(g.run==99)&(np.rint(g.old*33)==426)].iloc[0]
            ax.annotate('F427',(v.motion,v.onset),xytext=(4,4),textcoords='offset points',fontsize=8)
fig.supxlabel('두 후보 사이 뒤꿈치·발끝 수평 이동량 평균 (화면 너비 %)',fontproperties=font)
fig.supylabel('전방 후보 기준 TCN 상승 시작 (ms)',fontproperties=font)
bar=fig.colorbar(sc,ax=axes,shrink=.8);bar.set_label('앞당긴 뒤 절대오차 변화 (ms)',fontproperties=font)
fig.savefig(out/'dev_one_frame_motion.png',dpi=155)
