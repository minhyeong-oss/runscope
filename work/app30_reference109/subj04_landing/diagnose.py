"""Read archived predictions only. Fixed 04 reference stride IDs and original-frame tolerance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

out=Path(__file__).resolve().parent
src=out.parent
df=pd.read_csv(src/'stride_details.csv').query("subject=='Subj04'").copy().sort_values(['run','side','candidate_frame'])
assert len(df)==59 and df.groupby('run').app_id.nunique().sum()==59
band=1000/33+1e-8
def hit(x):return x.abs()<=band
for run,g in df.groupby('run'):
    clip=json.loads((src/f'Subj04_{run}.json').read_text())
    frame_map=np.array(clip['mapping'])[:,0]-1
    strides={s['id']:s for s in clip['strides']}
    for r in g.itertuples():
        s=strides[r.app_id];assert s['side']==r.side
        mid=s['grid'][np.flatnonzero(np.array(s['labels'])==1)[0]]
        cand_frame=frame_map[round(s['start']*30)]
        shown=s['source_landing_frame']-1
        ic=r.force_ic_video_s-10
        row=dict(old_candidate_ms=1000*(r.candidate_frame/33-ic),app_candidate_ms=1000*(cand_frame/33-ic),
                 app_candidate_frame=cand_frame,app_screen_frame=shown,app_mix_local_s=mid,reference_ic_local_s=ic,
                 screen_minus_nearest_native_frames=shown-round(mid*33))
        assert np.isclose(1000*(mid-ic),r.grid_err_ms) and np.isclose(1000*(shown/33-ic),r.app_err_ms)
        for k,v in row.items():df.loc[r.Index,k]=v
order=['old_candidate_ms','signed_error_ms','app_candidate_ms','grid_err_ms','app_err_ms']
flags=['old_c','old','app_c','mix','screen']
for a,b in zip(order,flags):df[b]=hit(df[a])
df['result']=np.select([df.old&df.screen,df.old,df.screen],['both','old_only','app_only'],default='neither')
df['path']=df[flags[2:]].astype(int).astype(str).agg(''.join,axis=1)
assert df.old.sum()==31 and df.screen.sum()==20
df.to_csv(out/'stride_diagnosis.csv',index=False)
cats=['both','old_only','app_only','neither']
ct=pd.crosstab([df.run,df.side],df.result).reindex(columns=cats,fill_value=0)
stage=df.groupby(['run','side'])[flags].sum()
print(ct.join(stage));print('\n',df.groupby(['result','path']).size())
print(df.groupby('result')[order].median().round(1))
print('total',df[flags].sum())
for a,b in zip(['old_c','app_c','mix','old'],['old','mix','screen','mix']):
    print(a,b,df.groupby(['run','side']).apply(lambda z:(int((z[a]&~z[b]).sum()),int((~z[a]&z[b]).sum())),include_groups=False).to_dict())
print(df[df.result.isin(['old_only','app_only'])][['run','side','candidate_frame','result','path']+order].round(1).to_string(index=False))
plt.rcParams['font.family']=FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name();plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
x=np.arange(len(ct));grp=[f'run{r}\n'+('왼발' if s=='left' else '오른발') for r,s in ct.index]
for ax,cols,names,colors in [(axs[0],['old_only','app_only'],['기존만 적중','앱만 적중'],['#356185','#d9813e']),
                             (axs[1],['app_c','mix','screen'],['앱 후보','앱 혼합 출력','앱 화면 프레임'],['#8a99ab','#187e77','#d9813e'])]:
    t=ct.join(stage);w=.77/len(cols)
    for j,(col,label,color) in enumerate(zip(cols,names,colors)):
        bars=ax.bar(x+(j-(len(cols)-1)/2)*w,t[col],w,label=label,color=color)
        ax.bar_label(bars,padding=2)
    ax.set(xticks=x,xticklabels=grp,ylabel='보폭 수',ylim=(0,max(3,t[cols].values.max()+3)))
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(loc='upper right',fontsize=9)
axs[0].set_title('두 경로 중 한쪽만 맞힌 보폭');axs[1].set_title('전체 59보폭에서 앱 단계별 ±1프레임 적중')
fig.suptitle('Twente 04 · 같은 시험과 같은 발에서 비교',fontsize=15)
fig.savefig(out/'trial_foot.png',dpi=160);plt.close(fig)
sub=df[df.result.isin(['old_only','app_only'])].sort_values(['run','side','candidate_frame'])
fig,axs=plt.subplots(1,2,figsize=(13,max(5,len(sub)*.34+1.6)),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1,1.35]})
y=np.arange(len(sub))
for ax,cols,labels,colors in [(axs[0],order[:2],['기존 후보','기존 혼합 출력'],['#8594a2','#254e75']),
                               (axs[1],order[2:],['앱 후보','앱 혼합 출력','앱 화면 프레임'],['#8594a2','#12796e','#c76823'])]:
    for i,(_,r) in enumerate(sub.iterrows()):
        ax.plot(r[cols].astype(float),np.linspace(i-.19,i+.19,len(cols)),color='#abb5bf',lw=.9)
    for j,(k,label,c) in enumerate(zip(cols,labels,colors)):
        ax.scatter(sub[k],y+np.linspace(-.19,.19,len(cols))[j],s=26,c=c,marker=['o','D','s'][j],label=label,zorder=3)
    ax.axvspan(-1000/33,1000/33,color='#dcefe5',alpha=.7);ax.axvline(0,color='#73827f',lw=.7)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=len(cols),fontsize=9)
    lim=max(60,abs(sub[order]).max().max()+6);ax.set_xlim(-lim,lim);ax.set_xlabel('힘판 대비 착지 오차 (ms)   ← 빠름     늦음 →')
    ax.grid(axis='y',alpha=.2)
axs[0].set_yticks(y,[f'{r.run} {"좌" if r.side=="left" else "우"}  F{r.candidate_frame} · '+('기존만' if r.result=='old_only' else '앱만') for r in sub.itertuples()])
axs[0].invert_yaxis()
fig.suptitle('결과가 갈린 각 보폭의 시점 · 초록 구간은 ±30.3 ms',fontsize=15)
fig.savefig(out/'discordant_stages.png',dpi=165);plt.close(fig)
