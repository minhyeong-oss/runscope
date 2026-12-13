from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
s=pd.read_csv(out/'s05_shoe_review_visual.csv').merge(pd.read_csv(out/'s05_shoe_review_key.csv'),validate='one_to_one')
gt=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_development_contacts.csv').query("subject=='Subj05' and run==99 and side=='right'").video_clock_s.to_numpy()
refs=[]
for kind in ('old','early'):
    dt=((s[kind].to_numpy()[:,None]-1)/33-gt)*1000
    ref=np.abs(dt).argmin(axis=1)
    refs.append(ref)
    s[kind+'_abs']=np.abs(dt[np.arange(len(ref)),ref])
    s[kind+'_hit']=s[kind+'_abs']<=1000/33
assert np.array_equal(*refs) and len(set(ref))==len(s)==11
s=s.sort_values(['exit','old']).reset_index(drop=True)
s.to_csv(out/'s05_shoe_score.csv',index=False)
print(s.to_string(index=False))
print(s.groupby('exit')[['old_abs','early_abs','old_hit','early_hit']].mean())
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,5.7),width_ratios=[1.5,1],layout='constrained')
for i,r in s.iterrows():
    ax.plot([r.old_abs,r.early_abs],[i,i],color='#a7adb5')
ax.scatter(s.old_abs,s.index,label='기존 후보',color='#7e8895')
ax.scatter(s.early_abs,s.index,label='전방 후보',color='#007e78')
ax.set_yticks(s.index,[f'F{r.old} → F{r.early}   '+('이탈' if r['exit'] else '') for _,r in s.iterrows()])
ax.axvline(1000/33,ls=':',color='black',label='1프레임 (30.3 ms)')
ax.set_xlabel('힘판 대비 절대오차 (ms)');ax.legend(fontsize=8);ax.set_title('보폭별 절대오차')
for i,(k,g) in enumerate(s.groupby('exit')):
    for j,(col,c) in enumerate([('old_hit','#7e8895'),('early_hit','#007e78')]):
        h=g[col].mean()*100
        bx.bar(i+(j-.5)*.36,h,width=.34,color=c)
        bx.text(i+(j-.5)*.36,h+2,f'{g[col].sum()}/{len(g)}',ha='center')
bx.set(xticks=[0,1],xticklabels=['뚜렷한 이탈 없음','이탈 있음'],ylabel='적중률 (%)',ylim=(0,113),title='±1프레임 적중 건수')
fig.savefig(out/'s05_shoe_score.png',dpi=160)
