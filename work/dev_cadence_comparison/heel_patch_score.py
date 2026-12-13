from pathlib import Path
import pandas as pd,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent; dest=out/'heel_patch_audit'
d=pd.read_csv(dest/'colors.csv')
# Labels in image order. 1 on posterior shoe region, 0 clearly off, ? uncertain.
for col,labels in {
'exact_base':'1110?111?1000?1','exact_vote':'111000???0?00?0',
'swap_base':'0110?11111?01' if False else '0110?11111'+'10111',
'swap_vote':'0??000???1?0010'
}.items():
    assert len(labels)==len(d);d[col]=list(labels)
d.to_csv(dest/'video_ratings.csv',index=False)
# Scoring comes after fixation of image readings.
s=pd.read_csv(out/'direction_after_overlap/score.csv')
s['peak']=np.where(s.subject=='Subj08',s.direction_near,s.vote)
d=d.merge(s[['subject','peak','base','vote','stop']],validate='one_to_one')
d['result']=np.select([(d.vote>0)&(d.stop==0),(d.vote==0)&(d.stop>0)],['유지만 적중','종료만 적중'],default='둘 다 적중')
d.to_csv(dest/'scored.csv',index=False)
print(d[['peak','exact_vote','swap_vote','color_support','result']].to_string(index=False))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,(a,b,c)=plt.subplots(1,3,figsize=(12,7),sharey=True,width_ratios=[1.5,1.55,1],layout='constrained')
labels={'1':'붙음','0':'이탈','?':'불명'}
for i,r in d.iterrows():
    for j,col in enumerate(['exact_base','exact_vote','swap_vote']):
        val=r[col];a.text(j,i,labels[val],ha='center',va='center',color={'1':'#076d54','0':'#ad421d','?':'#666'}[val])
    x=r.color_support
    if np.isfinite(x):
        b.barh(i,x,color='#0a7976' if x>0 else '#a25738');b.text(x+(1 if x>=0 else -1),i,f'{x:+.1f}',va='center',ha='left' if x>=0 else 'right')
    else:b.text(0,i,'측정 불가',va='center',ha='center',backgroundcolor='white')
    c.text(.5,i,r.result,va='center',ha='center')
for ax in [a,b,c]:ax.axhline(2.5,color='grey',lw=1)
a.set_yticks(range(len(d)),[f'{r.subject[-2:]} · F{r.peak}' for r in d.itertuples()]);a.invert_yaxis()
a.set(xlim=(-.5,2.5),xticks=[0,1,2],xticklabels=['후보 기존','후보 투표','교환 장면 투표'],title='영상 뒤축 판독')
b.axvline(0,color='grey',lw=.8);b.set(xlim=(-42,43),title='신발 색 차이 · 양수면 교환 지지')
c.set(xticks=[],xlim=(0,1),title='힘판 ±1프레임')
fig.savefig(dest/'stride_results.png',dpi=165)
