from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
subjects=['Subj'+x for x in ['05','06','07','08','09','10','12']]
a=pd.read_csv(out/'vote_gap_subject.csv')
p=pd.read_csv(out/'vote_gap_prescore.csv.gz')
ref=pd.read_csv(out/'multi_open_event_scores.csv')
assert all(set(v.subject)==set(subjects) for v in [a,p,ref])
keys=['subject','run','window_index_0based']
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')[keys].drop_duplicates()
p=p.merge(ex.assign(exc=True),on=keys,how='left').query('exc.isna()')
den=p.groupby(['subject','threshold']).size().rename('pred').rename_axis(['subject','gap'])
a=a.join(den,on=['subject','gap']).join(ref.groupby('subject').size().rename('truth'),on='subject')
assert a.notna().all().all() and len(a)==7*33
controls=pd.read_csv(out/'dev_bilateral_recheck_byfoot.csv').query("model=='base'").groupby('subject')[['pred','hit','gt']].sum()
base=a.query('gap==32').set_index('subject')
assert base.pred.equals(controls.pred) and base.hit.equals(controls.hit) and base.truth.equals(controls['gt'])
rows=[]
for sub in subjects:
    train=a[a.subject!=sub].groupby('gap')[['hit','pred','truth']].sum()
    values={t:Fraction(2*int(r.hit),int(r.pred+r.truth)) for t,r in train.iterrows()}
    ties=[t for t,v in values.items() if v==max(values.values())]
    gap=max(ties)
    row=a[(a.subject==sub)&(a.gap==gap)].iloc[0]
    b=base.loc[sub]
    rows.append(dict(subject=sub,gap=gap,ties='/'.join(map(str,ties)),train_f1=float(values[gap]),truth=b.truth,base_pred=b.pred,pred=row.pred,base_hit=b.hit,hit=row.hit,base_f1=2*b.hit/(b.pred+b.truth),f1=2*row.hit/(row.pred+row.truth),gain=row.gain,loss=row.loss))
r=pd.DataFrame(rows)
r['change']=r.f1-r.base_f1
assert (r.hit-r.base_hit==r.gain-r.loss).all()
r.to_csv(out/'vote_gap_loso.csv',index=False)
print(r.round(4).to_string(index=False))
v=r.sum(numeric_only=True)
print('totals',v[['truth','base_pred','pred','base_hit','hit','gain','loss']].to_dict(),2*v.hit/(v.truth+v.pred),r[['base_f1','f1']].mean().to_dict())
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,(left,right)=plt.subplots(1,2,figsize=(12,5.3),layout='constrained')
y=np.arange(len(r))
for ax,cols,labels in [(left,('base_f1','f1'),('기존','6명에서 선택')),(right,('gain','loss'),('새로 맞힘','새로 놓침'))]:
    for j,(col,label) in enumerate(zip(cols,labels)):
        bars=ax.barh(y+(j-.5)*.36,r[col],height=.34,label=label,color=(['#7b8895','#14796f'] if ax==left else ['#14796f','#ba542f'])[j])
        ax.bar_label(bars,fmt='%.3f' if ax==left else '%d',fontsize=8,padding=2)
    ax.set_yticks(y,[f'{v.subject[-2:]}번 · {v.gap}표' for v in r.itertuples()]);ax.invert_yaxis();ax.legend(loc='lower right');ax.margins(x=.2)
left.set(title='제외 참가자의 착지 ±1프레임 F1',xlabel='이벤트 F1',xlim=(0,1))
right.set(title='같은 접지에서 기존 대비 변화',xlabel='접지 수')
fig.savefig(out/'vote_gap_loso.png',dpi=160)
