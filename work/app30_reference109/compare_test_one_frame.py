"""Score archived predictions inside the fixed 109-stride test reference."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

d=Path(__file__).resolve().parent
archive=d.parents[1]/'experiments/twente_reference_109_baselines'
events=pd.read_csv(d/'stride_details.csv')
frames=pd.read_csv(d/'paired_frames.csv.gz')
baseline=pd.read_csv(archive/'pooled_109_landing_bands.csv')
assert events.groupby('subject').size().to_dict()=={'Subj04':59,'Subj11':50}
assert len(frames)==2661 and events.app_err_ms.isna().sum()==1
assert events.app_id.notna().equals(events.app_err_ms.notna())
miss=events.loc[events.app_id.isna()].iloc[0]
keys=['subject','run','side','candidate_frame']
unmatched_frames=frames.merge(events.loc[events.app_id.isna(),keys],on=keys)
assert len(unmatched_frames)>0 and unmatched_frames.app.eq(0).all()
def summarize(name,truth,pred,tp,stages):
    fp=pred-tp
    fn=truth-tp
    landing=2*tp/(2*tp+fp+fn)
    return dict(model=name,truth=truth,pred=pred,tp=tp,fp=fp,fn=fn,landing=landing,
                braking=stages[1],propulsion=stages[2],recovery=stages[3],
                mixed=np.mean([landing,*stages[1:]]),strict=np.mean(stages))
rows=[]
for r in baseline.itertuples():
    v=summarize(r.model,109,109,r.hits1,[r.landing_frame_f1,r.braking,r.propulsion,r.recovery])
    assert np.isclose(v['landing'],r.event1) and np.isclose(v['mixed'],r.mixed1)
    rows.append(v)
for subj in ['Subj04','Subj11','합산']:
    e=events if subj=='합산' else events[events.subject==subj]
    f=frames if subj=='합산' else frames[frames.subject==subj]
    tp=(e.app_err_ms.abs()<=1000/33+1e-8).sum()
    st=f1_score(f.truth,f.app,labels=[1,2,3,4],average=None)
    a=summarize('app30',len(e),e.app_err_ms.count(),int(tp),st)
    print(subj,a)
rows.append(a)
table=pd.DataFrame(rows).sort_values('mixed',ascending=False)
table.to_csv(d/'test109_event1_seven_models.csv',index=False)
plt.rcParams['font.family']=FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
names=dict(timing='시간 규칙',ridge='Ridge',twente_hybrid='기존 하이브리드',random_forest='Random Forest',extra_trees='Extra Trees',twente_tcn='TCN',app30='앱 30 Hz 하이브리드')
colors=table.model.map(lambda m: {'app30':'#be5c24','twente_hybrid':'#007b71'}.get(m,'#8399af'))
fig,axes=plt.subplots(1,2,figsize=(11.8,4.9),sharey=True,layout='constrained')
for ax,col,title in zip(axes,['landing','mixed'],['착지 이벤트 F1 (±1프레임)','4단계 혼합 평균']):
    bars=ax.barh(range(len(table)),table[col],color=colors,height=.60)
    ax.bar_label(bars,fmt='%.4f',padding=4)
    ax.set(xlim=(0,1.02),xticks=np.arange(0,1.01,.2),title=title,yticks=range(len(table)),yticklabels=table.model.map(names))
    ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.spines[['right','top','left']].set_visible(False)
axes[0].invert_yaxis();fig.suptitle('Twente 테스트 04·11  |  같은 109보폭 · 앱 미검출 1보폭 포함',fontsize=15)
fig.savefig(d/'test109_event1_seven_models.png',dpi=180);plt.close(fig)
from PIL import Image
Image.open(d/'test109_event1_seven_models.png').verify()
print(table.round(4).to_string(index=False))
