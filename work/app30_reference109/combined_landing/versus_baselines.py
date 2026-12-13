"""Use only archived Twente test outputs; all systems use the same ±1 native-frame tolerance."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from PIL import Image

out=Path(__file__).resolve().parent
work=out.parents[1]
repo=work.parent
archive=repo/'experiments/twente_reference_109_baselines'
baseline=pd.read_csv(work/'reference_04_11_rhythm/baselines_one_frame.csv')
app=pd.read_csv(out/'scores.csv').query("model=='착지만 시간 규칙'")
native_events=pd.read_csv(archive/'landing_events.csv')
app_events=pd.read_csv(out.parent/'stride_details.csv')
keys=['subject','run','side','candidate_frame','force_ic_video_s']
assert not app_events.duplicated(keys).any()
for _,g in native_events.groupby('model'):
    pd.testing.assert_frame_equal(g[keys].sort_values(keys).reset_index(drop=True),app_events[keys].sort_values(keys).reset_index(drop=True))
assert len(app_events)==109 and app_events.app_id.isna().sum()==1
names={'timing':'시간 규칙','ridge':'Ridge','extra_trees':'Extra Trees','random_forest':'Random Forest','twente_tcn':'TCN'}
base=baseline[baseline.model.isin(names)].rename(columns={'rate':'landing','hits':'tp'}).copy()
base['fp']=base.strides-base.tp;base['fn']=base.fp;base['path']='기존 경로'
base['model']=base.model.map(names)
app=app.assign(path='앱 30 Hz',model='앱 결합 방식')
cols=['subject','model','path','strides','tp','fp','fn','landing','mixed']
result=pd.concat([base[cols],app[cols]],ignore_index=True)
assert len(result)==18 and np.allclose(result.landing,2*result.tp/(2*result.tp+result.fp+result.fn))
result.to_csv(out/'six_models_one_frame.csv',index=False)
# Same-path control using the original timing event and original hybrid phases on the identical stride keys.
st=pd.read_csv(archive/'participant_scores.csv').query('model=="twente_hybrid"').set_index('subject')
pooled=pd.read_csv(archive/'pooled_109_landing_bands.csv').set_index('model').loc['twente_hybrid']
controls=[]
for sub in ['Subj04','Subj11','합산']:
    tim=base[(base.subject==sub)&(base.model=='시간 규칙')].iloc[0]
    phase=pooled if sub=='합산' else st.loc[sub]
    controls.append([sub,tim.landing,(tim.landing+phase.braking+phase.propulsion+phase.recovery)/4])
print('original-path control',controls)
pd.DataFrame(controls,columns=['subject','landing','mixed']).to_csv(out/'original_path_combination_control.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
order=['시간 규칙','Ridge','Extra Trees','앱 결합 방식','Random Forest','TCN']
fig,axs=plt.subplots(2,3,figsize=(14,7.8),sharex=True,sharey=True,layout='constrained')
for i,key in enumerate(['landing','mixed']):
    for j,(sub,n) in enumerate([('Subj04',59),('Subj11',50),('합산',109)]):
        ax=axs[i,j]
        z=result[result.subject==sub].set_index('model').loc[order]
        assert (z.strides==n).all()
        bars=ax.barh(np.arange(6),z[key],height=.58,color=['#0a7770' if name=='앱 결합 방식' else '#89a0b4' for name in order])
        ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
        label='착지 이벤트 F1' if i==0 else '4단계 혼합 평균'
        ax.set_title(f'{sub.replace("Subj","")} · {n}보폭   |   {label}',fontsize=13)
        ax.set(xlim=(0,1.04),xticks=np.arange(0,1.01,.25),yticks=range(6),yticklabels=order)
        ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True);ax.spines[['right','top','left']].set_visible(False)
axs[0,0].invert_yaxis()
fig.suptitle('Twente 테스트 · 착지 ±1 원본 프레임 (30.3 ms)',fontsize=18)
fig.supxlabel('초록: 착지만 시간 규칙 + 나머지 하이브리드 (앱 30 Hz)     |     회청색: 각 베이스라인의 기존 처리 경로',fontsize=12)
fig.savefig(out/'six_models_one_frame.png',dpi=175);plt.close(fig)
Image.open(out/'six_models_one_frame.png').verify()
print(result[result.subject=='합산'].sort_values('mixed',ascending=False).round(4).to_string(index=False))
