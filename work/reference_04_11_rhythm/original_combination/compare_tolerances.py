"""Rescore only the tolerance of archived native-clock test predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from PIL import Image
out=Path(__file__).resolve().parent
src=out.parents[2]/'experiments/twente_reference_109_baselines'
raw=pd.read_csv(src/'landing_events.csv')
arch=pd.read_csv(src/'runner_landing_bands.csv').set_index(['subject','model'])
pool=pd.read_csv(src/'pooled_109_landing_bands.csv').set_index('model')
tab=pd.read_csv(out/'comparison.csv',dtype={'subject':str})
models={'결합 방식':'timing','시간 규칙':'timing','Ridge':'ridge','Extra Trees':'extra_trees','Random Forest':'random_forest','TCN':'twente_tcn'}
data=[]
for r in tab.itertuples():
    m=models[r.model]
    e=raw[raw.model==m]
    if r.subject!='합산':
        e=e[e.subject=='Subj'+r.subject]
    assert len(e)==r.n and e.predicted_ic_video_s.notna().all() and not e.duplicated(['subject','run','side','candidate_frame']).any()
    error=(e.predicted_ic_video_s-e.force_ic_video_s).abs()
    result={'subject':r.subject,'model':r.model,'strides':r.n,'braking':r.braking,'propulsion':r.propulsion,'recovery':r.recovery}
    for k in (1,2):
        hits=int((error<=k/33+1e-9).sum())
        landing=hits/r.n
        mixed=np.mean([landing,r.braking,r.propulsion,r.recovery])
        ref=pool.loc[m] if r.subject=='합산' else arch.loc['Subj'+r.subject,m]
        assert hits==ref[f'hits{k}']
        if r.model!='결합 방식':
            assert np.isclose(ref[f'mixed{k}'],mixed)
        if k==1: assert np.allclose([r.tp,r.landing,r.mixed],[hits,landing,mixed])
        result.update({f'hits{k}':hits,f'landing{k}':landing,f'mixed{k}':mixed})
    result['additional_hits']=result['hits2']-result['hits1']
    data.append(result)
z=pd.DataFrame(data)
z.to_csv(out/'one_two.csv',index=False)
print(z[['model','subject','hits1','hits2','landing1','landing2','mixed1','mixed2']].round(4).to_string(index=False))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(2,3,figsize=(14.5,9.3),sharex=True,sharey=True,layout='constrained')
y=np.arange(6)
for i,(key,title) in enumerate([('landing','착지 이벤트 F1'),('mixed','4단계 혼합 평균')]):
    for ax,(subject,n) in zip(axs[i],[('04',59),('11',50),('합산',109)]):
        t=z[z.subject==subject].set_index('model').loc[list(models)]
        for k,c,offset in [(1,'#587890',-.19),(2,'#13776b',.19)]:
            bars=ax.barh(y+offset,t[f'{key}{k}'],.33,color=c,label=f'±{k}프레임')
            ax.bar_label(bars,fmt='%.4f',fontsize=8,padding=2)
        ax.set(yticks=y,yticklabels=list(models),xlim=(0,1.18),xticks=[0,.25,.5,.75,1],title=f'{subject} · {n}보폭   |   {title}')
        ax.grid(axis='x',alpha=.14);ax.set_axisbelow(True);ax.spines[['right','top','left']].set_visible(False)
axs[0,0].invert_yaxis()
fig.suptitle('Twente 테스트 · 기존 경로에서 착지 허용폭만 바꾼 결과',fontsize=18)
h,l=axs[0,0].get_legend_handles_labels()
fig.legend(h,['주 평가 ±1프레임 (30.3 ms)','보조 평가 ±2프레임 (60.6 ms)'],ncols=2,loc='outside lower center',frameon=False)
fig.savefig(out/'one_two.png',dpi=166);plt.close(fig);Image.open(out/'one_two.png').verify()
