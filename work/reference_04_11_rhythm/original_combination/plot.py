from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from PIL import Image

out=Path(__file__).resolve().parent
repo=out.parents[2]
src=repo/'experiments/twente_reference_109_baselines'
ev=pd.read_csv(src/'landing_events.csv')
fr=pd.read_csv(src/'frame_predictions.csv.gz')
keys=['subject','run','side','candidate_frame']
models={'결합 방식':('timing','twente_hybrid'),'시간 규칙':('timing','timing'),'Ridge':('ridge','ridge'),
        'Extra Trees':('extra_trees','extra_trees'),'Random Forest':('random_forest','random_forest'),'TCN':('twente_tcn','twente_tcn')}
def truth(df,cols):
    return df[cols].sort_values(cols).reset_index(drop=True)
rows=[]
for name,(landing,other) in models.items():
    a=ev[ev.model==landing]; b=fr[fr.model==other]
    for df,reference,cols in [(a,ev[ev.model=='timing'],keys+['force_ic_video_s']),
                              (b,fr[fr.model=='twente_hybrid'],keys+['native_video_time_s','truth'])]:
        pd.testing.assert_frame_equal(truth(df,cols),truth(reference,cols))
    assert len(a)==109 and len(b)==2661 and not a.duplicated(keys).any() and a.predicted_ic_video_s.notna().all()
    for who,n in [('04',59),('11',50),('합산',109)]:
        e=a if who=='합산' else a[a.subject=='Subj'+who]
        f=b if who=='합산' else b[b.subject=='Subj'+who]
        assert len(e)==n
        hits=int(((e.predicted_ic_video_s-e.force_ic_video_s).abs()<=1/33+1e-9).sum())
        scores=f1_score(f.truth,f.prediction,labels=[2,3,4],average=None,zero_division=0)
        landing_f1=2*hits/(len(e)+len(e))
        rows.append([name,who,n,hits,landing_f1,*scores,np.mean([landing_f1,*scores])])
z=pd.DataFrame(rows,columns=['model','subject','n','tp','landing','braking','propulsion','recovery','mixed'])
z.to_csv(out/'comparison.csv',index=False)
print(z[['model','subject','tp','landing','mixed']].round(4).to_string(index=False))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(2,3,figsize=(14,7.8),sharex=True,sharey=True,layout='constrained')
for i,(col,metric) in enumerate([('landing','착지 F1 (±1프레임)'),('mixed','4단계 혼합 평균')]):
    for j,(subject,n) in enumerate([('04',59),('11',50),('합산',109)]):
        ax=axs[i,j];v=z[z.subject==subject].set_index('model').loc[list(models)]
        bars=ax.barh(range(6),v[col],height=.58,color=['#0a756e']+['#90a4b6']*5)
        ax.bar_label(bars,fmt='%.4f',padding=3,fontsize=9)
        ax.set(yticks=range(6),yticklabels=list(models),xticks=[0,.25,.5,.75,1],xlim=(0,1.055),title=f'{subject} · {n}보폭   |   {metric}')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['right','top','left']].set_visible(False)
axs[0,0].invert_yaxis()
fig.suptitle('Twente 04·11 테스트  |  기존 경로에서 결합 방식과 다섯 베이스라인 비교',fontsize=17)
fig.supxlabel('결합 방식 = 시간 규칙의 착지 + 하이브리드의 제동·추진·회복   ·   원본 33 Hz 기준 ±30.3 ms',fontsize=12)
fig.savefig(out/'comparison.png',dpi=168);plt.close(fig);Image.open(out/'comparison.png').verify()
