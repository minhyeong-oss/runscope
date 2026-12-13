from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent
scores = pd.read_csv(out/'participant_scores.csv').set_index(['subject','model'])
events = pd.read_csv(out/'landing_events.csv')
models = {'timing':'시간 규칙','ridge':'Ridge','random_forest':'Random Forest','extra_trees':'Extra Trees','twente_tcn':'TCN','twente_hybrid':'우리 하이브리드'}
pooled = pd.read_csv(out/'pooled_109_landing_bands.csv').set_index('model')
for k in (1,2):
    g = events.assign(ok=events.signed_error_ms.abs()<=k*1000/33+1e-9).groupby(['subject','model']).ok.agg(['sum','count'])
    assert events.signed_error_ms.notna().all() and g['count'].equals(scores.strides.sort_index())
    scores[f'hits{k}'] = g['sum']
    scores[f'landing{k}'] = g['sum']/g['count']
    scores[f'mixed{k}'] = (scores[f'landing{k}']+scores.braking+scores.propulsion+scores.recovery)/4
    assert scores[f'hits{k}'].groupby('model').sum().equals(pooled[f'hits{k}'].sort_index())
cols=['strides','hits1','landing1','hits2','landing2','mixed1','mixed2','frame_macro']
scores[cols].to_csv(out/'runner_landing_bands.csv')
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axes=plt.subplots(2,3,figsize=(13.5,7.4),layout='constrained',sharex=True,sharey=True)
y=np.arange(6)
for row,(s,n) in enumerate([('Subj04',59),('Subj11',50)]):
    d=scores.loc[s].loc[list(models)]
    print(s,d[cols].round(4).to_string())
    for ax,title,columns in zip(axes[row],['착지 이벤트 F1','4단계 혼합 평균','기존 프레임 Macro F1'],[['landing1','landing2'],['mixed1','mixed2'],['frame_macro']]):
        ax.axhspan(4.53,5.47,color='#eef2f3',zorder=0)
        ax.set_title(f'{s} · {n}보폭   |   {title}',fontsize=11)
        for j,col in enumerate(columns):
            delta=(-.19,.19)[j] if len(columns)==2 else 0
            color=['#136c73','#c66a26'][j] if len(columns)==2 else '#566883'
            bars=ax.barh(y+delta,d[col],height=.29,color=color)
            ax.bar_label(bars,fmt='%.3f',padding=2,fontsize=7)
        ax.set_xlim(0,1.15);ax.set_xticks([0,.5,1]);ax.set_yticks(y,list(models.values()));ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
axes[0,0].invert_yaxis()
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color='#136c73',label='착지 ±1프레임'),Patch(color='#c66a26',label='착지 ±2프레임'),Patch(color='#566883',label='전 단계 프레임 분류')],loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Twente 참가자별 착지 허용 범위 비교',fontsize=16)
fig.savefig(out/'runner_landing_bands.png',dpi=165)
