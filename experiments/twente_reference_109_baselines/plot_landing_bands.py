from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
p=pd.read_csv(out/'pooled_109.csv').set_index('model')
events=pd.read_csv(out/'landing_events.csv')
for k in (1,2):
    count=events.assign(hit=events.signed_error_ms.abs()<=1000*k/33+1e-9).groupby('model').hit.agg(['sum','count'])
    assert (count['count']==109).all() and not events.signed_error_ms.isna().any()
    p[f'hits{k}']=count['sum']
    p[f'event{k}']=p[f'hits{k}']/109
    p[f'mixed{k}']=(p[f'event{k}']+p.braking+p.propulsion+p.recovery)/4
p=p.drop(columns=['landing_hits','landing_event_f1','mixed'])
p.to_csv(out/'pooled_109_landing_bands.csv')
print(p.round(4).to_string())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
names=['시간 규칙','Ridge','Random Forest','Extra Trees','TCN','Twente 하이브리드']
fig,axes=plt.subplots(1,4,figsize=(13,5.9),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1.35,1,1,1]})
y=np.arange(len(names))
axes[0].set_yticks(y,names);axes[0].invert_yaxis()
for ax,title,col in zip(axes,['착지','제동','추진','회복'],['landing_frame_f1','braking','propulsion','recovery']):
    ax.set(title=title,xlim=(0,1.21),xticks=[0,.5,1])
    ax.axhspan(4.53,5.48,color='#ebf1f3',zorder=0);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    ax.spines[['right','left','top']].set_visible(False)
    specs=[('event1',-.25,'#047064','착지 ±1프레임'),('event2',0,'#bc6323','착지 ±2프레임'),(col,.25,'#586d85','프레임 F1')] if title=='착지' else [(col,0,'#586d85','프레임 F1')]
    for c,d,color,label in specs:
        bars=ax.barh(y+d,p[c],height=.20 if len(specs)>1 else .34,color=color,label=label)
        ax.bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
axes[0].get_yticklabels()[-1].set_fontweight('bold')
fig.suptitle('Twente 04·11 합산 단계별 F1  |  109보폭 · 2,661프레임',fontsize=16)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.savefig(out/'pooled_109_landing_bands.png',dpi=170)
