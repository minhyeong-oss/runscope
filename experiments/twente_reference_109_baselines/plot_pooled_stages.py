from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
data = pd.read_csv(out / 'pooled_109.csv').set_index('model')
names = {'timing':'시간 규칙','ridge':'Ridge','random_forest':'Random Forest',
         'extra_trees':'Extra Trees','twente_tcn':'TCN','twente_hybrid':'Twente 하이브리드'}
data = data.loc[list(names)]
font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=True, sharex=True,
                         gridspec_kw={'width_ratios':[1.35,1,1,1]},layout='constrained')
y = np.arange(len(data))
axes[0].set_yticks(y, list(names.values()))
axes[0].invert_yaxis()
for i,(ax,title,col) in enumerate(zip(axes,['착지','제동','추진','회복'],
        ['landing_frame_f1','braking','propulsion','recovery'])):
    ax.set_title(title,fontweight='bold')
    ax.axhspan(4.53,5.48,color='#edf4f6',zorder=0)
    ax.set_xlim(0,1.18);ax.set_xticks([0,.5,1],['0','0.5','1']);ax.grid(axis='x',alpha=.15)
    ax.set_axisbelow(True);ax.spines[['top','right','left']].set_visible(False)
    bars=ax.barh(y+(.17 if i==0 else 0),data[col],height=.26 if i==0 else .36,color='#526882',label='프레임 F1')
    ax.bar_label(bars,fmt='%.4f',padding=2,fontsize=9)
    if i==0:
        bars=ax.barh(y-.17,data.landing_event_f1,height=.26,color='#007568',label='착지 이벤트 F1 (±3프레임)')
        ax.bar_label(bars,fmt='%.4f',padding=2,fontsize=9)
    if i:ax.tick_params(axis='y',length=0)
axes[0].get_yticklabels()[-1].set_fontweight('bold')
fig.suptitle('Twente 04·11 합산 단계별 F1  |  109보폭 · 2,661프레임',fontsize=16)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles[::-1],labels[::-1],loc='outside lower center',ncol=2,frameon=False)
fig.savefig(out/'pooled_109_stages.png',dpi=180)
