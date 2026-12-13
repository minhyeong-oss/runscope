"""Pool archived events and frame confusion counts across both reference runners."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

out = Path(__file__).resolve().parent
frames = pd.read_csv(out / 'frame_predictions.csv.gz')
events = pd.read_csv(out / 'landing_events.csv')
names = {'timing':'시간 규칙', 'ridge':'Ridge', 'random_forest':'Random Forest',
         'extra_trees':'Extra Trees', 'twente_tcn':'TCN', 'twente_hybrid':'Twente 하이브리드'}
keys = ['subject','run','side','candidate_frame']
rows = []
for model in names:
    f = frames[frames.model == model].sort_values(keys + ['native_video_time_s'])
    e = events[events.model == model].sort_values(keys)
    ref_f = f[keys + ['native_video_time_s','truth']].reset_index(drop=True)
    ref_e = e[keys + ['force_ic_video_s']].reset_index(drop=True)
    if not rows:
        common_f, common_e = ref_f, ref_e
    assert ref_f.equals(common_f) and ref_e.equals(common_e)
    assert len(f) == 2661 and len(e) == 109 and not e.duplicated(keys).any()
    assert e.groupby('subject').size().to_dict() == {'Subj04':59,'Subj11':50}
    assert e.signed_error_ms.notna().all()
    hits = int((e.signed_error_ms.abs() <= 3000/33 + 1e-9).sum())
    strict = f1_score(f.truth, f.prediction, labels=[1,2,3,4], average=None)
    mixed = (hits/109 + strict[1:].sum())/4
    rows.append([model,hits,hits/109,*strict,mixed,strict.mean()])
table = pd.DataFrame(rows,columns=['model','landing_hits','landing_event_f1','landing_frame_f1','braking','propulsion','recovery','mixed','frame_macro'])
table.to_csv(out / 'pooled_109.csv', index=False)
print(table.round(4).to_string(index=False))

font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
fig, ax = plt.subplots(figsize=(9,5.3), layout='constrained')
y = np.arange(len(table))*1.15
for delta,col,color,label in [(-.19,'mixed','#09756f','착지 ±3프레임 혼합 평균'),(.19,'frame_macro','#596985','기존 프레임 Macro F1')]:
    bars = ax.barh(y+delta,table[col],height=.32,color=color,label=label)
    ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10)
ax.set(yticks=y,yticklabels=list(names.values()),xlim=(0,1),xlabel='F1')
ax.invert_yaxis()
ax.set_axisbelow(True);ax.grid(axis='x',alpha=.17)
ax.spines[['top','right','left']].set_visible(False)
fig.suptitle('Twente 04·11 합산  |  109보폭 · 2,661프레임',fontsize=16)
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.29),ncol=2,frameon=False)
fig.savefig(out / 'pooled_109.png',dpi=180)
