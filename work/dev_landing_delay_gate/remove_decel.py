"""Compare the fixed gate with its foot-deceleration inequality removed."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h

d=pd.read_csv(out/'decisions_before_scoring.csv')
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
comp=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
assert len(d)==460 and d.source_row.is_unique and set(d.subject)==set(h.SUBJECTS)
idx=pd.Index(seq['source_rows']).get_indexer(d.source_row)
assert min(idx)>=0 and np.array_equal(comp['subjects'][idx],d.subject)
assert np.array_equal(seq['runs'][idx],d.run) and np.array_equal(seq['sides'][idx],d.side)
def landing(p):
    labels=h.tcn.monotonic_decode(np.log(np.clip(p,1e-8,1)))
    return np.flatnonzero(labels==1)[0]
prob_increase=[]
for i in idx:
    p=comp['tcn'][i]
    prob_increase.append(p[landing(p),0]>p[landing(comp['boundary'][i]),0])
d['new_delay']=(d.H>d.R)&(d['T']>d.R)&d.usable&prob_increase
assert (d.new_delay | ~d.delay).all()
d['new_time']=np.where(d.new_delay,d.H,d.R)
d.to_csv(out/'no_decel_prescore.csv',index=False)
# Scoring begins only after writing the label-independent predictions.
art=h.BOUNDARY_DIR/'artifacts'
ref=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','target_ic_offset_s'])
truth=(ref.detected_start_source_time_s+ref.target_ic_offset_s).loc[d.source_row].to_numpy()
for name,t in [('old',d.G),('new',d.new_time),('hybrid',d.H),('ridge',d.R)]:
    d[name]=(abs(t-truth)*1000 <= 1000/33+1e-9)
assert d.old.sum()==298 and np.array_equal(d.old,pd.read_csv(out/'scored.csv').set_index('source_row').loc[d.source_row,'Ghit'])
d['gain']=d.new & ~d.old
d['loss']=d.old & ~d.new
d['changed']=d.new_delay & ~d.delay
assert ((d.changed | ~(d.gain | d.loss))).all()
d.to_csv(out/'no_decel_scored.csv',index=False)
cols=['changed','gain','loss','old','new','hybrid']
s=d.groupby('subject')[cols].sum()
s['n']=d.groupby('subject').size()
s.to_csv(out/'no_decel_summary.csv')
print(s); print(s.sum())
for sub in ['Subj05','Subj12']:
    g=d[(d.subject==sub)&(d.side=='right')]
    print(sub,len(g),g[cols].sum().to_dict())
    print('discordants',g.loc[(g.ridge!=g.hybrid)&(g.hybrid==(sub=='Subj12')),['old','new','gain','loss']].sum().to_dict())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
x=np.arange(len(s))
for c,off,col,label in [('gain',-.18,'#167961','추가 복구'),('loss',.18,'#ad4836','새로 놓침')]:
    bars=ax.bar(x+off,s[c],width=.34,color=col,label=label)
    ax.bar_label(bars,padding=3)
ax.set(xticks=x,xticklabels=[f'{sub[-2:]}번\n({n}보폭)' for sub,n in s.n.items()],ylabel='보폭 수',ylim=(0,max(s.gain.max(),s.loss.max())+3),title='발 감속 조건 제거 전후 · 같은 보폭의 착지 ±1프레임 판정 변화')
ax.spines[['top','right']].set_visible(False)
ax.legend()
fig.savefig(out/'no_decel_participants.png',dpi=160)
