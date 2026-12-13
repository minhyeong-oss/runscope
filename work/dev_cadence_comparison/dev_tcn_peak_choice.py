from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
keys=['subject','run','side','i','j']
pairs=pd.read_csv(out/'dev_advance_bias_prescore.csv')
idx=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
bundle=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
assert np.array_equal(d.subject,bundle['subjects']) and set(pairs.subject)==set(h.SUBJECTS) and len(pairs)==129
lookup={(r.subject,r.run,r.side,round(r.start*33)):r for r in d.itertuples()};assert len(lookup)==len(d)
rows=[]
for (s,run),g in pairs.groupby(['subject','run']):
 t=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
 for v in g.itertuples():
    r=lookup.get((s,run,v.side,round(v.old*33)))
    if r is None:continue
    grid=np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
    prob=bundle['tcn'][r.Index,:,0];win=np.flatnonzero(abs(grid-r.H)<=.15)
    peak=grid[win[np.argmax(prob[win])]]
    rows.append([s,run,v.side,v.i,v.j,peak,v.old,v.new,abs(peak-v.new)<abs(peak-v.old)-1e-10,v.new>=grid[0]-1e-10])
p=pd.DataFrame(rows,columns=keys+['peak','old','early','switch','early_in_grid'])
p.to_csv(out/'dev_peak_choice_prescore.csv',index=False)
score=pd.read_csv(out/'dev_advance_bias_scored.csv')
a=p.merge(score,on=keys,validate='one_to_one')
assert len(a)==len(p)
a['hit']=np.where(a.switch,a.heelhit,a.basehit);a['ae']=np.where(a.switch,a.new_abs,a.old_abs)
a['gain']=a.hit&~a.basehit;a['loss']=~a.hit&a.basehit
a.to_csv(out/'dev_peak_choice_scored.csv',index=False)
def agg(g):
 return dict(n=len(g),mae_n=g.old_abs.count(),switched=int(g.switch.sum()),base_mae=g.old_abs.mean(),mae=g.ae.mean(),base_hit=int(g.basehit.sum()),hit=int(g.hit.sum()),gain=int(g.gain.sum()),loss=int(g.loss.sum()),all_early_mae=g.new_abs.mean(),all_early_hit=int(g.heelhit.sum()))
b=pd.DataFrame([dict(subject=s,side=f,eligible=len(gr),**agg(a[(a.subject==s)&(a.side==f)])) for (s,f),gr in pairs.groupby(['subject','side'])])
print(b.round(2).to_string(index=False));print(agg(a));print('both grids',agg(a[a.early_in_grid]));print('excluding 05 right',agg(a[~((a.subject=='Subj05')&(a.side=='right'))]))
b.to_csv(out/'dev_peak_choice_byfoot.csv',index=False)
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained',sharex='col')
for row,f in enumerate(['left','right']):
 g=b[b.side==f];y=np.arange(len(g))
 for ax,first,second,label in [(axs[row,0],g.base_mae,g.mae,'평균 절대오차 (ms)'),(axs[row,1],100*g.base_hit/g.n,100*g.hit/g.n,'±1프레임 적중률 (%)')]:
    ax.barh(y-.18,first,.34,color='#98a4ae',label='기존');ax.barh(y+.18,second,.34,color='#117e76',label='TCN 최고점 선택')
    for i,v in enumerate(g.itertuples()):
        if v.n==0:ax.text(1,i,'저장 확률 없음',va='center',fontsize=8)
    ax.set_yticks(y,[f'{v.subject[-2:]}번 · {v.n}/{v.eligible}' for v in g.itertuples()]);ax.invert_yaxis();ax.set_xlabel(label);ax.set_title('왼발' if f=='left' else '오른발')
axs[0,1].set_xlim(0,100);fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
fig.savefig(out/'dev_peak_choice.png',dpi=160)
