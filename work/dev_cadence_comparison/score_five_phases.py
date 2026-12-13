from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
p=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=d.loc[seq['source_rows']].reset_index()
assert set(d.subject)==set(h.SUBJECTS) and np.array_equal(d.subject,p['subjects']) and np.array_equal(d.subject,seq['subjects'])
fold=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv').set_index('held_out_subject')
base=np.zeros((len(d),64),dtype=int)
for s in h.SUBJECTS:
    mask=d.subject.eq(s)
    base[mask]=h.decoded_hybrid(p['tcn'][mask],p['boundary'][mask],h.CONFIGS[fold.loc[s,'selected_meta_config']])
gate=pd.read_csv(out/'five_gate_prescore.csv').set_index('source_row').loc[d.source_row]
assert len(d)==460 and gate.five.sum()==255 and d.neighbors.sum()==332
assert np.array_equal(gate.subject,d.subject) and np.array_equal(gate.side,d.side) and np.array_equal(gate.run,d.run)
d['five_gate']=gate.candidate.to_numpy()
assert np.allclose(d.five_gate,np.where(gate.five,d.rhythm,d.H))
modes=['H','rhythm','five_gate']
pred={m:base.copy() for m in modes}
for (s,r),g in d.groupby(['subject','run']):
    clk=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{r}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
    for row in g.itertuples():
        i=row.Index; grid=np.linspace(max(clk.iloc[0],row.start-.12),min(clk.iloc[-1],row.start+row.duration),64)
        ids=np.flatnonzero(base[i]==1);end=np.flatnonzero(base[i]==3)[0];width=len(ids)
        assert abs(grid[ids[0]]-row.H)<1e-8
        for m in modes[1:]:
            start=int(np.clip(np.argmin(abs(grid-getattr(row,m))),1,end-width-1))
            pred[m][i,:start]=4;pred[m][i,start:start+width]=1;pred[m][i,start+width:end]=2
assert np.array_equal(pred['five_gate'],np.where(gate.five.to_numpy()[:,None],pred['rhythm'],base))
rows=[]
truth=seq['y']
for m in modes:
    for s in ['전체']+h.SUBJECTS:
        ix=np.arange(len(d)) if s=='전체' else d.index[d.subject.eq(s)]
        rows.append(dict(model=m,subject=s,**h.score(truth[ix],pred[m][ix])))
result=pd.DataFrame(rows)
metrics=['landing','braking','propulsion','recovery','macro_f1']
archive=pd.read_csv(out/'phase_results.csv').set_index(['model','subject'])
checks=result[result.model.isin(['H','rhythm'])].set_index(['model','subject'])
assert np.allclose(checks[metrics],archive.loc[checks.index,metrics],rtol=0,atol=1e-12)
result.to_csv(out/'five_gate_phase_scores.csv',index=False)
print(result.query("subject=='전체'").round(5).to_string(index=False))
print(result.pivot(index='subject',columns='model',values='macro_f1').round(4))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
labels=['착지','제동','추진','회복','Macro F1']
names=['기존 하이브리드','332보폭 보정','5보폭 확보 시 보정']
colors=['#46586a','#168270','#c06c31']
# Annotated heatmaps retain small differences that bar heights cannot resolve.
for fname,subjects,ncols in [('overall',['전체'],1),('subjects',h.SUBJECTS,2)]:
    nr=(len(subjects)+ncols-1)//ncols
    fig,axes=plt.subplots(nr,ncols,figsize=(7*ncols,2.55*nr+.9),layout='constrained',squeeze=False)
    for ax,s in zip(axes.flat,subjects):
        a=result[result.subject==s].set_index('model').loc[modes,metrics].to_numpy()
        ax.imshow(a,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        for y,x in np.ndindex(a.shape):
            ax.text(x,y,f'{a[y,x]:.4f}',ha='center',va='center',color='white' if a[y,x]>.62 else '#13283b',fontsize=10)
        ax.set(xticks=np.arange(5),xticklabels=labels,yticks=np.arange(3),yticklabels=names,title=f"{s} · {len(d) if s=='전체' else sum(d.subject==s)}보폭")
    for ax in list(axes.flat)[len(subjects):]:ax.set_visible(False)
    fig.suptitle('개발군 4단계 프레임 F1 · 세 방식 비교')
    fig.savefig(out/f'five_gate_phase_{fname}.png',dpi=155);plt.close(fig)
