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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib import font_manager
from matplotlib.patches import Patch
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
target=d.neighbors & ~gate.five.to_numpy()
assert target.sum()==77
print('changed phase sequences',np.any(pred['rhythm'][target]!=base[target],axis=1).sum())
colors=['#cc692a','#4976ab','#358368','#b9accf']
cmap=ListedColormap(colors); norm=BoundaryNorm([.5,1.5,2.5,3.5,4.5],4)
truth=seq['y']
summary=[]; audit=[]
for s in ['Subj09','Subj10']:
    g=d[target & d.subject.eq(s)]
    fig,axes=plt.subplots(len(g),1,figsize=(12,1.37*len(g)+1),layout='constrained',sharex=True)
    for ax,r in zip(axes,g.itertuples()):
        i=r.Index; arr=np.stack([truth[i]]+[pred[m][i] for m in modes])
        ax.imshow(arr,cmap=cmap,norm=norm,extent=(-.5,63.5,3.5,-.5),aspect='auto',interpolation='nearest')
        ax.set_yticks(range(4),['힘판 기준','하이브리드','332 보정','5보폭 조건'],fontsize=7)
        ax.set_title(f'run{r.run} {"왼발" if r.side=="left" else "오른발"} #{r.source_row}   ·   332 보정 이동 {(r.rhythm-r.H)*1000:+.1f} ms',loc='left',fontsize=9)
        for boundary in [.5,1.5,2.5]:ax.axhline(boundary,color='white',lw=1)
        row=dict(subject=s,source_row=r.source_row,shift_ms=(r.rhythm-r.H)*1000)
        for k in [1,2]:
            for m in ['rhythm','five_gate']:
                row[f'tp{k}_{m}']=int(((truth[i]==k)&(pred[m][i]==k)).sum())
        audit.append(row)
    axes[-1].set_xlabel('보폭별 정규화 시간 격자 (0~63)')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['착지','제동','추진','회복'])],loc='outside lower center',ncol=4)
    fig.suptitle(f'{s[-2:]}번 · 세 방식과 힘판 기반 4단계 정답')
    fig.savefig(out/f'phase_window_{s[-2:]}.png',dpi=155);plt.close(fig)
    for m in modes:
        for k in [1,2]:
            y=(truth[g.index]==k);p_=pred[m][g.index]==k
            tp=int((p_&y).sum());fp=int((p_&~y).sum());fn=int((~p_&y).sum())
            summary.append(dict(subject=s,model=m,stage=k,tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn)))
    print(s,'changed',np.any(pred['rhythm'][g.index]!=base[g.index],axis=1).sum())
a=pd.DataFrame(audit);b=pd.DataFrame(summary)
a.to_csv(out/'phase_window_stride_tp.csv',index=False);b.to_csv(out/'phase_window_counts.csv',index=False)
print(b.round(4).to_string(index=False));print(a.round(1).to_string(index=False))
