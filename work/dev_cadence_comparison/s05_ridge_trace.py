from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
prior=pd.read_csv(out/'s05_timing_prescore.csv').set_index('id')
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
ids=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
p=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
cfg=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv').set_index('held_out_subject').loc['Subj05','selected_meta_config']
w=h.CONFIGS[cfg]
rows=[];curves={}
for n in [15,69,81]:
 r=d.loc[n];s=prior.loc[n];i=np.flatnonzero(ids==n).item()
 assert r.subject==p['subjects'][i]=='Subj05' and r.side=='right'
 grid=r.start+np.linspace(-.12,r.duration,64)
 t=p['tcn'][i];b=p['boundary'][i];mix=t*w+b*(1-w);mix/=mix.sum(axis=1,keepdims=True)
 labels=h.decoded_hybrid(t[None],b[None],w)[0]
 ridge=np.flatnonzero(b.argmax(axis=1)==0)[0]
 hits=np.flatnonzero(mix.argmax(axis=1)==0)
 final=grid[np.flatnonzero(labels==1)[0]]
 assert np.isclose(final,s.H,atol=1e-9,rtol=0) and np.isclose(grid[ridge],r.R,atol=1e-9,rtol=0)
 rows.append(dict(id=n,visual=s.visual,lo=s.lo,hi=s.hi,rise=s.rise,Rlo=grid[ridge-1],R=grid[ridge],mix=grid[hits[0]] if len(hits) else np.nan,H=final))
 curves[n]=(grid,t[:,0],mix[:,0])
a=pd.DataFrame(rows)
a.to_csv(out/'s05_ridge_prescore.csv',index=False)
refs=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['subject','source_row','Herr']).query("subject=='Subj05'").rename(columns={'source_row':'id'})
a=a.merge(refs,on='id',validate='one_to_one');a['force']=a.H-a.Herr/1000
fig,axs=plt.subplots(3,1,figsize=(10,6),sharex=True,layout='constrained')
for ax,r in zip(axs,a.itertuples()):
 x=lambda t:(t-r.visual)*1000
 grid,t,m=curves[r.id]
 ax.axvspan(x(r.lo),x(r.hi),color='#eeeeee',label='Visual reading range')
 ax.plot(x(grid),t,color='#5279b0',label='TCN landing probability')
 ax.plot(x(grid),m,color='#9877ac',ls='--',label='Mixed landing probability')
 ax.axvline(0,c='gray',ls=':',label='Visual contact');ax.axvline(x(r.force),c='#bb515e',ls='-.',label='Force (scoring only)')
 for y,v,mark,c,label in [(.86,r.R,'s','#8052a1','Ridge (grid)'),(.67,r.mix,'D','#bb8621','Mixed frame winner'),(.48,r.H,'o','#bc4926','Final decoded'),(.25,r.rise,'^','#008071','TCN rise')]:
    ax.scatter(x(v),y,marker=mark,c=c,s=80,label=label,zorder=5)
 ax.set(xlim=(-100,120),ylim=(-.03,1.05),ylabel=f'#{r.id}   p')
 print(r.id,*[round(x(v),1) for v in (r.rise,r.Rlo,r.R,r.mix,r.H,r.force)],'ridge-force',round((r.R-r.force)*1000,1))
axs[-1].set_xlabel('Time from visual first contact (ms)');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,fontsize=9)
fig.savefig(out/'s05_ridge_timeline.png',dpi=160);a.to_csv(out/'s05_ridge_scored.csv',index=False)
