from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
# One retrospective video reading. Tile numbers frozen before joining the key.
readings={'A':(4,5,6),'B':(3,4,5),'C':(5,6,7),'D':(4,5,6),'E':(5,6,7),'F':(4,5,6),'G':(3,4,5)}
pd.DataFrame.from_dict(readings,orient='index',columns=['early','pick','late']).to_csv(out/'s05_contact_reading.csv')
key=pd.read_csv(out/'s05_frames_key.csv')
sys.path.insert(0,str(out.parents[1]/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
ind=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
pr=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
res=[];curves={}
for clip,(lo,pk,hi) in readings.items():
 m=key[key['clip']==clip].set_index('tile');n=int(m.loc[pk,'id']);r=d.loc[n];assert r.subject=='Subj05' and r.side=='right'
 t=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
 grid=np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
 i=np.flatnonzero(ind==n).item();assert pr['subjects'][i]==r.subject
 p=pr['tcn'][i,:,0];win=np.flatnonzero(abs(grid-r.H)<=.15)
 peak=win[np.argmax(p[win])];pre=win[win<=peak];low=pre[np.argmin(p[pre])]
 def onset(frac):
    target=p[low]+frac*(p[peak]-p[low]);ids=np.flatnonzero(p[low:peak+1]>=target)
    j=low+ids[0];assert j>low
    return grid[j-1]+(grid[j]-grid[j-1])*(target-p[j-1])/(p[j]-p[j-1])
 res.append(dict(id=n,clip=clip,run=r.run,frame=int(m.loc[pk,'frame']),visual=m.loc[pk,'time'],lo=m.loc[lo,'time'],hi=m.loc[hi,'time'],rise=onset(.1),rise20=onset(.2),peak=grid[peak],H=r.H))
 curves[n]=(grid,p)
a=pd.DataFrame(res).sort_values('id')
a.to_csv(out/'s05_timing_prescore.csv',index=False)
ref=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['source_row','subject','Herr']).query("subject=='Subj05'").rename(columns={'source_row':'id'})
a=a.merge(ref,on='id',validate='one_to_one')
a['force']=a.H-a.Herr/1000
for x,y in [('visual','force'),('rise','visual'),('H','visual'),('H','rise'),('rise','force'),('rise20','rise'),('peak','H')]:a[x+'_'+y]=(a[x]-a[y])*1000
print(a[['id','clip','frame','visual_force','rise_force','Herr','rise_visual','H_visual','H_rise','rise20_rise','peak_H']].round(1).to_string(index=False))
fig,axs=plt.subplots(7,1,figsize=(10,9),sharex=True,layout='constrained')
for ax,r in zip(axs,a.itertuples()):
 grid,p=curves[r.id];x=lambda t:(t-r.visual)*1000
 ax.plot(x(grid),p,color='#554c76',lw=2,label='TCN landing probability')
 ax.axvspan(x(r.lo),x(r.hi),color='#d0dbdf',alpha=.5,label='Visual reading range')
 for t,c,style,l in [(r.visual,'#344350',':','Visual contact'),(r.rise,'#00766c','--','TCN rise (10%)'),(r.H,'#b25c00','-','Final hybrid'),(r.force,'#a72f65','-.','Force (scoring only)')]:ax.axvline(x(t),color=c,ls=style,label=l)
 ax.set(ylabel=f'#{r.id}',ylim=(-.04,1.04),yticks=[0,1],xlim=(-165,170))
axs[-1].set_xlabel('Time relative to visual first contact (ms)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,fontsize=9)
fig.savefig(out/'s05_contact_timeline.png',dpi=150);a.to_csv(out/'s05_timing_scored.csv',index=False)
