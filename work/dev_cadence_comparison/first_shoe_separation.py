"""End each uninterrupted vote-swap episode at its first visible horizontal shoe gap."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter,find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
votes=pd.read_csv(out/'multi_open_votes.csv')
tracks=pd.read_csv(out/'dev_bilateral_assignments.csv')
pred=[]; examples=[]; logs=[]
models=['base','vote','stop']
for sub,run,th in [('Subj08',99,17)]+[('Subj10',r,19) for r in (63,81,99)]:
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    f=p.source_frame_index.to_numpy()+1
    v=votes.query('subject==@sub and run==@run')
    track=tracks.query('subject==@sub and run==@run')
    assert np.array_equal(track.frame,f)
    cont=track.continuous.to_numpy(bool)
    at=np.searchsorted(v.frame,f,'right')-1
    k=at.clip(min=0)
    gap=(v.swap-v.keep).to_numpy()[k]
    swap=(at>=0)&(abs(gap)>=th)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
    shoe=lambda side:p[[side+'_heel_x',side+'_foot_index_x']].to_numpy()
    left,right=shoe('left'),shoe('right')
    separated=(left.max(axis=1)<right.min(axis=1))|(right.max(axis=1)<left.min(axis=1))
    stop=swap.copy()
    for a,z in zip(np.where(np.diff(np.r_[False,swap].astype(int))==1)[0],np.where(np.diff(np.r_[swap,False].astype(int))==-1)[0]):
        clear=np.flatnonzero(separated[a:z+1])
        if len(clear):
            off=a+clear[0]
            stop[off:z+1]=False
            logs.append((sub,run,f[a],f[z],f[off]))
    for model,mask in zip(models,[np.zeros_like(swap),swap,stop]):
        q=p.copy()
        for j in ['knee','ankle','heel','foot_index']:
            for a in ['x','y','z','visibility']:
                cols=[f'{s}_{j}_{a}' for s in ('left','right')]
                q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
        for side in ['left','right']:
            pk,_,d=br.detect_contacts(q,side)
            period=np.diff(pk)/33
            for n in pk[:-1][(.45<=period)&(period<=1.2)]:
                pred.append((sub,run,side,model,n,f[n],p.source_time_s.iat[n]))
            if sub=='Subj08' and side=='right':
                def raw(df):
                    get=lambda col:br.interpolate_column(df,col)
                    return np.stack([d*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')])
                refraw=raw(p)
                norm=(raw(q)-np.median(refraw,axis=1)[:,None])/np.maximum(np.ptp(np.percentile(refraw,[25,75],axis=1),axis=0),1e-6)[:,None]
                fixed=find_peaks(savgol_filter(np.array([.62,.25,.13])@norm,9,2),distance=round(.55*33),prominence=.35)[0]
                for old in [383,426,621]:
                    def local(pk):
                        fr,=f[pk][abs(f[pk]-old)<=6]
                        return fr
                    examples.append([old,model,local(pk),local(fixed)])
pr=pd.DataFrame(pred,columns='subject run side model window_index_0based frame time'.split())
pr.to_csv(out/'first_shoe_separation_candidates.csv',index=False)
exm=pd.DataFrame(examples,columns=['old','model','peak','fixed'])
print(exm.to_string(index=False));print([r for r in logs if r[0]=='Subj08' and any(r[2]-4<=x<=r[3]+4 for x in (383,426,621))])
# Score only after writing video-only candidates.
gt=pd.read_csv(out/'multi_open_event_scores.csv')
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv')
keys=['subject','run','window_index_0based']
pr=pr.merge(ex[keys].drop_duplicates().assign(excluded=True),how='left').query('excluded.isna()')
records=[]
for (sub,run,side),pg in pr.groupby(['subject','run','side']):
    g=gt.query('subject==@sub and run==@run and side==@side').copy()
    for model in models:
        z=pg.query('model==@model')
        e=abs(z.time.to_numpy()[:,None]-g.video_clock_s.to_numpy())
        ok=e<=1/33+1e-9
        a,b=linear_sum_assignment(np.where(ok,e,10000))
        hits=np.zeros(len(g),bool);hits[b[ok[a,b]]]=True
        g[model]=hits
    assert np.array_equal(g.base,g.base_hit)
    records.append(g)
events=pd.concat(records)
ten=events.query("subject=='Subj10' and not base and vote")
assert len(ten)==15
summary=ten.groupby(['run','side']).stop.agg(['sum','size'])
print(summary);print(events.query("subject=='Subj10'")[models].sum())
eight=gt.query("subject=='Subj08' and run==99 and side=='right'").video_clock_s.to_numpy()
for old,x in exm.groupby('old'):
    time=(old-1)/33;near=eight[np.argmin(abs(eight-time))]
    print(old,((x.peak.to_numpy()-1)/33-near)*1000)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for old,x in exm.groupby('old'):
    axs[0].plot(range(3),x.peak-old,'o-',label=f'F{old}')
    for i,y in enumerate(x.peak):axs[0].annotate(str(y),(i,y-old),xytext=(2,4 if old==383 else -13 if old==426 else 13),textcoords='offset points',fontsize=8)
axs[0].set(xticks=range(3),xticklabels=['기존','17표','첫 분리 종료'],ylabel='기존 후보 대비 이동 (프레임)',title='08번 run99 오른발');axs[0].margins(y=.25);axs[0].legend()
axis=axs[1];x=np.arange(len(summary))
for off,col,name in [(-.18,'size','19표로 복구'),(.18,'sum','첫 분리 종료 후 유지')]:
    bars=axis.bar(x+off,summary[col],width=.36,label=name);axis.bar_label(bars)
axis.set(xticks=x,xticklabels=[f'{r} '+('왼발' if s=='left' else '오른발') for r,s in summary.index],ylabel='착지 수',title='10번 · 기존 19표 복구 15건');axis.legend();axis.margins(y=.25)
fig.savefig(out/'first_shoe_separation.png',dpi=160)
