"""Compare archived video-only features before joining previously scored outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
art=exp/'boundary_regression_v1/artifacts'
d=pd.read_csv(out/'directions_prescore.csv').query("direction=='early' and (subject=='Subj07' or (subject=='Subj10' and side=='left'))")
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
rows=[];curves={}
fields=['heel_x','heel_y','foot_index_x','foot_index_y']
for (s,run,side),g in d.groupby(['subject','run','side']):
    cols=[side+'_'+c for c in fields]
    p=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']+cols)
    clk=p.source_time_s.to_numpy()
    for r in g.itertuples():
        i=np.flatnonzero(seq['source_rows']==r.source_row).item()
        assert seq['subjects'][i]==comp['subjects'][i]==s and seq['runs'][i]==run and seq['sides'][i]==side
        m=meta.iloc[r.source_row]; start=m.detected_start_source_time_s
        grid=np.linspace(max(clk[0],start-.12),min(clk[-1],start+m.detected_stride_duration_s),64)
        prob=comp['tcn'][i,:,0]; pr,ph=np.interp([r.R,r.H],grid,prob)
        vals={};traces=[]
        for c,k in zip(cols,fields):
            v=p[c].to_numpy()
            base,early=np.interp([r.R,r.H],clk,v)
            vals[k]=(base-early)*100
            traces.append((v-base)*100)
        rows.append(dict(source_row=r.source_row,subject=s,run=run,side=side,advance=-r.shift_ms,pr=pr,ph=ph,**vals))
        curves[r.source_row]=((clk-r.R)*1000,traces,(grid-r.R)*1000,prob)
f=pd.DataFrame(rows).merge(pd.read_csv(out.parent/'dev_pose_warning/stride_flags_before_scoring.csv',usecols=['source_row','status']),on='source_row',validate='one_to_one')
assert len(f)==len(d)
f.to_csv(out/'early_features_prescore.csv',index=False)
score=pd.read_csv(out/'strides_scored.csv',usecols=['source_row','gain','loss'])
x=f.merge(score,on='source_row',validate='one_to_one')
x=x[((x.subject=='Subj07')&x.gain)|((x.subject=='Subj10')&x.loss)].sort_values(['subject','run','source_row'])
assert x.groupby('subject').size().to_dict()=={'Subj07':10,'Subj10':3}
x.to_csv(out/'early13_values.csv',index=False)
print(x.round(3).to_string(index=False))
print(x.groupby('subject')[['advance','pr','ph']+fields].median().round(3))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
lo=-max(120,np.ceil(x.advance.max()/20)*20+20); hi=75
limits=[]
for a in [0,1]:
    vals=[]
    for rid in x.source_row:
        ts,tr,_,_=curves[rid]
        for j in [a,a+2]:vals.extend(tr[j][(ts>=lo)&(ts<=hi)])
    limits.append(max(1,np.ceil(np.nanmax(np.abs(vals)))))
for s,g in x.groupby('subject'):
    fig,axes=plt.subplots(len(g),3,figsize=(11,1.2*len(g)+1.65),sharex=True,layout='constrained')
    for k,r in enumerate(g.itertuples()):
        ts,tr,grid,prob=curves[r.source_row]
        for a in [0,1]:
            for j,col in [(a,'#23609b'),(a+2,'#c36321')]:
                axes[k,a].plot(ts,tr[j],'.-',color=col,ms=3)
            if not any(np.isfinite(tr[j]).any() for j in [a,a+2]):
                axes[k,a].text(.5,.7,'Ridge 기준 좌표 누락',transform=axes[k,a].transAxes,ha='center',fontsize=8)
            axes[k,a].set_ylim(-limits[a],limits[a])
            axes[k,a].axhline(0,color='.8',lw=.6)
        axes[k,2].plot(grid,prob,color='#604577');axes[k,2].set_ylim(-.04,1.04)
        for ax in axes[k]:
            ax.axvline(0,color='.3',ls=':',lw=1.2)
            ax.axvline(-r.advance,color='#00846b',lw=1.3)
            ax.set_xlim(lo,hi);ax.tick_params(labelsize=8)
        axes[k,0].set_ylabel(f"{r.run} · #{r.source_row} {'왼발' if r.side=='left' else '오른발'}\n{r.advance:.1f} ms 앞당김",fontsize=9)
    for ax,title in zip(axes[0],['수평 변위 (% 영상 너비, 오른쪽 +)','수직 변위 (% 영상 높이, 아래 +)','TCN 착지 확률']):ax.set_title(title,fontsize=10)
    for ax in axes[-1]:ax.set_xlabel('Ridge 기준 시간 (ms)')
    fig.suptitle(s[-2:]+'번 · '+('앞당겨 복구한 10보폭' if s=='Subj07' else '앞당겨 놓친 왼발 3보폭')+'\n파랑: 뒤꿈치 / 주황: 발끝   |   초록: 하이브리드 / 회색 점선: Ridge',fontsize=13)
    fig.savefig(out/f'early13_{s[-2:]}.png',dpi=155)
    plt.close(fig)
