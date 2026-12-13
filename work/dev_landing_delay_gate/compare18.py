"""Describe previously selected strides using archived video-only signals."""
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
d=pd.read_csv(out/'no_decel_prescore.csv')
d=d[d.subject.isin(['Subj05','Subj12']) & d.side.eq('right') & d.new_delay & ~d.delay]
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
cols=[f'right_{j}_{a}' for j in ('heel','foot_index') for a in ('x','y')]
rows=[];curves={}
for (s,run),g in d.groupby(['subject','run']):
    p=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']+cols)
    clk=p.source_time_s.to_numpy()
    for r in g.itertuples():
        i=np.flatnonzero(seq['source_rows']==r.source_row).item()
        assert seq['subjects'][i]==comp['subjects'][i]==s and seq['runs'][i]==run and seq['sides'][i]=='right'
        m=meta.iloc[r.source_row];grid=np.linspace(max(clk[0],m.detected_start_source_time_s-.12),min(clk[-1],m.detected_start_source_time_s+m.detected_stride_duration_s),64)
        prob=comp['tcn'][i,:,0];pr,ph,pt=np.interp([r.R,r.H,r.T],grid,prob)
        vals={}; traces=[]
        for c in cols:
            v=p[c].to_numpy()
            base,end=np.interp([r.R,r.H],clk,v)
            traces.append((v-base)*100)
            vals[c]=(end-base)*100
        rows.append(dict(source_row=r.source_row,subject=s,run=run,move=1000*(r.H-r.R),tcn_move=1000*(r.T-r.R),pr=pr,ph=ph,pt=pt,**vals))
        curves[r.source_row]=((clk-r.R)*1000,traces,(grid-r.R)*1000,prob)
f=pd.DataFrame(rows)
f.to_csv(out/'compare18_features_prescore.csv',index=False)
score=pd.read_csv(out/'no_decel_scored.csv',usecols=['source_row','gain','loss'])
x=f.merge(score,on='source_row',validate='one_to_one')
x=x[((x.subject=='Subj05')&x.loss)|((x.subject=='Subj12')&x.gain)].sort_values(['subject','run','source_row'])
assert x.groupby('subject').size().to_dict()=={'Subj05':7,'Subj12':11}
x.to_csv(out/'compare18_values.csv',index=False)
print(x.groupby('subject')[['move','tcn_move','pr','ph','pt']+cols].agg(['min','median','max']).round(3).T.to_string())
print(x[['subject','source_row','move','right_heel_x','right_foot_index_x','right_heel_y','right_foot_index_y']].round(1).to_string(index=False))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
limits=(-85,160)
ranges=[]
for a in [0,1]:
    visible=[]
    for rid in x.source_row:
        ts,tr,_,_=curves[rid]
        for j in [a,a+2]:visible.extend(tr[j][(ts>=limits[0])&(ts<=limits[1])])
    ranges.append(max(1,np.ceil(np.nanmax(np.abs(visible)))))
for s,g in x.groupby('subject'):
    fig,axes=plt.subplots(len(g),3,figsize=(10,1.18*len(g)+1.45),sharex=True,layout='constrained')
    for k,r in enumerate(g.itertuples()):
        ts,tr,grid,prob=curves[r.source_row]
        for a in [0,1]:
            ax=axes[k,a]
            for j,col in [(a,'#22649b'),(a+2,'#b95f14')]:
                ax.plot(ts,tr[j],'.-',ms=3,color=col)
            ax.set_ylim(-ranges[a],ranges[a]);ax.axhline(0,color='.8',lw=.55)
        axes[k,2].plot(grid,prob,color='#46376b');axes[k,2].set_ylim(-.04,1.04)
        for ax in axes[k]:
            ax.axvline(0,color='#555',ls=':',lw=1)
            ax.axvline(r.move,color='#00846c',lw=1.3)
            ax.axvline(r.tcn_move,color='#ab4177',ls='--',lw=.9)
            ax.set_xlim(*limits);ax.tick_params(labelsize=7)
        axes[k,0].set_ylabel(f'run{r.run} #{r.source_row}\n+{r.move:.1f} ms',fontsize=9)
    for ax,t in zip(axes[0],['수평 변위 (% 영상 너비, 오른쪽 +)','수직 변위 (% 영상 높이, 아래 +)','TCN 착지 확률']):ax.set_title(t,fontsize=10)
    for ax in axes[-1]:ax.set_xlabel('Ridge 기준 시간 (ms)')
    fig.suptitle(f'{s[-2:]} 오른발 · '+('새로 놓친 7보폭' if s=='Subj05' else '추가 복구한 11보폭')+'\n파랑 뒤꿈치 / 주황 발끝   |   회색 점선 Ridge / 초록 실선 하이브리드 / 자주색 파선 TCN',fontsize=13)
    fig.savefig(out/f'compare18_{s[-2:]}.png',dpi=145);plt.close(fig)
