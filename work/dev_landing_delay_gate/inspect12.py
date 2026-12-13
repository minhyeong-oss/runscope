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
dec=pd.read_csv(out/'decisions_before_scoring.csv').query("subject=='Subj12' and side=='right'")
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
rows=[]
for run,g in dec.groupby('run'):
    pose=pd.read_csv(art/f'raw_pose/Subj12_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s','right_heel_y','right_foot_index_y'])
    clk=pose.source_time_s.to_numpy()
    foot=pose[['right_heel_y','right_foot_index_y']].to_numpy().max(axis=1)
    for r in g.itertuples():
        i=np.flatnonzero(seq['source_rows']==r.source_row).item()
        assert seq['subjects'][i]==comp['subjects'][i]=='Subj12' and seq['sides'][i]=='right' and seq['runs'][i]==run
        m=meta.iloc[r.source_row]; start=m.detected_start_source_time_s
        grid=np.linspace(max(clk[0],start-.12),min(clk[-1],start+m.detected_stride_duration_s),64)
        vals=[]
        for t in (r.R,r.T):
            j=np.argmin(abs(grid-t)); assert abs(grid[j]-t)<1e-10
            a,b,c=np.interp(t+np.array([-1,0,1])/33,clk,foot,left=np.nan,right=np.nan)
            vals.append((comp['tcn'][i,j,0],2*b-a-c))
        (pr,ar),(pt,at)=vals
        usable=np.isfinite([ar,at]).all()
        passed=usable and at>max(0,ar)
        gate=r.H>r.R and r.T>r.R and pt>pr and passed
        assert gate==r.delay
        rows.append(dict(source_row=r.source_row,run=run,R_s=r.R,T_s=r.T,H_later=r.H>r.R,T_later=r.T>r.R,dt=(r.T-r.R)*1000,pr=pr,pt=pt,prob_pass=pt>pr,ar=ar,at=at,usable=usable,decel_pass=passed,delay=gate))
d=pd.DataFrame(rows)
d.to_csv(out/'subj12_right_conditions_prescore.csv',index=False)
sc=pd.read_csv(out/'scored.csv').query("subject=='Subj12' and side=='right' and not Rhit and Hhit")
g=d.merge(sc[['source_row','Ghit','Terr']],on='source_row',validate='one_to_one').sort_values(['Ghit','run','source_row'],ascending=[False,True,True])
assert len(g)==17 and g.Ghit.sum()==6 and (g.delay==g.Ghit).all()
g.to_csv(out/'subj12_right_17.csv',index=False)
print(g[['source_row','Ghit','dt','pr','pt','ar','at','usable','decel_pass','Terr']].round(4).to_string(index=False))
print(g.groupby('Ghit')[['H_later','T_later','prob_pass','usable','decel_pass']].sum())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,4,figsize=(13,8),layout='constrained',sharey=True,width_ratios=[1,1.35,1.35,1.2])
y=np.arange(len(g))
for j,r in enumerate(g.itertuples()):
    color='#137061' if r.Ghit else '#a8442e'
    axes[0].barh(j,r.dt,height=.48,color=color)
    for ax,left,right in [(axes[1],r.pr,r.pt),(axes[2],100*r.ar,100*r.at)]:
        ax.plot([left,right],[j,j],color='#a4a9ad',lw=1.6)
        ax.scatter(left,j,facecolor='white',edgecolor='#35516e',s=42,zorder=3)
        ax.scatter(right,j,marker='x',color=color,s=37,zorder=4)
    result='통과' if r.delay else ' · '.join(v for v,ok in [('혼합 시점',r.H_later),('TCN 시점',r.T_later),('확률',r.prob_pass),('감속' if r.usable else '좌표 누락',r.decel_pass)] if not ok)
    axes[3].text(.02,j,result,color=color,va='center')
axes[0].set_yticks(y,[f"{'복구' if r.Ghit else '미복구'}  {r.run} · #{r.source_row}" for r in g.itertuples()])
axes[0].invert_yaxis()
for ax in axes:ax.axhline(5.5,color='#888',lw=1);ax.spines[['top','right']].set_visible(False)
axes[0].set(title='TCN - Ridge',xlabel='착지 시각 차이 (ms)')
axes[1].set(title='TCN 착지 확률',xlabel='○ Ridge 시점   × TCN 시점',xlim=(-.03,1.03))
axes[2].set(title='발 하강 감속 지표',xlabel='영상 높이의 % · ○ Ridge   × TCN')
axes[2].axvline(0,ls=':',color='#777')
axes[3].set(title='막힌 조건',xticks=[],xlim=(0,1));axes[3].tick_params(left=False)
fig.suptitle('12번 오른발 17보폭   |   같은 영상에서 두 시점 비교')
fig.savefig(out/'subj12_right_17.png',dpi=155)
