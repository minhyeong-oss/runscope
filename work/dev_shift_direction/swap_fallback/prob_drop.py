from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
exp=out.parents[2]/'experiments'
art=exp/'boundary_regression_v1/artifacts'
d=pd.read_csv(out/'prescore.csv').query('switch').copy()
assert len(d)==13 and d.source_row.is_unique and set(d.subject)<=set('Subj'+s for s in ('05','06','07','08','09','10','12'))
meta=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
curves={}
for (s,run),g in d.groupby(['subject','run']):
    clk=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
    for r in g.itertuples():
        n=r.source_row
        i=np.flatnonzero(seq['source_rows']==n).item()
        assert seq['subjects'][i]==comp['subjects'][i]==s and seq['runs'][i]==run and seq['sides'][i]==r.side
        m=meta.iloc[n];start=m.detected_start_source_time_s
        grid=np.linspace(max(clk.iloc[0],start-.12),min(clk.iloc[-1],start+m.detected_stride_duration_s),64)
        a,b=[np.argmin(abs(grid-v)) for v in (r.H,r.R)]
        assert a<b and max(abs(grid[a]-r.H),abs(grid[b]-r.R))<1e-9
        p=100.*comp['tcn'][i,a:b+1,0].astype(float)
        d.loc[r.Index,['p_H','p_R','drop_pp']]=[p[0],p[-1],p[0]-p[-1]]
        curves[n]=((grid[a:b+1]-r.H)*1000,p)
d.to_csv(out/'prob_drop_prescore.csv',index=False)
g=d.merge(pd.read_csv(out/'scored.csv',usecols=['source_row','old','new']),on='source_row',validate='one_to_one')
g['group']=np.select([~g.old & g.new,g.old & ~g.new],['복구','손실'],default='그대로')
g['detail']=np.select([g.old & g.new,~g.old & ~g.new],['계속 적중','계속 실패'],default='')
g.to_csv(out/'prob_drop_scored.csv',index=False)
assert g.group.value_counts().to_dict()=={'복구':5,'그대로':5,'손실':3}
print(g[['source_row','p_H','p_R','drop_pp','group','detail']].round(1).to_string(index=False))
print(g.groupby('group').drop_pp.agg(['min','median','max']).round(1))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(5,3,figsize=(12,10),layout='constrained',sharex=True,sharey=True)
for j,(name,c) in enumerate([('복구','#197762'),('손실','#ad4936'),('그대로','#44668b')]):
    col=g[g.group==name].sort_values('source_row')
    for k,ax in enumerate(axs[:,j]):
        if k>=len(col):ax.set_visible(False);continue
        r=col.iloc[k];t,p=curves[r.source_row]
        ax.plot(t,p,color=c,marker='.',lw=1.6)
        ax.scatter(t[0],p[0],facecolors='white',edgecolors=c,zorder=3)
        ax.scatter(t[-1],p[-1],color=c,marker='x',zorder=3)
        ax.set(title=f'{name} · {r.subject[-2:]} #{r.source_row} {r.detail}',ylim=(-5,105),xlim=(-4,122))
        ax.text(.97,.95,f'{r.p_H:.1f} → {r.p_R:.1f}%\n하락 {r.drop_pp:+.1f}%p',transform=ax.transAxes,ha='right',va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.grid(alpha=.15)
fig.supxlabel('하이브리드 시점부터 경과 시간 (ms)');fig.supylabel('TCN 착지 확률 (%)')
fig.suptitle('Ridge로 전환한 13보폭 · ○ 하이브리드 시점에서 시작, × Ridge 시점에서 종료')
fig.savefig(out/'prob_drop_13.png',dpi=150)
