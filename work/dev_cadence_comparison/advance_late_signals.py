from pathlib import Path
import sys,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
keys=['subject','run','side','i','j']
pre=pd.read_csv(out/'dev_advance_bias_prescore.csv')
idx=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
bundle=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
assert np.array_equal(d.subject,bundle['subjects']) and set(pre.subject)==set(h.SUBJECTS)
lookup={(r.subject,r.run,r.side,round(r.start*33)):r for r in d.itertuples()};assert len(lookup)==len(d)
rows=[];series=[]
for (s,run,side),g in pre.groupby(keys[:3]):
    pose=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv')
    clk=pose.source_time_s.to_numpy()
    for r in g.itertuples():
        i,j=r.i,r.j;t=clk[j:i+1];assert len(t)==r.frames+1 and np.allclose(t[[0,-1]],[r.new,r.old])
        item=dict(zip(keys,[s,run,side,i,j]));item['frames']=r.frames
        trajectories={}
        for a in ['heel_x','heel_y','foot_index_x','foot_index_y']:
            v=pose[side+'_'+a].to_numpy()[j:i+1]*100
            trajectories[a]=v-v[0];item[a]=v[-1]-v[0]
        entry=lookup.get((s,run,side,round(r.old*33)))
        prob=np.full(t.shape,np.nan)
        if entry is not None:
            grid=np.linspace(max(clk[0],entry.start-.12),min(clk[-1],entry.start+entry.duration),64)
            prob=np.interp(t,grid,bundle['tcn'][entry.Index,:,0],left=np.nan,right=np.nan)
        item['p_early']=prob[0];item['p_old']=prob[-1];item['p_diff']=prob[0]-prob[-1]
        rows.append(item)
        for k in range(len(t)):
            series.append(dict(**{a:item[a] for a in keys},pct=k/r.frames,**{a:v[k] for a,v in trajectories.items()},prob=prob[k]))
f=pd.DataFrame(rows);curves=pd.DataFrame(series)
f.to_csv(out/'late_signals_before_score.csv',index=False);curves.to_csv(out/'late_curves_before_score.csv',index=False)
ref=pd.read_csv(out/'dev_advance_bias_scored.csv',usecols=keys+['old_ms','delta'])
f=f.merge(ref,on=keys,validate='one_to_one').query('old_ms>0').copy()
f['group']=np.where(f.delta<0,'가까워짐','멀어짐')
assert f.group.value_counts().to_dict()=={'가까워짐':78,'멀어짐':20}
f.to_csv(out/'late_signals_scored.csv',index=False)
features=['frames','heel_x','heel_y','foot_index_x','foot_index_y','p_early','p_old','p_diff']
print(f.groupby('group')[features].agg(['median','count']).round(3).T)
print(pd.crosstab(f.frames,f.group))
print(f.groupby(['subject','side','group']).agg(n=('i','size'),tcn=('p_diff','count')).unstack(fill_value=0))
pairs=[]
for layers in [['subject','side'],['subject','side','frames']]:
 for feat in features:
    groups=[]
    for _,g in f.dropna(subset=[feat]).groupby(layers):
        x=g[g.delta<0][feat].to_numpy();y=g[g.delta>0][feat].to_numpy()
        if len(x)*len(y):
            dif=x[:,None]-y;groups.append(((dif>0).sum()+.5*(dif==0).sum(),dif.size))
    if groups:pairs.append([len(layers),feat,len(groups),sum(v for _,v in groups),sum(v for v,_ in groups)/sum(v for _,v in groups)])
print(pd.DataFrame(pairs).round(3).to_string(index=False))
curves=curves.merge(f[keys+['group']],on=keys,validate='many_to_one')
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
colors={'가까워짐':'#087c70','멀어짐':'#c35439'}
for side in ['left','right']:
 fig,axs=plt.subplots(7,6,figsize=(14,12),sharey='col',layout='constrained')
 titles=['피크 간격 (프레임)','뒤꿈치 수평','뒤꿈치 수직','발끝 수평','발끝 수직','TCN 착지 확률']
 for col,title in enumerate(titles):axs[0,col].set_title(title,fontsize=11)
 for rr,s in enumerate(sorted(pre.subject.unique())):
    g=f[(f.subject==s)&(f.side==side)]
    ax=axs[rr,0]
    counts=g.group.value_counts()
    for n,(label,c) in enumerate(colors.items()):
        vals=g[g.group==label].frames
        if len(vals):
            ax.scatter(vals,np.full(len(vals),n)+np.linspace(-.14,.14,len(vals)),color=c,s=11,alpha=.7)
    ax.set(xlim=(.5,6.5),ylim=(-.5,1.5),yticks=[],ylabel=f'{s[-2:]}번\n{counts.get("가까워짐",0)} / {counts.get("멀어짐",0)}')
    for cc,feat in enumerate(['heel_x','heel_y','foot_index_x','foot_index_y','prob'],1):
        ax=axs[rr,cc];sub=curves[(curves.subject==s)&(curves.side==side)]
        for label,c in colors.items():
            allv=[]
            for _,v in sub[sub.group==label].groupby(keys):
                z=v[feat].to_numpy()
                if np.isfinite(z).all():
                    xx=np.linspace(0,1,21);allv.append(np.interp(xx,v.pct,z));ax.plot(v.pct,z,color=c,lw=.8,alpha=.3)
            if allv:ax.plot(xx,np.median(allv,axis=0),color=c,lw=2)
        if cc==5:ax.text(.03,.93,f'{g.p_diff.notna().sum()}/{len(g)}',transform=ax.transAxes,va='top',fontsize=8)
        ax.set_xticks([0,1],['전방','기존'] if rr==6 else ['','']);ax.axhline(0,color='#999',lw=.4)
 fig.suptitle(('왼발' if side=='left' else '오른발')+' · 초록 가까워짐 / 주황 멀어짐 · 가는 선은 보폭, 굵은 선은 중앙값\n변위는 전방 후보 기준 화면 너비·높이의 % (오른쪽·아래 +), TCN 칸은 양 끝 확률이 있는 수 / 전체')
 fig.savefig(out/f'late_signals_{side}.png',dpi=145);plt.close(fig)
