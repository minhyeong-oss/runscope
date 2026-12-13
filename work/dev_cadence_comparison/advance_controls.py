from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','advance']
pre=pd.read_csv(out/'advance05_06_prescore.csv')
p=pre[pre.advance.isin([1,2]) & ((pre.subject=='Subj05') | ((pre.subject=='Subj06') & (pre.run==81)))].copy()
p.to_csv(out/'control_pairs_prescore.csv',index=False)
saved=pd.read_csv(out/'dev_heelonly_prescore.csv').query("side=='right'")
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv');ex=pd.read_csv(audit/'private_excluded_frames.csv')
groups=[]
for (s,r),g in p.groupby(keys[:2]):
 cand=saved.query('subject==@s and run==@r')
 exc=ex.query('subject==@s and run==@r').window_index_0based
 cand=cand[~cand.window_index_0based.isin(exc)]
 ref=gt.query("subject==@s and run==@r and side=='right'").video_clock_s.to_numpy()
 hit=[]
 for m in ['base','heel']:
    c=cand[cand.model==m];t=c.time.to_numpy();frames=np.rint(t*33).astype(int)+1
    err=abs(t[:,None]-ref);ok=err<=1/33+1e-9
    a,b=linear_sum_assignment(np.where(ok,err,10000))
    hit.append({frames[i]:k for i,k in zip(a,b) if ok[i,k]})
    assert set(g['oldF' if m=='base' else 'newF']).issubset(frames)
 for row in g.itertuples():
    a=hit[0].get(row.oldF);b=hit[1].get(row.newF)
    assert a is None or b is None or a==b
    groups.append((row.Index,('둘 다 적중' if b is not None else '손실') if a is not None else ('복구' if b is not None else '둘 다 미적중')))
p['outcome']=pd.Series(dict(groups))
p['drop']=-p.dv
focus=pd.read_csv(out/'advance05_06_scored.csv')
cols=['subject','run','oldF','newF']
selected=p[((p.subject=='Subj05')&(p.outcome=='복구'))|((p.subject=='Subj06')&(p.outcome=='손실'))]
assert set(map(tuple,selected[cols].values))==set(map(tuple,focus[cols].values))
p=p[p.outcome.str.startswith('둘') | p.index.isin(selected.index)].copy()
p.to_csv(out/'advance_matched_controls.csv',index=False)
print(p.groupby(keys+['outcome']).size().unstack(fill_value=0))
print(p.groupby(['subject','outcome'])[['drop','dx']].agg(['size','min','median','max']).round(4))
for s,g in p.groupby('subject'):
 comparisons=[];closest=[]
 for (r,n),u in g.groupby(['run','advance']):
    c=u[u.outcome.str.startswith('둘')]
    for a in u[~u.outcome.str.startswith('둘')].itertuples():
      for b in c.itertuples():
        comparisons.append(a.drop>b.drop)
        closest.append((abs(a.drop-b.drop),r,n,a.oldF,a.drop,b.oldF,b.drop,b.outcome))
 print(s,'larger',sum(comparisons),len(comparisons),'closest',min(closest))
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
colors={'복구':'#097867','손실':'#c14e32','둘 다 적중':'#4075ae','둘 다 미적중':'#82798e'}
for s,g in p.groupby('subject'):
 g=g.sort_values(['run','advance','oldF']).reset_index(drop=True)
 fig,axs=plt.subplots(1,2,sharey=True,figsize=(10,max(4,len(g)*.32+1.7)),layout='constrained')
 labels=[f'{r.run} · {r.advance}F  |  F{r.oldF} → {r.newF}  ·  {r.outcome}' for r in g.itertuples()]
 for ax,k,title in zip(axs,['dx','dv'],['전방 점수 변화','수직 점수 변화']):
    ax.barh(g.index,g[k],color=[colors[v] for v in g.outcome]);ax.set_title(title);ax.grid(axis='x',alpha=.18)
    for start in g.groupby(['run','advance']).apply(lambda u:u.index.min(),include_groups=False):
        if start:ax.axhline(start-.5,color='#aaa',lw=.8)
 axs[0].set_yticks(g.index,labels,fontsize=8);axs[0].invert_yaxis()
 fig.suptitle(f'{s[-2:]}번 오른발 · 같은 시행·이동량끼리 비교\n행: 시행 · 앞당긴 프레임 수 | 기존 → 전방 후보 · 결과')
 fig.savefig(out/f'advance_matched_{s}.png',dpi=160);plt.close(fig)
