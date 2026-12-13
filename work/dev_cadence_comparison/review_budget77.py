from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
p=Path(__file__).resolve().parent
f=pd.read_csv(p/'triplet77_video.csv',usecols=['target','subject','source_row','location','overlap'])
assert len(f)==231 and f.groupby('source_row').overlap.nunique().max()==1 and set(f.subject)=={'Subj'+x for x in ['05','06','07','08','09','10','12']}
cur=f[f.location=='cur'].copy()
assert len(cur)==77 and (cur.target==cur.source_row).all()
rel=cur.copy()
rel['overlap']=rel.overlap-rel.target.map(f[f.location!='cur'].groupby('target').overlap.max())
ranks=[]
for name,group in [('current',cur),('all',f.drop_duplicates('source_row')),('relative',rel)]:
    g=group[['subject','source_row','overlap']].sort_values(['overlap','source_row'],ascending=[False,True]).copy()
    g['scope']=name
    for b in (10,20,30):g[str(b)]=np.arange(len(g))<int(np.ceil(len(g)*b/100))
    ranks.append(g)
r=pd.concat(ranks)
r.to_csv(p/'review_budget77_prescore.csv',index=False)
truth=pd.read_csv(p.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['source_row','subject','Herr'])
r=r.merge(truth,on=['source_row','subject'],how='left',validate='many_to_one')
assert r.Herr.notna().all()
r['error']=r.Herr.abs()>1000/33+1e-9
rows=[]
for name,g in r.groupby('scope'):
 for sub,s in [('전체',g),*g.groupby('subject')]:
    for b in (10,20,30):
        flag=s[str(b)];e=s.error
        rows.append([name,sub,b,len(s),sum(e),sum(flag),sum(flag&e),sum(flag&~e),sum(~flag&e)])
a=pd.DataFrame(rows,columns=['scope','subject','budget','n','errors','reviewed','tp','fp','missed'])
a.to_csv(p/'review_budget77_counts.csv',index=False)
print(a[a.subject=='전체'].to_string(index=False))
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
for scope in ['current','all','relative']:
 fig,axs=plt.subplots(1,3,figsize=(12,4.6),sharey=True,sharex=True,layout='constrained')
 for ax,b in zip(axs,[10,20,30]):
    s=a[(a.scope==scope)&(a.budget==b)&(a.subject!='전체')];y=np.arange(len(s))
    ax.barh(y,s.tp,color='#177e76',label='찾은 오차');ax.barh(y,s.fp,left=s.tp,color='#e1a661',label='불필요 경고')
    for i,(_,v) in enumerate(s.iterrows()):ax.text(v.reviewed+.12,i,f'{v.tp} / {v.fp}',va='center',fontsize=9)
    ax.set(yticks=y,yticklabels=[f'{v.subject[-2:]}번  (오차 {v.errors}건)' for v in s.itertuples()],title=f'상위 {b}% · 검토 {sum(s.reviewed)}건',xlabel='경고한 착지 수')
 axs[0].invert_yaxis();axs[0].set_xlim(0,a.query("scope==@scope and subject!='전체'").reviewed.max()+4)
 axs[-1].legend(loc='lower right')
 fig.suptitle({'current':'현재 착지 77건 · 양발 근접도','all':'앞·현재·뒤 고유 착지 218건 · 양발 근접도','relative':'현재 착지 77건 · 이웃 대비 양발 근접도'}[scope]+' 순위')
 fig.savefig(p/f'review_budget77_{scope}.png',dpi=155);plt.close(fig)
