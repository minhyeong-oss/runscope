from pathlib import Path
import pandas as pd,numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side']
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv')
assert set(gt.subject)=={'Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12'} and len(gt)==647
ex=pd.read_csv(audit/'private_excluded_frames.csv')
pk=['subject','run','window_index_0based']
p=pd.concat([pd.read_csv(out/'dev_bilateral_recheck_prescore.csv').query("model in ['base','recheck']"),pd.read_csv(out/'multi_open_candidates.csv')],ignore_index=True)
p=p.merge(ex[pk].drop_duplicates().assign(exc=True),on=pk,how='left').query('exc.isna()')
parts=[]
for key,g in gt.groupby(keys):
    g=g.copy()
    sub,run,side=key
    for m in ['base','recheck','multi']:
        q=p.query('subject==@sub and run==@run and side==@side and model==@m')
        e=abs(q.time.to_numpy()[:,None]-g.video_clock_s.to_numpy()[None,:])
        for tol,label in [(1/33,'hit'),(.140,'near')]:
            ok=e<=tol+1e-9
            i,j=linear_sum_assignment(np.where(ok,e,10000))
            g[m+'_'+label]=np.isin(np.arange(len(g)),j[ok[i,j]])
    parts.append(g)
s=pd.concat(parts).sort_index()
s['protected']=s.base_hit&~s.recheck_hit&s.multi_hit
s['retained']=~s.base_hit&s.recheck_hit&s.multi_hit
s.to_csv(out/'multi_open_event_scores.csv',index=False)
for m in ['base','recheck','multi']:
    hit=s[m+'_hit'];n=len(p[p.model==m])
    print(m,n,hit.sum(),(~s[m+'_near']).sum(),2*hit.sum()/(len(s)+n),sum(hit&~s.base_hit),sum(~hit&s.base_hit))
z=s[s.subject.isin(['Subj08','Subj09','Subj10'])].copy()
z['wanted']=np.where(z.subject=='Subj08',z.base_hit&~z.recheck_hit,~z.base_hit&z.recheck_hit)
z=z[z.wanted].copy()
r=z.groupby(keys).multi_hit.agg(['sum','count'])
print(r.to_string());print(z.groupby('subject').multi_hit.agg(['sum','count']));print(s.groupby('subject')[['base_hit','recheck_hit','multi_hit']].sum())
assert list(z.groupby('subject').size())==[55,11,12]
votes=pd.read_csv(out/'multi_open_votes.csv')
print(votes[votes['first']&votes.subject.isin(['Subj08','Subj09','Subj10'])].to_string(index=False))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
g=s.groupby('subject')[['base_hit','recheck_hit','multi_hit']].sum()
for j,(m,l,c) in enumerate(zip(g.columns,['기존','첫 장면','여러 장면'],['#78818e','#c46d38','#187c73'])):
    ax.bar(np.arange(len(g))+(j-1)*.25,g[m],.245,label=l,color=c)
ax.set(xticks=np.arange(len(g)),xticklabels=[v[-2:] for v in g.index],xlabel='개발 참가자',ylabel='±1프레임 적중 건수');ax.legend()
q=z.groupby(['subject','side']).multi_hit.agg(['sum','count'])
y=np.arange(len(q));bx.barh(y,q['count'],color='#dadfe4');bx.barh(y,q['sum'],color='#187c73')
for i,(_,v) in enumerate(q.iterrows()):bx.text(v['count']+.25,i,f"{v['sum']}/{v['count']}",va='center')
bx.set(yticks=y,yticklabels=[a[-2:]+(' 왼발' if b=='left' else ' 오른발') for a,b in q.index],xlim=(0,q['count'].max()+6),xlabel='초록 = 여러 장면 방식으로 맞힌 접지',title='08번 손실 방지 · 09/10번 복구 유지');bx.invert_yaxis()
fig.savefig(out/'multi_open_results.png',dpi=155)
