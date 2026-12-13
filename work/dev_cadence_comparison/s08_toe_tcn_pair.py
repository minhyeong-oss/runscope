from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/hybrid_v1/src'))
import evaluate_hybrid as h
idx=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
bundle=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[idx].reset_index()
p=pd.read_csv(h.BOUNDARY_DIR/'artifacts/raw_pose/Subj08_run99_side_10s_to_22s_mediapipe.csv')
t=p.source_time_s.to_numpy()
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name();plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
rows=[]
for old,color in [(687,'#176d77'),(513,'#ad6131')]:
 i=np.flatnonzero(p.source_frame_index==old-1).item();j=i-1
 r=d[(d.subject=='Subj08')&(d.run==99)&(d.side=='right')&np.isclose(d.start,t[i],rtol=0,atol=1e-8)].iloc[0]
 assert bundle['subjects'][r.name]=='Subj08'
 grid=np.linspace(max(t[0],r.start-.12),min(t[-1],r.start+r.duration),64)
 prob=bundle['tcn'][r.name,:,0];win=np.flatnonzero(abs(grid-r.H)<=.15)
 pk=win[prob[win].argmax()];pre=win[win<=pk];lo=pre[prob[pre].argmin()]
 def onset(f):
    level=prob[lo]+f*(prob[pk]-prob[lo]);k=lo+np.flatnonzero(prob[lo:pk+1]>=level)[0];assert k>lo
    return np.interp(level,prob[k-1:k+1],grid[k-1:k+1])
 ms=lambda v:(v-t[j])*1000
 toe=(p.right_foot_index_y-p.right_foot_index_y.iloc[j])*100
 idwin=np.arange(j-4,j+6);assert toe.iloc[idwin].notna().all()
 name=f'F{old} → F{old-1}'
 axs[0].plot(ms(t[idwin]),toe.iloc[idwin],'o-',color=color,label=name)
 axs[1].plot(ms(grid),prob,'.-',color=color,label=name)
 rise=onset(.1);axs[1].scatter(ms(rise),np.interp(rise,grid,prob),marker='^',s=85,color=color,zorder=5)
 rows.append([old,old-1,t[i],t[j],toe.iloc[i],ms(rise),ms(onset(.2)),ms(grid[pk]),*np.interp(t[[j,i]],grid,prob)])
 print(old,'toe',toe.iloc[j-2:j+4].round(2).tolist())
for ax in axs:
 ax.axvspan(0,1000/33,color='#aab0b5',alpha=.12);ax.axvline(0,color='gray',ls='--');ax.axvline(1000/33,color='gray',ls=':');ax.legend();ax.set_xlim(-125,150)
axs[0].set_ylabel('발끝 변위 (화면 높이 %, 아래 +)');axs[1].set_ylabel('TCN 착지 확률');axs[1].set_ylim(-.03,1.03)
axs[1].set_xlabel('전방 단독 후보 기준 시간 (ms)');fig.suptitle('08번 run99 오른발 · 0 ms = 앞 후보, +30.3 ms = 기존 후보, 삼각형 = 10% 상승 시점')
fig.savefig(out/'s08_toe_tcn_pair.png',dpi=160)
a=pd.DataFrame(rows,columns=['oldF','earlyF','old','early','toe_delta','rise10_ms','rise20_ms','peak_ms','p_early','p_old'])
a.to_csv(out/'s08_toe_tcn_pair_prescore.csv',index=False);print(a.round(4).to_string(index=False))
ref=pd.read_csv(out/'s08_direction_scored.csv',usecols=['run','oldF','earlyF','old_ms','new_ms'])
print(a.merge(ref.query('run==99'),on=['oldF','earlyF'],validate='one_to_one')[['oldF','old_ms','new_ms']])
