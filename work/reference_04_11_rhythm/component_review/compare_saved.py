from pathlib import Path
import json
from fractions import Fraction
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import html
out=Path(__file__).resolve().parent
root=out.parents[2]
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
colors={'시간 규칙':'#926308','Ridge':'#3365ac','TCN':'#b64c85','혼합':'#057b68'}
legend=[Line2D([],[],marker='o',lw=1,color=c,label=k) for k,c in colors.items()]
pages=[]
def draw(key,title,rows,pose,personal=False):
    for page,i in enumerate(range(0,len(rows),9),1):
        batch=rows[i:i+9]
        ncol=min(3,len(batch))
        fig,axes=plt.subplots((len(batch)+ncol-1)//ncol,ncol,figsize=(4.8*ncol,3.15*((len(batch)+ncol-1)//ncol)+1),squeeze=False)
        for ax,r in zip(axes.flat,batch):
            ts=(pose.time-r['zero'])*1000
            w=ts.between(-170,170)
            for part,col,style in [('heel','#25374d','-'),('foot_index','#909bad','--')]:
                v=-100*pose.loc[w,r['side']+'_'+part+'_y']
                if len(v):ax.plot(ts[w],v-v.iloc[0],style,color=col,lw=1.7,marker='.',ms=4)
            aa=ax.get_xaxis_transform()
            for j,(model,c) in enumerate(colors.items()):
                if model in r:
                    x=r[model]
                    ax.plot([x,x],[0,.87-j*.085],transform=aa,color=c,alpha=.75,lw=1,linestyle=':')
                    ax.plot(x,.87-j*.085,'o',transform=aa,color=c,ms=6)
            for x in r['refs']:ax.axvline(x,color='black',lw=1)
            if not personal:ax.axvspan(-1000/33,1000/33,color='#ddede3',zorder=-2)
            ax.set(xlim=(-170,170),title=r['label'],xlabel='혼합 착지 기준 (ms)' if personal else '힘판 접지 기준 (ms)',ylabel='상대 높이 (화면 높이 %)')
            ax.grid(axis='y',alpha=.15)
        for ax in list(axes.flat)[len(batch):]:ax.axis('off')
        fig.suptitle(title,fontsize=17)
        handles=legend[int(personal):]+[Line2D([],[],color='#25374d',label='뒤꿈치'),Line2D([],[],ls='--',color='#909bad',label='발끝'),Line2D([],[],color='black',label='4인 판독' if personal else '힘판')]
        fig.legend(handles=handles,loc='lower center',ncol=7)
        fig.tight_layout(rect=[0,.065,1,.95]);fn=f'{key}_{page}.png';fig.savefig(out/fn,dpi=135);plt.close(fig);pages.append((title,fn))
e=pd.read_csv(root/'experiments/twente_reference_109_baselines/landing_events.csv')
p=pd.read_csv(out.parent/'paired_errors.csv')
keys=['subject','run','side','candidate_frame']
z=e.pivot(index=keys,columns='model',values='signed_error_ms').reset_index().merge(p[keys+['class']],on=keys,validate='one_to_one')
z=z.merge(e[e.model=='timing'][keys+['force_ic_video_s']],on=keys)
parts=[]
for subject,run,side,cat,n in [('Subj04',99,'right','T',9),('Subj11',81,'left','H',6),('Subj11',81,'right','H',4)]:
    g=z[(z.subject==subject)&(z.run==run)&(z.side==side)&(z['class']==cat)].sort_values('force_ic_video_s').copy()
    assert len(g)==n
    parts.append(g);pose=pd.read_csv(root/f'experiments/landing_gate_hybrid_v1/artifacts/raw_pose/{subject}_run{run}_side_10s_to_22s_mediapipe.csv').rename(columns={'source_time_s':'time'})
    rows=[]
    for r in g.itertuples():
        rows.append(dict(side=side,zero=r.force_ic_video_s,refs=[0],label=f'힘판 {r.force_ic_video_s:.3f} s',**dict(zip(colors,[r.timing,r.ridge,r.twente_tcn,r.twente_hybrid]))))
    title=f'{subject[-2:]}번 run{run} '+('왼발' if side=='left' else '오른발')+f' · {n}보폭'
    draw(subject+side,title,rows,pose)
    print(title,g[['timing','ridge','twente_tcn','twente_hybrid']].median().round(1).to_dict(), 'H-R',(g.twente_hybrid-g.ridge).round(1).tolist(),'ridge hits',sum(abs(g.ridge)<=1000/33),'TCN hits',sum(abs(g.twente_tcn)<=1000/33))
pd.concat(parts).to_csv(out/'twente_19.csv',index=False)
private=root/'work/landing_blind_study_v2/private'
media=json.loads((private/'distribution_video_manifest.json').read_text())['videos']
truth=json.loads((private/'visual_truth_frozen.json').read_text())['truth']
scores=[]
for v in ['test2','test3']:
    folder=root/f'case_studies/user_{v}_frozen_ml_dl_20261115'
    b=pd.read_csv(folder/'reports/predicted_stage_boundaries.csv')
    pose=pd.read_csv(folder/f'artifacts/pose/{v}_mediapipe_33_landmarks.csv')
    m=media[v]; ticks=np.array(m['ticks'])*float(Fraction(m['time_base']))
    assert m['first_source_frame']==1
    pose=pose[pose.frame_index<len(ticks)].copy();pose['time']=ticks[pose.frame_index.to_numpy()]
    names={'boundary_regression':'Ridge','temporal_tcn':'TCN','hybrid':'혼합'}
    b=b[(b.stage==1)&b.model.isin(names)].copy()
    for side in ['left','right']:
        ref=next(r for r in truth if r['side']==side and r['video']==v)
        assert not ref['ignore_intervals']
        bs=b[b.side==side]
        for model,nm in names.items():
            pred=sorted(f+1 for f in bs[bs.model==model].source_frame if 0<=f<len(ticks))
            a=sorted(ref['contacts']);i=j=tp=0
            while i<len(a) and j<len(pred):
                if pred[j]<a[i]-1:j+=1
                elif pred[j]>a[i]+1:i+=1
                else:tp+=1;i+=1;j+=1
            scores.append([v,side,nm,len(a),len(pred),tp,2*tp/(len(a)+len(pred))])
        wide=bs.pivot(index='stride_id',columns='model',values='source_frame')
        rows=[]
        for ident,r in wide.iterrows():
            if not 0<=r.hybrid<len(ticks):continue
            zero=ticks[int(r.hybrid)]
            refs=np.array(ref['contact_median_times_ms'])-zero*1000
            pts={nm:1000*(ticks[int(r[model])]-zero) for model,nm in names.items() if 0<=r[model]<len(ticks)}
            rows.append(dict(label=f'{ident} · {zero:.3f} s',side=side,zero=zero,refs=refs[abs(refs)<=170],**pts))
        draw(v+side,v+' '+('왼발' if side=='left' else '오른발')+' · 첫 15초',rows,pose,True)
s=pd.DataFrame(scores,columns=['video','side','model','truth','pred','tp','F1']);s.to_csv(out/'personal_scores.csv',index=False);print(s.to_string(index=False))
(out/'index.html').write_text('<meta charset="utf-8"><title>보폭별 착지 비교</title><style>body{font:18px system-ui;max-width:1500px;margin:auto;padding:24px}img{width:100%}</style><h1>보폭별 착지 시점</h1><p>위로 갈수록 발이 높습니다. 뒤꿈치와 발끝 각각의 첫 표시 표본을 높이 0으로 두었습니다. 점선 위 색 점은 각 경로가 출력한 착지 시점입니다. 개인 영상의 검은 선은 표시 구간 안의 같은 발 판독입니다. 확률은 저장되지 않아 표시하지 않았습니다.</p>'+''.join(f'<h2>{html.escape(t)}</h2><img loading="lazy" src="{f}">' for t,f in pages))
