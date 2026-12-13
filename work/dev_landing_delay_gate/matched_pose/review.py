from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
base=out.parent
root=base.parents[1]
art=root/'experiments/boundary_regression_v1/artifacts/raw_pose'
d=pd.read_csv(base/'no_decel_prescore.csv')
d=d[d.subject.isin(['Subj05','Subj12']) & d.side.eq('right') & d.new_delay & ~d.delay]
trials={'Subj05':[63,81,99],'Subj12':[63,81]}
d=d[[r.run in trials[r.subject] for r in d.itertuples()]]
traces={}
mont=[]
gallery=[]
for (s,run),g in d.groupby(['subject','run']):
    p=pd.read_csv(art/f'{s}_run{run}_side_10s_to_22s_mediapipe.csv')
    clk=p.source_time_s.to_numpy()
    for r in g.itertuples():
        t=np.arange(-60,121,3)
        cols=[f'right_{j}_{a}' for j in ['heel','foot_index'] for a in 'xy']
        traces[r.source_row]=[(np.interp(r.R+t/1000,clk,p[c])-np.interp(r.R,clk,p[c]))*100 for c in cols]
    if (s,run)!=('Subj12',81):continue
    cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj12/run_81_side_anonymized.avi'))
    for r in g.itertuples():
        ids=np.arange(np.searchsorted(clk,r.R)-4,np.searchsorted(clk,r.H)+5)
        frames=[]; pairs=[]
        for i in ids:
            f=int(p.source_frame_index.iloc[i]);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,b=cap.read();assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==f+1
            h,w=b.shape[:2]
            points=np.array([[[p[f'{leg}_{joint}_{a}'].iloc[i] for a in 'xy'] for joint in ['hip','knee','ankle','heel','foot_index']] for leg in ['left','right']])*[w,h]
            frames.append((f,b,points))
        box=np.concatenate([a[2].reshape(-1,2) for a in frames]);x0,y0=np.maximum(box.min(axis=0)-[28,8],0).astype(int);x1,y1=np.minimum(box.max(axis=0)+[28,16],[w,h]).astype(int)
        for i,(f,b,points) in zip(ids,frames):
            raw=b.copy()
            for leg,col in zip(points.astype(int),[(240,130,190),(0,235,255)]):
                for a,k in [(0,1),(1,2),(2,3),(3,4),(4,2)]:cv2.line(b,tuple(leg[a]),tuple(leg[k]),col,2,cv2.LINE_AA)
            pair=np.hstack([a[y0:y1,x0:x1] for a in [raw,b]])
            im=Image.fromarray(cv2.cvtColor(pair,cv2.COLOR_BGR2RGB))
            tile=Image.new('RGB',(im.width,im.height+20),'#18232d');tile.paste(im,(0,20)); dr=ImageDraw.Draw(tile)
            dr.text((4,3),f'#{r.source_row} F{f+1} | Ridge {1000*(clk[i]-r.R):+.0f} ms | H {1000*(r.H-r.R):+.0f} ms',fill='white')
            pairs.append(tile)
        pairs[0].save(out/f'{r.source_row}.gif',save_all=True,append_images=pairs[1:],duration=200,loop=0)
        gallery.append(f'<h2>#{r.source_row}</h2><img src="{r.source_row}.gif">')
        short=[]
        for j in range(2,len(pairs)-2):
            im=pairs[j].copy();im.thumbnail((240,150));short.append(im)
        strip=Image.new('RGB',(240*len(short),150),'white')
        for j,im in enumerate(short):strip.paste(im,(240*j,0))
        mont.append((r.source_row,strip))
    cap.release()
for sl in [mont[:5],mont[5:]]:
    sheet=Image.new('RGB',(max(z.width for _,z in sl),150*len(sl)),'white')
    for j,(_,im) in enumerate(sl):sheet.paste(im,(0,j*150))
    sheet.save(out/f'sheet_{sl[0][0]}.jpg')
(out/'index.html').write_text('<meta charset=utf-8><h1>12번 run81 오른발</h1><p>왼쪽 원본, 오른쪽 관절선. 노랑은 오른발 라벨, 보라는 왼발 라벨. F는 1부터 센 영상 프레임. Ridge는 해당 프레임의 상대시간, H는 하이브리드의 상대시간.</p>'+''.join(gallery))
# Attach previous score flags only after assembling the video evidence.
sc=pd.read_csv(base/'no_decel_scored.csv',usecols=['source_row','old','new'])
d=d.merge(sc,on='source_row',validate='one_to_one')
d['group']=np.select([d.old!=d.new,d.old],['사례','계속 적중'],default='계속 실패')
d.to_csv(out/'roster.csv',index=False)
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(5,4,figsize=(13,10),layout='constrained',sharex=True,sharey='col')
for (key,g),row in zip(d.groupby(['subject','run']),axes):
    for r in g.itertuples():
        color={'사례':'#b34e24','계속 적중':'#176ba4','계속 실패':'#6e4e99'}[r.group]
        for ax,v in zip(row,traces[r.source_row]):
            line,=ax.plot(t,v,color=color,alpha=.75,ls='--' if r.group=='계속 실패' else '-')
            dt=(r.H-r.R)*1000
            ax.plot(dt,np.interp(dt,t,v),'o',ms=3,color=color)
    for ax in row:ax.axvline(0,lw=.8,color='.35')
    row[0].set_ylabel(f'{key[0][-2:]} · run{key[1]}\n사례 {sum(g.group=="사례")} / 대조 {sum(g.group!="사례")}')
for ax,title in zip(axes[0],['뒤꿈치 수평 (% 너비)','뒤꿈치 수직 (% 높이)','발끝 수평 (% 너비)','발끝 수직 (% 높이)']):ax.set_title(title)
for ax in axes[-1]:ax.set_xlabel('Ridge 시점 기준 (ms)')
fig.suptitle('동일 시험 오른발 궤적 · 주황: 기존 18사례 / 파랑: 계속 적중 / 보라 점선: 계속 실패\n각 선은 한 보폭, 점은 하이브리드 시점. 오른쪽·아래쪽이 양수.')
fig.savefig(out/'traces.png',dpi=145)
print(d.groupby(['subject','run','group']).size())
