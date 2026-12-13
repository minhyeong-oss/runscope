from pathlib import Path
import json,os
import pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent
study=O.parents[1]/'work/landing_blind_study_v2/private/landing_drive_20261203'
out=study/'representative_frames_v1';out.mkdir(exist_ok=True)
frame_root=study/'four_event_reader/frames'
font=lambda n:ImageFont.truetype('/System/Library/Fonts/AppleSDGothicNeo.ttc',n)
clips=json.loads((study/'product_assisted_30s_v1/manifest.js').read_text()[14:-1])
pred=pd.read_csv(O/'personal_events.csv');pred=pred[(pred['mode']=='legacy')&(pred.kph==8.1)]
intervals=pd.read_csv(study/'frozen_four_stage_30s/per_frame.csv')
html=['<!doctype html><html lang="ko"><meta charset="utf-8"><title>혼합 모델 대표 프레임</title><style>body{max-width:1000px;margin:32px auto;font:16px system-ui}article{display:flex;gap:12px}figure{margin:0}img{width:100%;max-height:310px;object-fit:contain}</style><h1>혼합 모델 · 단계별 경계 장면</h1><p>사진은 경계에 가장 가까운 원본 프레임입니다. 구간 시작은 경계 이후 첫 프레임입니다. F는 영상의 1번부터 센 프레임 번호입니다.</p>']
mock=None;checks=0
for c in clips:
    cid=c['id'];ts=np.array(c['pts'])*c['num']/c['den'];poses=np.load(study/'training_pose_30hz_v1'/f'{cid}.npz')
    for side,g in pred[pred['clip']==cid].groupby('side'):
        labels=intervals[intervals['clip']==cid].set_index('frame_1based')[side+'_stage']
        for _,r in g.iterrows():
            if not ts[c['first']-1]<=r.IC<r.Mix<=ts[c['last']-1]:continue
            html.append(f'<h3>{cid} · {"왼발" if side=="left" else "오른발"} · {r.IC:.2f}초</h3><article>')
            for event,label in [('IC','착지'),('LE','제동'),('BP','추진'),('Mix','회복')]:
                v=r[event];a=int(np.argmin(abs(ts-v)))+1;b=int(np.searchsorted(ts,v))+1
                assert labels.loc[b]==label;checks+=1
                path=frame_root/cid/f'{a:05}.jpg'
                assert path.exists()
                html.append(f'<figure><img loading="lazy" src="{os.path.relpath(path,out)}"><figcaption>{label} · 사진 F{a}<br>구간 시작 F{b}</figcaption></figure>')
                if mock is None and event=='IC':
                    im=Image.open(path).convert('RGB');w,h=im.size
                    pts=poses['pose'][np.argmin(abs(poses['t']-ts[a-1]))];ids=[23,25,27,29,31] if side=='left' else [24,26,28,30,32]
                    pts=pts[ids];xy=pts[:,:2]*[w,h];d=ImageDraw.Draw(im)
                    if min(pts[:,2])>=.5:
                        d.line(list(map(tuple,xy)),fill='#80cafa',width=max(2,w//100))
                        for x,y in xy:d.ellipse((x-3,y-3,x+3,y+3),fill='white')
                    im.thumbnail((330,480));mock=Image.new('RGB',(940,585),'#f3f6f7');draw=ImageDraw.Draw(mock)
                    draw.text((24,15),'RunScope   /   착지 중심 결과 화면 시안',font=font(32),fill='#18383c')
                    mock.paste(im,(25,72));draw.text((25,550),f'{cid}   ·   F{a}   ·   최근접 착지 장면',font=font(18),fill='#24383a')
                    for y,title,detail in [(85,'착지   |   왼발' if side=='left' else '착지   |   오른발','삼각대 고정 · 트레드밀 측면'),(184,'착지 시점과 관절선','추정 위치 표시 · 자세 등급 보류'),(293,'이지 장면과 접지시간','판단 불가 · 이지 시각 오차가 큼'),(396,'제동 비율과 회복 시작 자세','판단 불가 · 이지에 의존')]:
                        draw.text((380,y),title,font=font(26),fill='#233f43' if y<290 else '#646e71');draw.text((380,y+41),detail,font=font(19),fill='#606f72')
            html.append('</article>')
from landing_display import render
render(study,clips,list(pred[['clip','side','IC']].itertuples(index=False,name=None)),out/'index.html')
print(checks,'verified stage starts')
