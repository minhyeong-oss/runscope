"""User-facing presentation of frozen continuous events; independent of runner ID."""
from html import escape
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw

def render(study,clips,events,destination):
    out=destination.parent;assets=out/'landing_cards';assets.mkdir(exist_ok=True)
    html=['<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>RunScope · 착지 분석</title><style>body{max-width:850px;margin:2rem auto;padding:0 1rem;font:16px/1.55 system-ui;color:#203e44}aside{background:#eee;color:#555;padding:1rem;border-radius:8px}img{max-height:340px;max-width:100%}details{margin:.6rem 0}h1,h2{line-height:1.25}</style><h1>착지 분석</h1><p>고정된 측면 영상 기준입니다. 사진은 착지 시각에 가장 가까운 원본 프레임입니다. 관절각은 영상에 투영된 추정값입니다.</p><aside><b>이지 장면 · 회복 시작 자세 — 판단 불가</b><br>발이 벨트에서 떨어지는 순간을 정확히 짚기 어렵습니다.<br><b>접지·추진·비행 시간, 접지율·제동 비율, 관련 좌우 차이 — 판단 불가</b><br>발이 떨어지는 시점이 달라지면 이 값들도 달라집니다.<br><b>제동·추진 전환 — 참고만 가능</b><br>힘의 방향이 바뀌는 순간은 영상에서 직접 보이지 않습니다.</aside>']
    for c in clips:
        cid=c['id'];ts=np.asarray(c['pts'])*c['num']/c['den']
        with np.load(study/'training_pose_30hz_v1'/f'{cid}.npz') as z:t,p=z['t'],z['pose']
        for side in ('left','right'):
            vals=sorted(v for i,s,v in events if i==cid and s==side and ts[c['first']-1]<=v<=ts[c['last']-1])
            html.append(f'<h2>{escape(cid)} · {"왼발" if side=="left" else "오른발"}</h2><p>분석 구간 {(ts[c["last"]-1]-ts[c["first"]-1]):.1f}초 · 착지 후보 {len(vals)}건</p>')
            for idx,v in enumerate(vals):
                f=int(np.argmin(abs(ts-v)));img=Image.open(study/'four_event_reader/frames'/cid/f'{f+1:05}.jpg').convert('RGB')
                ids=[11,23,25,27,29,31] if side=='left' else [12,24,26,28,30,32]
                points=p[np.argmin(abs(t-ts[f])),ids];xy=points[:,:2]*img.size
                text='판단 불가 · 발이나 관절의 위치가 불분명합니다.'
                if np.isfinite(points).all() and points[:,2].min()>=.5:
                    draw=ImageDraw.Draw(img);draw.line([tuple(q) for q in xy],fill='#7ed0fc',width=3)
                    for x,y in xy:draw.ellipse((x-3,y-3,x+3,y+3),fill='white')
                    a,b=xy[1]-xy[2],xy[3]-xy[2]
                    if np.linalg.norm(a)*np.linalg.norm(b)>0:
                        knee=np.degrees(np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))
                        text=f'무릎 내각 {knee:.0f}° · 몸통 수직 기울기 {np.degrees(np.arctan2(abs(xy[0,0]-xy[1,0]),abs(xy[0,1]-xy[1,1]))):.0f}°'
                file=f'{cid}_{side}_{f+1}.jpg';img.thumbnail((360,600));img.save(assets/file,quality=86)
                html.append(f'<details {"open" if idx==0 else ""}><summary>착지 {idx+1} · F{f+1} · {ts[f]-ts[0]:.3f}초</summary><img loading="lazy" src="landing_cards/{file}" alt="착지 장면"><p>{text}</p></details>')
    destination.write_text(''.join(html)+'</html>')

if __name__=='__main__':
    import pandas as pd
    o=Path(__file__).resolve().parent
    study=o.parents[1]/'work/landing_blind_study_v2/private/landing_drive_20261203'
    clips=json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1])
    df=pd.read_csv(o/'personal_events.csv')
    events=list(df[(df['mode']=='legacy')&(df.kph==8.1)][['clip','side','IC']].itertuples(index=False,name=None))
    render(study,clips,events,study/'representative_frames_v1/index.html')
