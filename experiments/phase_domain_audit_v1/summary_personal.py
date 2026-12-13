from pathlib import Path
import json,numpy as np,pandas as pd
from matching import match
O=Path(__file__).resolve().parent
study=O.parents[1]/'work/landing_blind_study_v2/private/landing_drive_20261203'
prior=O.parent/'toeoff_path_audit_v1'
events=pd.read_csv(O/'personal_events.csv',dtype={'mode':str})
gt=pd.read_csv(prior/'personal_pairs.csv').dropna(subset=['label_to'])
clips=json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1])
rows=[]
for (mode,kph,clip,side),g in events.groupby(['mode','kph','clip','side']):
    g=g.sort_values('anchor');z=gt[(gt['clip']==clip)&(gt.side==side)].sort_values('pose_ic_anchor')
    for i,j in match(z.pose_ic_anchor.to_numpy(),g.anchor.to_numpy(),.14):
        r=g.iloc[j];orig=z.iloc[i]
        if mode=='legacy' and kph==8.1:assert np.allclose(r[['Mix','TCN','Ridge']].astype(float),orig[['decode_to','TCN','Ridge']].astype(float))
        rows.append([mode,kph,z.index[i],*[(r[k]-orig.label_to)*1000 for k in ['Mix','Ridge','TCN']]])
q=pd.DataFrame(rows,columns=['mode','kph','event_id','Mix','Ridge','TCN'])
print(q.groupby(["mode","kph"]).size(),len(gt))
assert len(q[q['mode']=='legacy'])==355
common=set.intersection(*(set(x.event_id) for _,x in q.groupby(['mode','kph'])))
print('mode counts',q.groupby(['mode','kph']).size().to_dict(),'common',len(common))
print(q[q['mode']=='legacy'].groupby('kph')[['Mix','Ridge','TCN']].mean().round(2))
print(q[q.event_id.isin(common)&(q.kph==8.1)].groupby('mode')[['Mix','Ridge','TCN']].mean().round(2))
q.to_csv(O/'paired_personal.csv',index=False)
labels=pd.read_csv(study/'assisted_30s/calibration_rater01_v1/labels.csv')
out=study/'product_assisted_30s_v1';out.mkdir(exist_ok=True)
rounded=[]
for c in clips:
    ts=np.array(c['pts'])*c['num']/c['den'];first,last=c['first'],c['last']
    sample=events[(events['mode']=='legacy')&(events.kph==8.1)&(events['clip']==c['id'])]
    c['events']=[]
    for side,g in sample.groupby('side'):
        for event,old,new in [('landing','IC','IC30'),('toe_off','Mix','Mix')]:
            z=g[g[old].between(ts[first-1],ts[last-1])].sort_values(old)
            for _,r in z.iterrows():
                v=r[old];fr=int(np.argmin(abs(ts-v)))+1
                c['events'].append(dict(uid=f"{c['id']}-{side}-{event}-{fr}",side=side,type=event,start=fr,end=fr,original=fr,continuous_s=v))
            l=labels[(labels.clip_id==c['id'])&(labels.side==side)&(labels.event==event)].dropna(subset=['start_pts']).sort_values('start_pts')
            lt=(l.start_pts*l.time_base_num/l.time_base_den).to_numpy()
            for i,j in match(ts[np.searchsorted(ts,z[old].to_numpy())],lt,.12):
                v=z.iloc[i][new];rounded.append([event,1000*(ts[np.searchsorted(ts,v)]-lt[j]),1000*(ts[np.argmin(abs(ts-v))]-lt[j])])
    c['events'].sort(key=lambda e:e['start'])
    for e in c['events']:assert (study/'four_event_reader/frames'/c['id']/f"{e['start']:05}.jpg").is_file()
pd.DataFrame(rounded,columns=['event','ceil','nearest']).groupby('event').agg(['mean','count']).to_csv(O/'personal_rounding.csv')
(out/'manifest.js').write_text('const CLIPS = '+json.dumps(clips,separators=(',',':'))+';')
src=study/'assisted_30s'
(out/'index.html').write_text((src/'index.html').read_text().replace('착지·이지 후보 교정','제품 혼합 경로의 착지·이지 교정').replace('목록의 프레임을','연속 경계에 가장 가까운 원본 프레임을 표시해. 구간 라벨은 경계 이후 첫 프레임부터 시작해. 목록의 프레임을'))
(out/'reader.js').write_text((src/'reader.js').read_text().replace('runscope-assisted-30s-v1','runscope-product-assisted-v1').replace('runscope_assisted_30s_', 'runscope_product_assisted_').replace("'window_last']]","'window_last','product_event_seconds']]").replace('c.first,c.last])',"c.first,c.last,e?.continuous_s??''])"))
print('Reader',[(c['id'],len(c['events'])) for c in clips])
