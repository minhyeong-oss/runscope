from pathlib import Path
import json,csv
import numpy as np
from collections import Counter
out=Path(__file__).resolve().parent
sessions=json.loads((out/'inventory.json').read_text())
candidates=json.loads((out/'video_candidates.json').read_text())
corrections={l.split()[0]:l.split()[1:] for l in (out/'visual_review.txt').read_text().splitlines()}
backup=json.loads((out/'fallback_reads.json').read_text());extra_read=dict(zip([r['key'] for r in backup],(out/'fallback_review.txt').read_text().split()))
events=[];summary=[];usable=[]
for s in sessions:
 key=s['sub']+'_'+str(s['session']);ev=[]
 assert len(corrections[key])==len(s['chosen'])==len(candidates[key])
 for i,(a,r,delta) in enumerate(zip(s['chosen'],candidates[key],corrections[key])):
  assert a['trial']==r['trial']
  ev.append(dict(session=key,trial=a['trial'],side=a['side'],force_s=a['force'],role='cal' if i<2 else 'check',visual_F=None if delta=='x' else r['frame']+1+int(delta)))
 for r in backup:
  if r['key']==key:
   delta=extra_read[key];ev.append(dict(session=key,trial=r['trial'],side=r['side'],force_s=r['force'],role='cal_fallback',visual_F=None if delta=='x' else r['frame']+1+int(delta)))
 cal=[round(e['force_s']*1000-20*(e['visual_F']-1),5) for e in ev if e['role'].startswith('cal') and e['visual_F']]
 off=float(np.median(cal)) if cal else None
 vals=[]
 for e in ev:
  e['offset_ms']=off;e['mapped_F']=int(np.floor((e['force_s']*1000-off)/20+.5+1e-8))+1 if off is not None else None
  e['error_frames']=e['mapped_F']-e['visual_F'] if e['visual_F'] and e['mapped_F'] else None
  if e['role']=='check':vals.append(e['error_frames'])
 ok=sum(k is not None and abs(k)<=3 for k in vals)
 status='PASS' if len(cal)>=2 and ok==len(vals) and ok else 'FAIL' if any(k is not None and abs(k)>3 for k in vals) else 'INCOMPLETE'
 summary.append(dict(session=key,offset_ms=off,cal_offsets_ms='/'.join(map(str,cal)),n_cal=len(cal),n_check=len(vals),readable=sum(x is not None for x in vals),within3=ok,status=status,eligible=len(s['eligible'])))
 events+=ev
 if status=='PASS':
  usable.extend(e for e in ev if e['visual_F'] and abs(e['error_frames'])<=3)
def write(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
write('sessions.csv',summary);write('reviewed_events.csv',events);write('training_allowlist.csv',usable)
print(Counter(s['status'] for s in summary),len(usable),Counter(e['side'] for e in usable), 'pass subjects',len(set(e['session'].split('_')[0] for e in usable)))
print('eligible',sum(s['eligible'] for s in summary),'checks',sum(s['n_check'] for s in summary),'readable',sum(s['readable'] for s in summary),'hits',sum(s['within3'] for s in summary))
print('offsets',[(s['session'],s['offset_ms'],s['within3'],s['n_check'],s['status']) for s in summary])
import matplotlib.pyplot as plt
fig,(a,b)=plt.subplots(1,2,figsize=(11,9),sharey=True,layout='constrained')
for i,s in enumerate(summary):
 y=i//2+(-.15 if i%2==0 else .15);col=['#056574','#be571d'][i%2];a.scatter(s['offset_ms'],y,c=col,s=22,marker='os'[i%2]);ee=[e for e in events if e['session']==s['session'] and e['role']=='check' and e['error_frames'] is not None]
 for j,e in enumerate(ee):b.scatter(e['error_frames'],y+.055*(j-.5),s=22,c=col,marker='os'[i%2])
b.axvspan(-3,3,color='#d9eeea',zorder=0);a.axvline(0,color='#bbbbbb',lw=1);a.set_yticks(range(21),[s['session'].split('_')[0] for s in summary[::2]]);a.invert_yaxis();a.set_xlabel('Force time minus video time (ms)');b.set_xlabel('Mapped minus visually read frame');fig.suptitle('Riglet training participants / comfortable overground running\nSession 1: teal circle     Session 2: orange square     |     shaded: +/-3 frames')
for ax in (a,b):ax.grid(axis='y',alpha=.2)
fig.savefig(out/'sessions.png',dpi=150)
