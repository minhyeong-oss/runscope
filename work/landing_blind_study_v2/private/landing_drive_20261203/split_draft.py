from pathlib import Path
from itertools import combinations
import json,hashlib
p=Path(__file__).resolve().parent
data=json.loads((p/'inventory.json').read_text())
count={}
for r in data: count[r['recording']]=count.get(r['recording'],0)+1
groups=set(count)
best=None
for v in combinations(sorted(groups-{'IMG_0410'}),2):
 for t in combinations(sorted(groups-set(v)-{'IMG_0410'}),2):
  tr=sorted(groups-set(v)-set(t))
  n=[sum(count[g] for g in part) for part in (tr,v,t)]
  loss=sum((c/len(data)-goal)**2 for c,goal in zip(n,[.7,.15,.15]))
  tie=hashlib.sha256(('/'.join((*v,*t))+'|runscope-20261203').encode()).hexdigest()
  key=(round(loss,10),tie)
  if best is None or key<best[0]:best=(key,dict(train=tr,validation=list(v),test=list(t)),n)
_,grp,n=best
draft={'status':'provisional_recording_groups_pending_runner_and_prior_evaluation_identity','groups':grp,'clip_counts':dict(zip(grp,n)),'pilot': 'IMG_0410_000','requested_ratio':[.7,.15,.15]}
(p/'provisional_split.json').write_text(json.dumps(draft,indent=2))
print(draft)
