from pathlib import Path
import json,re,shutil
import av,cv2
from PIL import Image
out=Path(__file__).resolve().parent
study=out.parents[1]
src=study/'test_review'
video='IMG_0418_000'
info=next(r for r in json.loads((out/'inventory.json').read_text()) if r['file']==video+'.mp4')
reader=out/'train_reader'; folder=reader/'frames'/video
folder.mkdir(exist_ok=True,parents=True)
for name in ['reader.css','reader-draft.js']:shutil.copyfile(study/name,reader/name)
html=(src/'index.html').read_text().replace('../reader','reader').replace('test2 · test3 각 첫 15초 판독',video+' · 첫 접지 판독')
html=re.sub(r'<button data-video="test2".*?</button><button data-video="test3".*?</button>',video,html)
(reader/'index.html').write_text(html)
js=(src/'reader.js').read_text().replace('({test2:{entries:[],done:false,pos:1},test3:{entries:[],done:false,pos:1}})','Object.fromEntries(videos.map(v=>[v,{entries:[],done:false,pos:1}]))').replace('"runscope_"+rater','"runscope_'+video+'_"+rater')
(reader/'reader.js').write_text(js)
ticks=[]
with av.open(str(out.parent/'downloads/20261203_test2'/info['file'])) as c:
 s=c.streams.video[0]
 for f in c.decode(s):
  ticks.append(f.pts)
  im=cv2.resize(f.to_ndarray(format='bgr24'),(720,1280),interpolation=cv2.INTER_AREA);assert cv2.imwrite(str(folder/f'{len(ticks):05}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,88])
 meta=dict(width=720,height=1280,ticks=ticks,time_base=str(s.time_base))
assert all(a<b for a,b in zip(ticks,ticks[1:])) and len(ticks)==info['frames']
(reader/'manifest.js').write_text('const STUDY = '+json.dumps(dict(study_id='drive-contact-v1-'+info['sha256'],videos={video:meta}))+';')
print(len(ticks))
