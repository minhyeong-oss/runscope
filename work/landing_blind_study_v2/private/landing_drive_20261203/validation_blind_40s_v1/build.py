from pathlib import Path
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,av
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

out=Path(__file__).resolve().parent
study=out.parent;src=study/'independent_blind_subset_v1';pkg=out/'RunScope_validation_40s'
pkg.mkdir(exist_ok=True)
val=json.loads((study/'runner_split_v1.json').read_text())['splits']['validation']
names=val['recordings']
assert set(names)=={'IMG_0410','IMG_0413','IMG_0417','IMG_0420'}
def extract(pair):
 i,name=pair
 candidates=sorted((x for x in val['clips'] if x['file'].startswith(name+'_')),key=lambda x:x['file'])
 entry=candidates[(len(candidates)-1)//2]
 path=study.parent/'downloads/20261203_test2'/entry['file']
 with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==entry['sha256']
 id=f'V{i:02}';dst=pkg/'frames'/id;dst.mkdir(parents=True,exist_ok=True)
 pts=[];source_frames=[]
 with av.open(str(path)) as container:
  stream=container.streams.video[0];tb=stream.time_base
  for n,im in enumerate(container.decode(stream),1):
   if n==1:origin=im.pts
   elapsed=(im.pts-origin)*tb
   if elapsed<Fraction(5,2):continue
   if elapsed>=Fraction(25,2):break
   assert not im.rotation
   pts.append(im.pts);source_frames.append(n)
   im.reformat(width=540,height=960,format='rgb24').to_image().save(dst/f'{len(pts):05}.webp','WEBP',quality=76,method=1)
 assert len(pts)==1200 and all(b-a==128 for a,b in zip(pts,pts[1:]))
 return dict(id=id,num=tb.numerator,den=tb.denominator,sha=entry['sha256'],pts=pts),dict(id=id,file=path.name,first_frame=source_frames[0],last_frame=source_frames[-1],first_pts=pts[0],last_pts=pts[-1])
with ThreadPoolExecutor(max_workers=4) as pool: result=list(pool.map(extract,enumerate(names,1)))
clips,mapping=zip(*result)
(out/'private_frame_map.json').write_text(json.dumps(mapping,indent=2))
(pkg/'manifest.js').write_text('const CLIPS = '+json.dumps(clips,separators=(',',':'))+';')
s=(src/'reader.js').read_text().replace("runscope-blind-subset-v1:","runscope-validation-40s-v1:").replace("runscope_blind_subset_","runscope_validation_40s_").replace("'.jpg'","'.webp'")
s=s.replace("if(!/^[\\p{L}\\p{N}_-]{1,40}$/u.test(name))","if(!/^rater0[1-4]$/.test(name))").replace('ID는 한글·영문·숫자·밑줄·하이픈으로 입력해.','배정받은 rater01, rater02, rater03, rater04 중 하나를 입력해.')
(pkg/'reader.js').write_text(s)
s=(src/'index.html').read_text().replace('3초씩 3구간','검증 러너 · 10초씩 4구간').replace('왼발·오른발 접지 판독','왼발·오른발 착지와 이지 판독').replace('예: rater01','rater01~04').replace('뒤꿈치가 떠도 앞꿈치가 닿아 있으면 기다려.','다음 프레임에서도 분리가 이어지는지 확인해. 뒤꿈치가 떠도 앞꿈치가 닿아 있으면 기다려.')
(pkg/'index.html').write_text(s)
(pkg/'먼저읽기.txt').write_text('PC에서 ZIP 전체 압축을 풀고 index.html을 Chrome 또는 Edge로 여세요. 폴더 안의 파일을 함께 두세요.\n각자 배정된 rater01~rater04 한 ID만 사용하세요. 네 명 모두 V01~V04를 다른 사람 기록을 보지 않고 판독하세요. 러너 기준 왼발·오른발 착지와 이지를 각각 한 번 기록하고 모호하면 판독 불가 구간을 표시하세요. 각 영상 완료 후 4/4를 확인하고 CSV 하나를 보내 주세요. 판독 중에는 같은 폴더·브라우저를 사용하세요.\n',encoding='utf-8-sig')
dest=out/'RunScope_validation_40s.zip'
with ZipFile(dest,'w') as z:
 for f in sorted(pkg.rglob('*')):
  if f.is_file() and (f.suffix=='.webp' or f.parent==pkg and f.suffix in ('.html','.js','.txt')):z.write(f,f.relative_to(out),compress_type=ZIP_STORED if f.suffix=='.webp' else ZIP_DEFLATED)
print(dest,dest.stat().st_size/1e6,mapping,flush=True)
