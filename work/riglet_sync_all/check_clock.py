import io,json,zipfile
from pathlib import Path
import av
out=Path(__file__).resolve().parent;result={}
with zipfile.ZipFile('data/riglet_2024/Data_Run_Walk.zip') as z:
 for s in json.loads((out/'inventory.json').read_text()):
  key=f"{s['sub']}_{s['session']}";member=f"Data_Run_Walk/{s['sub']}/Session{s['session']}/Overground_Run/Run_Comfortable/Video/Run_Comfortable.avi"
  with av.open(io.BytesIO(z.read(member))) as v:
   for i,f in enumerate(v.decode(video=0)):assert f.pts is not None and abs(float(f.pts*f.time_base)-i/50)<1e-6,(key,i)
   result[key]={'frames':i+1,'archive_member':member}
(out/'video_clocks.json').write_text(json.dumps(result,indent=2))
