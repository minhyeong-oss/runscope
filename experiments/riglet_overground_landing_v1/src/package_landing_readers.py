"""Build a relocatable reader ZIP from explicitly allowed presentation assets."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "work/landing_blind_study_v2"
PRIVATE = STUDY / "private"
SOURCE = PRIVATE / "video_manifest.json"
MEDIA = PRIVATE / "distribution_video_manifest.json"
ARCHIVE = STUDY / "exports" / "RunScope_판독용_15초.zip"
START_FRAMES = {"test2": 1, "test3": 1}
DURATION_S = 15


def public_video():
    original = json.loads(SOURCE.read_text())
    selected = {}
    for name, data in original["videos"].items():
        index = START_FRAMES[name] - 1
        time_base = Fraction(data["time_base"])
        ticks = [t for t in data["ticks"][index:] if (t-data["ticks"][index])*time_base<DURATION_S]
        selected[name] = {k:data[k] for k in ("time_base","width","height","average_fps","source_sha256")}
        selected[name].update(ticks=ticks,first_source_frame=index+1,duration_s=DURATION_S)
    content = json.dumps(selected,sort_keys=True,separators=(",",":"))
    return {"study_id":hashlib.sha256(content.encode()).hexdigest(),"videos":selected}


def serve_js(manifest):
    videos = {name:{k:d[k] for k in ("ticks","time_base","width","height","first_source_frame","duration_s")}
              for name,d in manifest["videos"].items()}
    return "const STUDY = "+json.dumps({"study_id":manifest["study_id"],"videos":videos})+";\n"


def standalone(directory, data_script):
    html = (directory/"index.html").read_text()
    css = (STUDY/"reader.css").read_text()
    draft = (STUDY/"reader-draft.js").read_text()
    js = (directory/"reader.js").read_text()
    html = html.replace('<link rel="stylesheet" href="../reader.css">',"<style>"+css+"</style>")
    data_file = "deck.js" if directory.name=="twente_reader" else "manifest.js"
    for asset,content in ((data_file,data_script),("../reader-draft.js",draft),("reader.js",js)):
        token = f'<script src="{asset}"></script>'
        if html.count(token)!=1 or "</script" in content.lower():
            raise ValueError(f"Cannot inline {asset}")
        html = html.replace(token,"<script>\n"+content+"\n</script>")
    return html


def package():
    manifest = public_video()
    MEDIA.write_text(json.dumps(manifest),encoding="utf-8")
    movie = STUDY/"test_review"
    movies_js = serve_js(manifest)
    (movie/"manifest.js").write_text(movies_js,encoding="utf-8")
    twente = STUDY/"twente_reader"
    deck_js = (twente/"deck.js").read_text()
    deck = json.loads(deck_js.strip().removeprefix("const DECK = ").removesuffix(";"))
    if not all(set(w)=={"id","side","count"} for w in deck["windows"]):
        raise ValueError("Unexpected fields in public Twente deck")
    out_tmp = ARCHIVE.with_suffix(".tmp")
    with ZipFile(out_tmp,"w",compression=ZIP_DEFLATED) as z:
        z.writestr("index.html",'''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RunScope 판독</title>
<style>body{font:17px system-ui;max-width:740px;margin:4em auto;padding:0 1.5em;line-height:1.6}a{display:block;margin:1em 0}</style>
<h1>RunScope 판독</h1><p>ZIP 전체를 한 폴더에 푼 뒤 시작하세요. 두 화면에서 같은 판독자 ID를 사용하고, 다른 사람의 제출은 판독 전에 보지 마세요.</p>
<a href="twente_reader/index.html">Twente 블라인드 20세트</a>
<a href="test_review/index.html">test2·test3 각 첫 15초</a>
<p>rater01~rater04 중 팀에서 배정한 ID를 쓰세요. 각 화면에서 완료 CSV를 저장해 두 파일을 보내 주세요.</p>
</html>''')
        z.writestr("twente_reader/index.html",standalone(twente,deck_js))
        z.writestr("test_review/index.html",standalone(movie,movies_js))
        for window in deck["windows"]:
            for n in range(1,window["count"]+1):
                relative=Path("twente_reader")/"frames"/window["id"]/f"{n:02d}.jpg"
                z.write(STUDY/relative,relative.as_posix(),compress_type=ZIP_STORED)
        for name, data in manifest["videos"].items():
            for n in range(1,len(data["ticks"])+1):
                source = data["first_source_frame"]+n-1
                relative=Path("test_review")/"frames"/name
                z.write(STUDY/relative/f"{source:05d}.jpg",(relative/f"{n:05d}.jpg").as_posix(),compress_type=ZIP_STORED)
    out_tmp.replace(ARCHIVE)
    print("Packaged training-viewer and first-15-second personal videos:",
          {n:len(x["ticks"]) for n,x in manifest["videos"].items()},
          "ZIP size:",ARCHIVE.stat().st_size)


if __name__ == "__main__":
    package()
