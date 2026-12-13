"""Decode every original study-video frame and build the timestamp manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "work/landing_blind_study_v2"


def prepare():
    viewer = STUDY / "test_review"
    viewer.mkdir(parents=True, exist_ok=True)
    videos = {}
    for name in ("test2", "test3"):
        source = Path.home() / "Downloads" / f"{name}.MOV"
        dst = viewer / "frames" / name
        dst.mkdir(parents=True, exist_ok=True)
        ticks = []
        with av.open(str(source)) as media:
            stream = media.streams.video[0]
            for i, frame in enumerate(media.decode(stream), 1):
                if frame.pts is None or frame.time_base != stream.time_base:
                    raise ValueError(f"Missing or inconsistent frame timestamps in {name}")
                ticks.append(frame.pts)
                image = frame.to_image()
                if frame.rotation:
                    image = image.rotate(frame.rotation, expand=True)
                image.save(dst / f"{i:05d}.jpg", quality=88)
            if any(a>=b for a,b in zip(ticks,ticks[1:])):
                raise ValueError(f"Non-increasing frame timestamps in {name}")
            coded_count = stream.frames
            seconds = float((ticks[-1]-ticks[0])*stream.time_base)
            videos[name] = dict(ticks=ticks,time_base=str(stream.time_base),width=image.width,height=image.height,
                                average_fps=float(stream.average_rate),coded_frames=coded_count)
        with av.open(str(source)) as media:
            discarded = sum(p.is_discard for p in media.demux(media.streams.video[0]))
        if len(ticks)!=coded_count-discarded or len(list(dst.glob("*.jpg")))!=len(ticks):
            raise ValueError(f"Presentation count does not reconcile with the container edit list for {name}")
        with source.open("rb") as fh:
            videos[name]["source_sha256"]=hashlib.file_digest(fh,"sha256").hexdigest()
        videos[name]["edit_list_discarded_frames"]=discarded
        print(f"{name}: {len(ticks)} displayed frames, {discarded} discarded, {seconds:.3f} s",flush=True)
    payload = json.dumps(videos,separators=(",",":"))
    manifest = dict(study_id=hashlib.sha256(payload.encode()).hexdigest(),videos=videos)
    (STUDY/"private"/"video_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    (viewer/"manifest.js").write_text("const STUDY = "+json.dumps(manifest)+";\n",encoding="utf-8")


if __name__ == "__main__":
    prepare()
