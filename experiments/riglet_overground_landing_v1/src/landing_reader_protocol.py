"""Compare independent reading CSVs and freeze adjudicated visual ground truth."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "work/landing_blind_study_v2"
PRIVATE = STUDY / "private"
MEDIA = PRIVATE / "distribution_video_manifest.json"
TRUTH = PRIVATE / "visual_truth_frozen.json"
SIDES = ("left", "right")
CONTACT_PROTOCOL = "first-contact-descent-stop-15s-v2"
READER_IDS = ("rater01","rater02","rater03","rater04")
INPUT_FIELDS = ("study_id","protocol_revision","rater_id","video","kind","side","frame","end_frame","time_ms","end_time_ms")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def write_once(path, value):
    with path.open("x",encoding="utf-8") as file:
        json.dump(value,file,ensure_ascii=False,indent=2)


def to_ms(media, video, frame):
    src = media["videos"][video]
    ticks = src["ticks"]
    if not 1<=frame<=len(ticks):
        raise ValueError(f"Frame outside {video}: {frame}")
    return float((ticks[frame-1]-ticks[0])*Fraction(src["time_base"])*1000)


def read_reader(path, media):
    records = defaultdict(set)
    exclude = defaultdict(list)
    done, ids = set(),set()
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=INPUT_FIELDS:
            raise ValueError("Reader CSV header does not match the study")
        for row in reader:
            video, side, kind = row["video"],row["side"],row["kind"]
            identifier = row["rater_id"]
            if (row["study_id"]!=media["study_id"] or row["protocol_revision"]!=CONTACT_PROTOCOL
                    or video not in media["videos"] or identifier not in READER_IDS):
                raise ValueError("CSV belongs to another study or protocol, or has an invalid video or reader ID")
            ids.add(identifier)
            if kind=="complete":
                if video in done:
                    raise ValueError(f"Repeated completion entry: {video}")
                done.add(video)
                continue
            if side not in SIDES or kind not in ("contact","uncertain"):
                raise ValueError("Unrecognized side or entry type")
            frame = int(row["frame"])
            if not np.isclose(float(row["time_ms"]),to_ms(media,video,frame),rtol=0,atol=.001):
                raise ValueError("Reader timestamp differs from the source frame")
            if kind=="contact":
                if frame in records[video,side]:
                    raise ValueError(f"Repeated contact: {video} {side} F{frame}")
                records[video,side].add(frame)
            else:
                end = int(row["end_frame"])
                if end<frame or not np.isclose(float(row["end_time_ms"]),to_ms(media,video,end),rtol=0,atol=.001):
                    raise ValueError("Invalid uncertainty interval")
                exclude[video,side].append((frame,end))
    if len(ids)!=1 or done!=set(media["videos"]):
        raise ValueError("Each reader must complete both videos and use one reader ID.")
    if any(masked(f,exclude[k]) for k,frames in records.items() for f in frames):
        raise ValueError("A marked contact overlaps the same reader's uncertain interval.")
    return ids.pop(),records,exclude


def masked(frame, intervals):
    return any(a<=frame<=b for a,b in intervals)


def pairs(a,b,tolerance):
    a,b = sorted(a),sorted(b)
    distances = np.abs(np.asarray(a)[:,None]-np.asarray(b)[None,:])
    allowed = distances<=tolerance
    penalty = (tolerance+1)*(max(len(a),len(b))+1)
    rows,cols = linear_sum_assignment(np.where(allowed,distances,penalty))
    return [(a[i],b[j]) for i,j in zip(rows,cols) if allowed[i,j]]


def summary(n1,n2,m):
    return {"rater_1_events":n1,"rater_2_events":n2,"matches":m,"f1":2*m/(n1+n2) if n1+n2 else None}


def compare(paths, media):
    id1,a,x = read_reader(paths[0],media)
    id2,b,y = read_reader(paths[1],media)
    if id1==id2:
        raise ValueError("The two reports need independent reader IDs")
    matches, counts, issues, exact, masks = [],[],[],{},{}
    for video in media["videos"]:
        for side in SIDES:
            key = video,side
            hidden = x[key]+y[key]
            masks[key] = hidden
            a1 = {f for f in a[key] if not masked(f,hidden)}
            b1 = {f for f in b[key] if not masked(f,hidden)}
            for tol in (0,1,2):
                keep = pairs(a1,b1,tol)
                counts.append(dict(video=video,side=side,tolerance_frames=tol,rater_1_excluded=len(a[key])-len(a1),
                                   rater_2_excluded=len(b[key])-len(b1),
                                   masked_frames=sum(masked(f,hidden) for f in range(1,len(media["videos"][video]["ticks"])+1)),
                                   **summary(len(a1),len(b1),len(keep))))
            paired = pairs(a1,b1,2)
            exact[key] = a1 & b1
            for f1,f2 in paired:
                matches.append(dict(video=video,side=side,rater_1_frame=f1,rater_2_frame=f2,
                                    signed_frames=f2-f1,signed_ms=to_ms(media,video,f2)-to_ms(media,video,f1)))
            remaining_a, remaining_b = a1-exact[key], b1-exact[key]
            review_pairs = pairs(remaining_a,remaining_b,2)
            disputed = (review_pairs
                       +[(f,None) for f in remaining_a-{i for i,_ in review_pairs}]
                       +[(None,f) for f in remaining_b-{j for _,j in review_pairs}])
            for f1,f2 in sorted(disputed,key=lambda p:min(x for x in p if x is not None)):
                issues.append(dict(issue=f"D{len(issues)+1:03d}",video=video,side=side,
                                   rater_1_frame=f1 or "",rater_2_frame=f2 or ""))
    aggregate = []
    for label in (*media["videos"],"all"):
        for tol in (0,1,2):
            rows = [r for r in counts if (label=="all" or label==r["video"]) and r["tolerance_frames"]==tol]
            values = [sum(r[k] for r in rows) for k in ("rater_1_events","rater_2_events","matches")]
            aggregate.append(dict(video=label,side="both",tolerance_frames=tol,
                                  **{k:sum(r[k] for r in rows) for k in ("rater_1_excluded","rater_2_excluded","masked_frames")},
                                  **summary(*values)))
    return dict(reader_ids=(id1,id2),counts=counts+aggregate,matches=matches,
                issues=issues,exact=exact,masks=masks)


def write_table(path, columns, rows):
    with path.open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    from landing_multi_reader import main as four_reader_main
    four_reader_main()


if __name__ == "__main__":
    main()
