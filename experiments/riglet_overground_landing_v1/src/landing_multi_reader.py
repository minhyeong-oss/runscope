"""Run all six personal-video reader comparisons and lock four-reader consensus."""
from __future__ import annotations

import argparse
import json
from itertools import combinations, groupby
from math import floor
from pathlib import Path
from statistics import median

from landing_reader_protocol import (CONTACT_PROTOCOL, MEDIA, PRIVATE, READER_IDS, SIDES, STUDY, TRUTH, compare,
                                     masked, read_reader, sha, to_ms, write_once, write_table)


def rounded_median(votes):
    return floor(median(votes))


def spans(frames):
    for _, group in groupby(enumerate(sorted(frames)),key=lambda r:r[1]-r[0]):
        sub = [frame for _,frame in group]
        yield sub[0],sub[-1]


def read_all(paths, media):
    if len(paths)!=len(READER_IDS):
        raise ValueError("All four completed reader CSVs are required.")
    opened = []
    for path in paths:
        reader, events, unknown = read_reader(path,media)
        opened.append((reader,path,events,unknown))
    opened.sort(key=lambda x:x[0])
    if tuple(x[0] for x in opened)!=READER_IDS:
        raise ValueError("The four assigned IDs must each appear exactly once.")
    return opened


def consensus(readers, media):
    approved, exclusions, issues = {}, {}, []
    for video,data in media["videos"].items():
        for side in SIDES:
            key = video,side
            covered = [f for f in range(1,len(data["ticks"])+1)
                       if sum(masked(f,unknown[key]) for _,_,_,unknown in readers)>=3]
            masks = list(spans(covered))
            exclusions[key] = masks
            voted = sorted((f,reader) for reader,_,events,_ in readers for f in events[key])
            groups = []
            for vote in voted:
                if not groups or vote[0]-groups[-1][-1][0]>2:
                    groups.append([])
                groups[-1].append(vote)
            approved[key] = {}
            for group in groups:
                votes = [f for f,_ in group]
                people = {r for _,r in group}
                center = rounded_median(votes)
                if len(people)>=3 and len(people)==len(group) and max(votes)-min(votes)<=4 and not masked(center,masks):
                    if all(abs(f-center)<=2 for f in votes):
                        approved[key][center] = median(to_ms(media,video,f) for f in votes)
                        continue
                issues.append({"issue":f"D{len(issues)+1:03d}","video":video,"side":side,
                               "votes":[{"rater_id":r,"frame":f} for f,r in group]})
    return approved,exclusions,issues


def report(readers, media):
    out = PRIVATE/"four_reader_review"
    out.mkdir(exist_ok=True)
    summary, offsets = [], []
    for a,b in combinations(readers,2):
        result = compare((a[1],b[1]),media)
        prefix = {"rater_1":a[0],"rater_2":b[0]}
        summary.extend(dict(prefix,**r) for r in result["counts"])
        offsets.extend(dict(prefix,**r) for r in result["matches"])
    write_table(out/"all_pair_agreement.csv",list(summary[0]),summary)
    write_table(out/"all_pair_offsets.csv",("rater_1","rater_2","video","side","rater_1_frame","rater_2_frame","signed_frames","signed_ms"),offsets)
    approved,masks,issues = consensus(readers,media)
    review = out/"review_queue.json"
    queue = {"issues":issues,"auto_contacts":sum(map(len,approved.values())),
             "majority_excluded_intervals":sum(map(len,masks.values()))}
    if review.exists():
        if json.loads(review.read_text())!=queue:
            raise ValueError("The current CSVs do not match the saved review queue.")
    else:
        write_once(review,queue)
    print(json.dumps({"reader_pairs":len(list(combinations(readers,2))),"manual_reviews":len(issues)},ensure_ascii=False))


def freeze(readers, media, decisions_file):
    approved,masks,issues = consensus(readers,media)
    decisions = json.loads(decisions_file.read_text())
    if not isinstance(decisions,dict) or set(decisions)!={r["issue"] for r in issues}:
        raise ValueError("An explicit decision is required for every review issue.")
    for issue in issues:
        decision = decisions[issue["issue"]]
        if not isinstance(decision.get("reason"),str) or not decision["reason"].strip():
            raise ValueError("Each decision needs a visual justification.")
        key = issue["video"],issue["side"]
        available = {(x["rater_id"],x["frame"]) for x in issue["votes"]}
        action = decision["action"]
        if action=="drop":
            continue
        if action=="uncertain":
            lo,hi = decision["interval"]
            for f in (lo,hi):
                to_ms(media,key[0],f)
            if not all(lo<=f<=hi for _,f in available):
                raise ValueError("An uncertainty interval must cover every disputed frame.")
            masks[key].append((lo,hi))
        elif action=="keep":
            used = set()
            for group in decision["groups"]:
                votes = {(x["rater_id"],x["frame"]) for x in group}
                if not votes or votes & used or not votes <= available or len(votes)!=len({r for r,_ in votes}):
                    raise ValueError("Each reviewed contact needs distinct original reader votes.")
                center = rounded_median([f for _,f in votes])
                if center in approved[key]:
                    raise ValueError("Duplicate retained contact.")
                approved[key][center] = median(to_ms(media,key[0],f) for _,f in votes)
                used |= votes
            if not used:
                raise ValueError("No valid contact was provided; use drop or uncertain.")
        else:
            raise ValueError("Decision must be keep, drop, or uncertain.")
    truth = []
    for (video,side),times in approved.items():
        intervals = sorted(masks[video,side])
        frames = sorted(f for f in times if not masked(f,intervals))
        truth.append({"video":video,"side":side,"contacts":frames,
                      "contact_median_times_ms":[times[f] for f in frames],"ignore_intervals":intervals})
    write_once(TRUTH,{"study_id":media["study_id"],"protocol_revision":CONTACT_PROTOCOL,
                      "protocol_sha256":sha(STUDY/"PROTOCOL.md"),"raters":list(READER_IDS),
                      "annotation_sha256":[sha(path) for _,path,_,_ in readers],
                      "adjudication_sha256":sha(decisions_file),"truth":truth})
    print("Four-reader visual truth locked:",sha(TRUTH))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("compare","lock"))
    parser.add_argument("csv",nargs=len(READER_IDS),type=Path)
    parser.add_argument("--decisions",type=Path)
    args = parser.parse_args()
    media=json.loads(MEDIA.read_text())
    readers=read_all(args.csv,media)
    if args.action=="compare":
        report(readers,media)
    else:
        if args.decisions is None:
            parser.error("--decisions is required")
        freeze(readers,media,args.decisions)


if __name__=="__main__":
    main()
