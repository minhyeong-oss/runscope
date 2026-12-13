"""Validate two completed Twente reader submissions without reading the answer key."""
from __future__ import annotations

import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path

from landing_reader_protocol import CONTACT_PROTOCOL, PRIVATE, READER_IDS, STUDY, sha, write_once, write_table

FIELDS = ("deck_id", "protocol_revision", "rater_id", "clip", "judgment")
RECEIPT = PRIVATE / "twente_readers_received.json"


def public_deck():
    text = (STUDY / "twente_reader/deck.js").read_text(encoding="utf-8").strip()
    return json.loads(text.removeprefix("const DECK = ").removesuffix(";"))


def validate(path, deck):
    windows = {w["id"]: w["count"] for w in deck["windows"]}
    readers = set()
    seen = set()
    answers = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError("Twente CSV format or contact definition differs.")
        for row in rows:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Invalid row length.")
            clip, answer, reader = (row[field] for field in ("clip", "judgment", "rater_id"))
            if row["deck_id"] != deck["id"] or row["protocol_revision"] != CONTACT_PROTOCOL:
                raise ValueError("Twente deck or contact definition differs.")
            if reader not in READER_IDS or clip not in windows or clip in seen:
                raise ValueError("Invalid reader ID, unknown set, or repeated set.")
            if answer == "?":
                answers[clip] = None
            elif not re.fullmatch(r"F[0-9]{2}", answer) or not 1 <= int(answer[1:]) <= windows[clip]:
                raise ValueError("Invalid frame judgment.")
            else:
                answers[clip] = int(answer[1:])
            readers.add(reader)
            seen.add(clip)
    if len(readers) != 1 or seen != set(windows):
        raise ValueError("Each reader must complete every set using one reader ID.")
    return {"rater_id": readers.pop(), "sets": len(seen), "uncertain": sum(x is None for x in answers.values()),
            "csv_sha256": sha(path)}, answers


def register(paths, destination=RECEIPT):
    paths = tuple(paths)
    if len(paths) != len(READER_IDS):
        raise ValueError("All four completed Twente CSVs are required.")
    deck = public_deck()
    parsed = sorted((validate(path, deck) for path in paths),key=lambda p:p[0]["rater_id"])
    submissions = [r for r,_ in parsed]
    if tuple(r["rater_id"] for r in submissions) != READER_IDS:
        raise ValueError("Each of the four assigned reader IDs is required exactly once.")
    receipt = {"deck_id": deck["id"], "protocol_revision": CONTACT_PROTOCOL, "readers": submissions,
               "protocol_sha256": sha(STUDY / "PROTOCOL.md")}
    scores, offsets = [], []
    for (first,a),(second,b) in combinations(parsed,2):
        metadata = {"rater_1":first["rater_id"],"rater_2":second["rater_id"]}
        gaps = {k:b[k]-a[k] for k in a if a[k] is not None and b[k] is not None}
        for tolerance in (0,1,2):
            matches = sum(abs(diff)<=tolerance for diff in gaps.values())
            scores.append(dict(metadata,tolerance_frames=tolerance,comparable=len(gaps),matches=matches,
                               f1=matches/len(gaps) if gaps else None))
        offsets.extend(dict(metadata,clip=k,signed_frames=diff,signed_ms=diff*1000/33) for k,diff in gaps.items())
    write_once(destination, receipt)
    write_table(destination.with_name("twente_all_pair_agreement.csv"),list(scores[0]),scores)
    write_table(destination.with_name("twente_pair_offsets.csv"),("rater_1","rater_2","clip","signed_frames","signed_ms"),offsets)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs=len(READER_IDS), type=Path)
    args = parser.parse_args()
    register(args.csv)
    print("All four Twente submissions verified. No reference or model output was read.")


if __name__ == "__main__":
    main()
