"""Sample audited Twente development events without running pose or event models."""
from __future__ import annotations

import json
import math
import random
import secrets
from collections import defaultdict
from pathlib import Path

import cv2
import pandas as pd
from scipy.io import loadmat

from audit_twente_force_labels import SIDES, duration_rule
from audit_twente_video_continuity import FPS, TIMING, avi_path, sensor_path, trial_inputs

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "work/landing_blind_study_v2"
WINDOW = 21
PRE = range(8,14)
COUNT = 20


def overlaps(first, last, intervals):
    return any(lo<=last and first<=hi for lo,hi in intervals)


def prepare():
    key_path = STUDY/"private"/"twente_deck_key.json"
    if key_path.exists():
        raise SystemExit("The Twente deck has already been fixed.")
    data = pd.read_csv(TIMING/"blind_answer_key_for_later_comparison.csv",
                       usecols=["subject","run","first_source_frame","last_source_frame"])
    blocked = defaultdict(list)
    for r in data.itertuples(index=False):
        blocked[r.subject,r.run].append((r.first_source_frame,r.last_source_frame))
    trials = {(r.subject,r.run):r for r in trial_inputs().itertuples(index=False)}
    choices = []
    seed = secrets.randbits(128)
    rng = random.Random(seed)
    for key,trial in trials.items():
        sensor = loadmat(sensor_path(trial),simplify_cells=True,variable_names=["Datastr"])["Datastr"]
        audit = duration_rule(sensor)[0]
        offset = trial.archived_sync_ms/1000
        unresolved = [((lo-offset)*FPS,(hi-offset)*FPS) for lo,hi in audit.excluded]
        for side in SIDES:
            onset = [(pulse.start/audit.rate-offset)*FPS for pulse in audit.reconciled[side]]
            for j,frame in enumerate(onset):
                if not 10*FPS <= frame < 22*FPS:
                    continue
                after = math.ceil(frame-1e-8)
                allowed = []
                for before in PRE:
                    first = after-before
                    last = first+WINDOW-1
                    if first<10*FPS or last>=22*FPS or overlaps(first,last,blocked[key]+unresolved):
                        continue
                    if any(first<=p<=last for k,p in enumerate(onset) if k!=j):
                        continue
                    allowed.append(first)
                if allowed:
                    choices.append((key,side,frame,allowed))
    rng.shuffle(choices)
    deck = []
    for key,side,frame,allowed in choices:
        available = [f for f in allowed if not overlaps(f,f+WINDOW-1,blocked[key])]
        if not available:
            continue
        first = rng.choice(available)
        blocked[key].append((first,first+WINDOW-1))
        deck.append(dict(id=f"N{len(deck)+1:02d}",subject=key[0],run=key[1],side=side,
                         first=first,last=first+WINDOW-1,force_frame_continuous=frame))
        if len(deck)==COUNT:
            break
    if len(deck)!=COUNT:
        raise RuntimeError("Unable to sample the requested non-overlapping windows")
    public = STUDY/"twente_reader"
    for item in deck:
        dst = public/"frames"/item["id"]
        dst.mkdir(parents=True,exist_ok=True)
        cap = cv2.VideoCapture(str(avi_path(trials[item["subject"],item["run"]])))
        try:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,item["first"]):
                raise RuntimeError("Cannot seek to sampled Twente window")
            for n in range(WINDOW):
                ok,image = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))-1!=item["first"]+n:
                    raise RuntimeError("Twente deck frame mismatch")
                if not cv2.imwrite(str(dst/f"{n+1:02d}.jpg"),image,[cv2.IMWRITE_JPEG_QUALITY,94]):
                    raise RuntimeError("Cannot save blind frame")
        finally:
            cap.release()
    deck_id = __import__("hashlib").sha256(str(seed).encode()).hexdigest()[:12]
    (public/"deck.js").write_text("const DECK = "+json.dumps(dict(id=deck_id,windows=[dict(id=x["id"],side=x["side"],count=WINDOW) for x in deck]))+";\n",encoding="utf-8")
    key_path.write_text(json.dumps(dict(deck_id=deck_id,seed=seed,windows=deck),indent=2),encoding="utf-8")
    print(f"Deck verified: {len(deck)} windows of {WINDOW} frames, {len(set(x['subject'] for x in deck))} participants, no overlap.",flush=True)


if __name__=="__main__":
    prepare()
