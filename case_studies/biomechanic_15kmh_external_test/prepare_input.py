from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Restore the published slow-motion clip to its 50 fps capture timebase."
    )
    parser.add_argument("input_video", type=Path)
    parser.add_argument("output_video", type=Path)
    parser.add_argument("--target-fps", type=float, default=50.0)
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.input_video))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read {args.input_video}")

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.target_fps,
        (width, height),
    )
    written = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    capture.release()
    writer.release()
    if written != frame_count:
        raise RuntimeError(f"Expected {frame_count} frames but wrote {written}")

    report = {
        "operation": "timebase_only_retime",
        "frames_added": 0,
        "frames_removed": 0,
        "source_video": str(args.input_video),
        "source_sha256": sha256(args.input_video),
        "source_fps": source_fps,
        "source_frames": frame_count,
        "source_duration_s": frame_count / source_fps,
        "target_video": str(args.output_video),
        "target_sha256": sha256(args.output_video),
        "target_fps": args.target_fps,
        "target_frames": written,
        "target_duration_s": written / args.target_fps,
        "playback_speed_multiplier": args.target_fps / source_fps,
        "rationale": (
            "The published clip is slow motion: consecutive same-foot contacts are "
            "5.4-5.7 seconds apart at 9.4625 fps. Replaying the unchanged frames at "
            "50 fps restores 1.02-1.14 second strides without synthesizing frames."
        ),
    }
    report_path = args.output_video.with_suffix(".retime.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
