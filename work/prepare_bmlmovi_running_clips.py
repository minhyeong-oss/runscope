from pathlib import Path
import csv

import cv2


VIDEO_DIR = Path("local_inputs/BMLmovi_dataset8/videos_subject1")
OUTPUT_DIR = VIDEO_DIR / "prepared_running_clips"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Subject 1 F-round flags30 from F_v3d_Subject_1.mat. Values are 1-based and inclusive.
ACTIONS = {
    "running_in_spot": (1028, 1134),
    "jogging": (2884, 3089),
}
VIEWS = {
    "running_in_spot": {"PG1": "front", "PG2": "side"},
    "jogging": {"PG1": "side", "PG2": "front"},
}

manifest = []
for camera in ("PG1", "PG2"):
    source = VIDEO_DIR / f"F_{camera}_Subject_1_L.avi"
    cap = cv2.VideoCapture(str(source))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(f"Could not open {source}")

    for action, (start_1based, end_1based) in ACTIONS.items():
        view = VIEWS[action][camera]
        start = start_1based - 1
        frame_count = end_1based - start_1based + 1
        output = OUTPUT_DIR / f"Subject_1_{action}_{camera}_{view}.mp4"
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        written = 0
        while written < frame_count:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            written += 1
        writer.release()
        if written != frame_count:
            raise RuntimeError(f"Short clip for {output}: {written}/{frame_count}")
        manifest.append({
            "subject_id": "Subject_1",
            "action": action,
            "camera": camera,
            "view": view,
            "source_file": source.name,
            "source_start_frame_1based": start_1based,
            "source_end_frame_1based": end_1based,
            "frames": written,
            "fps": fps,
            "duration_s": written / fps,
            "output_file": output.name,
        })
    cap.release()

with (OUTPUT_DIR / "clips_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=manifest[0].keys())
    writer.writeheader()
    writer.writerows(manifest)

for row in manifest:
    print(row)

preview_dir = Path("/private/tmp/bmlmovi_prepared_previews")
preview_dir.mkdir(parents=True, exist_ok=True)
for output in sorted(OUTPUT_DIR.glob("*.mp4")):
    cap = cv2.VideoCapture(str(output))
    middle = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle)
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(preview_dir / f"{output.stem}.jpg"), frame)
