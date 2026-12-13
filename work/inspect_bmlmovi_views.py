from pathlib import Path

import cv2
import numpy as np


VIDEO_DIR = Path("local_inputs/BMLmovi_dataset8/videos_subject1")
OUTPUT_DIR = Path("/private/tmp/bmlmovi_view_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for video_path in sorted(VIDEO_DIR.glob("*.avi")):
    cap = cv2.VideoCapture(str(video_path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frames / fps if fps else 0.0
    print(video_path.name, {"frames": frames, "fps": fps, "size": f"{width}x{height}", "duration_s": duration})

    sample_indices = np.linspace(0, max(frames - 1, 0), 12, dtype=int)
    tiles = []
    for frame_index in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (400, 300), interpolation=cv2.INTER_AREA)
        seconds = frame_index / fps if fps else 0.0
        cv2.putText(
            frame,
            f"{seconds:5.1f}s",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(frame)
    cap.release()

    while len(tiles) < 12:
        tiles.append(np.zeros((300, 400, 3), dtype=np.uint8))
    contact = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    output_path = OUTPUT_DIR / f"{video_path.stem}_contact.jpg"
    cv2.imwrite(str(output_path), contact, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(output_path)
