from __future__ import annotations

from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "test_videos/side_running/01_vimeo_treadmill_side_fullbody.mp4"
OUTPUT = ROOT / "case_studies/vimeo01_shadow_test/artifacts/input/vimeo01_runner_roi_enhanced.mp4"

# Fixed ROI selected once from the first quality review. It contains the foreground
# runner and treadmill while excluding most unrelated people on the left.
X1, Y1, X2, Y2 = 400, 0, 940, 720


def main() -> None:
    capture = cv2.VideoCapture(str(SOURCE))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {SOURCE}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (X2 - X1, Y2 - Y1)
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        crop = frame[Y1:Y2, X1:X2]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        lightness = clahe.apply(lightness)
        enhanced = cv2.cvtColor(cv2.merge((lightness, channel_a, channel_b)), cv2.COLOR_LAB2BGR)
        writer.write(enhanced)
        frames += 1
    capture.release()
    writer.release()
    print({"output": str(OUTPUT), "frames": frames, "fps": fps, "size": [X2 - X1, Y2 - Y1]})


if __name__ == "__main__":
    main()
