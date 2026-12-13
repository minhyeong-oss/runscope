from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "case_studies/user_test3_frozen_ml_dl_20261115/run_frozen_models.py"


def load_source():
    spec = importlib.util.spec_from_file_location("test2_frozen_model_base", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = load_source()
    case = ROOT / "case_studies/user_test2_frozen_ml_dl_20261115"
    video = Path("local_inputs/test2.MOV")
    reports = case / "reports"
    module.CASE = case
    module.VIDEO = video
    module.POSE_PATH = case / "artifacts/pose/test2_mediapipe_33_landmarks.csv"
    module.REPORTS = reports
    module.base.VIDEO_300 = video
    module.base.REPORTS = reports
    module.main()


if __name__ == "__main__":
    main()

