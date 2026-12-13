"""Authorized single scoring run using the original OpenCV pose extractor."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys

import score_frozen_a_on_visual_truth as scoring
from landing_reader_protocol import PRIVATE, ROOT, STUDY, TRUTH, sha, to_ms, write_once

SOURCE_MODULE = Path(scoring.__file__)
shared=PRIVATE/"a_original_path_diagnostic"
repeat_file=shared/"twente_reproducibility.json"
decode_file=shared/"personal_decode_only.json"
repeat=json.loads(repeat_file.read_text())
decode=json.loads(decode_file.read_text())
assert repeat["passes_twente_gate"] and set(decode)=={"test2","test3"} and all(x["passed"] for x in decode.values())

old_freeze=json.loads(scoring.FROZEN.read_text())
failure=json.loads((PRIVATE/"a_scoring_failed_2026-11-28.json").read_text())
original_receipt=json.loads(scoring.RUN_STARTED.read_text())
assert failure["inference_attempts"]==1 and not failure["score_available"] and not failure["test3_inference_started"]
assert not list(scoring.RESULTS.iterdir()) and not (PRIVATE/"a_rgb_retry").exists()
assert original_receipt["truth_sha256"]==sha(TRUTH) and original_receipt["detector_sha256"]==sha(scoring.FROZEN)
assert failure["auxiliary_timing_sha256"]==sha(scoring.AUXILIARY_TIMING)

def original_predict(source,media,name):
    import cv2
    import numpy as np
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    sys.path.insert(0,str(scoring.A_CODE))
    from extract_development_pose import extract_clip
    from train_boundary_regression import detect_contacts

    full=media["videos"][name]
    expected_count=len(full["ticks"])
    capture=cv2.VideoCapture(str(source))
    try:
        fps=capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if not fps>0 or int(round(expected_count/fps*fps))!=expected_count:
        raise ValueError("Original OpenCV extractor scope is invalid")
    options=vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(scoring.POSE_ASSET)),
        running_mode=vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,
        min_tracking_confidence=.5,output_segmentation_masks=False,
    )
    with vision.PoseLandmarker.create_from_options(options) as worker:
        pose=extract_clip(source,worker,0.0,expected_count/fps)
    if list(pose.source_frame_index)!=list(range(expected_count)):
        raise ValueError("OpenCV returned unexpected pose frame indices")
    print(f"{name}: original OpenCV path processed {len(pose)} frames, {int(pose.pose_detected.sum())} pose detections",flush=True)
    guesses={}
    for side in scoring.SIDES:
        needed=["nose_x","left_hip_x","right_hip_x",f"{side}_heel_x",f"{side}_heel_y",f"{side}_hip_y",f"{side}_foot_index_y"]
        if any(col not in pose or pose[col].isna().all() for col in needed):
            raise ValueError(f"A has no usable pose sequence for {name}/{side}")
        peaks,_,_=detect_contacts(pose,side)
        indices=[int(p)+1 for p in peaks]
        stamped=np.array([to_ms(media,name,p) for p in indices])
        keep=(np.diff(stamped)>=450)&(np.diff(stamped)<=1200)
        guesses[side]=[p for p,ok in zip(indices[:-1],keep) if ok]
    return guesses

protocol=STUDY/"PROTOCOL.md"
content=protocol.read_bytes()
old_protocol_hash=sha256(content).hexdigest()
assert old_protocol_hash==json.loads(TRUTH.read_text())["protocol_sha256"]
relative_source=str(SOURCE_MODULE.relative_to(ROOT))
orig_line=b'data=frame.to_ndarray(format="rgb24")'
edited_line=b'data=np.ascontiguousarray(frame.to_ndarray(format="rgb24"))'
src=SOURCE_MODULE.read_bytes()
assert src.count(edited_line)==1
assert sha256(src.replace(edited_line,orig_line)).hexdigest()==old_freeze["files"][relative_source]
for file,digest in old_freeze["files"].items():
    if file!=relative_source:
        assert sha(ROOT/file)==digest,file

results_root=PRIVATE/"a_original_path_run"
results_root.mkdir(exist_ok=False)
archived_protocol=results_root/"scoring_protocol"
archived_protocol.mkdir()
(archived_protocol/"PROTOCOL.md").write_bytes(content)
launcher=results_root/"authorized_original_path_launcher.py"
launcher.write_bytes(Path(__file__).read_bytes())
scoring.STUDY=archived_protocol
scoring.FROZEN=results_root/"detector_freeze_original_path.json"
scoring.RUN_STARTED=results_root/"a_scoring_started.json"
scoring.RESULTS=results_root/"a_final_score"
locked=scoring.record()
changes=dict(old_freeze["files"])
assert changes.pop(str(protocol.relative_to(ROOT)))==old_protocol_hash
changes[str((archived_protocol/"PROTOCOL.md").relative_to(ROOT))]=old_protocol_hash
changes[relative_source]=sha(SOURCE_MODULE)
assert changes==locked["files"]
assert {k:v for k,v in locked.items() if k!="files"}=={k:v for k,v in old_freeze.items() if k!="files"}
write_once(scoring.FROZEN,locked)
write_once(results_root/"execution_scope.json",{
    "pose_frontend":"original OpenCV extract_development_pose.extract_clip",
    "launcher_sha256":sha(launcher),"twente_gate_sha256":sha(repeat_file),"decode_check_sha256":sha(decode_file),
    "truth_sha256":sha(TRUTH),"auxiliary_offset_sha256":sha(scoring.AUXILIARY_TIMING),
    "primary_adjustment_ms":0.0,"trial_limit":1
})
with protocol.open("ab") as f:
    f.write("""\n## 2026-11-28 원래 OpenCV 경로로 재실행\n\n- 최초 A는 개인 MOV의 비연속 RGB 버퍼 때문에 포즈 입력 오류로 중단됐다. RGB 복사만 고친 PyAV 경로는 Twente에서 저장된 후보를 재현하지 못했다.\n- Subj08 run81(10–22초)의 원래 OpenCV 경로 두 실행은 저장된 A 후보 33건 전부를 같은 프레임에 재현했고, 좌표 거리 95백분위는 두 실행 모두 1 px 미만이었다. 같은 학습 코드에서 디코더만 PyAV로 교체했을 때 좌표 거리 95백분위는 38.42 px였다.\n- 개인 MOV에서 모델 없이 OpenCV의 실제 표시 프레임 수, 방향, 판독 구간의 프레임 번호 및 원본 표시 시각을 확인했다. 이 조건을 통과해, 사용자 승인에 따라 개인 영상은 원래 OpenCV 포즈 입력 경로로 한 번만 실행한다. 포즈 추출은 원래 프레임 번호 / FPS, A의 지속시간과 채점 및 오차 보고는 기존 원본 표시 시각을 사용한다. 정답, 후보 임계값, 채점 기준, 주 보정 0 ms, 보조 보정 +1.193 ms는 고정한다. 잠긴 정답은 기존 프로토콜 원문 해시로 검증한다.\n""".encode())

try:
    with patch.object(scoring,"predict",original_predict):
        scoring.final_score(sha(TRUTH))
except BaseException as err:
    write_once(results_root/"failure.json",{
        "error":f"{type(err).__name__}: {err}","score_available":(scoring.RESULTS/"visually_annotated_a_scores.csv").is_file(),
        "saved_predictions":sorted(p.name for p in scoring.RESULTS.glob("*_predictions.json")),
        "run_started":scoring.RUN_STARTED.exists()
    })
    raise
