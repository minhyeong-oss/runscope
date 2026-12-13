# BioMechanic 15 km/h external test

This case keeps the public BioMechanic side-view treadmill clip separate from all
training and validation data. The frozen RunScope video pipeline is applied only
for out-of-domain inference; the clip has no force-plate four-stage labels, so no
F1 score is calculated.

The published 59.2-second file contains 560 slow-motion frames at 9.4625 fps.
`prepare_input.py` preserves every source frame and changes only the playback
timebase to 50 fps. This gives 1.02-1.14 second same-foot cycles, consistent with
the existing stride detector's accepted range. No interpolation or model tuning
is performed.

Source: <https://www.youtube.com/shorts/-wQKZFfMC7Y>

## Frozen external-test result

- Test date: 2026-11-09 (Asia/Seoul)
- Retraining or threshold tuning: none
- Decoder: frozen `temporal-prior-v2`
- Advertised speed: 15 km/h (4.1667 m/s)
- Pose detection: 560/560 frames (100%)
- Multi-person frames / rejected track jumps: 0 / 0
- Accepted same-foot strides: 9 left, 0 right
- Four-stage scene sets rendered: 9
- Mean phase probability: 0.806
- Highest-probability stride: `stride_008`, 0.867
- Technical quality: 1 `GOOD_EXTRACTION`, 8 `REVIEW_REQUIRED`
- Phase-overlay coverage: 472/560 frames (84.3%)
- Force-plate ground truth: unavailable; F1 was not calculated

## Decision

`PARTIAL_PASS_DEMO_ONLY`. The clip is suitable for demonstrating four-stage
left-foot output, and the skeleton visually follows the runner rather than a
background person. It is not accepted as a two-foot accuracy benchmark because
the far-side foot does not pass the frozen side-view gate. The advertised
4.1667 m/s speed is also outside the model's 1.8-2.4 m/s training range.

## Display-pose correction

The first storyboard used YOLO COCO-17, which has ankle points but no heel or
toe points. Its leg line visibly left the shoe in braking and recovery frames.
The phase timing and model outputs were kept unchanged, while the display layer
was replaced with MediaPipe 33 landmarks:

- five-frame rolling-median stabilization;
- physical-leg continuity matching across left/right label swaps;
- explicit ankle, heel and foot-index rendering;
- segment visibility gate of 0.70 (hide uncertain lines instead of guessing).

MediaPipe detected all 560 frames. Mean heel/toe visibility ranged from 0.918
to 0.987. Corrected storyboards are under `outputs_refined_pose/`; the original
YOLO storyboards remain untouched for comparison.
