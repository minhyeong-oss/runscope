# Landing visual-contact v2 result

## Outcome

The first locked test in `landing_visual_contact_v1` failed with event F1 0.0.
Those test participants were not reused for v2 training, threshold selection,
or evaluation.

Version 2 uses robust per-video normalization and leave-one-participant-out
predictions across 10 development participants.

| Event tolerance | Development OOF F1 | Interpretation |
| --- | ---: | --- |
| +/-1 frame | 0.705 | strict 30 fps contact timing |
| +/-2 frames | 0.896 | contact within about 67 ms |
| +/-3 frames | 0.957 | contact within about 100 ms |

## What can be claimed

- The pose model learned repeatable treadmill contact timing across development
  participants.
- It exceeds F1 0.85 only when the accepted visual timing error is +/-2 frames.
- This is not a force-plate F1 result.
- This is not a new untouched-test result because the original v1 test was
  already observed and deliberately not reused.

## Next valid evaluation

Use a new synchronized side-running source, or record a new side video with an
independent contact reference. Freeze the v2 artifact and decoder before that
data is opened. Evaluate the new data once without retraining.
