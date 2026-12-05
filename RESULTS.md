# Pilot results: session test01

**Question:** do models with similar computer-vision (CV) accuracy give similar psychometrics?

One pilot session: 1 adult participant, 12 LWL trials (`--reps 1`), built-in MacBook webcam, 1920x1080 at
30 fps, head still. Three MobileGaze models (trained on Gaze360) were compared with frame-by-frame manual coding
of the same video. **This is a pilot: the sample is small (see Limitations).**

## Pipeline

1. `record_session.py`: 9 calibration dots, 4 validation dots, 12 LWL trials, 4 final validation dots.
2. `mobilegaze/export_preds.py`: per-frame gaze angles (yaw, pitch) for each model
   (`data/test01/preds_<model>.csv`).
3. `psychometrics/analyze_session.py`: linear calibration on the 9 dots, accuracy and precision on the
   validation dots, and an AOI label per frame.
4. `lwl_coder.html`: manual coding of every frame from 1 s before to 2.5 s after each noun onset
   (`data/test01/manual_Yiran.csv`). This is the ground truth.
5. `psychometrics/psychometrics.py`: the same cleaning and the same per-trial measures for the model and the
   manual coding, then bias, mean absolute error (MAE), correlation and frame-level Cohen's kappa.
6. `psychometrics/smoothing_sweep.py`: steps 3 and 5 for every model with
   - median smoothing of yaw / pitch over 0 (none), 3, 5, 7 and 9 frames, and
   - two AOI definitions: **boxes** (inside a picture box = left / right, otherwise away; the default) and
     **halves** (left / right half of the screen).

### Measures (per trial, time relative to the noun onset)

| Measure | Definition |
|---|---|
| accuracy (proportion of target looking) | target time / (target + distractor time), 0.3-1.8 s |
| rt_s (reaction time) | trials not on the target at noun onset: first frame leaving the starting state |
| arrival_s | first frame on the target |
| first_fix_s | duration of the first look at the target |
| dwell_target_s | total time on the target |
| n_shifts | number of state changes after the noun onset |

## Results

### Default analysis (picture boxes, no smoothing)

| | resnet50 | resnet34 | mobileone_s0 |
|---|---|---|---|
| CV accuracy, validation (deg) | 1.26 | 1.74 | 1.56 |
| CV precision, RMS-S2S (deg) | 1.69 | 1.63 | 3.52 |
| Frame agreement, kappa (cleaned) | **0.77** | 0.65 | 0.42 |
| Proportion of target looking, MAE | **0.016** | 0.038 | 0.098 |
| Reaction time, MAE (n = 3-4 trials) | 51 ms | 58 ms | 100 ms |
| First fixation duration, bias | -0.63 s | -0.33 s | -0.81 s |
| Number of shifts, bias (manual mean 1.5) | +1.1 | +1.5 | +2.7 |

### Best setting found (screen halves, 7-frame median filter)

| | resnet50 | resnet34 | mobileone_s0 |
|---|---|---|---|
| Frame agreement, kappa (cleaned) | **0.91** | 0.88 | 0.84 |
| Proportion of target looking, MAE | **0.008** | 0.020 | 0.040 |
| Reaction time, MAE (n = 4 trials) | 17 ms | 117 ms | 51 ms |
| First fixation duration, bias | **0.00 s** | +0.04 s | -0.51 s |
| Number of shifts, bias | -0.2 | -0.2 | +0.3 |

All combinations: `results/test01/smoothing_sweep.csv`. Trial-by-trial comparison with the manual coding:
`results/test01/<model>_s<window>/psy_<boxes|halves>/raster.png`.

## Findings

1. **CV accuracy did not predict psychometric quality.** The three models are within 0.5 deg of each other in
   accuracy (1.26-1.74 deg), but frame-level agreement with the manual coding ranges from kappa 0.77 to 0.42 in
   the default analysis.

2. **Better CV precision did not translate into better psychometrics either.** A 7-frame median filter reduced
   resnet50's sample-to-sample precision from 1.69 to 0.44 deg, yet with picture boxes kappa only moved from
   0.77 to 0.79 and the first-fixation bias stayed at -0.62 s. The model's main errors are not frame-to-frame
   jitter but stretches of 0.3-0.7 s where the estimate drifts just outside the picture box while staying on the
   correct side of the screen (see the gray segments in `resnet50_s0/psy_boxes/raster.png`). RMS-S2S precision
   does not capture this slow drift.

3. **Psychometrics differ in robustness.** The proportion of target looking was accurate for every model and
   setting (MAE at most 0.10; resnet50 r = 0.98). Reaction time and arrival time were within tens of
   milliseconds, on few trials. First-fixation duration and the number of shifts were fragile: a single short
   misclassification splits one long look into two, giving biases of 0.3-0.8 s and 1-3 extra shifts.

4. **The analysis choice mattered more than the model.** Switching from picture boxes to screen halves raised
   kappa for every model (resnet50 0.77 -> 0.90, resnet34 0.65 -> 0.89, mobileone_s0 0.42 -> 0.85). The weakest
   model with halves (0.85) agreed better with the manual coding than the strongest model with boxes (0.77).

5. **Smoothing helped only together with a suitable AOI definition.** With screen halves, a 7-frame median filter
   removed resnet50's first-fixation bias (-0.33 -> 0.00 s) and corrected the number of shifts. It did not
   rescue mobileone_s0, whose first fixations stayed 0.5 s too short.

## Limitations

- One participant and 12 trials; only 3-4 trials have a valid reaction time, so correlations and RT errors are
  not reliable.
- One coder, who was also the participant. A second independent coder is needed to report inter-coder agreement
  as an upper bound for the models.
- The smoothing window and the AOI definition were chosen on the same data they were evaluated on. They must be
  fixed in advance and tested on new sessions.
- Adult participant who knew the design; many shifts happened less than 0.3 s after the noun onset, faster than
  typical. If other sessions show the same, the audio-video timing should be checked.
- Screen halves cannot represent looking away. This is acceptable for instructed adults but not for children,
  who often look off screen; an off-screen / no-face rule would be needed.

## Next steps

1. Record more sessions: a full 24-trial session, a "natural" head-movement session, and teammates' sessions.
2. Have two people code each session.
3. Fix the analysis settings (e.g. halves + 7-frame filter vs. the default) and test them on the new sessions.
4. Add UniGaze to the same comparison (same input format: one row per frame with frame, yaw, pitch).

## Reproduce

```bash
pip install -r requirements.txt pandas matplotlib
python psychometrics/smoothing_sweep.py --session data/test01 --manual data/test01/manual_Yiran.csv
```

`data/test01/` holds everything except the video (which shows the participant's face and is not shared):
`log.csv`, `trials.csv`, `session.json`, the manual coding, and each model's predictions.
