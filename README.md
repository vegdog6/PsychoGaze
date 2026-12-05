# PsychoGaze: webcam gaze models vs. looking-time psychometrics

Records a webcam video of a participant doing a short Looking-While-Listening (LWL) task, together with a
frame-by-frame log of what was on screen. The recordings are used to evaluate webcam gaze-estimation models
against psychometrics such as reaction time, proportion of target looking and fixation duration.
No gaze model is needed to record: gaze is estimated later from the saved video.

**Pilot results: [RESULTS.md](RESULTS.md).**

## Repository layout

| Path | Contents |
|---|---|
| `record_session.py`, `stimuli/` | recording script, pictures and pre-recorded sentences |
| `lwl_coder.html` | manual frame-by-frame coding tool (open in a browser) |
| `mobilegaze/export_preds.py` | per-frame gaze angles from MobileGaze models (see below) |
| `psychometrics/` | calibration, psychometrics, comparison with manual coding, smoothing sweep (`PSYCHOMETRICS.txt`) |
| `data/<session>/` | shareable session data: logs, manual coding, model predictions (no video) |
| `results/<session>/` | analysis outputs and the smoothing sweep |

## Task

1. **Calibration**: 9 red dots, one at a time, in random order. Look at each dot.
2. **Validation**: 4 red dots.
3. **LWL trials**: a fixation cross, then two pictures (left and right). After 1.5 s a voice says
   "Look at the *fish*" (or another picture). Look at the named picture.
4. **Final validation**: 4 red dots.

The pictures (moon, fish, star, vase, snake, man) are line drawings, and the audio is pre-recorded, so every
session uses identical stimuli.

## Setup

Requires Python 3.9+ on macOS (Windows / Linux should also work with `--screen` given).

```bash
git clone https://github.com/vegdog6/PsychoGaze.git
cd PsychoGaze
pip install -r requirements.txt
```

## Record

Run from the **Terminal app**, inside the `PsychoGaze` folder:

```bash
python record_session.py --camera 0 --out sessions/p02 --screen 1512 982 --dist_cm 60 --screen_cm 30.4 --condition still
```

| Option | Meaning |
|---|---|
| `--camera` | camera index (0 = built-in webcam on most laptops) |
| `--out` | output folder; use a new one per session, e.g. `sessions/p02`, `sessions/p03` |
| `--screen W H` | screen size in pixels. On macOS: System Settings > Displays, the "looks like" resolution |
| `--dist_cm` | distance from your eyes to the screen in cm (measure it) |
| `--screen_cm` | width of the visible screen area in cm (measure it) |
| `--condition` | `still` = keep your head still; `natural` = look naturally |
| `--reps` | `1` = short test (12 trials, ~1.5 min); default `2` = full session (24 trials, ~3 min) |

Press **SPACE** to start and **q** to stop early (whatever was recorded is still saved).

### Before recording

- **Camera permission**: on the first run macOS asks for camera access for Terminal. Allow it, then run the
  command again. If it was denied: System Settings > Privacy & Security > Camera > enable Terminal, quit and
  reopen Terminal.
- **Audio**: use the built-in speakers or wired headphones, not Bluetooth (Bluetooth adds a variable delay).
  Set the volume so the sentences are clearly audible.
- **Camera view**: light on your face from the front (no bright lamp or window behind you), whole face visible,
  roughly centered, at a normal distance from the screen. Keep the same position for the whole session.

## Output

```
sessions/p02/
  video.mp4      webcam video (no audio)
  log.csv        one row per video frame: time, phase, dot position, target side, noun onset
  trials.csv     one row per trial: left picture, right picture, target, noun onset
  session.json   screen size, picture areas, viewing distance, screen width, condition
```

Send the whole session folder privately to the analysis team. **The video shows your face: do not commit
`sessions/` to GitHub** (it is excluded in `.gitignore`).

## Analysis

1. **Gaze per frame.** Any model works if it writes one row per video frame with `frame, yaw, pitch`
   (frame numbers start at 0 and match the rows of `log.csv`; keep a row with empty values when there is no face).
   For the MobileGaze models, copy `mobilegaze/export_preds.py` into a clone of
   [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation), download the weights there, and run
   ```bash
   python export_preds.py --model resnet50 --weight weights/resnet50.pt --session <session folder>
   ```
2. **Manual coding.** Open `lwl_coder.html` in a browser, load `video.mp4`, `log.csv` and `trials.csv`, and export
   `manual_<name>.csv`. Code each session once; the same file is used for every model.
3. **Scoring.** See `psychometrics/PSYCHOMETRICS.txt`, or run the full sweep (all models, smoothing windows and
   AOI definitions):
   ```bash
   pip install pandas matplotlib
   python psychometrics/smoothing_sweep.py --session data/p02 --manual data/p02/manual_<name>.csv
   ```
   Put the session files (everything except `video.mp4`) and the `preds_<model>.csv` files in `data/<session>/`.
