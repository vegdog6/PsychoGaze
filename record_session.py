"""
Record one Looking-While-Listening (LWL) session with a webcam.

Session layout:
  9-point calibration -> 4-point validation -> LWL trials -> 4-point validation (to measure drift)

One LWL trial:
  fixation cross (~1 s) -> two pictures appear (left / right), free viewing for 1.5 s ->
  a sentence is played ("Look at the dog!") -> the pictures stay on screen for 2.5 s after the noun onset.
Within each picture pair, each picture is the target equally often and appears equally often on each side.

The audio for the whole session is pre-mixed into one track and played once (sounddevice). The moment the
first audio sample reaches the output device is used as t = 0, and the screen follows the same clock, so the
noun onset of every trial is known precisely.

Prepare stimuli first:  python make_stimuli.py   (see that file)
Usage:
  python record_session.py --camera 0 --out sessions/p01 --screen 1512 982 \
      --dist_cm 60 --screen_cm 30.4 --condition still
  Press SPACE to start, q to quit at any time. With --reps 2 and 3 picture pairs: 24 trials, about 3 minutes.
  --screen     screen size in pixels (on macOS use the "looks like" resolution in System Settings > Displays)
  --dist_cm    eye-to-screen distance (cm); --screen_cm visible screen width (cm). Needed to report degrees.
  --condition  still = keep the head still; natural = look naturally, head movement allowed
  Use the built-in speakers or wired headphones (Bluetooth adds a large, variable delay). No microphone needed.
Outputs (in --out):
  video.mp4     webcam video (no audio), input for the gaze models and for manual coding
  log.csv       one row per frame: time, phase, calibration dot position, target side, noun onset
  trials.csv    one row per trial: left picture, right picture, target, noun onset
  session.json  screen size, picture areas (AOIs), viewing distance, etc.
Everything recorded so far is saved even if the session is stopped early (q, Ctrl+C or an error).
"""
import argparse, csv, json, os, random, sys, time, wave
import cv2
import numpy as np
import sounddevice as sd

PREVIEW, POST = 1.5, 2.5          # free viewing before the sentence; time kept after the noun onset (s)

p = argparse.ArgumentParser()
p.add_argument("--camera", type=int, default=0)
p.add_argument("--out", default="sessions/test")
p.add_argument("--stimuli", default="stimuli", help="folder created by make_stimuli.py")
p.add_argument("--screen", type=int, nargs=2, help="screen width and height in pixels (auto-detected if omitted)")
p.add_argument("--reps", type=int, default=2, help="repetitions of each (pair x target x side) combination")
p.add_argument("--dist_cm", type=float, help="eye-to-screen distance (cm)")
p.add_argument("--screen_cm", type=float, help="visible screen width (cm)")
p.add_argument("--condition", choices=["still", "natural"], default="still")
p.add_argument("--seed", type=int, help="random seed (a different order every run if omitted)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = random.Random(args.seed)

if args.screen:
    W, H = args.screen
else:
    import tkinter as tk
    root = tk.Tk(); W, H = root.winfo_screenwidth(), root.winfo_screenheight(); root.destroy()
    print(f"Detected screen size: {W} x {H} (pass --screen if this is wrong)")

# ---------- stimuli ----------
stim_path = os.path.join(args.stimuli, "stimuli.json")
if not os.path.exists(stim_path):
    raise SystemExit(f"{stim_path} not found. Run: python make_stimuli.py")
stim = json.load(open(stim_path))
SR = stim["sr"]


def load_wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


audio = {w: load_wav(os.path.join(args.stimuli, it["audio"])) for w, it in stim["items"].items()}

# two picture areas (AOIs): one square on the left, one on the right
side = min(0.30 * W, 0.45 * H)
aois = [[cx * W - side / 2, H / 2 - side / 2, cx * W + side / 2, H / 2 + side / 2] for cx in (0.25, 0.75)]


def fit(img):
    """Scale a picture to fit the AOI square (keeping aspect ratio) and center it on white."""
    s = int(side)
    h, w = img.shape[:2]
    k = s / max(h, w)
    img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))))
    canvas = np.full((s, s, 3), 255, np.uint8)
    y0, x0 = (s - img.shape[0]) // 2, (s - img.shape[1]) // 2
    canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return canvas


images = {}
for w, it in stim["items"].items():
    img = cv2.imread(os.path.join(args.stimuli, it["image"]), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Cannot read image {it['image']}")
    images[w] = fit(img)

# ---------- trial list: pair x which picture is the target x target side x repetitions ----------
trial_list = []
for a, b in stim["pairs"]:
    for tgt, dis in ((a, b), (b, a)):
        for tside in (0, 1):
            trial_list += [(tgt, dis, tside)] * args.reps


def can_follow(seq, t):
    """Target on the same side at most 3 times in a row; the same pair never twice in a row."""
    if seq and {t[0], t[1]} == {seq[-1][0], seq[-1][1]}:
        return False
    return not (len(seq) >= 3 and all(s[2] == t[2] for s in seq[-3:]))


for _ in range(1000):                            # pick valid trials one by one; restart if stuck
    left, seq = trial_list[:], []
    while left:
        ok = [t for t in left if can_follow(seq, t)]
        if not ok:
            break
        t = rng.choice(ok)
        seq.append(t)
        left.remove(t)
    if not left:
        trial_list = seq
        break
else:
    rng.shuffle(trial_list)
    print("Warning: no order satisfied the constraints; using a fully random order")

# ---------- screen sequence ----------
VALID_PTS = [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)]
segs = []  # dict: phase, dur, dot, target (0 left / 1 right / -1 none), plus trial info for LWL trials
# Dot order is randomized: with a fixed order participants anticipate the next dot.
CALIB_PTS = [(fx, fy) for fy in (0.1, 0.5, 0.9) for fx in (0.1, 0.5, 0.9)]
rng.shuffle(CALIB_PTS)
for fx, fy in CALIB_PTS:                        # 9-point calibration (3x3 grid)
    segs.append({"phase": "calib", "dur": 2.0, "dot": (fx * W, fy * H), "target": -1})
rng.shuffle(VALID_PTS)
for fx, fy in VALID_PTS:                        # 4-point validation (accuracy / precision)
    segs.append({"phase": "valid", "dur": 2.0, "dot": (fx * W, fy * H), "target": -1})
for k, (tgt, dis, tside) in enumerate(trial_list):
    segs.append({"phase": "iti", "dur": rng.uniform(0.8, 1.2), "dot": None, "target": -1})
    left, right = (tgt, dis) if tside == 0 else (dis, tgt)
    segs.append({"phase": "lwl", "dur": PREVIEW + stim["items"][tgt]["noun_onset"] + POST, "dot": None,
                 "target": tside, "trial": k, "left": left, "right": right, "word": tgt})
rng.shuffle(VALID_PTS)
for fx, fy in VALID_PTS:                        # validation again at the end (drift)
    segs.append({"phase": "valid2", "dur": 2.0, "dot": (fx * W, fy * H), "target": -1})
starts = np.cumsum([0] + [s["dur"] for s in segs])

# ---------- session audio track: each sentence starts PREVIEW seconds after the pictures appear ----------
track = np.zeros(int((starts[-1] + 1) * SR), np.float32)
for i, s in enumerate(segs):
    if s["phase"] == "lwl":
        a = audio[s["word"]]
        i0 = int(round((starts[i] + PREVIEW) * SR))
        track[i0:i0 + len(a)] += a
        s["noun_t"] = starts[i] + PREVIEW + stim["items"][s["word"]]["noun_onset"]   # noun onset (relative to t0)


class Player:
    """Plays the track from a callback and records when the first sample reaches the output (perf_counter clock)."""

    def __init__(self, x):
        self.x, self.pos, self.first = x, 0, None
        self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", callback=self.cb, latency="low")

    def cb(self, out, frames, ti, status):
        if self.first is None:
            now = time.perf_counter()
            dac, cur = ti.outputBufferDacTime, ti.currentTime
            self.first = now + (dac - cur) if dac and cur else now + self.stream.latency
        chunk = self.x[self.pos:self.pos + frames]
        out[:len(chunk), 0] = chunk
        out[len(chunk):, 0] = 0
        self.pos += frames
        if self.pos >= len(self.x):
            raise sd.CallbackStop


def draw(s, blank):
    img = blank.copy()
    if s["phase"] in ("calib", "valid", "valid2"):
        x, y = int(s["dot"][0]), int(s["dot"][1])
        cv2.circle(img, (x, y), 22, (0, 0, 220), -1)
        cv2.circle(img, (x, y), 4, (0, 0, 0), -1)
    elif s["phase"] == "iti":
        cx, cy = W // 2, H // 2
        cv2.line(img, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 3)
        cv2.line(img, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 3)
    else:
        for (x1, y1, _, _), word in zip(aois, (s["left"], s["right"])):
            pic = images[word]
            img[int(y1):int(y1) + pic.shape[0], int(x1):int(x1) + pic.shape[1]] = pic
    return img


def save(rows, completed, sync):
    with open(os.path.join(args.out, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "phase", "seg", "seg_t", "dot_x", "dot_y", "target", "noun_t"])
        w.writerows(rows)
    with open(os.path.join(args.out, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "seg", "left", "right", "word", "target", "noun_t"])
        for i, s in enumerate(segs):
            if s["phase"] == "lwl":
                w.writerow([s["trial"], i, s["left"], s["right"], s["word"], s["target"], round(s["noun_t"], 4)])
    info = {"task": "lwl", "screen": [W, H], "aois": aois, "aoi_names": ["left", "right"],
            "dist_cm": args.dist_cm, "screen_cm": args.screen_cm, "condition": args.condition,
            "completed": completed, "n_frames": len(rows), "preview_s": PREVIEW, "post_s": POST,
            "audio_sync": sync, "stimuli": stim}
    with open(os.path.join(args.out, "session.json"), "w") as f:
        json.dump(info, f, indent=2)


backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY   # use AVFoundation directly on macOS
cap = cv2.VideoCapture(args.camera, backend)
ok, frame = False, None
for _ in range(30):                              # the first frames may fail while the camera starts (wait up to 3 s)
    ok, frame = cap.read()
    if ok:
        break
    time.sleep(0.1)
if not ok:
    raise SystemExit("Cannot read from the camera. On macOS, allow camera access for the app you are running this "
                     "command from (System Settings > Privacy & Security > Camera), quit and reopen that app, "
                     "and run again. With several cameras, try another --camera index.")
t_fps = time.perf_counter()                      # measure the real frame rate (the reported value is often wrong)
for _ in range(30):
    cap.read()
fps = round(30 / (time.perf_counter() - t_fps))
# H.264 ("avc1") plays in QuickTime and browsers; fall back to MPEG-4 Part 2 ("mp4v") if it is not available
for codec in ("avc1", "mp4v"):
    writer = cv2.VideoWriter(os.path.join(args.out, "video.mp4"), cv2.VideoWriter_fourcc(*codec),
                             fps, (frame.shape[1], frame.shape[0]))
    if writer.isOpened():
        break
    writer.release()
if not writer.isOpened():
    raise SystemExit("Cannot create video.mp4 (no usable video codec)")

rows, n, completed, sync, player = [], 0, False, {}, None
try:
    cv2.namedWindow("stim", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("stim", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    blank = np.full((H, W, 3), 255, np.uint8)

    head = "Keep your head still." if args.condition == "still" else "Look naturally, you may move your head."
    intro = blank.copy()
    for k, line in enumerate(["First look at each red dot.",
                              "Then listen, and look at the picture that is named. " + head,
                              "Press SPACE to start"]):
        cv2.putText(intro, line, (int(0.05 * W), H // 2 - 50 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    while True:
        cv2.imshow("stim", intro)
        cap.read()                               # keep the camera running
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            break
        if k == ord("q"):
            raise KeyboardInterrupt

    player = Player(track)
    player.stream.start()
    while player.first is None:                  # wait for the first callback to know when audio really starts
        time.sleep(0.001)
    t0 = player.first
    sync = {"method": "sounddevice_dac_time", "output_latency_s": round(float(player.stream.latency), 4)}
    while time.perf_counter() < t0:
        pass

    while True:
        i = int(np.searchsorted(starts, time.perf_counter() - t0, side="right") - 1)
        if i >= len(segs):
            completed = True
            break
        s = segs[i]
        cv2.imshow("stim", draw(s, blank))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        ok, frame = cap.read()
        if not ok:
            print("Failed to read a camera frame; stopping early")
            break
        t = time.perf_counter() - t0             # capture time of this frame
        writer.write(frame)
        dot = s["dot"] or (np.nan, np.nan)
        rows.append([n, round(t, 4), s["phase"], i, round(t - starts[i], 4), dot[0], dot[1], s["target"],
                     round(s["noun_t"], 4) if "noun_t" in s else np.nan])
        n += 1
except KeyboardInterrupt:
    print("Stopped by user")
finally:
    if player is not None:
        player.stream.abort()
    writer.release(); cap.release(); cv2.destroyAllWindows()
    save(rows, completed, sync)
    real_fps = (n - 1) / rows[-1][1] if n > 1 and rows[-1][1] > 0 else float("nan")
    status = "Done" if completed else "Incomplete (partial recording saved)"
    print(f"{status}: {n} frames, ~{real_fps:.1f} fps, saved to {args.out}/")
