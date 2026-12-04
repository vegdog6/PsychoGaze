"""
Calibrate UniGaze output to screen coordinates, measure accuracy, and label each frame with an AOI.

Inputs (one recording session):
  log.csv, trials.csv, session.json   from record_session.py
  video_gaze.csv                      from predict_gaze_video_csv.py
Usage:
  python analyze_session.py --session sessions/p01 --gaze output/video_gaze.csv --out analysis/p01
Outputs (in --out):
  frames.csv        one row per frame: time, phase, UniGaze angles, estimated screen x/y, AOI label
  validation.csv    one row per validation dot: accuracy and precision in pixels and degrees
  summary.json      calibration model, overall accuracy, drift, frame rate, etc.
  calibration.png   calibration and validation dots vs estimated gaze
  trials_model.csv  one row per trial: AOI at noun onset, first look to target, proportion and dwell on target
  timecourse.png    proportion of looks to the target around the noun onset (sanity check)
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--session", required=True, help="folder with log.csv, trials.csv, session.json")
p.add_argument("--gaze", required=True, help="CSV from predict_gaze_video_csv.py")
p.add_argument("--out", default="analysis")
p.add_argument("--skip", type=float, default=0.6, help="ignore the first N seconds of each dot (eyes still moving)")
p.add_argument("--features", choices=["normalized", "camera"], default="normalized",
               help="normalized = pitch/yaw; camera = pitch_cam/yaw_cam")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

log = pd.read_csv(os.path.join(args.session, "log.csv"))
trials = pd.read_csv(os.path.join(args.session, "trials.csv"))
info = json.load(open(os.path.join(args.session, "session.json")))
gaze = pd.read_csv(args.gaze)
W, H = info["screen"]

# ---------- 1. merge: frame i of the video = row i of log.csv ----------
if len(log) != len(gaze):
    raise SystemExit(f"Frame counts differ: log.csv {len(log)} vs gaze CSV {len(gaze)}. Do not merge.")
fy, fp = ("yaw", "pitch") if args.features == "normalized" else ("yaw_cam", "pitch_cam")
# Any gaze model works if its CSV has frame, pitch and yaw (one row per video frame).
# status is optional: without it, a frame counts as ok when pitch and yaw are present.
missing = [c for c in ("frame", fy, fp) if c not in gaze.columns]
if missing:
    raise SystemExit(f"Gaze CSV is missing column(s) {missing}; it needs frame, {fp}, {fy} (one row per frame).")
if "status" not in gaze.columns:
    gaze["status"] = np.where(gaze[fy].notna() & gaze[fp].notna(), "ok", "no_face")
d = log.merge(gaze, on="frame", how="left")
d["ok"] = (d["status"] == "ok") & d[fy].notna()
print(f"frames: {len(d)}, with gaze: {d.ok.mean():.1%}, mean frame rate: {(len(d) - 1) / (d.t.iloc[-1] - d.t.iloc[0]):.1f} fps")

# ---------- 2. calibration: (yaw, pitch) -> (x, y), linear least squares ----------
def design(df):
    return np.column_stack([np.ones(len(df)), df[fy], df[fp]])

steady = d.ok & (d.seg_t >= args.skip)
cal = d[steady & (d.phase == "calib")]
# median per dot, so that blinks and saccade spikes do not pull the fit
cal_pts = cal.groupby("seg").agg(dot_x=("dot_x", "first"), dot_y=("dot_y", "first"),
                                 **{fy: (fy, "median"), fp: (fp, "median")}).reset_index()
# drop at most 2 calibration dots that the fit cannot explain (e.g. the participant was not yet looking)
use = np.ones(len(cal_pts), bool)
for _ in range(2):
    cx, *_ = np.linalg.lstsq(design(cal_pts[use]), cal_pts.dot_x[use], rcond=None)
    cy, *_ = np.linalg.lstsq(design(cal_pts[use]), cal_pts.dot_y[use], rcond=None)
    res = np.hypot(design(cal_pts) @ cx - cal_pts.dot_x, design(cal_pts) @ cy - cal_pts.dot_y)
    worst = int(np.argmax(np.where(use, res, -1)))
    if res[worst] > max(100, 3 * np.median(res[use])):
        use[worst] = False
    else:
        break
cx, *_ = np.linalg.lstsq(design(cal_pts[use]), cal_pts.dot_x[use], rcond=None)
cy, *_ = np.linalg.lstsq(design(cal_pts[use]), cal_pts.dot_y[use], rcond=None)
dropped = cal_pts.seg[~use].tolist()
print("calibration dots dropped:", dropped or "none")
d["x"] = np.where(d.ok, design(d.fillna({fy: 0, fp: 0})) @ cx, np.nan)
d["y"] = np.where(d.ok, design(d.fillna({fy: 0, fp: 0})) @ cy, np.nan)
print(f"x = {cx[0]:.0f} + {cx[1]:.0f}*{fy} + {cx[2]:.0f}*{fp}")
print(f"y = {cy[0]:.0f} + {cy[1]:.0f}*{fy} + {cy[2]:.0f}*{fp}")

# ---------- 3. accuracy in degrees (eye assumed in front of the screen center) ----------
cm_per_px = info["screen_cm"] / W
D = info["dist_cm"]

def to_vec(x, y):
    """Unit vector from the eye to a screen point (pixels)."""
    v = np.stack([(np.asarray(x) - W / 2) * cm_per_px, (np.asarray(y) - H / 2) * cm_per_px,
                  np.full(np.shape(x), D)], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def ang(x1, y1, x2, y2):
    return np.degrees(np.arccos(np.clip((to_vec(x1, y1) * to_vec(x2, y2)).sum(-1), -1, 1)))

rows = []
for phase in ("calib", "valid", "valid2"):
    for seg, g in d[steady & (d.phase == phase)].groupby("seg"):
        mx, my = g.x.median(), g.y.median()
        rows.append({"phase": phase, "seg": seg, "dot_x": g.dot_x.iloc[0], "dot_y": g.dot_y.iloc[0],
                     "n_frames": len(g), "mean_x": round(mx, 1), "mean_y": round(my, 1),
                     "accuracy_px": round(np.hypot(mx - g.dot_x.iloc[0], my - g.dot_y.iloc[0]), 1),
                     "accuracy_deg": round(float(ang(mx, my, g.dot_x.iloc[0], g.dot_y.iloc[0])), 2),
                     # precision: RMS of sample-to-sample angular distance (standard eye-tracking definition)
                     "precision_rms_deg": round(float(np.sqrt(np.mean(ang(g.x.values[1:], g.y.values[1:],
                                                                          g.x.values[:-1], g.y.values[:-1]) ** 2))), 2),
                     "sd_x_px": round(g.x.std(), 1), "sd_y_px": round(g.y.std(), 1)})
val = pd.DataFrame(rows)
val.to_csv(os.path.join(args.out, "validation.csv"), index=False)
acc = val.groupby("phase")[["accuracy_deg", "precision_rms_deg"]].mean().round(2)
print(acc)

# ---------- 4. AOI label per frame ----------
def aoi_of(x, y):
    if np.isnan(x):
        return "missing"
    for name, (x1, y1, x2, y2) in zip(info["aoi_names"], info["aois"]):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return "away"

d["aoi"] = [aoi_of(x, y) for x, y in zip(d.x, d.y)]
d["side"] = np.where(d.x < W / 2, "left", "right")   # coarse label: which half of the screen
d.loc[~d.ok, "side"] = "missing"

# trial info for LWL frames
tr = trials.set_index("seg")
lw = d.phase == "lwl"
d.loc[lw, "trial"] = d.loc[lw, "seg"].map(tr.trial)
d.loc[lw, "word"] = d.loc[lw, "seg"].map(tr.word)
d.loc[lw, "t_from_noun"] = d.loc[lw, "t"] - d.loc[lw, "noun_t"]
tside = d.target.map({0: "left", 1: "right"})
d["look"] = np.select([d.aoi == tside, d.aoi.isin(["left", "right"])], ["target", "distractor"], "other")
d.loc[~lw, "look"] = ""

cols = ["frame", "t", "phase", "seg", "seg_t", "dot_x", "dot_y", "trial", "word", "target", "noun_t", "t_from_noun",
        "status", "pitch", "yaw", "pitch_cam", "yaw_cam", "head_pitch", "head_yaw", "face_cx", "face_cy", "face_w",
        "x", "y", "aoi", "side", "look"]
cols = [c for c in cols if c in d.columns]      # columns a different gaze model does not output are skipped
d[cols].round(4).to_csv(os.path.join(args.out, "frames.csv"), index=False)

# ---------- 5. summary ----------
lwd = d[lw]
summary = {
    "frames": len(d), "frames_with_gaze": int(d.ok.sum()),
    "fps_mean": round((len(d) - 1) / (d.t.iloc[-1] - d.t.iloc[0]), 2),
    "max_frame_gap_ms": round(d.t.diff().max() * 1000, 1),
    "features": [fy, fp], "skip_s": args.skip, "calibration_dots_dropped": dropped,
    "calibration": {"x": [round(v, 2) for v in cx], "y": [round(v, 2) for v in cy]},
    "accuracy_deg": acc["accuracy_deg"].to_dict(), "precision_rms_deg": acc["precision_rms_deg"].to_dict(),
    "drift_deg_valid2_minus_valid": round(acc.loc["valid2", "accuracy_deg"] - acc.loc["valid", "accuracy_deg"], 2),
    "lwl_aoi_share": lwd.aoi.value_counts(normalize=True).round(3).to_dict(),
    "deg_per_px_at_center": round(np.degrees(np.arctan(cm_per_px / D)), 4),
}
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)

# ---------- per-trial table (model only; compare with manual coding later) ----------
per = []
for k, g in d[lw & d.ok].groupby("trial"):
    at0 = g.iloc[(g.t_from_noun.abs()).argmin()]
    after = g[(g.t_from_noun >= 0.3)]          # standard LWL window starts ~300 ms after the noun onset
    first_t = g[(g.t_from_noun >= 0) & (g.look == "target")].t_from_noun
    on_pic = after.look.isin(["target", "distractor"])
    per.append({"trial": int(k), "word": g.word.iloc[0], "target": "left" if g.target.iloc[0] == 0 else "right",
                "aoi_at_noun": at0.aoi,
                "first_target_look_s": round(first_t.iloc[0], 3) if len(first_t) else np.nan,
                "prop_target_0.3s_to_end": round((after.look == "target").sum() / max(1, on_pic.sum()), 3),
                "dwell_target_s": round(after[after.look == "target"].t.diff().clip(upper=0.1).sum(), 3)})
per = pd.DataFrame(per)
per.to_csv(os.path.join(args.out, "trials_model.csv"), index=False)
summary["trials_correct"] = int((per["prop_target_0.3s_to_end"] > 0.5).sum())
summary["first_target_look_s_median"] = round(float(per.first_target_look_s.median()), 3)
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
print(per.to_string(index=False))

# ---------- 6. plots ----------
fig, ax = plt.subplots(figsize=(9, 6))
ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, ec="k"))
for x1, y1, x2, y2 in info["aois"]:
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fc="0.92", ec="0.6"))
colors = {"calib": "C0", "valid": "C2", "valid2": "C3"}
for phase, c in colors.items():
    g = d[steady & (d.phase == phase)]
    ax.scatter(g.x, g.y, s=3, c=c, alpha=.25)
    v = val[val.phase == phase]
    ax.scatter(v.dot_x, v.dot_y, marker="+", s=180, c=c, lw=2, label=f"{phase} dots")
    ax.scatter(v.mean_x, v.mean_y, marker="o", s=40, facecolors="none", edgecolors=c, lw=1.5)
    for _, r in v.iterrows():
        ax.plot([r.dot_x, r.mean_x], [r.dot_y, r.mean_y], c=c, lw=1)
ax.set_xlim(-100, W + 100); ax.set_ylim(H + 100, -100); ax.set_aspect("equal")
ax.set_title("Dots (+) vs estimated gaze (small points; circle = median)")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(args.out, "calibration.png"), dpi=110); plt.close()

bins = np.arange(-1.5, 2.5 + 1e-9, 0.1)
lwd = d[lw & d.ok].copy()
lwd["bin"] = pd.cut(lwd.t_from_noun, bins, labels=bins[:-1] + 0.05)
prop = lwd.groupby("bin", observed=False).look.apply(
    lambda s: (s == "target").sum() / max(1, s.isin(["target", "distractor"]).sum()))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(prop.index.astype(float), prop.values, marker="o", ms=3)
ax.axhline(.5, c="0.6", ls="--"); ax.axvline(0, c="k", lw=1)
ax.set_xlabel("time from noun onset (s)"); ax.set_ylabel("P(target | on a picture)")
ax.set_ylim(0, 1.02); ax.set_title(f"Looks to the target, {lwd.trial.nunique()} trials")
plt.tight_layout(); plt.savefig(os.path.join(args.out, "timecourse.png"), dpi=110); plt.close()
print("saved to", args.out)
