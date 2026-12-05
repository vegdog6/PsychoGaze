"""
Smoothing / AOI sweep: median-filter a model's gaze angles with several window sizes, label frames with two AOI
definitions, and score every version against the same manual coding with analyze_session.py + psychometrics.py.

Usage (from the repository root):
  python psychometrics/smoothing_sweep.py --session data/test01 --manual data/test01/manual_Yiran.csv \
      --models resnet50 resnet34 mobileone_s0 --windows 0 3 5 7 9 --aoi boxes halves
  --aoi boxes   a frame is left / right only when the gaze estimate is inside a picture box, otherwise away
                (the default of analyze_session.py)
  --aoi halves  left / right half of the screen (the model never says away)
Inputs:  <session>/preds_<model>.csv: one row per video frame with frame, yaw, pitch
Outputs: results/<session>/<model>_s<window>/            analyze_session.py output (calibration, accuracy)
         results/<session>/<model>_s<window>/psy_<aoi>/  psychometrics.py output
         results/<session>/smoothing_sweep.csv           one row per (model, window, aoi) with the main numbers
"""
import argparse, json, os, subprocess, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYZE = os.path.join(HERE, "analyze_session.py")
PSY = os.path.join(HERE, "psychometrics.py")
METRICS = ("accuracy", "rt_s", "arrival_s", "first_fix_s", "dwell_target_s", "n_shifts")

p = argparse.ArgumentParser()
p.add_argument("--session", required=True, help="folder with log.csv, trials.csv, session.json, preds_<model>.csv")
p.add_argument("--manual", required=True, nargs="+", help="manual coding file(s); the first is the reference")
p.add_argument("--models", nargs="+", default=["resnet50", "resnet34", "mobileone_s0"])
p.add_argument("--windows", type=int, nargs="+", default=[0, 3, 5, 7, 9], help="median filter windows (frames)")
p.add_argument("--aoi", nargs="+", choices=["boxes", "halves"], default=["boxes", "halves"])
p.add_argument("--results", default="results")
p.add_argument("--keep_frames", action="store_true", help="keep the large per-frame CSV files")
args = p.parse_args()

sess = os.path.basename(os.path.normpath(args.session))


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"Failed: {' '.join(cmd)}\n{r.stderr[-2000:]}")


def score(model, w, aoi, summary, psy):
    a = json.load(open(os.path.join(psy, "agreement.json")))
    c = pd.read_csv(os.path.join(psy, "comparison.csv")).set_index("metric")
    key = [k for k in a if k.startswith("model_vs_") and k.endswith("_cleaned")][0]
    row = {"model": model, "window": w, "aoi": aoi,
           "accuracy_deg": summary["accuracy_deg"].get("valid"),
           "precision_rms_deg": summary["precision_rms_deg"].get("valid"),
           "kappa_raw": a[key.replace("_cleaned", "_raw")]["kappa"], "kappa_clean": a[key]["kappa"],
           "lag_ms": a["lag"]["approx_ms"]}
    for m in METRICS:
        row[f"{m}_bias"], row[f"{m}_mae"] = c.loc[m, "bias"], c.loc[m, "mae"]
    row["rt_n"] = int(c.loc["rt_s", "n_trials"])
    print(f"{model:13s} window {w} {aoi:6s}: kappa {row['kappa_clean']:.3f}, "
          f"first_fix bias {row['first_fix_s_bias']:+.3f} s, n_shifts bias {row['n_shifts_bias']:+.2f}, "
          f"accuracy MAE {row['accuracy_mae']:.3f}")
    return row


rows = []
for model in args.models:
    preds = pd.read_csv(os.path.join(args.session, f"preds_{model}.csv"))
    for w in args.windows:
        out = os.path.join(args.results, sess, f"{model}_s{w}")
        os.makedirs(out, exist_ok=True)
        sm = preds.copy()
        if w > 1:   # centered running median over w frames; frames without a face stay empty
            sm[["yaw", "pitch"]] = sm[["yaw", "pitch"]].rolling(w, center=True, min_periods=1).median()
            sm.loc[preds.yaw.isna(), ["yaw", "pitch"]] = None
        gaze = os.path.join(out, "gaze.csv")
        sm.to_csv(gaze, index=False)
        run([ANALYZE, "--session", args.session, "--gaze", gaze, "--out", out])
        summary = json.load(open(os.path.join(out, "summary.json")))
        frames = os.path.join(out, "frames.csv")
        for aoi in args.aoi:
            psy = os.path.join(out, f"psy_{aoi}")
            fr = frames
            if aoi == "halves":                  # use the screen-half label instead of the picture box
                f = pd.read_csv(frames)
                f["aoi"] = f["side"]
                fr = os.path.join(out, "frames_halves.csv")
                f.to_csv(fr, index=False)
            run([PSY, "--frames", fr, "--manual", *args.manual, "--out", psy])
            rows.append(score(model, w, aoi, summary, psy))
        if not args.keep_frames:                 # per-frame files are large and can be regenerated
            for f in ("gaze.csv", "frames.csv", "frames_halves.csv", "trials_model.csv"):
                if os.path.exists(os.path.join(out, f)):
                    os.remove(os.path.join(out, f))

table = pd.DataFrame(rows)
path = os.path.join(args.results, sess, "smoothing_sweep.csv")
table.to_csv(path, index=False)
print(f"Saved {path}")
