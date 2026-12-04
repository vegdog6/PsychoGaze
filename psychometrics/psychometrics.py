"""
Compute LWL psychometrics from manual coding and from the model, then compare them.

Inputs:
  frames.csv          from analyze_session.py (model AOI per frame)
  manual_*.csv        from lwl_coder.html (one file per coder; the first is the reference)
Usage:
  python psychometrics.py --frames analysis/p01/frames.csv --manual manual_A.csv [manual_B.csv] --out analysis/p01/psy
Outputs (in --out):
  trial_metrics.csv   one row per trial and source (each coder, model)
  comparison.csv      per metric: means, bias (model - reference), mean absolute error, correlation
  agreement.json      frame-level agreement (percent, Cohen's kappa), time lag, settings
  raster.png          every trial: reference coding vs model, frame by frame
  timecourse.png      P(target) around the noun onset: reference vs model
  scatter.png         each metric: reference (x) vs model (y), one point per trial
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--frames", required=True)
p.add_argument("--manual", required=True, nargs="+")
p.add_argument("--out", default="psy")
p.add_argument("--win", type=float, nargs=2, default=[0.3, 1.8], help="analysis window after the noun onset (s)")
p.add_argument("--rt_range", type=float, nargs=2, default=[0.3, 1.8], help="valid reaction times (s)")
p.add_argument("--min_run", type=int, default=3, help="looks shorter than this many frames are treated as noise")
p.add_argument("--max_gap", type=int, default=3, help="fill missing runs up to this many frames if both sides agree")
p.add_argument("--min_fps", type=float, default=20, help="trials recorded below this frame rate are excluded")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
STATES = ["target", "distractor", "away", "missing"]
COL = {"target": "#2f6fb5", "distractor": "#e08a2b", "away": "#c9c9c9", "missing": "#3a3a3a"}

frames = pd.read_csv(args.frames)
# The only things taken from the model: one row per video frame with frame, target (0 = left, 1 = right, from log.csv)
# and aoi (left / right / away / missing). Any gaze model can be compared once its output is in this form.
need = [c for c in ("frame", "target", "aoi") if c not in frames.columns]
if need:
    raise SystemExit(f"{args.frames} is missing column(s) {need}; it needs frame, target, aoi.")
bad_aoi = set(frames.aoi.dropna().unique()) - {"left", "right", "away", "missing"}
if bad_aoi:
    raise SystemExit(f"Unknown aoi value(s) {sorted(bad_aoi)}; use only left, right, away, missing.")
manuals = [pd.read_csv(f) for f in args.manual]
names = [m.coder.iloc[0] if "coder" in m and len(m) else os.path.basename(f) for m, f in zip(manuals, args.manual)]
names = [str(n).replace(" ", "_") for n in names]

# ---------- frame table: one row per coded frame, one label column per source ----------
base = manuals[0][["trial", "frame", "t", "t_from_noun"]].copy()
for n, m in zip(names, manuals):
    base = base.merge(m[["frame", "label"]].rename(columns={"label": n}), on="frame", how="left")
fm = frames.set_index("frame")
base["model"] = base.frame.map(fm.aoi)
base["target_side"] = base.frame.map(fm.target).map({0: "left", 1: "right"})
SOURCES = names + ["model"]
REF = names[0]


def rel(lab, side):
    if lab in ("left", "right"):
        return "target" if lab == side else "distractor"
    return "away" if lab == "away" else "missing"   # unknown / blank / missing


for s in SOURCES:
    base[s + "_rel"] = [rel(l, sd) for l, sd in zip(base[s], base.target_side)]


def runs(seq):
    out, start = [], 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            out.append([seq[start], start, i])
            start = i
    return out


def clean(seq):
    """Shared preprocessing: fill short gaps, then merge looks shorter than min_run into the previous look."""
    seq = list(seq)
    for lab, a, b in runs(seq):                               # 1. short missing gaps between equal labels
        if lab == "missing" and b - a <= args.max_gap and a > 0 and b < len(seq) and seq[a - 1] == seq[b]:
            seq[a:b] = [seq[a - 1]] * (b - a)
    changed = True
    while changed:                                            # 2. too-short looks are noise
        changed = False
        rs = runs(seq)
        for k, (lab, a, b) in enumerate(rs):
            if lab != "missing" and b - a < args.min_run and len(rs) > 1:
                nb = rs[k - 1][0] if k > 0 and rs[k - 1][0] != "missing" else (
                     rs[k + 1][0] if k + 1 < len(rs) and rs[k + 1][0] != "missing" else None)
                if nb and nb != lab:
                    seq[a:b] = [nb] * (b - a)
                    changed = True
                    break
    return seq


for s in SOURCES:
    base[s + "_clean"] = None
for k, g in base.groupby("trial"):
    for s in SOURCES:
        base.loc[g.index, s + "_clean"] = clean(g[s + "_rel"].tolist())

# frame durations (frame rate is not constant)
base["dur"] = base.groupby("trial").t.diff().shift(-1).clip(upper=0.1)
base["dur"] = base["dur"].fillna(base.dur.median())
trial_fps = base.groupby("trial").apply(lambda g: (len(g) - 1) / (g.t.iloc[-1] - g.t.iloc[0]), include_groups=False)
bad = set(trial_fps[trial_fps < args.min_fps].index)


# ---------- per-trial psychometrics ----------
def metrics(g, col):
    lab, rt, dur = g[col].tolist(), g.t_from_noun.values, g.dur.values
    post = rt >= 0
    i0 = int(np.argmin(np.abs(rt)))
    onset = lab[i0]
    if onset == "missing":      # e.g. a blink at the noun onset: use the last known state within 300 ms before it
        prev = [lab[i] for i in range(i0, -1, -1) if lab[i] != "missing" and rt[i] >= -0.3]
        onset = prev[0] if prev else "missing"
    w = (rt >= args.win[0]) & (rt <= args.win[1])
    tgt = sum(d for l, d, m in zip(lab, dur, w) if m and l == "target")
    dis = sum(d for l, d, m in zip(lab, dur, w) if m and l == "distractor")
    out = {"onset_state": onset,
           "accuracy": tgt / (tgt + dis) if tgt + dis > 0 else np.nan,
           "dwell_target_s": sum(d for l, d, m in zip(lab, dur, post) if m and l == "target"),
           "dwell_distractor_s": sum(d for l, d, m in zip(lab, dur, post) if m and l == "distractor"),
           "n_shifts": len([r for r in runs([l for l, m in zip(lab, post) if m and l != "missing"])]) - 1,
           "rt_s": np.nan, "rt_valid": False, "arrival_s": np.nan, "first_fix_s": np.nan, "first_fix_truncated": False}
    idx = [i for i in range(len(lab)) if post[i]]
    arr = next((i for i in idx if lab[i] == "target"), None)
    if arr is not None:
        out["arrival_s"] = rt[arr]
        j = arr
        while j < len(lab) and lab[j] == "target":
            j += 1
        out["first_fix_s"] = float(dur[arr:j].sum())
        out["first_fix_truncated"] = j == len(lab)
    if onset in ("distractor", "away"):
        # reaction time = first frame (after the noun onset) where the eyes leave the starting state
        leave = next((i for i in idx if lab[i] not in (onset, "missing")), None)
        if leave is not None:
            out["rt_s"] = rt[leave]
            dest = next((lab[i] for i in idx if i >= leave and lab[i] in ("target", "distractor")), None)
            out["rt_valid"] = bool(dest == "target" and args.rt_range[0] <= rt[leave] <= args.rt_range[1])
    return out


rows = []
for k, g in base.groupby("trial"):
    for s in SOURCES:
        rows.append({"trial": k, "source": s, "fps": round(trial_fps[k], 1), "excluded_low_fps": k in bad,
                     **metrics(g, s + "_clean")})
tm = pd.DataFrame(rows)
tm.round(4).to_csv(os.path.join(args.out, "trial_metrics.csv"), index=False)

# ---------- comparisons ----------
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan

use = ~base.trial.isin(bad)
agree = {}
for s in SOURCES[1:]:
    for kind, suf in (("raw", "_rel"), ("cleaned", "_clean")):
        m = use & (base[REF + suf] != "missing") & (base[s + suf] != "missing")
        agree[f"{s}_vs_{REF}_{kind}"] = {"frames": int(m.sum()),
                                          "percent": round(100 * (base[REF + suf][m] == base[s + suf][m]).mean(), 1),
                                          "kappa": round(kappa(base[REF + suf][m], base[s + suf][m]), 3)}
m = use & (base[REF + "_rel"] != "missing") & (base["model_rel"] != "missing")
agree["confusion_raw_rows_reference_cols_model"] = pd.crosstab(base[REF + "_rel"][m], base["model_rel"][m]).to_dict()

# time lag: shift the model by k frames and see where it agrees best with the reference (target vs not)
lags = {}
for k in range(-10, 11):
    hits = n = 0
    for _, g in base[use].groupby("trial"):
        r = (np.array(g[REF + "_clean"].tolist()) == "target")
        mo = (np.array(g["model_clean"].tolist()) == "target")
        ok = np.array([x != "missing" for x in g[REF + "_clean"]])
        if k >= 0:
            r, mo, ok = r[:len(r) - k] if k else r, mo[k:], ok[:len(ok) - k] if k else ok
        else:
            r, mo, ok = r[-k:], mo[:k], ok[-k:]
        hits += (r == mo)[ok].sum(); n += ok.sum()
    lags[k] = hits / n
best = max(lags, key=lags.get)
frame_ms = 1000 * base.t.diff()[base.t.diff() > 0].median()
agree["lag"] = {"best_shift_frames": best, "approx_ms": round(best * frame_ms),
                "meaning": "positive = model is later than the reference",
                "agreement_by_shift": {k: round(v, 4) for k, v in lags.items()}}
agree["excluded_trials_low_fps"] = sorted(int(x) for x in bad)
agree["settings"] = vars(args)
json.dump(agree, open(os.path.join(args.out, "agreement.json"), "w"), indent=2, default=str)

MET = [("accuracy", "accuracy (prop. target)", None), ("rt_s", "reaction time (s)", "rt_valid"),
       ("arrival_s", "arrival on target (s)", None), ("first_fix_s", "first fixation on target (s)", None),
       ("dwell_target_s", "dwell on target (s)", None), ("n_shifts", "number of shifts", None)]
comp = []
wide = tm[~tm.excluded_low_fps].pivot(index="trial", columns="source")
for s in SOURCES[1:]:
    for key, label, valid in MET:
        a, b = wide[key][REF].astype(float), wide[key][s].astype(float)
        ok = a.notna() & b.notna()
        if valid:   # judge on the trials that are valid for the reference (do not hide the model's mistakes)
            ok &= wide[valid][REF].astype(bool)
        d = (b - a)[ok]
        comp.append({"metric": key, "source": s, "n_trials": int(ok.sum()),
                     "reference_mean": round(a[ok].mean(), 3), "source_mean": round(b[ok].mean(), 3),
                     "bias": round(d.mean(), 3), "mae": round(d.abs().mean(), 3),
                     "r": round(np.corrcoef(a[ok], b[ok])[0, 1], 3) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan})
    rv, sv = wide["rt_valid"][REF].astype(bool), wide["rt_valid"][s].astype(bool)
    comp.append({"metric": "rt_valid_same", "source": s, "n_trials": len(wide), "bias": np.nan,
                 "reference_mean": round(rv.mean(), 3), "source_mean": round((rv == sv).mean(), 3), "mae": np.nan, "r": np.nan})
    agree_on = (wide["onset_state"][REF] == wide["onset_state"][s]).mean()
    comp.append({"metric": "onset_state_same", "source": s, "n_trials": len(wide), "bias": np.nan,
                 "reference_mean": np.nan, "source_mean": round(agree_on, 3), "mae": np.nan, "r": np.nan})
comp = pd.DataFrame(comp)
comp.to_csv(os.path.join(args.out, "comparison.csv"), index=False)

# ---------- plots ----------
tr = sorted(base.trial.unique())
fig, ax = plt.subplots(figsize=(11, 0.42 * len(tr) + 1.2))
for i, k in enumerate(tr):
    g = base[base.trial == k]
    for j, s in enumerate([REF, "model"]):
        y = i * 3 + (0 if j == 0 else 1.05)   # y axis is inverted: reference on top
        for lab, a, b in runs(g[s + "_clean"].tolist()):
            t0 = g.t_from_noun.iloc[a]; t1 = g.t_from_noun.iloc[b - 1] + g.dur.iloc[b - 1]
            ax.barh(y, t1 - t0, left=t0, height=0.95, color=COL[lab], lw=0)
    ax.text(-1.08, i * 3 + 0.5, f"{k}" + ("*" if k in bad else ""), ha="right", va="center", fontsize=8)
ax.axvline(0, c="k", lw=1)
ax.axvspan(*args.win, color="#ffe9a8", alpha=.35, lw=0, zorder=0)
ax.set_yticks([]); ax.set_xlim(-1.0, 2.55); ax.invert_yaxis()
ax.set_xlabel("time from noun onset (s)")
ax.set_title(f"Each trial: top = {REF} (manual), bottom = model.  * = low frame rate", fontsize=10)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COL[s], label=s) for s in STATES], loc="upper center",
          bbox_to_anchor=(.5, -0.06), ncol=4, fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(args.out, "raster.png"), dpi=110); plt.close()

bins = np.arange(-1.0, 2.5 + 1e-9, 0.1)
fig, ax = plt.subplots(figsize=(8, 4))
b = base[use].copy(); b["bin"] = pd.cut(b.t_from_noun, bins, labels=bins[:-1] + 0.05)
for s, c in zip(SOURCES, ["k", "#7a5195", "#ef5675"][:len(SOURCES) - 1] + ["#2f6fb5"]):
    pr = b.groupby("bin", observed=False)[s + "_clean"].apply(
        lambda x: (x == "target").sum() / max(1, x.isin(["target", "distractor"]).sum()))
    ax.plot(pr.index.astype(float), pr.values, marker="o", ms=3, c=c, label=s)
ax.axhline(.5, c="0.6", ls="--"); ax.axvline(0, c="k", lw=1); ax.axvspan(*args.win, color="#ffe9a8", alpha=.35, lw=0)
ax.set_ylim(0, 1.02); ax.set_xlabel("time from noun onset (s)"); ax.set_ylabel("P(target | on a picture)")
ax.legend(); ax.set_title("Looks to the target over time")
plt.tight_layout(); plt.savefig(os.path.join(args.out, "timecourse.png"), dpi=110); plt.close()

fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
for axx, (key, label, valid) in zip(axs.flat, MET):
    a, b2 = wide[key][REF].astype(float), wide[key]["model"].astype(float)
    ok = a.notna() & b2.notna()
    if valid:
        ok &= wide[valid][REF].astype(bool)
    axx.scatter(a[ok], b2[ok], s=22, c="#2f6fb5")
    for k in a[ok].index:
        axx.annotate(str(k), (a[k], b2[k]), fontsize=6, xytext=(2, 2), textcoords="offset points", color="0.4")
    lo = np.nanmin([a[ok].min(), b2[ok].min()]) if ok.any() else 0
    hi = np.nanmax([a[ok].max(), b2[ok].max()]) if ok.any() else 1
    pad = (hi - lo) * .08 + 1e-6
    axx.plot([lo - pad, hi + pad], [lo - pad, hi + pad], c="0.6", ls="--", lw=1)
    r = comp[(comp.metric == key) & (comp.source == "model")].iloc[0]
    axx.set_title(f"{label}\nn={r.n_trials}, bias={r.bias:+.3f}, MAE={r.mae:.3f}", fontsize=9)
    axx.set_xlabel(f"{REF} (manual)", fontsize=8); axx.set_ylabel("model", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(args.out, "scatter.png"), dpi=110); plt.close()

print(json.dumps({k: v for k, v in agree.items() if k not in ("settings", "confusion_raw_rows_reference_cols_model")}, indent=1, default=str)[:1500])
print(comp.to_string(index=False))
