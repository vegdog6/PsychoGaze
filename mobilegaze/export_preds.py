"""
Run a MobileGaze model on a recorded session video and save the per-frame gaze angles to a csv
(input for psychometrics.py). Run from the gaze-estimation folder (uses config.py and utils/).

Usage:
  python export_preds.py --model resnet50 --weight weights/resnet50.pt --session sessions/p01
Output:
  sessions/p01/preds_resnet50.csv
    frame, yaw, pitch           gaze angles in degrees (yaw = horizontal, pitch = vertical); empty if no face
    face_cx, face_cy, face_w    face box center and width in pixels (head movement; optional head compensation)
"""
import argparse, csv, os
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms

import uniface
from config import data_config
from utils.helpers import get_model

p = argparse.ArgumentParser()
p.add_argument("--model", default="resnet50")
p.add_argument("--weight", required=True)
p.add_argument("--session", required=True)
p.add_argument("--dataset", default="gaze360")
args = p.parse_args()

# ---------- device: Apple-silicon GPU (mps) if available, otherwise CPU ----------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ---------- angle bins (the model classifies each angle into bins) ----------
cfg = data_config[args.dataset]
bins, binwidth, angle = cfg["bins"], cfg["binwidth"], cfg["angle"]
idx = torch.arange(bins, device=device, dtype=torch.float32)

# ---------- model ----------
try:
    model = get_model(args.model, bins, inference_mode=True)
except TypeError:
    model = get_model(args.model, bins)
model.load_state_dict(torch.load(args.weight, map_location="cpu"))
model.to(device).eval()

face_detector = uniface.RetinaFace()

tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(448),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def biggest_face(frame):
    """Largest face in the frame (the participant) as x1, y1, x2, y2, or None."""
    out = face_detector.detect(frame)
    if isinstance(out, tuple):                   # older uniface: (bboxes, keypoints)
        boxes = out[0]
    else:                                        # newer uniface: list of face objects or dicts
        boxes = [f["bbox"] if isinstance(f, dict) else f.bbox for f in out]
    if boxes is None or len(boxes) == 0:
        return None
    boxes = [list(map(int, b[:4])) for b in boxes]
    box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return box if box[2] - box[0] > 10 and box[3] - box[1] > 10 else None   # ignore tiny / empty boxes


def to_degrees(logits):
    """Expected angle under the softmax distribution over bins."""
    return (torch.sum(F.softmax(logits, dim=1) * idx, dim=1) * binwidth - angle).item()


video = os.path.join(args.session, "video.mp4")
cap = cv2.VideoCapture(video)
assert cap.isOpened(), f"Cannot open {video} (a recording that was killed mid-way can be corrupted)"
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
rows, n = [], 0
with torch.no_grad():
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box = biggest_face(frame)
        if box is None:
            rows.append([n, "", "", "", "", ""])  # no face: keep the row, leave values empty
        else:
            x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), box[2], box[3]
            face = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            yaw, pitch = model(tf(face).unsqueeze(0).to(device))   # model output order is (yaw, pitch)
            rows.append([n, round(to_degrees(yaw), 3), round(to_degrees(pitch), 3),
                         (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1])
        n += 1
        if n % 300 == 0:
            print(f"  {n}/{total} frames")
cap.release()

out = os.path.join(args.session, f"preds_{args.model}.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "yaw", "pitch", "face_cx", "face_cy", "face_w"])
    w.writerows(rows)
missing = sum(1 for r in rows if r[1] == "")
print(f"Done: {n} frames, {missing} without a detected face, saved to {out}")
