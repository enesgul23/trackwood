"""Track floating wood in the flume videos.

    python track.py                                       every video in videos/
    python track.py videos/1060.MP4 --detector yolo11m    one video, second detector

Written to output/ for every video: the video with the tracks and the running counts at the lines L1 and L2, and a
CSV file of the tracks (track, frame, x, y in px).
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
SIZE = 896             # input size of both detectors (px)
MIN_SCORE = 0.25       # lowest detection score
NMS_IOU = 0.6          # duplicate boxes above this overlap are removed
GATE_IOU = 0.3         # lowest overlap between a predicted and a detected box
MIN_UPDATES = 3        # updates that confirm a track
MAX_LOST_S = 2.0       # time for which a lost track is kept (s)
LINES = {"L1": 0.20, "L2": 0.80}        # counting lines (share of the frame width)
# water surface between the glass walls, y = a x + b (px); boxes centered outside are reflections in the glass
TOP = (-0.014067388523391785, 707.8907017543859)
BOTTOM = (-0.0011829769736839797, 1757.442631578947)


# ---------------------------------------------------------------- detection
def load_detector(name):
    """Return a function that maps a frame to boxes (x1, y1, x2, y2) and scores."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{name} on {device}")
    if name == "rfdetr":
        from rfdetr import RFDETRBase
        model = RFDETRBase(pretrain_weights=str(HERE / "weights" / "rfdetr_base_896_best.pt"), resolution=SIZE, device=device)

        def detect(frame):
            d = model.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=0.05)
            return np.asarray(d.xyxy, np.float32).reshape(-1, 4), np.asarray(d.confidence, np.float32)
    else:
        from ultralytics import YOLO
        model = YOLO(str(HERE / "weights" / "yolo11m_random_best.pt"))

        def detect(frame):
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            b = model.predict(small, conf=0.05, iou=NMS_IOU, imgsz=SIZE, device=device, verbose=False)[0].boxes
            return b.xyxy.cpu().numpy() * np.array([w, h, w, h], np.float32) / SIZE, b.conf.cpu().numpy()
    return detect


def iou(a, b):
    """Intersection over union of every box in a with every box in b."""
    w = np.minimum(a[:, 2, None], b[:, 2]) - np.maximum(a[:, 0, None], b[:, 0])
    h = np.minimum(a[:, 3, None], b[:, 3]) - np.maximum(a[:, 1, None], b[:, 1])
    inter = np.maximum(0, w) * np.maximum(0, h)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (area(a)[:, None] + area(b) - inter + 1e-6)


def clean(boxes, scores):
    """Keep boxes with a sufficient score on the water surface and remove duplicates."""
    x, y = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    ok = (scores >= MIN_SCORE) & (y >= np.polyval(TOP, x)) & (y <= np.polyval(BOTTOM, x))
    boxes = boxes[ok][np.argsort(-scores[ok], kind="stable")]
    kept = []
    while len(boxes):
        kept.append(boxes[0])
        boxes = boxes[1:][iou(boxes[:1], boxes[1:])[0] <= NMS_IOU]
    return np.array(kept).reshape(-1, 4).astype(int)


# ---------------------------------------------------------------- tracking and counting
class Track:
    """One piece of wood: Kalman filter with constant velocity on box center, area and aspect ratio."""

    def __init__(self, number, box, frame):
        self.number, self.lost, self.points, self.side, self.crossed = number, 0, [], {}, set()
        k = self.k = KalmanFilter(dim_x=7, dim_z=4)
        k.F = np.eye(7)
        k.F[0, 4] = k.F[1, 5] = k.F[2, 6] = 1
        k.H = np.eye(4, 7)
        k.R *= 10
        k.Q *= 0.01
        k.P *= 10
        k.P[4:, 4:] *= 1000
        k.x[:4] = self.measure(box)
        self.record(frame)

    @staticmethod
    def measure(box):
        w, h = box[2] - box[0], box[3] - box[1]
        return np.array([[box[0] + w / 2], [box[1] + h / 2], [w * h], [w / (h + 1e-6)]], float)

    def predict(self):
        self.k.predict()
        self.lost += 1
        x, y, area, ratio = self.k.x[:4, 0]
        w = math.sqrt(max(area, 1e-6) * max(ratio, 1e-6))
        h = max(area, 1e-6) / w
        return [int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)]

    def update(self, box, frame):
        self.k.update(self.measure(box))
        self.lost = 0
        self.record(frame)

    def record(self, frame):
        self.points.append((frame, float(self.k.x[0, 0]), float(self.k.x[1, 0])))

    def check(self, line, x_line):
        """A crossing is a change of side; centers within 1 px of the line have no side."""
        d = self.points[-1][1] - x_line
        if abs(d) >= 1:
            if self.side.setdefault(line, d > 0) != (d > 0):
                self.crossed.add(line)
            self.side[line] = d > 0


class Tracker:
    def __init__(self, width, fps):
        self.lines = {name: int(width * share) for name, share in LINES.items()}
        self.max_lost, self.frame, self.tracks, self.active = int(fps * MAX_LOST_S), -1, [], []

    def update(self, boxes):
        """Match the boxes of the next frame to the tracks (Hungarian method on the overlap)."""
        self.frame += 1
        free = set(range(len(boxes)))
        if self.active:
            predicted = np.array([t.predict() for t in self.active])
            if len(boxes):
                overlap = iou(predicted, boxes)
                for i, j in zip(*linear_sum_assignment(1 - overlap)):
                    if overlap[i, j] > GATE_IOU:
                        self.active[i].update(boxes[j], self.frame)
                        free.discard(j)
        for j in sorted(free):
            self.active.append(Track(len(self.tracks) + 1, boxes[j], self.frame))
            self.tracks.append(self.active[-1])
        self.active = [t for t in self.active if t.lost <= self.max_lost]
        for t in self.active:
            if t.lost == 0:
                for name, x in self.lines.items():
                    t.check(name, x)

    def confirmed(self):
        return [t for t in self.tracks if len(t.points) >= MIN_UPDATES]

    def counts(self):
        return {name: sum(name in t.crossed for t in self.confirmed()) for name in self.lines}


# ---------------------------------------------------------------- output
def draw(frame, tracker, width=1280):
    s = width / frame.shape[1]
    img = cv2.resize(frame, (width, round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    for name, n in tracker.counts().items():
        x = int(tracker.lines[name] * s)
        cv2.line(img, (x, 0), (x, img.shape[0]), (255, 255, 255), 1)
        cv2.putText(img, f"{name}: {n}", (x + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for t in tracker.active:
        if t.lost == 0 and len(t.points) >= MIN_UPDATES:
            color = [int(c) for c in np.random.default_rng(t.number).integers(60, 256, 3)]
            trail = (np.array(t.points[-60:])[:, 1:] * s).astype(np.int32)
            cv2.polylines(img, [trail], False, color, 2)
            cv2.circle(img, [int(v) for v in trail[-1]], 4, color, -1)
    return img


def process(video, detect, name, max_frames):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = min(total, max_frames or total)
    tracker = Tracker(cap.get(cv2.CAP_PROP_FRAME_WIDTH), fps)
    out = HERE / "output" / f"{video.stem}_{name}"
    out.parent.mkdir(exist_ok=True)
    writer = None
    while tracker.frame + 1 < total:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(clean(*detect(frame)))
        img = draw(frame, tracker)
        if writer is None:
            writer = cv2.VideoWriter(f"{out}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, img.shape[1::-1])
        writer.write(img)
        if tracker.frame % 50 == 0:
            print(f"\r{video.name}  frame {tracker.frame}/{total}  {tracker.counts()}", end="", flush=True)
    cap.release()
    writer.release()
    with open(f"{out}_tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track", "frame", "x_px", "y_px"])
        w.writerows([t.number, k, round(x, 1), round(y, 1)] for t in tracker.confirmed() for k, x, y in t.points)
    print(f"\r{video.name}  {tracker.frame + 1} frames  pieces counted {tracker.counts()}  ->  {out}.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", type=Path, nargs="*", help="default: every video in videos/")
    ap.add_argument("--detector", choices=["rfdetr", "yolo11m"], default="rfdetr")
    ap.add_argument("--frames", type=int, default=0, help="stop after this number of frames")
    args = ap.parse_args()
    videos = args.videos or sorted(p for p in (HERE / "videos").glob("*") if p.suffix.lower() == ".mp4")
    if not videos:
        raise SystemExit("no video found; unpack videos.zip into videos/")
    detect = load_detector(args.detector)
    for v in videos:
        process(v, detect, args.detector, args.frames)
