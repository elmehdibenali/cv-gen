"""Détection et suivi de visages dans une vidéo (OpenCV, CPU).

Pipeline :
  1. Prétraitement  : égalisation d'histogramme (canal luminance) de chaque frame
  2. Détection      : Haar Cascade ou DNN SSD ResNet-10
  3. Initialisation : un tracker KCF / CSRT par visage détecté
  4. Inférence      : suivi image par image + trajectoire de chaque visage

Le détecteur tourne toutes les `--detect-every` frames pour (ré)initialiser
les trackers ; entre-temps seuls les trackers (rapides) sont exécutés.
"""
import argparse
import csv
import pathlib
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

MODEL_DIR = pathlib.Path(__file__).parent / "models"


# ----------------------------------------------------------------- 1. prétraitement
def preprocess(frame):
    """Égalisation d'histogramme sur la luminance (YCrCb) -> (BGR égalisé, gris égalisé)."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), ycrcb[:, :, 0]


# ----------------------------------------------------------------- 2. détection
class HaarDetector:
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            sys.exit(f"Cascade introuvable : {path}")

    def detect(self, bgr, gray):
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        return [tuple(int(v) for v in b) for b in boxes]


class DnnDetector:
    def __init__(self, conf=0.6):
        proto = MODEL_DIR / "deploy.prototxt"
        weights = MODEL_DIR / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
        if not (proto.exists() and weights.exists()):
            sys.exit("Modèle DNN absent : lancez `python download_dnn_model.py`")
        self.net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        self.conf = conf

    def detect(self, bgr, gray):
        h, w = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        out = self.net.forward()[0, 0]
        boxes = []
        for det in out:
            if det[2] < self.conf:
                continue
            x1, y1, x2, y2 = det[3:7] * np.array([w, h, w, h])
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            x2, y2 = min(int(x2), w - 1), min(int(y2), h - 1)
            if x2 - x1 > 10 and y2 - y1 > 10:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes


# ----------------------------------------------------------------- 3. tracking
def make_tracker(name):
    legacy = getattr(cv2, "legacy", None)
    for ns in (cv2, legacy):
        fn = getattr(ns, f"Tracker{name}_create", None) if ns else None
        if fn:
            return fn()
    sys.exit(f"Tracker {name} indisponible : installez opencv-contrib-python")


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    id: int
    box: tuple
    tracker: object
    path: list = field(default_factory=list)
    misses: int = 0

    def record(self, frame_idx):
        x, y, w, h = self.box
        self.path.append((frame_idx, x + w // 2, y + h // 2))


class FaceTracker:
    def __init__(self, detector, tracker_name="KCF", detect_every=10,
                 iou_thr=0.3, max_misses=3):
        self.detector, self.tracker_name = detector, tracker_name
        self.detect_every, self.iou_thr, self.max_misses = detect_every, iou_thr, max_misses
        self.tracks, self.finished, self.next_id = [], [], 0

    def _new_track(self, frame, box):
        t = make_tracker(self.tracker_name)
        t.init(frame, box)
        self.tracks.append(Track(self.next_id, box, t))
        self.next_id += 1

    def update(self, idx, bgr, gray):
        # a) avancer chaque tracker
        for tr in self.tracks[:]:
            ok, box = tr.tracker.update(bgr)
            if ok:
                tr.box = tuple(int(v) for v in box)
                tr.record(idx)
            else:
                self.tracks.remove(tr)
                self.finished.append(tr)

        # b) détection périodique : recaler / créer / retirer des tracks
        if idx % self.detect_every == 0:
            dets = self.detector.detect(bgr, gray)
            unmatched = list(range(len(dets)))
            for tr in self.tracks[:]:
                best = max(unmatched, key=lambda i: iou(tr.box, dets[i]), default=None)
                if best is not None and iou(tr.box, dets[best]) >= self.iou_thr:
                    unmatched.remove(best)
                    tr.misses = 0
                    tr.box = dets[best]                 # ré-initialisation = anti-dérive
                    tr.tracker = make_tracker(self.tracker_name)
                    tr.tracker.init(bgr, dets[best])
                else:
                    tr.misses += 1
                    if tr.misses > self.max_misses:      # visage disparu
                        self.tracks.remove(tr)
                        self.finished.append(tr)
            for i in unmatched:
                self._new_track(bgr, dets[i])
                self.tracks[-1].record(idx)
        return self.tracks

    def all_tracks(self):
        return self.finished + self.tracks


# ----------------------------------------------------------------- 4. affichage / sortie
def color(i):
    rng = np.random.RandomState(i * 7 + 3)
    return tuple(int(c) for c in rng.randint(60, 255, 3))


def draw(frame, tracks, fps):
    for tr in tracks:
        x, y, w, h = tr.box
        c = color(tr.id)
        cv2.rectangle(frame, (x, y), (x + w, y + h), c, 2)
        cv2.putText(frame, f"ID {tr.id}", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        pts = np.array([(px, py) for _, px, py in tr.path[-60:]], np.int32)
        if len(pts) > 1:
            cv2.polylines(frame, [pts], False, c, 2)
    cv2.putText(frame, f"{fps:.1f} FPS", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="vidéo d'entrée, ou 0 pour la webcam")
    p.add_argument("-o", "--output", default="output.mp4")
    p.add_argument("--csv", default="trajectories.csv")
    p.add_argument("--detector", choices=["haar", "dnn"], default="haar")
    p.add_argument("--tracker", choices=["KCF", "CSRT"], default="KCF")
    p.add_argument("--detect-every", type=int, default=10)
    p.add_argument("--no-equalize", action="store_true", help="désactive l'égalisation")
    p.add_argument("--show", action="store_true", help="affichage temps réel (GUI)")
    a = p.parse_args()

    cap = cv2.VideoCapture(int(a.video) if a.video.isdigit() else a.video)
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir {a.video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size)

    detector = HaarDetector() if a.detector == "haar" else DnnDetector()
    ft = FaceTracker(detector, a.tracker, a.detect_every)

    idx, fps = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = cv2.getTickCount()
        if a.no_equalize:
            proc, gray = frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            proc, gray = preprocess(frame)
        tracks = ft.update(idx, proc, gray)
        dt = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt

        draw(frame, tracks, fps)          # on dessine sur l'image originale
        writer.write(frame)
        if a.show:
            cv2.imshow("faces", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        idx += 1

    cap.release()
    writer.release()
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["face_id", "frame", "cx", "cy"])
        for tr in ft.all_tracks():
            for fr, cx, cy in tr.path:
                w.writerow([tr.id, fr, cx, cy])
    print(f"{idx} frames, {ft.next_id} visage(s) suivi(s) -> {a.output}, {a.csv}")


if __name__ == "__main__":
    main()
