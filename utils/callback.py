"""Per-frame logic: detect vehicles, track them, and note which zone each one passes."""
import os
from collections import Counter
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

# COCO ids kept from the model.
CLASSES = {2: "Avtomobil", 3: "Mototsikl", 5: "Avtobus", 6: "Poyezd", 7: "Yuk mashinasi"}
ANALYSIS_FPS = 10
FORGET_AFTER = 60  # seconds a vehicle is remembered after it was last seen
HEAT_W, HEAT_H = 64, 36

_trained = Path(__file__).parent.parent / "model" / "vehicles.pt"
MODEL_PATH = os.getenv("MODEL_PATH") or (str(_trained) if _trained.exists() else "yolov8n.pt")


@cache
def load_model():
    from ultralytics import YOLO  # slow import: keep it out of server start-up
    return YOLO(MODEL_PATH)


class FrameAnalyzer:
    """`zones` are dicts with an `id` and `points`, polygon corners as fractions of the frame size."""

    def __init__(self, zones):
        self.zones = zones
        # At 10 fps a vehicle moves further between frames than ByteTrack's defaults expect, so less overlap is asked.
        self.tracker = sv.ByteTrack(frame_rate=ANALYSIS_FPS, lost_track_buffer=60, minimum_matching_threshold=.9)
        self.votes = {}   # track id -> Counter of detected classes
        self.seen = {}    # track id -> last time seen
        self.visits = {}  # (track id, zone id) -> [enter, left]
        self.heat = np.zeros((HEAT_H, HEAT_W), int)

    def __call__(self, frame, t):
        """Returns [track id, class, x1, y1, x2, y2] per vehicle, coordinates as fractions of the frame."""
        # ByteTrack uses the weak detections (0.1 to 0.25) to follow a partly hidden vehicle, never to start a new one.
        result = load_model()(frame, conf=.1, agnostic_nms=True, classes=list(CLASSES), verbose=False)[0]
        found = self.tracker.update_with_detections(sv.Detections.from_ultralytics(result))
        height, width = frame.shape[:2]
        boxes = found.xyxy / [width, height, width, height]
        return self.count(t, [(int(i), int(c), *map(float, b))
                              for i, c, b in zip(found.tracker_id, found.class_id, boxes)])

    def count(self, t, vehicles):
        polygons = [(z["id"], np.array(z["points"], np.float32)) for z in self.zones]
        out = []
        for track, cls, x1, y1, x2, y2 in vehicles:
            # The detector flips between car and truck from frame to frame: the majority decides.
            votes = self.votes.setdefault(track, Counter())
            votes[cls] += 1
            self.seen[track] = t
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            self.heat[min(max(int(y * HEAT_H), 0), HEAT_H - 1), min(max(int(x * HEAT_W), 0), HEAT_W - 1)] += 1
            for zone, polygon in polygons:
                if cv2.pointPolygonTest(polygon, (x, y), False) >= 0:
                    self.visits.setdefault((track, zone), [t, t])[1] = t
            out.append([track, votes.most_common(1)[0][0], *(round(v, 4) for v in (x1, y1, x2, y2))])
        return out

    def take_passes(self, t):
        """(track, zone, class, enter, left) for recent vehicles; those long gone are forgotten."""
        rows = [(track, zone, self.votes[track].most_common(1)[0][0], *times)
                for (track, zone), times in self.visits.items()]
        gone = {track for track, last in self.seen.items() if t - last > FORGET_AFTER}
        for track in gone:
            del self.seen[track], self.votes[track]
        self.visits = {k: v for k, v in self.visits.items() if k[0] not in gone}
        return rows
