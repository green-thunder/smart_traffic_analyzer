"""Reads a source in a background thread, analyzes it and publishes frames for the browser."""
import json
import logging
import queue
import struct
import threading
import time

import cv2

from utils import db
from utils.callback import ANALYSIS_FPS, FrameAnalyzer, load_model

log = logging.getLogger("uvicorn.error")
VIEW_WIDTH = 1280
TIMEOUTS = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000]


def open_capture(uri):
    return cv2.VideoCapture(int(uri)) if uri.isdigit() else cv2.VideoCapture(uri, cv2.CAP_FFMPEG, TIMEOUTS)


def encode(frame):
    height, width = frame.shape[:2]
    if width > VIEW_WIDTH:
        frame = cv2.resize(frame, (VIEW_WIDTH, round(height * VIEW_WIDTH / width)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()


def grab_preview(uri):
    """A still of the source as JPEG, or None if it cannot be opened."""
    cap = open_capture(uri)
    try:
        ok, frame = cap.read()
        for _ in range(15 if uri.isdigit() else 0):  # a webcam starts almost black until its exposure settles
            ok, frame = cap.read()
        return encode(frame) if ok else None
    finally:
        cap.release()


class Run(threading.Thread):
    def __init__(self, source, fast):
        super().__init__(daemon=True)
        self.source, self.fast = source, fast
        self.session_id = db.add_session(source)
        self.analyzer = FrameAnalyzer(source["zones"])
        self.stopping, self.going = threading.Event(), threading.Event()
        self.going.set()
        self.state, self.progress, self.t = "loading", None, 0.0
        self.fps = None  # analyzed frames per second of a live camera
        self.jpeg, self.seq, self.packet = b"", 0, b""
        self.publish([])

    def publish(self, vehicles):
        head = json.dumps({"session": self.session_id, "source": self.source["id"], "state": self.state, "t": self.t,
                           "progress": self.progress, "fps": self.fps, "vehicles": vehicles}).encode()
        self.packet = struct.pack("<I", len(head)) + head + self.jpeg
        self.seq += 1

    def set_state(self, state):
        if state != self.state:
            self.state = state
            self.publish([])

    def set_zones(self, zones):
        self.analyzer.zones = zones
        db.set_session_zones(self.session_id, zones)

    def pause(self, paused):
        self.going.clear() if paused else self.going.set()

    def stop(self):
        self.stopping.set()
        self.going.set()
        self.join(timeout=15)

    def run(self):
        status, error, saved = "finished", None, 0.0
        try:
            load_model()
            for self.t, frame in (self.file_frames() if self.source["kind"] == "file" else self.live_frames()):
                vehicles = self.analyzer(frame, self.t)
                self.jpeg, self.state = encode(frame), "running"
                self.publish(vehicles)
                if time.monotonic() - saved >= 1:
                    self.save()
                    saved = time.monotonic()
            if self.stopping.is_set():
                status = "stopped"
        except Exception as e:
            log.exception("analysis failed")
            status, error = "failed", str(e)
        try:
            self.save()
        finally:
            db.finish(self.session_id, status, error)
            self.set_state(status)

    def save(self):
        db.save(self.session_id, self.t, self.analyzer.take_passes(self.t), self.analyzer.heat.tolist())

    def file_frames(self):
        cap = open_capture(self.source["uri"])
        try:
            if not cap.isOpened():
                raise RuntimeError("Video fayl ochilmadi")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 240 else 25
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            stride = max(1, round(fps / ANALYSIS_FPS))
            started, index = time.monotonic(), 0
            while cap.grab():
                if index % stride == 0:
                    if not self.going.is_set():
                        self.set_state("paused")
                        self.going.wait()
                    t = index / fps
                    ahead = started + t - time.monotonic()
                    if ahead > 0 and not self.fast:
                        self.stopping.wait(ahead)
                    else:
                        started -= ahead  # running late: do not rush to catch up afterwards
                    if self.stopping.is_set():
                        return
                    ok, frame = cap.retrieve()
                    if not ok:
                        return
                    self.progress = min(index / total, 1) if total > 0 else None
                    yield t, frame
                index += 1
            self.progress = 1
        finally:
            cap.release()

    def live_frames(self):
        """Newest frame only: a slow detector must not fall behind the camera."""
        newest = queue.Queue(maxsize=1)

        def read():
            while not self.stopping.is_set():
                cap = open_capture(self.source["uri"])
                while not self.stopping.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    try:
                        newest.get_nowait()
                    except queue.Empty:
                        pass
                    newest.put((time.monotonic(), frame))
                cap.release()
                self.stopping.wait(3)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        started, last = time.monotonic(), float("-inf")
        while not self.stopping.is_set():
            try:
                taken, frame = newest.get(timeout=1)
            except queue.Empty:
                if time.monotonic() - max(last, started) > 5:
                    self.set_state("reconnecting")
                continue
            if taken - last >= 1 / ANALYSIS_FPS:
                rate = 1 / (taken - last)
                self.fps = round(rate if self.fps is None else .9 * self.fps + .1 * rate, 1) if rate else None
                last = taken
                yield taken - started, frame
        reader.join(timeout=10)
