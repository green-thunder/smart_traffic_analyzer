import os
import tempfile

os.environ["TRAFFIC_DATA"] = tempfile.mkdtemp()

import cv2
import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from utils import db
from utils.api import app
from utils.callback import FrameAnalyzer

CAR, TRUCK = 2, 7
WEST = {"id": "w", "name": "G'arb", "points": [[0, 0], [.3, 0], [.3, 1], [0, 1]]}
EAST = {"id": "e", "name": "Sharq", "points": [[.7, 0], [1, 0], [1, 1], [.7, 1]]}


@pytest.fixture
def client():
    with TestClient(app, "http://127.0.0.1", client=("127.0.0.1", 50000)) as c:
        yield c


def at(track, x, cls=CAR):
    return (track, cls, x - .05, .45, x + .05, .55)


def analyze(source_id, frames):
    """Runs hand-made tracks through counting and storage. `frames` is a list of (time, vehicles)."""
    source = db.source(source_id)
    sid, analyzer = db.add_session(source), FrameAnalyzer(source["zones"])
    for t, vehicles in frames:
        analyzer.count(t, vehicles)
        db.save(sid, t, analyzer.take_passes(t), analyzer.heat.tolist())
    db.finish(sid, "finished")
    return sid


def test_counts_flows_and_dwell(client):
    source = db.add_source("Test", "0", "live")
    db.update_source(source, zones=[WEST, EAST])
    sid = analyze(source, [
        (0, [at(1, .1)]),
        (4, [at(1, .2, TRUCK), at(2, .9)]),   # one misread class does not change vehicle 1
        (6, [at(1, .5), at(2, .9)]),
        (8, [at(1, .8), at(2, .5)]),
        (9, [at(1, .5)]),
        (90, [at(1, .8), at(3, .5)]),         # vehicle 1 returns: still one vehicle in the zone
    ])
    s = db.stats(sid)
    west, east = s["zones"]
    assert (west["count"], east["count"], s["total"]) == (1, 2, 2)
    assert s["classes"] == {CAR: 2}
    assert s["flows"] == [{"from": "w", "to": "e", "n": 1}]
    assert west["dwell"] == 4 and west["los"] == "A"
    assert east["per_hour"] == 80
    assert sum(sum(x.values()) for x in s["series"]) == 2


def test_deleted_zone_leaves_statistics(client):
    source = db.add_source("Test", "0", "live")
    db.update_source(source, zones=[WEST, EAST])
    sid = analyze(source, [(0, [at(1, .1)]), (5, [at(1, .9)])])
    db.set_session_zones(sid, [WEST])
    s = db.stats(sid)
    assert s["total"] == 1 and s["flows"] == []


def test_source_lifecycle(client):
    path = os.path.join(os.environ["TRAFFIC_DATA"], "clip.avi")
    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
    for _ in range(5):
        video.write(np.zeros((90, 160, 3), np.uint8))
    video.release()

    assert client.post("/api/sources", json={"name": "x", "uri": "/yoq.mp4"}).status_code == 400
    with open(path, "rb") as f:
        source = client.post("/api/upload", files={"file": ("Chorraha.avi", f)}).json()
    assert source["name"] == "Chorraha" and source["kind"] == "file"
    for fake in (b"#EXTM3U\n/etc/hosts", b"<!--free--><MPD/>", b"RIFF<MPD/>    "):
        assert client.post("/api/upload", files={"file": ("a.mp4", fake)}).json()["detail"] == "Bu fayl video emas"
    url = f"/api/sources/{source['id']}"
    assert client.get(f"{url}/frame.jpg").content[:2] == b"\xff\xd8"
    assert client.patch(url, json={"zones": [{**WEST, "points": [[0, 0], [2, 0], [1, 1]]}]}).status_code == 422
    assert client.patch(url, json={"zones": [WEST]}).json()["zones"][0]["name"] == "G'arb"

    sid = analyze(source["id"], [(0, [at(1, .1)]), (2, [at(1, .1)])])
    assert "1,Avtomobil,G'arb,0.0,2.0,2.0," in client.get(f"/api/sessions/{sid}/export.csv").text
    assert client.get(f"{url}/sessions").json()[0]["total"] == 1
    client.patch(url, json={"zones": [{**WEST, "name": "=1;=2"}]})
    formula = analyze(source["id"], [(0, [at(1, .1)]), (2, [at(1, .1)])])
    assert ",'=1 =2," in client.get(f"/api/sessions/{formula}/export.csv").text

    client.delete(url)
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert not list((db.DATA / "uploads").iterdir()) and os.path.exists(path)


def test_other_sites_and_passwords_are_kept_out(client):
    for uri in ("rtsp://admin:sir@10.0.0.5/1", "rtsp://admin:p@sir@10.0.0.5/1", "http://10.0.0.5/v?password=sir"):
        source = db.add_source("IP", uri, "live")
        assert "sir" not in client.get("/api/state").text
        assert "sir" not in client.patch(f"/api/sources/{source}", json={"name": "Kamera"}).text
    visitor = TestClient(app, "http://192.168.1.20:8000", client=("192.168.1.50", 50000))
    assert visitor.get("/api/state").status_code == 200
    assert visitor.post("/api/sources", json={"name": "x", "uri": "http://127.0.0.1:1/"}).status_code == 403
    with client.websocket_connect("ws://127.0.0.1/ws"):
        pass
    rebound = {"origin": "http://evil.example", "host": "evil.example"}
    for evil in ({"origin": "https://evil.example"}, rebound, {"host": "evil.example"}, {"host": "[bad"}):
        assert client.post("/api/run/stop", headers=evil).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("ws://127.0.0.1/ws", headers=evil):
                pass
