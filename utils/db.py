"""SQLite storage. Every number in the UI, live or past, is derived from the `passes` table."""
import json
import os
import sqlite3
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

DATA = Path(os.getenv("TRAFFIC_DATA", Path(__file__).parent.parent / "data"))

SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY, name TEXT, uri TEXT, kind TEXT, zones TEXT, created REAL);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT REFERENCES sources ON DELETE CASCADE,
    zones TEXT, started REAL, duration REAL DEFAULT 0, status TEXT DEFAULT 'running', error TEXT, heat TEXT);
CREATE TABLE IF NOT EXISTS passes (
    session_id INTEGER REFERENCES sessions ON DELETE CASCADE, track_id INTEGER, zone_id TEXT,
    cls INTEGER, enter REAL, leave REAL, PRIMARY KEY (session_id, track_id, zone_id)) WITHOUT ROWID;
"""

# HCM level of service for signalized intersections: control delay, seconds per vehicle.
LOS = [(10, "A"), (20, "B"), (35, "C"), (55, "D"), (80, "E")]
STEPS = [5, 10, 30, 60, 300, 900, 3600, 21600, 86400]


@contextmanager
def connect():
    con = sqlite3.connect(DATA / "traffic.db", timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def init():
    for folder in ("uploads", "frames"):
        (DATA / folder).mkdir(parents=True, exist_ok=True)
    with connect() as con:
        con.executescript(SCHEMA)
        # A session still "running" at startup was cut off by a crash or a kill.
        con.execute("UPDATE sessions SET status = 'stopped' WHERE status = 'running'")


def _source(row):
    return {**dict(row), "zones": json.loads(row["zones"])} if row else None


def sources():
    with connect() as con:
        return [_source(r) for r in con.execute("SELECT * FROM sources ORDER BY created")]


def source(source_id):
    with connect() as con:
        return _source(con.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone())


def add_source(name, uri, kind):
    source_id = uuid.uuid4().hex[:12]
    with connect() as con:
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, '[]', ?)", (source_id, name, uri, kind, time.time()))
    return source_id


def update_source(source_id, name=None, zones=None):
    with connect() as con:
        if name is not None:
            con.execute("UPDATE sources SET name = ? WHERE id = ?", (name, source_id))
        if zones is not None:
            con.execute("UPDATE sources SET zones = ? WHERE id = ?", (json.dumps(zones), source_id))


def delete_source(source_id):
    with connect() as con:
        con.execute("DELETE FROM sources WHERE id = ?", (source_id,))


def sessions(source_id):
    with connect() as con:
        return [dict(r) for r in con.execute(
            """SELECT s.id, s.started, s.duration, s.status, s.error, COUNT(DISTINCT p.track_id) AS total
               FROM sessions s LEFT JOIN passes p ON p.session_id = s.id
               WHERE s.source_id = ? GROUP BY s.id ORDER BY s.id DESC LIMIT 100""", (source_id,))]


def add_session(source):
    with connect() as con:
        return con.execute("INSERT INTO sessions (source_id, zones, started) VALUES (?, ?, ?)",
                           (source["id"], json.dumps(source["zones"]), time.time())).lastrowid


def set_session_zones(session_id, zones):
    with connect() as con:
        con.execute("UPDATE sessions SET zones = ? WHERE id = ?", (json.dumps(zones), session_id))


def save(session_id, duration, passes, heat):
    with connect() as con:
        con.executemany(
            """INSERT INTO passes VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT DO UPDATE SET cls = excluded.cls, leave = excluded.leave""",
            [(session_id, *p) for p in passes])
        con.execute("UPDATE sessions SET duration = ?, heat = ? WHERE id = ?",
                    (duration, json.dumps(heat), session_id))


def finish(session_id, status, error=None):
    with connect() as con:
        con.execute("UPDATE sessions SET status = ?, error = ? WHERE id = ?", (status, error, session_id))


def delete_session(session_id):
    with connect() as con:
        con.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


def passes(session_id):
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT * FROM passes WHERE session_id = ? ORDER BY enter", (session_id,))]


def session(session_id):
    with connect() as con:
        row = con.execute("""SELECT s.*, c.kind, c.name AS source_name FROM sessions s
                             JOIN sources c ON c.id = s.source_id WHERE s.id = ?""", (session_id,)).fetchone()
    return {**dict(row), "zones": json.loads(row["zones"]), "heat": json.loads(row["heat"] or "[]")} if row else None


def stats(session_id):
    """Counts per zone, class and time step, and the origin-destination flows between zones."""
    s = session(session_id)
    if not s:
        return None
    # Passes of a zone deleted mid-session stay stored but leave the statistics.
    args = {"sid": session_id, "zones": json.dumps([z["id"] for z in s["zones"]])}
    kept = "SELECT * FROM passes WHERE session_id = :sid AND zone_id IN (SELECT value FROM json_each(:zones))"
    step = next((x for x in STEPS if s["duration"] <= 40 * x), STEPS[-1])
    with connect() as con:
        per_zone = con.execute(
            f"""SELECT zone_id, cls, COUNT(*) AS n, SUM(leave - enter) AS dwell, SUM(leave >= :now) AS inside
                FROM ({kept}) GROUP BY zone_id, cls""", {**args, "now": s["duration"] - 1}).fetchall()
        # A vehicle is one trip: from the first zone it entered to the last one.
        trips = con.execute(
            f"""SELECT origin, dest, cls, CAST(seen / :step AS INTEGER) AS slot, COUNT(*) AS n FROM (
                    SELECT DISTINCT track_id, FIRST_VALUE(zone_id) OVER w AS origin, LAST_VALUE(zone_id) OVER w AS dest,
                           LAST_VALUE(cls) OVER w AS cls, FIRST_VALUE(enter) OVER w AS seen
                    FROM ({kept}) WINDOW w AS (PARTITION BY track_id ORDER BY enter, zone_id
                         ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING))
                GROUP BY origin, dest, cls, slot""", {**args, "step": step}).fetchall()
        feed = [dict(r) for r in con.execute(f"{kept} ORDER BY enter DESC LIMIT 12", args)]

    zones = {z["id"]: {**z, "count": 0, "inside": 0, "dwell": 0} for z in s["zones"]}
    for r in per_zone:
        z = zones[r["zone_id"]]
        z["count"] += r["n"]
        z["dwell"] += r["dwell"]
        z["inside"] += r["inside"] if s["status"] == "running" else 0
    for z in zones.values():
        z["dwell"] = z["dwell"] / z["count"] if z["count"] else None
        # Less than a minute of traffic says nothing about an hourly rate or a level of service.
        enough = z["count"] and s["duration"] >= 60
        z["per_hour"] = round(z["count"] * 3600 / s["duration"]) if enough else None
        # shortcut: time inside the zone stands in for control delay, calibrate per site before publishing LOS
        z["los"] = next((g for limit, g in LOS if z["dwell"] <= limit), "F") if enough else None

    classes, flows, series = Counter(), Counter(), defaultdict(Counter)
    for r in trips:
        classes[r["cls"]] += r["n"]
        series[r["slot"]][r["cls"]] += r["n"]
        if r["origin"] != r["dest"]:
            flows[r["origin"], r["dest"]] += r["n"]
    slots = int(s["duration"] // step) + 1 if s["duration"] else 0
    return {
        **{k: s[k] for k in ("id", "source_id", "source_name", "kind", "started", "duration", "status", "error", "heat")},
        "zones": list(zones.values()), "classes": classes, "total": sum(classes.values()),
        "flows": [{"from": a, "to": b, "n": n} for (a, b), n in flows.most_common()],
        "step": step, "series": [series[i] for i in range(slots)], "feed": feed,
    }
