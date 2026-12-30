"""HTTP and WebSocket API behind the dashboard."""
import asyncio
import csv
import io
import ipaddress
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from utils import db, runner
from utils.callback import CLASSES, MODEL_PATH

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
# shortcut: one analysis at a time, start one server per camera when several must run together
current: runner.Run | None = None
lock = threading.Lock()


@asynccontextmanager
async def lifespan(_):
    db.init()
    yield
    if current:
        await asyncio.to_thread(current.stop)


app = FastAPI(title="Smart Traffic Analyzer", lifespan=lifespan)


def is_direct(host):
    """True for localhost and IP addresses. DNS rebinding needs a domain name, so names are refused."""
    # shortcut: names like mac.local are refused too, add an allowlist when the app runs behind a domain
    try:
        name = urlsplit(f"//{host}").hostname
        return name == "localhost" or bool(ipaddress.ip_address(name))
    except ValueError:
        return False


class SameOrigin:
    """There is no login, so pages of other sites must not reach the cameras through the user's browser."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        headers = dict(scope.get("headers", []))
        host = headers.get(b"host", b"").decode("latin-1")
        origin = headers.get(b"origin")
        if scope["type"] != "lifespan" and (
                not is_direct(host) or origin and urlsplit(origin.decode("latin-1")).netloc != host):
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("Soʻrov rad etildi. Sahifani IP manzil yoki localhost orqali oching", 403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


app.add_middleware(SameOrigin)

Name = Annotated[str, Field(min_length=1, max_length=60)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class Zone(BaseModel):
    id: Annotated[str, Field(pattern=r"^[\w-]{1,40}$")]
    name: Name
    points: Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3, max_length=40)]


class NewSource(BaseModel):
    name: Name
    uri: Annotated[str, Field(min_length=1, max_length=1000)]


class SourceChange(BaseModel):
    name: Name | None = None
    zones: Annotated[list[Zone], Field(max_length=30)] | None = None


class Start(BaseModel):
    source_id: str
    fast: bool = False


def running():
    return current if current and current.is_alive() else None


def find(source_id):
    source = db.source(source_id)
    if not source:
        raise HTTPException(404, "Kamera topilmadi")
    return source


def public(source):
    # A stream address often carries the camera's password, and the page has no use for it.
    return {k: v for k, v in source.items() if k != "uri"}


def frame_path(source_id):
    return db.DATA / "frames" / f"{source_id}.jpg"


def register(name, uri, kind):
    preview = runner.grab_preview(uri)
    if not preview:
        raise HTTPException(400, "Kamera ochilmadi. Tizim kameraga ruxsat soʻrasa, ruxsat berib, qayta urining."
                            if uri.isdigit() else
                            "Tasvir olinmadi. Manzil toʻgʻriligini va kamera yoqilganini tekshiring.")
    source_id = db.add_source(name, uri, kind)
    frame_path(source_id).write_bytes(preview)
    return public(db.source(source_id))


@app.get("/api/state")
def state():
    run = running()
    return {"sources": [public(s) for s in db.sources()], "classes": CLASSES, "model": Path(MODEL_PATH).name,
            "run": run and {"session": run.session_id, "source": run.source["id"], "state": run.state}}


@app.post("/api/sources")
def add_source(body: NewSource, request: Request):
    # Without a login, a visitor from the network must not make this computer open addresses or files of their choice.
    if request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Kamera manzilini faqat dastur ishlayotgan kompyuterdan qoʻshish mumkin")
    uri = body.uri.strip()
    if uri.isdigit() or re.match(r"(rtsps?|rtmp|https?)://", uri):
        return register(body.name, uri, "live")
    path = Path(uri).expanduser()
    if path.suffix.lower() not in VIDEO_TYPES or not path.is_file():
        raise HTTPException(400, "Bunday video fayl yoʻq. Toʻliq yoʻlni yoki rtsp:// manzilni kiriting.")
    return register(body.name, str(path.resolve()), "file")


@app.post("/api/upload")
def upload(file: UploadFile):
    name = Path(file.filename or "video")
    if name.suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, f"Bu fayl turi mos emas. Mos turlar: {', '.join(sorted(VIDEO_TYPES))}")
    head = file.file.read(12)
    file.file.seek(0)
    # A playlist renamed to .mp4 makes FFmpeg open other files, so the content must be AVI, Matroska or MP4.
    # The zero byte matters: without it "<!--free--><MPD" passes as MP4 and is read as a DASH playlist.
    if not re.match(rb"RIFF....AVI |\x1aE\xdf\xa3|\0...(ftyp|moov|mdat|wide|free|skip)", head, re.S):
        raise HTTPException(400, "Bu fayl video emas")
    path = db.DATA / "uploads" / (uuid.uuid4().hex + name.suffix.lower())
    try:
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        return register(name.stem[:60] or "Video", str(path), "file")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@app.patch("/api/sources/{source_id}")
def change_source(source_id: str, body: SourceChange):
    find(source_id)
    zones = None if body.zones is None else [z.model_dump() for z in body.zones]
    db.update_source(source_id, body.name, zones)
    run = running()
    if zones is not None and run and run.source["id"] == source_id:
        run.set_zones(zones)
    return public(find(source_id))


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: str):
    source = find(source_id)
    with lock:
        if (run := running()) and run.source["id"] == source_id:
            raise HTTPException(409, "Avval tahlilni toʻxtating")
        db.delete_source(source_id)
    frame_path(source_id).unlink(missing_ok=True)
    video = Path(source["uri"])
    if video.parent == db.DATA / "uploads":  # only our own copy, never the user's file
        video.unlink(missing_ok=True)


@app.get("/api/sources/{source_id}/frame.jpg")
def frame(source_id: str):
    find(source_id)
    return FileResponse(frame_path(source_id), headers={"Cache-Control": "no-cache"})


@app.get("/api/sources/{source_id}/sessions")
def sessions(source_id: str):
    return db.sessions(source_id)


@app.post("/api/run")
def start(body: Start):
    global current
    source = find(body.source_id)
    with lock:
        if running():
            raise HTTPException(409, "Boshqa tahlil ketmoqda. Avval uni toʻxtating.")
        current = runner.Run(source, body.fast)
        current.start()
    return {"session": current.session_id}


@app.post("/api/run/{action}")
def control(action: str):
    run = running()
    if not run:
        raise HTTPException(409, "Hozir tahlil ketmayapti")
    if action == "stop":
        run.stop()
    elif action in ("pause", "resume"):
        run.pause(action == "pause")
    else:
        raise HTTPException(404)


def known(value):
    if not value:
        raise HTTPException(404, "Tahlil topilmadi")
    return value


@app.get("/api/sessions/{session_id}")
def session(session_id: int):
    return known(db.stats(session_id))


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: int):
    with lock:
        if (run := running()) and run.session_id == session_id:
            raise HTTPException(409, "Avval tahlilni toʻxtating")
        db.delete_session(session_id)


@app.get("/api/sessions/{session_id}/export.csv")
def export(session_id: int):
    info = known(db.session(session_id))
    # Excel must not run a zone name as a formula. Where it splits cells at ";", one can also hide after that.
    names = {z["id"]: re.sub(r"^(?=\s*[=+\-@])", "'", re.sub(r"[;\t\r\n]", " ", z["name"])) for z in info["zones"]}
    out = io.StringIO()
    table = csv.writer(out)
    table.writerow(["transport_id", "tur", "zona", "kirdi_s", "chiqdi_s", "turdi_s", "vaqt"])
    for p in db.passes(session_id):
        if p["zone_id"] in names:
            # A recorded file has no wall-clock time, only its own.
            clock = datetime.fromtimestamp(info["started"] + p["enter"]).isoformat(" ", "seconds")
            table.writerow([p["track_id"], CLASSES[p["cls"]], names[p["zone_id"]], round(p["enter"], 1),
                            round(p["leave"], 1), round(p["leave"] - p["enter"], 1),
                            clock if info["kind"] == "live" else ""])
    # The byte-order mark makes Excel read the file as UTF-8.
    return Response(out.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="tahlil-{session_id}.csv"'})


@app.websocket("/ws")
async def frames(socket: WebSocket):
    """The page asks for the next frame after drawing one, so a slow browser simply gets fewer frames."""
    await socket.accept()
    sent = None
    try:
        while True:
            await socket.receive_text()
            for _ in range(300):
                newest = current and (current.session_id, current.seq)
                if newest and newest != sent:
                    break
                await asyncio.sleep(0.03)
            packet = current.packet if newest and newest != sent else b""
            sent = newest
            await socket.send_bytes(packet)
    except (WebSocketDisconnect, RuntimeError):
        pass


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "web", html=True))
