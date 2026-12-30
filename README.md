# Smart Traffic Analyzer

Turns road video into traffic data: how many vehicles passed, of which type, how long they waited, and **which way they turned**. It runs on your own computer, in the browser, on video files, IP cameras and webcams.

Built in collaboration with Tashkent State University of Railway Engineering to turn raw camera video into traffic data for transport planning. The interface is in Uzbek.

![Dashboard](docs/dashboard.jpg)

## What it does

- **Zones drawn in the browser.** Click the corners on the picture, name the zone, drag a corner to correct it. No coordinates in code.
- **Counts by vehicle type** for every zone: cars, motorcycles, buses, trains, trucks. Each vehicle is counted once per zone.
- **Origin-destination matrix.** With zones on the entries and exits of a junction it becomes a turning-movement count. The flows are also drawn as arrows on the picture.
- **Per zone:** vehicles inside now, hourly rate, average time spent, and an approximate level of service (A to F).
- **Layers** on the live picture: vehicles, trails, zones, flows, density.
- **History** of every analysis, CSV export for Excel, and a printable report.

## Setup

Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Put the trained vehicle model in `model/vehicles.pt`:

```bash
mkdir -p model
pip install gdown
gdown '1bqFNJx4n6HVIsRwTu7kG3hbNIwFUHV9j' -O model/vehicles.pt
```

Without it the general `yolov8n.pt` is downloaded on the first run. To use another model, set `MODEL_PATH`. `yolov8n.pt` is the smallest and often takes a truck for a bus; `yolov8s.pt` and larger tell them apart better and run slower. The model must use the COCO class ids 2, 3, 5, 6 and 7.

## Run

```bash
python main.py
```

Open http://127.0.0.1:8000, add a video or a camera, draw the zones and start the analysis.

| Setting | Meaning |
|---|---|
| `--port 8000` | Port of the web page |
| `--host 0.0.0.0` | Opens the page to your network. **There is no login**: anyone who can reach it sees the cameras and can run or delete analyses. Camera addresses can still be added only from the computer itself. Open the page by IP address: domain names are refused |
| `MODEL_PATH` | Path to a YOLO model |
| `TRAFFIC_DATA` | Folder for the database and uploaded videos, `data/` by default |

## How it works

1. A YOLO model finds the vehicles, 10 frames per second of video.
2. **ByteTrack** gives each vehicle a stable ID across frames. Its type is decided by majority over all frames.
3. When the centre of a vehicle is inside a zone, the visit is stored in SQLite with its enter and leave time.
4. Every number on the page is calculated from those visits.

A video file is always analyzed in full, however slow the computer is. A live camera cannot wait: if the computer manages fewer than about 5 frames per second, fast vehicles are missed, and the page says so.

| Path | What it does |
|---|---|
| `main.py` | Starts the server |
| `utils/callback.py` | Per-frame logic: detection, tracking, zones |
| `utils/runner.py` | Reads the video or camera in the background |
| `utils/db.py` | Storage and statistics |
| `utils/api.py` | HTTP and WebSocket API |
| `web/` | The page: plain HTML, CSS and JavaScript, no build step |
| `example/traffic_analyser.ipynb` | The original notebook |

## Limits

- One analysis at a time. For several cameras at once, start one server per camera with its own `--port` and `TRAFFIC_DATA`.
- Level of service uses the time spent inside the zone in place of the control delay of the Highway Capacity Manual. Calibrate it on site before publishing.
- Stream addresses are stored as entered, including a camera password, in `data/traffic.db`.

## Tests

```bash
pip install pytest httpx
python -m pytest
```

## Tech

Python · Ultralytics YOLOv8 · Supervision · ByteTrack · OpenCV · PyTorch · FastAPI · SQLite

The Overpass typeface is included under the SIL Open Font License (`web/fonts/OFL.txt`).
