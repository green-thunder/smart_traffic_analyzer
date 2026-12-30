# Smart Traffic Analyzer

Turns road video into traffic data: how many vehicles passed, of which type, how long they waited, and **which way they turned**. It runs on your own computer, in the browser, on video files, IP cameras and webcams.

Built in collaboration with Tashkent State University of Railway Engineering to turn raw camera video into traffic data for transport planning. The interface is in Uzbek; this guide gives every label with its meaning.

![The dashboard: a junction with turning flows drawn as arrows, counts per zone and a chart over time](docs/dashboard.jpg)

**Contents:** [What it does](#what-it-does) · [Quick start](#quick-start) · [Using it](#using-it) · [Settings](#settings) · [Accuracy](#accuracy) · [Troubleshooting](#troubleshooting) · [HTTP API](#http-api) · [How it works](#how-it-works) · [Security](#security) · [Limits](#limits) · [Development](#development)

## What it does

- **Zones drawn in the browser.** Click the corners on the picture and name the zone. No coordinates in code.
- **Counts by vehicle type** for every zone: cars, motorcycles, buses, trains, trucks. Each vehicle is counted once per zone.
- **Turning movements.** With zones on the entries and exits of a junction you get an origin-destination matrix, also drawn as arrows on the picture.
- **Per zone:** vehicles inside now, hourly rate, average time spent, and an approximate level of service (A to F).
- **Density map** of where vehicles spend their time.
- **History** of every analysis, CSV export, and a printable report.

## Quick start

You need Python 3.10 or newer. Tested on macOS with Python 3.12.

```bash
git clone https://github.com/green-thunder/smart_traffic_analyzer.git
cd smart_traffic_analyzer
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Open http://127.0.0.1:8000.

### The model

The project has its own trained vehicle model. Put it in `model/vehicles.pt`:

```bash
mkdir -p model
pip install gdown
gdown '1bqFNJx4n6HVIsRwTu7kG3hbNIwFUHV9j' -O model/vehicles.pt
```

Without it, the general `yolov8n.pt` is downloaded on the first analysis. It is the smallest YOLOv8 model and often takes a truck for a bus. `yolov8s.pt` and larger tell them apart better and run slower:

```bash
MODEL_PATH=yolov8s.pt python main.py
```

Any YOLO model works if it uses the COCO class ids 2 (car), 3 (motorcycle), 5 (bus), 6 (train) and 7 (truck).

## Using it

### 1. Add a source

Press **Kamera qoʻshish** (Add camera) and choose the kind:

| Kind | What to enter |
|---|---|
| **Video fayl** (video file) | An `.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv` or `.webm` file. It is copied into the data folder |
| **IP kamera** (IP camera) | The stream address: `rtsp://`, `rtsps://`, `rtmp://`, `http://` or `https://`, for example `rtsp://user:password@192.168.1.20:554/stream` |
| **Veb-kamera** (webcam) | The camera number. `0` is the first one |

For a long recording that is already on this computer, choose **IP kamera** and enter the full path of the file in place of an address. The file is then read where it is, not copied.

### 2. Draw the zones

![Zone editing: eight named zones on a junction and a ninth being drawn](docs/zones.jpg)

Press **Zona chizish** (Draw zone; later **Zonalarni tahrirlash**, Edit zones).

- Click the corners one after another, then click the first corner again to close the zone. Type its name.
- Drag a corner to correct it. `Esc` cancels the zone being drawn.
- **Zonani oʻchirish** next to a zone deletes it. **Tayyor** (Done) finishes editing.

Draw the zones **before** you start. Only visits to zones are stored, so a zone added during a run counts from that moment on, and one added after it needs a new run.

A vehicle is in a zone when the **centre** of its box is inside. Make zones long enough for a vehicle to stay in them for several frames. For turning movements, draw one zone on each entry and one on each exit, and leave the middle of the junction empty.

### 3. Run the analysis

**Tahlilni boshlash** starts it and **Toʻxtatish** stops it. Results are saved every second.

- Video files play at normal speed and can be paused (**Pauza**). **Tez rejim** (Fast mode) goes as fast as the computer can.
- Live cameras run until you stop them and reconnect by themselves when the stream drops.

The **Qatlamlar** (layers) switches control what is drawn on the picture: **Transport** (vehicles), **Izlar** (trails), **Zonalar** (zones), **Oqimlar** (flows) and **Zichlik** (density).

### 4. Read the results

| On the page | Meaning |
|---|---|
| **ta transport oʻtdi** | Vehicles that entered at least one zone, each counted once |
| **Ichida** | Vehicles in the zone now (live only) |
| **Soatiga** | Hourly rate, projected from the length of the analysis. Shown after 60 seconds |
| **Turish** | Average time a vehicle spent in the zone |
| **A** to **F** | Approximate level of service from that time: A up to 10 s, B 20, C 35, D 55, E 80, F above. Shown after 60 seconds |
| **Vaqt boʻyicha oqim** | New vehicles over time, by type |
| **Qayerdan qayerga** | From where to where, see below |
| **Soʻnggi oʻtishlar** | The latest zone entries |

![Turning movements: rows are the first zone, columns the last, cells the number of vehicles](docs/turning-movements.jpg)

In the turning-movement table the row is the first zone a vehicle entered and the column is the last. Here 15 vehicles came from the north and left to the south. Point at a cell to see its arrow on the picture. Vehicles seen in only one zone are in the total but not in this table.

### 5. Export

**Tahlillar tarixi** (History) lists past analyses. **Ochish** opens one again, **CSV** downloads it, **Oʻchirish** deletes it. **Hisobotni chop etish** prints a report, or saves it as PDF from the print window.

The CSV has one row per vehicle and zone:

| Column | Meaning |
|---|---|
| `transport_id` | Vehicle number within this analysis |
| `tur` | Type: Avtomobil (car), Mototsikl (motorcycle), Avtobus (bus), Poyezd (train), Yuk mashinasi (truck) |
| `zona` | Zone name |
| `kirdi_s`, `chiqdi_s` | When it entered and left, in seconds from the start |
| `turdi_s` | Seconds spent in the zone |
| `vaqt` | Date and time of entry. Live cameras only: a recording has no clock of its own |

## Settings

| Setting | Meaning |
|---|---|
| `--port 8000` | Port of the web page |
| `--host 127.0.0.1` | Address to listen on. `0.0.0.0` opens the page to your network; read [Security](#security) first |
| `MODEL_PATH` | Path to a YOLO model |
| `TRAFFIC_DATA` | Folder for the database and uploaded videos, `data/` by default |

`MODEL_PATH` and `TRAFFIC_DATA` are environment variables. One server runs one analysis at a time. For several cameras at once, start one server for each:

```bash
TRAFFIC_DATA=data/north python main.py --port 8001
TRAFFIC_DATA=data/south python main.py --port 8002
```

## Accuracy

Check a few minutes by hand on your own camera before you rely on the numbers. They depend on the camera angle, the light, the model and the zones.

What has been checked so far, with `yolov8n.pt` on a 108-second video of a junction: one exit was counted by eye for 12.5 seconds, 6 vehicles against 6 in the app. Of the vehicles that left the junction, 82% were linked to the entry they came from. The rest were lost on the way, for example behind another vehicle, and count as new ones.

**Speed matters for live cameras.** The analysis aims at 10 frames per second. A video file is always analyzed in full, however slow the computer is. A live camera cannot wait: below about 5 frames per second fast vehicles are missed, and the page says so. A 2018 laptop processor reaches 5 to 6 frames per second with `yolov8s.pt`. An NVIDIA graphics card is used automatically when PyTorch is installed with CUDA.

## Troubleshooting

| Message or problem | What to do |
|---|---|
| **Kamera ochilmadi** (the webcam did not open) | On macOS the first attempt fails while the system asks for permission. Allow it and try again. Permission belongs to the program you started the server from, such as Terminal: System Settings → Privacy & Security → Camera |
| **Tasvir olinmadi** (no picture) | Open the same address in VLC. If it fails there too, check the address, the password and whether the camera is on |
| **Bu fayl video emas** (not a video) | The content is not MP4/MOV, AVI or MKV/WebM, whatever the extension. Convert it: `ffmpeg -i input -c copy output.mp4` |
| **Kompyuter ulgurmayapti** (the computer cannot keep up) | Use a smaller model or an NVIDIA graphics card, or record the camera and analyze the file |
| **Soʻrov rad etildi** (request refused) | Open the page by IP address or `localhost`. Domain names such as `mac.local` are refused |
| **Boshqa tahlil ketmoqda** (another analysis is running) | Stop it first, or start a second server |
| Everything is zero | Check that there are zones and that the centres of vehicles pass through them |
| No hourly rate or level of service | They need at least 60 seconds of analysis |
| Excel shows the CSV in one column | Import it with Data → From Text/CSV and choose the comma as the separator |

## HTTP API

The page uses the same API. While the server runs, `/docs` lists it with a form for each call (that page loads its scripts from the internet).

| Request | What it does |
|---|---|
| `GET /api/state` | Sources, vehicle types, the model, and the running analysis |
| `POST /api/sources` | Adds a camera or a local file: `{"name", "uri"}`. Only from the computer itself |
| `POST /api/upload` | Uploads a video, form field `file` |
| `PATCH /api/sources/{id}` | Changes `name`, `zones`, or both |
| `DELETE /api/sources/{id}` | Deletes the source, its zones and its analyses |
| `GET /api/sources/{id}/frame.jpg` | A still picture |
| `GET /api/sources/{id}/sessions` | Its last 100 analyses |
| `POST /api/run` | Starts an analysis: `{"source_id", "fast"}` |
| `POST /api/run/{action}` | `stop`, `pause` or `resume`. Pausing affects video files only |
| `GET /api/sessions/{id}` | All results of one analysis |
| `DELETE /api/sessions/{id}` | Deletes one analysis |
| `GET /api/sessions/{id}/export.csv` | The CSV file |
| `WS /ws` | Live pictures and vehicles |

A full run from the command line:

```bash
API=http://127.0.0.1:8000/api
JSON='Content-Type: application/json'

# Add a video from this computer. The answer contains its id.
curl -X POST $API/sources -H "$JSON" -d '{"name": "Junction", "uri": "/videos/junction.mp4"}'

# Draw a zone. Corners are fractions of the width and height, from the top left.
curl -X PATCH $API/sources/SOURCE_ID -H "$JSON" -d '{"zones": [
  {"id": "north", "name": "North entry", "points": [[0.1, 0.4], [0.4, 0.4], [0.4, 0.6], [0.1, 0.6]]}]}'

# Start. The answer contains the session number.
curl -X POST $API/run -H "$JSON" -d '{"source_id": "SOURCE_ID", "fast": true}'

# Read the results, during the run or after it.
curl $API/sessions/SESSION
curl $API/sessions/SESSION/export.csv -o results.csv
```

In the results, vehicle types are COCO class ids, times are seconds from the start, and `status` is `running`, `finished`, `stopped` or `failed`. `flows` holds the turning movements, and `series` the new vehicles in each step of `step` seconds.

Errors come as `{"detail": "…"}` with a message in Uzbek: 400 for a source that cannot be opened, 403 when refused, 404 when not found, 409 when an analysis is in the way. For wrong input, 422 lists the wrong fields in English. A request refused for its domain name or website gets plain text.

**WebSocket.** Send any text message to ask for the next picture. The answer is binary: 4 bytes with the header length (little-endian), a JSON header, then a JPEG. The header has `session`, `source`, `state`, `t`, `progress`, `fps` and `vehicles`, where each vehicle is `[id, class, x1, y1, x2, y2]` with corners as fractions of the picture. The answer is empty when nothing new came for about 9 seconds.

## How it works

1. A YOLO model finds the vehicles, 10 frames per second of video.
2. **ByteTrack** gives each vehicle a stable number across frames. Its type is decided by majority over all frames.
3. When the centre of a vehicle is inside a zone, the visit is stored in SQLite with its enter and leave time.
4. Every number on the page is calculated from those visits.

| Path | What it does |
|---|---|
| `main.py` | Starts the server |
| `utils/callback.py` | Per-frame logic: detection, tracking, zones |
| `utils/runner.py` | Reads the video or camera in the background |
| `utils/db.py` | Storage and statistics |
| `utils/api.py` | HTTP and WebSocket API |
| `web/` | The page: plain HTML, CSS and JavaScript, no build step |
| `tests/` | Tests |
| `example/traffic_analyser.ipynb` | The original notebook |

## Security

Video is processed on your computer and is not sent anywhere. The Ultralytics library sends anonymous usage statistics by default; `yolo settings sync=False` turns that off.

**There is no login.** By default only this computer can open the page. With `--host 0.0.0.0`, anyone who can reach it sees the cameras, can upload videos, and can run or delete analyses. Use it only on a network you trust.

- Camera addresses can be added only from the computer the server runs on, and the page never shows them again.
- An address is stored as entered, **including the camera password**, in `data/traffic.db`. The `data/` folder is not in git; do not share it.
- Requests from other websites and from domain names are refused.

## Limits

- One analysis at a time per server.
- Level of service uses the time spent inside the zone in place of the control delay of the Highway Capacity Manual. Calibrate it on site before publishing.
- A vehicle that is hidden for more than about 2 seconds gets a new number and is counted again.

## Development

```bash
pip install pytest httpx
python -m pytest
```

The tests need no camera, video or model. There is no build step: edit a file in `web/` and reload the page; restart the server after changes in Python.

**Built with** Ultralytics YOLOv8, Supervision, ByteTrack, OpenCV, PyTorch, FastAPI and SQLite. The Overpass typeface is included under the SIL Open Font License (`web/fonts/OFL.txt`).
