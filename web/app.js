const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

// On the picture the colours sit on asphalt in both themes, so they are fixed (the dark-surface steps).
const ON_VIDEO = { 2: "#338ced", 3: "#e76624", 5: "#00a888", 6: "#d28e05", 7: "#e24d8b" };
const PAINT = "#ffc21a", BOARD = "#0f4f9e";
const RUN_LABEL = { loading: "Model yuklanmoqda", running: "Tahlil ketmoqda", paused: "Pauza", reconnecting: "Kameraga qayta ulanmoqda" };
const END_LABEL = { running: "Ketmoqda", finished: "Yakunlangan", stopped: "Toʻxtatilgan", failed: "Xatolik" };
const LOS_NOTE = { A: "erkin", B: "yaxshi", C: "oʻrtacha", D: "sekin", E: "chegarada", F: "tirband" };

const app = {
  sources: [], classes: {}, run: null,
  source: null,    // selected camera
  archived: null,  // id of a past session opened from the history
  stats: null, history: [],
  head: null, image: null, still: null, trails: new Map(),
  editing: false, draft: [], drag: null, pointer: null, hover: null,
};

/* ---------- Server ---------- */

async function api(path, method = "GET", body) {
  const init = { method };
  if (body instanceof FormData) init.body = body;
  else if (body) Object.assign(init, { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } });
  let response;
  try { response = await fetch("/api" + path, init); }
  catch { throw new Error("Server javob bermayapti. U ishlab turganini tekshiring."); }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `Soʻrov bajarilmadi (${response.status})`);
  return data;
}

function notify(message, passing = false) {
  $("notice").textContent = message;
  $("notice").hidden = !message;
  $("notice").classList.toggle("passing", passing);
}

// Runs a user action; its error goes to the notice bar.
const act = work => async event => {
  try { notify(""); await work(event); } catch (error) { notify(error.message); }
};

// Work the page does by itself: its error disappears as soon as a later attempt succeeds.
const quietly = async work => {
  try {
    await work();
    if ($("notice").classList.contains("passing")) notify("");
  } catch (error) { notify(error.message, true); }
};

const isLive = () => app.run && app.run.source === app.source?.id && !app.archived;
const outline = zones => JSON.stringify(zones.map(z => [z.id, z.points]));

async function refresh() {
  Object.assign(app, await api("/state"));
  const selected = app.source?.id ?? app.run?.source;
  app.source = app.sources.find(s => s.id === selected) ?? app.sources[0] ?? null;
  if (app.source) {
    loadStill(app.source);
    app.history = await api(`/sources/${app.source.id}/sessions`);
    await loadStats();
  }
  render();
}

async function loadStats() {
  const id = app.archived ?? (isLive() ? app.run.session : app.history[0]?.id);
  const stats = id ? await api(`/sessions/${id}`) : null;
  // After the zones move, the last session describes another layout: it stays in the history only.
  const outdated = stats && !app.archived && !isLive() && outline(stats.zones) !== outline(app.source.zones);
  app.stats = outdated ? null : stats;
  if (app.stats && !app.archived) for (const zone of stats.zones) zone.name = app.source.zones.find(z => z.id === zone.id)?.name ?? zone.name;
}

async function select(source, archived = null) {
  stopEditing();
  Object.assign(app, { source, archived, image: null, stats: null });
  app.trails.clear();
  await refresh();
}

// The stored first frame stands in while no live picture is coming.
function loadStill({ id }) {
  if (app.still?.source === id) return;
  const still = app.still = Object.assign(new Image(), { source: id, src: `/api/sources/${id}/frame.jpg` });
  still.onload = draw;
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onopen = () => socket.send("");
  socket.onmessage = async ({ data }) => {
    try { if (data.byteLength) await onFrame(data); } finally { socket.send(""); }
  };
  socket.onclose = () => setTimeout(() => { connect(); quietly(refresh); }, 2000);
}

async function onFrame(data) {
  const size = new DataView(data).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size)));
  const changed = app.head?.state !== head.state || app.head?.session !== head.session;
  app.head = head;
  if (changed) {
    app.trails.clear();
    await quietly(refresh);
  }
  if (!isLive()) return;
  if (data.byteLength > 4 + size) app.image = await createImageBitmap(new Blob([new Uint8Array(data, 4 + size)]));
  const present = new Set();
  for (const [id, , x1, y1, x2, y2] of head.vehicles) {
    present.add(id);
    const trail = app.trails.get(id) ?? [];
    trail.push([(x1 + x2) / 2, (y1 + y2) / 2]);
    app.trails.set(id, trail.slice(-25));
  }
  for (const id of app.trails.keys()) if (!present.has(id)) app.trails.delete(id);
  draw();
  renderLane();
}

/* ---------- Picture ---------- */

const canvas = $("view"), ctx = canvas.getContext("2d");
const layer = name => document.querySelector(`#layers [name=${name}]`).checked;
const shownZones = () => app.editing || !app.stats ? app.source.zones : app.stats.zones;
const center = points => points.reduce(([a, b], [x, y]) => [a + x / points.length, b + y / points.length], [0, 0]);

function draw() {
  if (!app.source) return;
  const picture = (isLive() && app.image) || (app.still?.naturalWidth ? app.still : null);
  const ratio = picture ? picture.width / picture.height : 16 / 9;
  canvas.style.aspectRatio = ratio;
  const W = canvas.clientWidth, H = W / ratio, scale = devicePixelRatio;
  if (canvas.width !== Math.round(W * scale) || canvas.height !== Math.round(H * scale)) {
    canvas.width = Math.round(W * scale);
    canvas.height = Math.round(H * scale);
  }
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.clearRect(0, 0, W, H);
  if (picture) ctx.drawImage(picture, 0, 0, W, H);

  const zones = shownZones(), pairHover = app.hover?.from;
  const flows = (layer("flows") || pairHover) && !app.editing, heat = layer("heat") && !app.editing;
  if (flows || heat) { ctx.fillStyle = "#0f182099"; ctx.fillRect(0, 0, W, H); }
  if (heat) drawHeat(W, H);

  if (layer("zones") || app.editing) for (const zone of zones) drawZone(zone, W, H);
  if (isLive() && app.head) {
    if (layer("trails")) for (const [id] of app.head.vehicles) drawTrail(id, W, H);
    if (layer("boxes")) for (const vehicle of app.head.vehicles) drawBox(vehicle, W, H);
  }
  if (flows) drawFlows(zones, W, H);
  if (layer("zones") || app.editing) for (const zone of zones) drawPlate(zone, W, H);
  if (app.editing) drawDraft(W, H);
}

function trace(points, W, H, close = true) {
  ctx.beginPath();
  points.forEach(([x, y], i) => i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H));
  if (close) ctx.closePath();
}

function drawZone(zone, W, H) {
  const lit = app.hover?.zone === zone.id || (isLive() && zone.inside > 0);
  trace(zone.points, W, H);
  ctx.fillStyle = lit ? "#ffc21a4d" : "#ffffff1f";
  ctx.fill();
  ctx.strokeStyle = "#0f182080"; ctx.lineWidth = 5; ctx.stroke();
  ctx.strokeStyle = app.hover?.zone === zone.id ? PAINT : "#fff"; ctx.lineWidth = 2.5; ctx.stroke();
  if (app.editing) for (const [x, y] of zone.points) dot(x * W, y * H, 6, "#fff", BOARD);
}

function dot(x, y, radius, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 7);
  ctx.fillStyle = fill; ctx.fill();
  ctx.strokeStyle = stroke; ctx.lineWidth = 2.5; ctx.stroke();
}

// A miniature of the direction sign from the side column.
function plate(zone, W, H) {
  const [x, y] = center(zone.points), size = W < 620 ? 11 : 14;
  ctx.font = `700 ${size}px Overpass, sans-serif`;
  const count = app.editing || zone.count === undefined ? "" : `  ${zone.count}`;
  const text = ((W < 620 && count ? "" : zone.name) + count).trim();
  const width = ctx.measureText(text).width + size * 1.5, height = size * 1.9;
  return { text, width, height, size, left: Math.min(Math.max(x * W - width / 2, 2), W - width - 2), top: y * H - height / 2 };
}

function drawPlate(zone, W, H) {
  const { text, width, height, size, left, top } = plate(zone, W, H);
  ctx.fillStyle = BOARD;
  ctx.beginPath(); ctx.roundRect(left, top, width, height, 5); ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.roundRect(left + 2, top + 2, width - 4, height - 4, 3.5); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
  ctx.fillText(text, left + size * .75, top + height / 2 + 1.5);
}

function drawTrail(id, W, H) {
  const trail = app.trails.get(id) ?? [];
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5;
  for (let i = 1; i < trail.length; i++) {
    ctx.globalAlpha = .85 * i / trail.length;
    trace([trail[i - 1], trail[i]], W, H, false);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawBox([, cls, x1, y1, x2, y2], W, H) {
  const x = x1 * W, y = y1 * H, color = ON_VIDEO[cls];
  ctx.beginPath(); ctx.roundRect(x, y, (x2 - x1) * W, (y2 - y1) * H, 4);
  ctx.strokeStyle = "#0f182080"; ctx.lineWidth = 4; ctx.stroke();
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
  if (cls === 2) return;  // cars are the rule: only the exceptions are named
  ctx.font = "700 12px Overpass, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
  const label = app.classes[cls], width = ctx.measureText(label).width + 10, top = Math.max(y - 19, 0);
  ctx.fillStyle = "#0f1820d9"; ctx.beginPath(); ctx.roundRect(x, top, width, 17, 3); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.fillText(label, x + 5, top + 9.5);
}

function drawFlows(zones, W, H) {
  const at = Object.fromEntries(zones.map(z => {
    const { left, top, width, height } = plate(z, W, H);
    return [z.id, { x: left + width / 2, y: top + height / 2, w: width / 2 + 3, h: height / 2 + 3 }];
  }));
  const all = app.stats?.flows ?? [], most = all[0]?.n;
  const only = app.hover?.from && all.filter(f => f.from === app.hover.from && f.to === app.hover.to);
  const shown = (only || all).filter(f => at[f.from] && at[f.to]);
  const arrows = shown.map(({ from, to, n }) => {
    const { x: ax, y: ay } = at[from], end = at[to];
    let { x: bx, y: by } = end;
    // Bowed to one side, so that opposite directions do not cover each other.
    const cx = (ax + bx) / 2 - (by - ay) * .16, cy = (ay + by) / 2 + (bx - ax) * .16;
    const width = 2 + 12 * n / most, angle = Math.atan2(by - cy, bx - cx), tip = width * 1.3 + 7;
    // The head stops at the edge of the sign instead of hiding under it.
    const reach = Math.min(end.w / Math.abs(Math.cos(angle)), end.h / Math.abs(Math.sin(angle)));
    bx -= Math.cos(angle) * reach;
    by -= Math.sin(angle) * reach;
    return { n, ax, ay, cx, cy, bx, by, width, angle, tip, mx: (ax + 2 * cx + bx) / 4, my: (ay + 2 * cy + by) / 4 };
  }).reverse();
  for (const a of arrows) {
    for (const [color, extra] of [["#0f1820", 3], [PAINT, 0]]) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = a.width + extra;
      ctx.lineCap = "butt";
      ctx.beginPath(); ctx.moveTo(a.ax, a.ay);
      ctx.quadraticCurveTo(a.cx, a.cy, a.bx - Math.cos(a.angle) * a.tip, a.by - Math.sin(a.angle) * a.tip); ctx.stroke();
      ctx.save(); ctx.translate(a.bx, a.by); ctx.rotate(a.angle);
      ctx.beginPath(); ctx.moveTo(extra, 0); ctx.lineTo(-a.tip - extra / 2, -a.tip * .72 - extra); ctx.lineTo(-a.tip - extra / 2, a.tip * .72 + extra);
      ctx.fill(); ctx.restore();
    }
  }
  ctx.font = "800 14px Overpass, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (const a of arrows.slice(-5)) {
    ctx.fillStyle = "#0f1820"; ctx.beginPath(); ctx.arc(a.mx, a.my, 13, 0, 7); ctx.fill();
    ctx.fillStyle = PAINT; ctx.fillText(a.n, a.mx, a.my + 1.5);
  }
}

function drawHeat(W, H) {
  const rows = app.stats?.heat ?? [];
  if (!rows.length) return;
  const cells = rows.flat(), busy = cells.filter(n => n).sort((a, b) => a - b), cols = rows[0].length;
  // Full strength from the 95th percentile up: vehicles waiting at a stop line would otherwise hide the moving ones.
  const full = busy[Math.floor(busy.length * .95)] ?? 1, small = new OffscreenCanvas(cols, rows.length);
  const image = new ImageData(cols, rows.length);
  cells.forEach((n, i) => image.data.set([255, 194, 26, 235 * Math.sqrt(Math.min(n / full, 1))], i * 4));
  small.getContext("2d").putImageData(image, 0, 0);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, W, H);
}

function drawDraft(W, H) {
  if (!app.draft.length) return;
  const points = app.pointer ? [...app.draft, app.pointer] : app.draft;
  trace(points, W, H, false);
  ctx.strokeStyle = PAINT; ctx.lineWidth = 3; ctx.stroke();
  app.draft.forEach(([x, y], i) => dot(x * W, y * H, i ? 5 : 8, PAINT, "#17212b"));
}

/* ---------- Zone editing ---------- */

const pointerAt = event => {
  const box = canvas.getBoundingClientRect();
  return [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height].map(v => Math.min(Math.max(v, 0), 1));
};
const near = ([ax, ay], [bx, by]) => Math.hypot((ax - bx) * canvas.clientWidth, (ay - by) * canvas.clientHeight) < 13;

const saveZones = async () => {
  const { id, zones } = app.source;
  await api(`/sources/${id}`, "PATCH", { zones: zones.map(({ id, name, points }) => ({ id, name, points })) });
  if (isLive()) await loadStats();
};

function stopEditing() {
  Object.assign(app, { editing: false, draft: [], drag: null, pointer: null });
}

function cornerAt(point) {
  for (const zone of app.source.zones) {
    const index = zone.points.findIndex(p => near(p, point));
    if (index >= 0) return { zone, index };
  }
}

canvas.addEventListener("pointerdown", act(async event => {
  if (!app.editing || event.button) return;
  const point = pointerAt(event);
  if (!app.draft.length && (app.drag = cornerAt(point))) return canvas.setPointerCapture(event.pointerId);
  if (app.draft.length >= 3 && near(app.draft[0], point)) {
    const zone = { id: "z" + Date.now().toString(36), name: `Zona ${app.source.zones.length + 1}`, points: app.draft };
    app.source.zones.push(zone);
    app.draft = [];
    render();
    const input = document.querySelector(`.sign[data-id="${zone.id}"] .name`);
    input.focus(); input.select();
    await saveZones();
  } else if (!app.draft.length || !near(app.draft.at(-1), point)) app.draft.push(point);
  draw();
}));

canvas.addEventListener("pointermove", event => {
  if (!app.editing) return;
  app.pointer = pointerAt(event);
  if (app.drag) app.drag.zone.points[app.drag.index] = app.pointer;
  canvas.classList.toggle("grab", !app.draft.length && !!cornerAt(app.pointer));
  draw();
});

canvas.addEventListener("pointerup", act(async () => {
  if (!app.drag) return;
  app.drag = null;
  await saveZones();
}));

addEventListener("keydown", event => {
  if (event.key === "Escape" && app.editing) { app.draft = []; draw(); }
});

/* ---------- Page ---------- */

const minutes = s => {
  const [h, m, sec] = [Math.floor(s / 3600), Math.floor(s / 60) % 60, Math.floor(s) % 60].map(v => String(v).padStart(2, "0"));
  return h === "00" ? `${m}:${sec}` : `${h}:${m}:${sec}`;
};
// A camera is read by the clock, a recorded file by its own time.
const moment = t => app.stats.kind === "live"
  ? new Date((app.stats.started + t) * 1000).toLocaleTimeString("ru", app.stats.step < 60 ? {} : { hour: "2-digit", minute: "2-digit" }) : minutes(t);
const spell = s => s < 60 ? `${s} soniya` : s < 3600 ? `${s / 60} daqiqa` : `${s / 3600} soat`;
const span = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} daq ${Math.round(s % 60)} s`;
const key = cls => { const k = el("i", { className: "key" }); k.style.background = `var(--c${cls})`; return k; };

function render() {
  $("welcome").hidden = !!app.source;
  $("main").hidden = !app.source;
  $("add").hidden = !app.source;
  $("sources").replaceChildren(...app.sources.map(source => {
    const button = el("button", { textContent: source.name, className: app.run?.source === source.id ? "on" : "", onclick: act(() => select(source)) });
    button.setAttribute("aria-current", source.id === app.source?.id);
    return button;
  }));
  if (!app.source) return;

  const live = isLive(), past = app.history.find(s => s.id === app.archived);
  $("archive").hidden = !past;
  if (past) $("archive").firstElementChild.textContent = `Arxiv: ${date(past.started)} dagi tahlil`;
  $("start").hidden = live || !!past;
  $("stop").hidden = !live;
  $("pause").hidden = !live || app.source.kind !== "file";
  $("pause").textContent = app.head?.state === "paused" ? "Davom ettirish" : "Pauza";
  $("fast-label").hidden = live || !!past || app.source.kind !== "file";
  $("edit").hidden = !!past;
  $("edit").setAttribute("aria-pressed", app.editing);
  $("edit").textContent = app.editing ? "Tayyor" : app.source.zones.length ? "Zonalarni tahrirlash" : "Zona chizish";
  $("hint").hidden = !app.editing;
  $("layers").hidden = app.editing;
  canvas.classList.toggle("editing", app.editing);
  if (document.activeElement !== $("source-name")) $("source-name").value = app.source.name;
  $("model").textContent = `Model: ${app.model}`;
  $("delete-source").disabled = live;
  $("print").disabled = !app.stats;
  $("report-info").textContent = app.stats ? `Tahlil: ${date(app.stats.started)}, davomiyligi ${minutes(app.stats.duration)}` : "";

  renderSigns();
  renderStats();
  renderHistory();
  renderLane();
  draw();
}

function renderSigns() {
  const zones = shownZones();
  $("no-zones").hidden = zones.length > 0;
  $("signs").replaceChildren(...zones.map(zone => {
    const name = el("input", { className: "name", value: zone.name, maxLength: 60, readOnly: !!app.archived, ariaLabel: "Zona nomi" });
    name.onchange = act(async () => {
      const own = app.source.zones.find(z => z.id === zone.id);
      own.name = name.value = name.value.trim() || own.name;
      await saveZones();
      draw();
    });
    const cell = (label, field) => el("div", {}, el("dt", { textContent: label }), el("dd", { className: field }));
    const sign = el("li", { className: "sign" }, name, el("span", { className: "count" }), el("span", { className: "los" }));
    sign.dataset.id = zone.id;
    if (app.editing) {
      sign.append(el("button", { textContent: "Zonani oʻchirish", onclick: act(async () => {
        app.source.zones = app.source.zones.filter(z => z.id !== zone.id);
        await saveZones();
        render();
      }) }));
    } else sign.append(el("dl", {}, ...(isLive() ? [cell("Ichida", "inside")] : []), cell("Soatiga", "rate"), cell("Turish", "dwell")));
    sign.onpointerenter = () => { app.hover = { zone: zone.id }; draw(); };
    sign.onpointerleave = () => { app.hover = null; draw(); };
    return sign;
  }));
}

function renderStats() {
  const stats = app.stats, total = stats?.total ?? 0;
  $("total").textContent = total.toLocaleString("ru");
  const present = Object.keys(app.classes).filter(cls => stats?.classes[cls]);
  $("split").replaceChildren(...present.map(cls => {
    const part = el("i");
    part.style.cssText = `flex: ${stats.classes[cls]}; background: var(--c${cls})`;
    return part;
  }));
  $("split").ariaLabel = present.map(cls => `${app.classes[cls]}: ${stats.classes[cls]}`).join(", ") || "Hali transport yoʻq";
  $("legend").replaceChildren(...present.map(cls => el("li", {}, key(cls), `${app.classes[cls]} `, el("b", { textContent: stats.classes[cls] }))));

  for (const zone of stats && !app.editing ? stats.zones : []) {
    const sign = document.querySelector(`.sign[data-id="${zone.id}"]`);
    if (!sign) continue;
    const put = (field, text) => { sign.querySelector("." + field).textContent = text; };
    put("count", zone.count);
    if (isLive()) put("inside", zone.inside);
    put("rate", zone.per_hour ?? "–");
    put("dwell", zone.dwell === null ? "–" : span(zone.dwell));
    const los = sign.querySelector(".los");
    los.textContent = zone.los ?? "";
    los.title = zone.los ? `Xizmat darajasi ${zone.los}: ${LOS_NOTE[zone.los]} (zonada turish vaqti boʻyicha taxminiy)` : "";
    los.className = "los" + ({ D: " slow", E: " slow", F: " jam" }[zone.los] ?? "");
  }
  renderChart();
  renderMatrix();
  $("feed").replaceChildren(...(stats?.feed ?? []).slice(0, 9).map(pass => el("li", {},
    el("time", { textContent: moment(pass.enter) }),
    el("span", {}, key(pass.cls), `${app.classes[pass.cls]}, ${stats.zones.find(z => z.id === pass.zone_id).name}`))));
  if (!stats?.feed.length) $("feed").append(el("li", { className: "none", textContent: "Hali oʻtish yoʻq" }));
}

function renderLane() {
  const live = isLive(), head = live ? app.head : null, stats = app.stats;
  document.querySelector(".lane").classList.toggle("live", app.source.kind === "live");
  $("status").textContent = live ? RUN_LABEL[head?.state ?? app.run.state] : stats
    ? END_LABEL[stats.status] + (stats.error ? `: ${stats.error}` : "") : "Tahlil hali boshlanmagan";
  const done = Math.round(100 * (live ? head?.progress ?? 0 : stats?.status === "finished" ? 1 : 0));
  $("progress").style.setProperty("--done", done + "%");
  $("progress").setAttribute("aria-valuenow", done);
  // Below this rate fast vehicles jump too far between frames to be tracked, and the count comes out low.
  const slow = live && head?.state === "running" && head.fps !== null && head.fps < 5;
  if (slow) $("status").textContent = `Kompyuter ulgurmayapti (sekundiga ${Math.round(head.fps)} kadr): hisob kam chiqishi mumkin`;
  $("clock").textContent = live ? minutes(head?.t ?? 0) : stats ? minutes(stats.duration) : "";
}

const svg = (tag, attributes, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
};

function renderChart() {
  const stats = app.stats, box = $("chart");
  $("chart-sub").textContent = stats?.total ? `Har ${spell(stats.step)}da zonalarga kirgan yangi transport soni` : "";
  if (!stats?.total) {
    box.replaceChildren(el("p", { className: "none", textContent: "Tahlil boshlangach, transport soni shu yerda vaqt boʻyicha chiqadi." }));
    $("chart-table").replaceChildren();
    return;
  }
  const W = box.clientWidth, H = 220, left = 40, bottom = 26, top = 10;
  const present = Object.keys(app.classes).filter(cls => stats.classes[cls]);
  const totals = stats.series.map(slot => Object.values(slot).reduce((a, b) => a + b, 0)), most = Math.max(...totals);
  const unit = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].find(u => most / u <= 4) ?? 50000;
  const ceiling = Math.ceil(most / unit) * unit, y = n => H - bottom - (H - bottom - top) * n / ceiling;
  const slotWidth = (W - left) / stats.series.length, barWidth = Math.min(24, slotWidth - 2);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Vaqt boʻyicha transport soni. Qiymatlar pastdagi jadvalda." });
  for (let n = 0; n <= ceiling; n += unit) {
    root.append(svg("line", { class: "grid", x1: left, x2: W, y1: y(n), y2: y(n) }), svg("text", { x: left - 10, y: y(n) + 5, "text-anchor": "end" }, n));
  }
  const every = Math.ceil(80 / slotWidth);
  stats.series.forEach((slot, i) => {
    const x = left + slotWidth * i;
    const band = svg("rect", { class: "band", x, y: top, width: slotWidth, height: H - bottom - top });
    band.onpointermove = event => tip(event, `${moment(i * stats.step)} – ${moment((i + 1) * stats.step)}`,
      [...present.map(cls => [app.classes[cls], slot[cls] ?? 0, cls]), ["Jami", totals[i]]]);
    band.onpointerleave = () => { $("tip").hidden = true; };
    root.append(band);
    let base = 0;
    const parts = present.filter(cls => slot[cls]);
    parts.forEach((cls, k) => {
      const low = y(base), high = y(base += slot[cls]), last = k === parts.length - 1;
      const height = Math.max(low - high - (last ? 0 : 2), 1), r = last ? Math.min(4, height, barWidth / 2) : 0, bx = x + (slotWidth - barWidth) / 2;
      root.append(svg("path", { style: `fill: var(--c${cls}); pointer-events: none`,
        d: `M${bx} ${low}v${r - height}q0 ${-r} ${r} ${-r}h${barWidth - 2 * r}q${r} 0 ${r} ${r}v${height - r}z` }));
    });
    if (i % every === 0) root.append(svg("text", { x, y: H - 6 }, moment(i * stats.step)));
  });
  box.replaceChildren(root);
  $("chart-table").replaceChildren(table(["Vaqt", ...present.map(cls => app.classes[cls]), "Jami"],
    stats.series.map((slot, i) => [moment(i * stats.step), ...present.map(cls => slot[cls] ?? 0), totals[i]])));
}

function tip(event, title, rows) {
  $("tip").replaceChildren(el("b", { textContent: title }),
    ...rows.map(([name, value, cls]) => el("span", {}, ...(cls ? [key(cls)] : []), name, el("em", { textContent: value }))));
  $("tip").hidden = false;
  const { offsetWidth: w, offsetHeight: h } = $("tip");
  $("tip").style.left = Math.min(event.clientX + 14, innerWidth - w - 8) + "px";
  $("tip").style.top = Math.max(event.clientY - h - 12, 8) + "px";
}

function table(head, rows) {
  const cells = (tag, row) => el("tr", {}, ...row.map((v, i) => el(tag, { className: i ? "num" : "" }, v instanceof Node ? v : String(v))));
  return el("table", { className: "plain" }, el("thead", {}, cells("th", head)), el("tbody", {}, ...rows.map(row => cells("td", row))));
}

function renderMatrix() {
  const stats = app.stats, box = $("matrix");
  if (!stats?.flows.length) {
    box.replaceChildren(el("p", { className: "none", textContent: (stats?.zones.length ?? app.source.zones.length) < 2
      ? "Burilishlarni koʻrish uchun kamida ikkita zona kerak: kirish va chiqish." : "Hali birorta transport ikki zonadan oʻtmagan." }));
    return;
  }
  // Rebuilding under the pointer would drop the highlighted arrow every second.
  const version = JSON.stringify([stats.id, stats.flows, stats.zones.map(z => z.name)]);
  if (box.dataset.version === version && box.querySelector("table")) return;
  box.dataset.version = version;
  const most = stats.flows[0].n, count = (a, b) => stats.flows.find(f => f.from === a && f.to === b)?.n ?? 0;
  const sum = (field, id) => stats.flows.filter(f => f[field] === id).reduce((n, f) => n + f.n, 0);
  const from = stats.zones.filter(z => sum("from", z.id)), to = stats.zones.filter(z => sum("to", z.id));
  const cell = (a, b) => {
    const n = count(a.id, b.id), td = el("td", { className: a.id === b.id ? "same" : "" });
    if (!n) return td;
    const button = el("button", { textContent: n, className: n / most > .55 ? "strong" : "", ariaLabel: `${a.name}dan ${b.name}ga: ${n}` });
    button.style.setProperty("--share", Math.round(100 * n / most) + "%");
    button.onpointerenter = button.onfocus = () => { app.hover = { from: a.id, to: b.id }; draw(); };
    button.onpointerleave = button.onblur = () => { app.hover = null; draw(); };
    td.append(button);
    return td;
  };
  box.replaceChildren(el("table", { className: "od" },
    el("thead", {}, el("tr", {}, el("th"), ...to.map(z => el("th", { scope: "col" }, z.name)), el("th", { className: "sum", textContent: "Jami" }))),
    el("tbody", {}, ...from.map(a => el("tr", {}, el("th", { scope: "row", textContent: a.name }), ...to.map(b => cell(a, b)),
      el("td", { className: "sum", textContent: sum("from", a.id) }))))));
}

const date = seconds => new Date(seconds * 1000).toLocaleString("ru", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" });

function renderHistory() {
  if (!app.history.length) {
    $("history").replaceChildren(el("p", { className: "none", textContent: "Bu kamera hali tahlil qilinmagan." }));
    return;
  }
  const rows = app.history.map(s => {
    const buttons = el("span");
    if (s.id !== app.run?.session) buttons.append(
      el("button", { className: "link", textContent: "Ochish", onclick: act(async () => { await select(app.source, s.id); scrollTo({ top: 0, behavior: "smooth" }); }) }),
      el("a", { href: `/api/sessions/${s.id}/export.csv`, textContent: "CSV" }),
      el("button", { className: "link", textContent: "Oʻchirish", onclick: act(async () => {
        if (!confirm(`${date(s.started)} dagi tahlil butunlay oʻchirilsinmi?`)) return;
        await api(`/sessions/${s.id}`, "DELETE");
        if (app.archived === s.id) app.archived = null;
        await refresh();
      }) }));
    return [date(s.started), END_LABEL[s.status], minutes(s.duration), s.total, buttons];
  });
  $("history").replaceChildren(table(["Boshlangan", "Holati", "Davomiyligi", "Transport", ""], rows));
  app.history.forEach((s, i) => $("history").querySelectorAll("tbody tr")[i].setAttribute("aria-current", s.id === app.stats?.id));
}

/* ---------- Controls ---------- */

$("start").onclick = act(async () => {
  stopEditing();
  await api("/run", "POST", { source_id: app.source.id, fast: $("fast").checked });
  app.image = null;
  await refresh();
});
$("stop").onclick = act(async () => {
  $("stop").disabled = true;
  try { await api("/run/stop", "POST"); } finally { $("stop").disabled = false; }
  await refresh();
});
$("pause").onclick = act(() => api(`/run/${app.head?.state === "paused" ? "resume" : "pause"}`, "POST"));
$("edit").onclick = act(async () => {
  if (app.editing) { stopEditing(); await loadStats(); } else app.editing = true;
  render();
});
$("leave-archive").onclick = act(() => select(app.source));
$("source-name").onchange = act(async () => {
  const name = $("source-name").value.trim();
  if (name) await api(`/sources/${app.source.id}`, "PATCH", { name });
  await refresh();
});
$("delete-source").onclick = act(async () => {
  if (!confirm(`«${app.source.name}» kamerasi, uning zonalari va barcha tahlillari butunlay oʻchirilsinmi?`)) return;
  await api(`/sources/${app.source.id}`, "DELETE");
  await select(null);
});
$("print").onclick = () => print();
$("layers").onchange = draw;
addEventListener("resize", () => { if (app.source) { draw(); renderChart(); } });

const form = $("new-source");
const showKind = () => form.querySelectorAll("[data-kind]").forEach(label => { label.hidden = !label.dataset.kind.split(" ").includes(form.kind.value); });
$("add").onclick = $("add-first").onclick = () => { form.reset(); showKind(); $("dialog-error").hidden = true; $("dialog").showModal(); };
$("cancel").onclick = () => $("dialog").close();
form.querySelector(".kinds").onchange = showKind;
form.onsubmit = async event => {
  event.preventDefault();
  const { kind, file, name, uri, index } = form.elements, submit = $("submit");
  submit.disabled = true; submit.textContent = "Tekshirilmoqda…"; $("dialog-error").hidden = true;
  try {
    let source;
    if (kind.value === "file") {
      if (!file.files[0]) throw new Error("Video faylni tanlang.");
      const body = new FormData();
      body.append("file", file.files[0]);
      source = await api("/upload", "POST", body);
    } else {
      const address = kind.value === "ip" ? uri.value.trim() : index.value;
      if (!address) throw new Error("Oqim manzilini kiriting.");
      source = await api("/sources", "POST", { name: name.value.trim() || (kind.value === "ip" ? "IP kamera" : "Veb-kamera"), uri: address });
    }
    $("dialog").close();
    await select(source);
  } catch (error) {
    $("dialog-error").textContent = error.message;
    $("dialog-error").hidden = false;
  }
  submit.disabled = false; submit.textContent = "Qoʻshish";
};

setInterval(() => isLive() && quietly(async () => { await loadStats(); renderStats(); }), 1000);

document.fonts.ready.then(draw);
quietly(refresh);
connect();
