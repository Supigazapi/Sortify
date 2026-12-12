// Sortify web demo: runs the ONNX model in the browser with onnxruntime-web.
// Two modes: classify an uploaded photo, or classify the live camera feed.
const IMG_SIZE = 224;
const LOW_CONFIDENCE = 0.6;   // below this the model is often wrong (see results/error_analysis)
const GUIDE_ASPECT = 4 / 3;   // TrashNet photos are 4:3, so we crop the camera frame the same way
const SMOOTHING = 0.5;        // live mode: weight of the newest frame in the moving average
const MIN_FRAME_GAP_MS = 150; // live mode: don't run the model more often than this

let session = null;
let labels = [];

const $ = (id) => document.getElementById(id);
const statusEl = $("status"), barsEl = $("bars"), preview = $("preview"), drop = $("drop");
const video = $("video"), fpsEl = $("fps");

// Reusable 224x224 canvas used to turn any image/video frame into model input
const canvas = document.createElement("canvas");
canvas.width = canvas.height = IMG_SIZE;
const ctx = canvas.getContext("2d", { willReadFrequently: true });

async function init() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    labels = await (await fetch("model/labels.json")).json();
    session = await ort.InferenceSession.create("model/sortify.onnx");
    statusEl.textContent = "Model ready. Add a photo or start the camera.";
  } catch (err) {
    statusEl.textContent = "Could not load the model: " + err.message;
    console.error(err);
  }
}

// Draw (part of) an image or video frame onto the 224x224 canvas and turn it
// into a float32 tensor [1, 224, 224, 3] with raw 0-255 values (the model
// rescales pixels itself). Like in training, the region is simply resized.
function toTensor(source, sx, sy, sw, sh) {
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE); // RGBA bytes
  const floats = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    floats[j++] = data[i]; floats[j++] = data[i + 1]; floats[j++] = data[i + 2];
  }
  return new ort.Tensor("float32", floats, [1, IMG_SIZE, IMG_SIZE, 3]);
}

async function predict(source, sx, sy, sw, sh) {
  const feeds = { [session.inputNames[0]]: toTensor(source, sx, sy, sw, sh) };
  const output = await session.run(feeds);
  return Array.from(output[session.outputNames[0]].data);
}

function showResult(probs) {
  const ranked = probs.map((p, i) => ({ label: labels[i], p })).sort((a, b) => b.p - a.p);
  const top = ranked[0];
  const sure = top.p >= LOW_CONFIDENCE;
  statusEl.textContent = sure
    ? `Looks like ${top.label} (${(top.p * 100).toFixed(1)}%)`
    : `Not sure. Maybe ${top.label} (${(top.p * 100).toFixed(1)}%)? Try one item on a plain background.`;
  statusEl.className = sure ? "" : "unsure";
  barsEl.innerHTML = ranked.map((r, k) => `
    <li class="${k === 0 ? "top" : ""}">
      <span>${r.label}</span>
      <span class="track"><span class="fill" style="width:${(r.p * 100).toFixed(1)}%"></span></span>
      <span class="pct">${(r.p * 100).toFixed(1)}%</span>
    </li>`).join("");
}

// ---------------- Mode 1: uploaded photo ----------------
function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  preview.onload = async () => {
    if (!session) return;
    statusEl.textContent = "Thinking…";
    showResult(await predict(preview, 0, 0, preview.naturalWidth, preview.naturalHeight));
  };
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  $("drop-text").hidden = true;
}

$("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handleFile(e.dataTransfer.files[0]); });
window.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) { showMode("upload"); handleFile(item.getAsFile()); }
});

// ---------------- Mode 2: live camera ----------------
let stream = null;
let facingMode = "environment";   // rear camera on phones
let running = false;
let smoothed = null;              // moving average of probabilities (less flicker)
let lastRun = 0;

// The crop region: the largest 4:3 box in the middle of the frame, matching
// the on-screen guide box. Only this part of the frame goes to the model.
function guideRegion() {
  const w = video.videoWidth, h = video.videoHeight;
  let cw = w * 0.8, ch = cw / GUIDE_ASPECT;
  if (ch > h * 0.8) { ch = h * 0.8; cw = ch * GUIDE_ASPECT; }
  return [(w - cw) / 2, (h - ch) / 2, cw, ch];
}

function positionGuide() {
  // Place the guide over the same region of the displayed video (object-fit: cover)
  const box = video.getBoundingClientRect();
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  const scale = Math.max(box.width / vw, box.height / vh);
  const offX = (box.width - vw * scale) / 2, offY = (box.height - vh * scale) / 2;
  const [sx, sy, sw, sh] = guideRegion();
  Object.assign($("guide").style, {
    left: `${offX + sx * scale}px`, top: `${offY + sy * scale}px`,
    width: `${sw * scale}px`, height: `${sh * scale}px`,
  });
}

async function loop(now) {
  if (!running) return;
  if (session && video.readyState >= 2 && now - lastRun >= MIN_FRAME_GAP_MS) {
    lastRun = now;
    const t0 = performance.now();
    const probs = await predict(video, ...guideRegion());
    const ms = performance.now() - t0;
    // Exponential moving average over frames so the label doesn't jump around
    smoothed = smoothed ? smoothed.map((p, i) => (1 - SMOOTHING) * p + SMOOTHING * probs[i]) : probs;
    if (running) {
      showResult(smoothed);
      fpsEl.textContent = `${ms.toFixed(0)} ms per frame`;
    }
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    statusEl.textContent = "This browser can't use the camera. Try the photo upload instead.";
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (err) {
    statusEl.textContent = "Camera not available: " + err.message;
    return;
  }
  video.srcObject = stream;
  await video.play();
  $("camera-placeholder").hidden = true;
  $("guide").hidden = false;
  positionGuide();
  running = true;
  smoothed = null;
  $("camera-toggle").textContent = "Stop camera";
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  $("camera-flip").hidden = cams.length < 2;
  statusEl.textContent = "Looking…";
  requestAnimationFrame(loop);
}

function stopCamera() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  $("camera-placeholder").hidden = false;
  $("guide").hidden = true;
  $("camera-toggle").textContent = "Start camera";
  fpsEl.textContent = "";
}

$("camera-toggle").addEventListener("click", () => (running ? stopCamera() : startCamera()));
$("camera-flip").addEventListener("click", async () => {
  facingMode = facingMode === "environment" ? "user" : "environment";
  stopCamera();
  await startCamera();
});
window.addEventListener("resize", positionGuide);
video.addEventListener("loadedmetadata", positionGuide);

// ---------------- Tabs ----------------
function showMode(mode) {
  const camera = mode === "camera";
  $("upload-mode").hidden = camera;
  $("camera-mode").hidden = !camera;
  $("tab-upload").classList.toggle("active", !camera);
  $("tab-camera").classList.toggle("active", camera);
  $("tab-upload").setAttribute("aria-selected", String(!camera));
  $("tab-camera").setAttribute("aria-selected", String(camera));
  barsEl.innerHTML = "";
  statusEl.className = "";
  if (camera) {
    statusEl.textContent = session ? "Press Start camera." : "Loading model…";
  } else {
    stopCamera();
    statusEl.textContent = session ? "Model ready. Add a photo to classify it." : "Loading model…";
  }
}
$("tab-upload").addEventListener("click", () => showMode("upload"));
$("tab-camera").addEventListener("click", () => showMode("camera"));
document.addEventListener("visibilitychange", () => { if (document.hidden && running) stopCamera(); });

init();
