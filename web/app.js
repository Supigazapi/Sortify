// Sortify web demo: runs the ONNX model in the browser with onnxruntime-web.
const IMG_SIZE = 224;
const LOW_CONFIDENCE = 0.6;
let session = null;
let labels = [];

const $ = (id) => document.getElementById(id);
const statusEl = $("status"), barsEl = $("bars"), preview = $("preview"), drop = $("drop");

async function init() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    labels = await (await fetch("model/labels.json")).json();
    session = await ort.InferenceSession.create("model/sortify.onnx");
    statusEl.textContent = "Model ready. Add a photo to classify it.";
  } catch (err) {
    statusEl.textContent = "Could not load the model: " + err.message;
    console.error(err);
  }
}

// Draw the image onto a 224x224 canvas and turn it into a float32 tensor
// of shape [1, 224, 224, 3] with raw 0-255 values (the model rescales itself).
function imageToTensor(img) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE); // same plain resize as in training
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE); // RGBA bytes
  const floats = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    floats[j++] = data[i]; floats[j++] = data[i + 1]; floats[j++] = data[i + 2];
  }
  return new ort.Tensor("float32", floats, [1, IMG_SIZE, IMG_SIZE, 3]);
}

async function classify(img) {
  if (!session) return;
  statusEl.textContent = "Thinking…";
  const feeds = { [session.inputNames[0]]: imageToTensor(img) };
  const output = await session.run(feeds);
  const probs = Array.from(output[session.outputNames[0]].data);
  const ranked = probs.map((p, i) => ({ label: labels[i], p })).sort((a, b) => b.p - a.p);
  const top = ranked[0];
  // Below this confidence the model is often wrong (see results/error_analysis),
  // so we tell the user instead of pretending to be sure.
  statusEl.textContent = top.p >= LOW_CONFIDENCE
    ? `Looks like ${top.label} (${(top.p * 100).toFixed(1)}%)`
    : `Not sure. Maybe ${top.label} (${(top.p * 100).toFixed(1)}%)? Try a clearer photo on a plain background.`;
  statusEl.className = top.p >= LOW_CONFIDENCE ? "" : "unsure";
  barsEl.innerHTML = ranked.map((r, k) => `
    <li class="${k === 0 ? "top" : ""}">
      <span>${r.label}</span>
      <span class="track"><span class="fill" style="width:${(r.p * 100).toFixed(1)}%"></span></span>
      <span class="pct">${(r.p * 100).toFixed(1)}%</span>
    </li>`).join("");
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  preview.onload = () => classify(preview);
  preview.src = url;
  preview.hidden = false;
  $("drop-text").hidden = true;
}

$("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handleFile(e.dataTransfer.files[0]); });
window.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) handleFile(item.getAsFile());
});

init();
