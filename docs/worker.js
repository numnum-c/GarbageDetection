// Runs the YOLO model off the main thread, so the page stays smooth.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const SIZE = 640, MIN_CONF = 0.05, IOU = 0.7;
const canvas = new OffscreenCanvas(SIZE, SIZE);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const input = new Float32Array(3 * SIZE * SIZE);
let session;

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("Could not download the model (" + res.status + ")");
  const total = +res.headers.get("Content-Length") || 0, reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) postMessage({ type: "progress", value: Math.min(1, got / total) });
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

async function start() {
  const model = await download("model.onnx");
  postMessage({ type: "starting" });
  let device = "CPU";
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  if (adapter && !adapter.info?.isFallbackAdapter) {
    try {
      const gpu = await ort.InferenceSession.create(model, { executionProviders: ["webgpu"] });
      const run = () => gpu.run({ [gpu.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
      await run();                              // the first run compiles shaders
      const t = performance.now(); await run();
      if (performance.now() - t < 800) { session = gpu; device = "GPU"; }   // otherwise the CPU is likely faster
      else await gpu.release();
    } catch (e) { console.warn("WebGPU failed, using CPU", e); }
  }
  session ??= await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  postMessage({ type: "ready", device });
}

const overlap = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
};

async function detect(image) {
  // Resize keeping the aspect ratio, then pad to a square
  const w = image.width, h = image.height, scale = Math.min(SIZE / w, SIZE / h);
  const nw = Math.round(w * scale), nh = Math.round(h * scale), left = (SIZE - nw) >> 1, top = (SIZE - nh) >> 1;
  ctx.fillStyle = "rgb(114,114,114)"; ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(image, left, top, nw, nh); image.close();
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    input[i] = px[j] / 255; input[i + n] = px[j + 1] / 255; input[i + 2 * n] = px[j + 2] / 255;
  }
  const out = (await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) }))[session.outputNames[0]];
  const data = out.data, [, rows, count] = out.dims, found = [];   // 4 box values, then one score per class
  for (let i = 0; i < count; i++) {
    let best = 4;
    for (let c = 5; c < rows; c++) if (data[c * count + i] > data[best * count + i]) best = c;
    const conf = data[best * count + i];
    if (conf < MIN_CONF) continue;
    const cx = data[i], cy = data[count + i], bw = data[2 * count + i], bh = data[3 * count + i];
    found.push({ box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], conf, cls: best - 4 });
  }
  found.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const d of found) if (!kept.some(k => k.cls === d.cls && overlap(k.box, d.box) > IOU)) kept.push(d);
  const fit = (v, pad, len) => Math.min(1, Math.max(0, (v - pad) / len));
  return kept.map(d => ({ ...d, box: [fit(d.box[0], left, nw), fit(d.box[1], top, nh), fit(d.box[2], left, nw), fit(d.box[3], top, nh)] }));
}

onmessage = async ({ data }) => {
  try { postMessage({ type: "result", id: data.id, detections: await detect(data.image) }); }
  catch (e) { postMessage({ type: "error", message: e.message }); }
};
start().catch(e => postMessage({ type: "error", message: e.message, fatal: true }));
