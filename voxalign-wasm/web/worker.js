// Downloads the model and runs voxalign, away from the thread that draws the page.
import init, { Aligner } from "./pkg/voxalign_wasm.js";

let aligner; // One worker serves one model on one device.

onmessage = async ({ data: { model, webgpu, samples, text, language } }) => {
  const progress = (stage, done, total) => postMessage({ type: "progress", stage, done, total });
  try {
    if (!aligner) {
      await init();
      const { config, weights } = await fetchModel(model, (done, total) => progress("download", done, total));
      progress("load", 0, 1);
      aligner = await Aligner.load(config, weights, { webgpu });
    }
    const result = await aligner.align(samples, 16000, text, {
      language: language || undefined,
      onProgress: (done, total) => progress("align", done, total),
    });
    postMessage({ type: "result", result });
  } catch (e) {
    const crashed = e instanceof WebAssembly.RuntimeError || e instanceof RangeError;
    // A lost GPU or a broken module stays broken: the page must start a new worker.
    const fatal = crashed || /^(model|WebGPU):/.test(e.message);
    postMessage({ type: "error", message: e.message ?? String(e), crashed, fatal });
  }
};

async function fetchModel(model, progress) {
  const files = [model.config, model.weights];
  // Storage can be missing (private window) or full; the page works without it.
  const cache = await globalThis.caches?.open("voxalign-v1").catch(() => null);
  const stored = await Promise.all(files.map((f) => cache?.match(f).catch(() => null)));
  if (stored.every(Boolean)) {
    return { config: await stored[0].text(), weights: new Uint8Array(await stored[1].arrayBuffer()) };
  }
  const config = await (await get(files[0])).text();
  const weights = await download(files[1], progress);
  try {
    await cache?.put(files[0], new Response(config));
    await cache?.put(files[1], new Response(weights));
  } catch {
    // Downloaded again next time.
  }
  postMessage({ type: "stored" });
  return { config, weights };
}

async function get(url) {
  const response = await fetch(url, { cache: "no-store" }).catch(() => {
    throw new Error("The model could not be downloaded. Check the connection and try again.");
  });
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  return response;
}

/** Reads into one array, so that the model is not held in memory twice. */
async function download(url, progress) {
  const response = await get(url);
  const total = Number(response.headers.get("Content-Length"));
  const bytes = new Uint8Array(total);
  let done = 0;
  const broken = () => new Error("The download of the model broke off. Try again.");
  const reader = response.body.getReader();
  for (;;) {
    const part = await reader.read().catch(() => { throw broken(); });
    if (part.done) break;
    if (done + part.value.length > total) throw broken();
    bytes.set(part.value, done);
    done += part.value.length;
    progress(done, total);
  }
  if (!total || done !== total) throw broken();
  return bytes;
}
