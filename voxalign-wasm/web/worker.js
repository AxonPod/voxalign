// Downloads the model and runs voxalign, away from the thread that draws the page.
import init, { Aligner } from "./pkg/voxalign_wasm.js";
import { fetchModel } from "./model-store.js";

let aligner; // One worker serves one model on one device.

onmessage = async ({ data: { model, webgpu, samples, text, language } }) => {
  const progress = (stage, done, total) => postMessage({ type: "progress", stage, done, total });
  try {
    if (!aligner) {
      await init();
      // Storage can be missing (private window); the page works without it.
      const cache = await globalThis.caches?.open("voxalign-v1").catch(() => null) ?? null;
      const { config, weights } = await fetchModel(model, {
        cache,
        fetch: (url) => fetch(url, { cache: "no-store" }),
        progress: (done, total) => progress("download", done, total),
        log: (stage) => { if (stage === "store-end") postMessage({ type: "stored" }); },
      });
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
