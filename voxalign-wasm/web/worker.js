// Downloads the model and runs voxalign, away from the thread that draws the page.
import init, { Aligner, WeightsBuffer, buildInfo } from "./pkg/voxalign_wasm.js";
import { fetchModel } from "./model-store.js";

let aligner; // One worker serves one model on one device.
let wasm; // The module's exports, for the size of its memory in the log.

/** An entry of the page's diagnostic log. */
const log = (stage, detail) => postMessage({ type: "log", stage, detail });
const memory = () => (wasm ? `memory ${Math.round(wasm.memory.buffer.byteLength / 1e6)} MB` : "");

// A Rust panic and the errors of WebGPU only reach the worker's console: copy them to the log, where
// they can be read on a phone without developer tools.
const text = (value) => (value instanceof Error ? `${value.name}: ${value.message}\n${value.stack ?? ""}` : String(value));
for (const level of ["error", "warn"]) {
  const original = console[level].bind(console);
  console[level] = (...args) => {
    original(...args);
    log(`console.${level}`, args.map(text).join(" ").slice(0, 4000));
  };
}
addEventListener("error", (e) => log("uncaught", text(e.error ?? e.message).slice(0, 4000)));
addEventListener("unhandledrejection", (e) => log("unhandled rejection", text(e.reason).slice(0, 4000)));

/** What the browser's WebGPU adapter offers: limits that decide whether the model fits. */
async function describeGpu() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (!adapter) return "no adapter";
  const { limits, features, info } = adapter;
  const mb = (bytes) => `${Math.round(bytes / 1e6)} MB`;
  return [
    `${info?.vendor ?? "?"} ${info?.architecture ?? ""}`.trim(),
    `max buffer ${mb(limits.maxBufferSize)}`,
    `max storage binding ${mb(limits.maxStorageBufferBindingSize)}`,
    `workgroup storage ${limits.maxComputeWorkgroupStorageSize} B`,
    `invocations ${limits.maxComputeInvocationsPerWorkgroup}`,
    features.has("shader-f16") ? "shader-f16" : "no shader-f16",
    features.has("subgroups") ? "subgroups" : "no subgroups",
  ].join(", ");
}

// `debug`, the advanced settings of the page: `sync` waits for the device after every this many stages
// of the model (0: never) and logs those stages; `window` and `context` set the windows of audio in
// seconds; `free` returns unused GPU memory after each window; `memory` is how WebGPU reserves it.
onmessage = async ({ data: { model, webgpu, f16 = false, samples, text, language, debug = {} } }) => {
  const progress = (stage, done, total) => postMessage({ type: "progress", stage, done, total });
  try {
    if (!aligner) {
      wasm = await init();
      log("init", `module ${buildInfo()}, ${memory()}`);
      // Storage can be missing (private window); the page works without it.
      const opfs = await navigator.storage?.getDirectory?.().catch(() => null) ?? null;
      const cache = await globalThis.caches?.open("voxalign-v1").catch(() => null) ?? null;
      const { config, weights } = await fetchModel(model, {
        opfs,
        cache,
        fetch: (url) => fetch(url, { cache: "no-store" }),
        // The file is written straight into the module's memory, which loads it without a copy.
        allocate: (size) => new WeightsBuffer(size),
        progress: (done, total) => progress("download", done, total),
        log: (stage, detail) => {
          log(stage, detail);
          if (stage === "store-end") postMessage({ type: "stored" });
        },
      });
      progress("load", 0, 1);
      if (webgpu) log("gpu", await describeGpu());
      log("load-start", `${webgpu ? "WebGPU" : "CPU"}${f16 ? ", f16" : ""}`);
      const loading = performance.now();
      aligner = await Aligner.loadBuffer(config, weights, { webgpu, f16: Boolean(f16), memory: debug.memory });
      const gpu = aligner.memoryUsage();
      log("load-end", `${Math.round(performance.now() - loading)} ms, ${memory()}${gpu ? `, GPU ${gpu}` : ""}`);
    }
    const seconds = samples.length / 16000;
    const windows = `${debug.window ? `, windows of ${debug.window} s` : ""}${debug.pieces ? `, convolutions in pieces of ${debug.pieces} s` : ""}`;
    const waits = debug.sync ? `, waiting every ${debug.sync} stage${debug.sync > 1 ? "s" : ""}` : "";
    log("align-start", `${seconds.toFixed(1)} s of audio${windows}${waits}`);
    const aligning = performance.now();
    let last = aligning;
    let stageStart = aligning;
    const result = await aligner.align(samples, 16000, text, {
      language: language || undefined,
      windowSeconds: debug.window || undefined,
      contextSeconds: debug.context || undefined,
      syncEvery: debug.sync || undefined,
      convChunkSeconds: debug.pieces || undefined,
      onTrace: debug.sync
        ? (stage) => {
          const now = performance.now();
          // What the GPU's memory pools hold after the stage: where the peak of a window is.
          const gpu = aligner.memoryUsage();
          log("trace", `${stage} ${Math.round(now - stageStart)} ms${gpu ? `, GPU ${gpu}` : ""}`);
          stageStart = now;
        }
        : undefined,
      onProgress: (done, total) => {
        const now = performance.now();
        if (done) {
          // The GPU is idle between windows: what its memory pools hold, then free what is unused.
          const gpu = aligner.memoryUsage();
          if (debug.free) aligner.freeMemory();
          const after = debug.free && gpu ? `; after freeing: ${aligner.memoryUsage()}` : "";
          log("window", `${done}/${total} ${Math.round(now - last)} ms${gpu ? `, GPU ${gpu}${after}` : ""}`);
        }
        last = now;
        progress("align", done, total);
      },
    });
    const ms = performance.now() - aligning;
    log("align-end", `${Math.round(ms)} ms, ${Math.round(ms / seconds)} ms per second of audio, ${memory()}`);
    postMessage({ type: "result", result });
  } catch (e) {
    const crashed = e instanceof WebAssembly.RuntimeError || e instanceof RangeError;
    // A lost GPU or a broken module stays broken: the page must start a new worker.
    const fatal = crashed || /^(model|WebGPU):/.test(e.message);
    log("error", `${e?.name}: ${e?.message ?? String(e)}`);
    postMessage({ type: "error", message: e.message ?? String(e), crashed, fatal });
  }
};
