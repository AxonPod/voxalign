# Mobile memory — what is done and what comes later

Goal: voxalign in the browser on phones (an iPhone tab may use about 1.5 GB; source: WebKit bug
268816, comment 10), and recordings longer than today's 30-minute limit.

## Done (branch `mobile-memory`)

- The model goes from the network straight into storage, in the origin private file system (OPFS),
  chunk by chunk; Cache Storage only as a fallback (Safari refuses 631 MB there with
  "Internal error"). Confirmed on an iPhone: the second visit does not download the model.
- A diagnostic log of the last attempt that survives the tab being killed, with the stages, the
  time per window and the memory of the module; and what the look at stored models found.
- A preview of the page on GitHub Pages from any branch (job `preview` of `release.yml`).

## Principle: views and references instead of copies

Every copy of the model or the audio counts against the tab's limit, and the module's memory never
shrinks. Where data is copied today, and what replaces it:

| Where | Today | Instead |
|---|---|---|
| Model: OPFS → JS → wasm | `arrayBuffer()` copy in JS, then wasm-bindgen copies into `Vec<u8>` | the module reserves the buffer, JS gets a `Uint8Array` view on it and reads the OPFS file in chunks straight into it (`syncHandle.read(view)`) |
| Audio: page → worker | `recording.samples.slice()` on every Align | samples transferred to the worker once and kept there; the page keeps only the peaks for drawing |
| Audio: worker → wasm | wasm-bindgen copies the `Float32Array` into `Vec<f32>` | buffer in the module, view in JS, the mono mix written straight into it |
| Mono audio in JS | always a new array | for mono recordings `getChannelData(0)` as a view |
| Windows in `cut()` | padded copy of the audio plus a copy of every window | windows as slices `&samples[a..b]`; only the first and last get small zero-padded buffers |
| Emissions in `join()` | one `Vec` of log-probs, then a second with the `<star>` column | written straight into the final buffer |

The copy of one window into a tensor (about 1 MB) stays. To check: whether Burn can keep q8
weights without a second copy when loading. Views on the module's memory need a little `unsafe`
in `voxalign-wasm` (which has no `forbid(unsafe_code)` already); the `voxalign` library stays
without it.

## Next

1. **Quantized weights (q8, q4) next to the fp16 ones**, one config for all. Experiment in
   `voxalign/examples/quantize.rs`. Note: Burn's CPU backend (flex) keeps every quantized value
   as one byte, so q4 needs no less memory than q8 there; packing would only shrink the download.
2. **Read the model from OPFS straight into the module's memory**, without a copy in JavaScript.
2a. **f16 weights on WebGPU with `shader-f16`.** Expanding the weights to f32 when loading
   (`FloatCastAdapter::to(DType::F32)` in `voxalign/src/model/mod.rs`) is needed only on the CPU.
   On a WebGPU adapter with `shader-f16` keep them in f16 as in the file: half the memory of the
   weights (631 MB instead of 1262 MB), no conversion step, half the memory traffic, the same
   weights as today. Per device: WebGPU with `shader-f16` → the f16 file as it is; WebGPU without
   it → f32 as today (or q8 if Burn computes q8 well on the GPU, to check); CPU → q8. To find out
   on an iPhone: whether WebGPU works in Safari with Burn at all (the log shows the error), and
   whether GPU buffers count against the tab's limit (Safari keeps them in its GPU process — a
   hypothesis).
3. **Audio**: keep samples as i16 and cut the windows on the fly instead of the padded copy and the
   copied windows in `cut()` (`voxalign/src/model/emissions.rs`); about 58 MB instead of about
   390 MB in the module for 30 minutes.

## WebGPU in Safari (at the end)

On the iPhone the compact model loads on WebGPU (1047 MB, 346 ms) and the module then panics while
aligning (`RuntimeError: Unreachable code should not be executed`). Next: put the panic message in
the diagnostic log (the panic hook writes it to the console of the worker, which the log does not
see), and a preview build of the module with function names (debug info, no `wasm-opt` stripping)
to read the stack.

Android: the compact model aligns on the CPU (slowly); on WebGPU it fails with a different error
than on the iPhone — get the log and fix it at the end, with the rest of WebGPU.

Then **4-bit weights packed on the GPU**. Burn's GPU backend (CubeCL: WebGPU, Metal, Vulkan, CUDA)
already keeps 4-bit values packed 8 per `u32` (`QuantStore::PackedU32`,
`burn-cubecl-0.22.1/src/ops/qtensor.rs`) and its `q_matmul` hands quantized tensors straight to the
matmul kernel, which unpacks them while multiplying — no kernel of our own needed. What is missing:
1. A q4 file in the packed format. Ours was written by the CPU backend (flex), one byte per value,
   which the GPU backend refuses (`panic!("Can't store native sub-byte values")`). Convert so that
   `PackedU32` is written (quantize natively on the Metal backend, or pack in the converter):
   about 180 MB.
2. Measure q8 and q4 on WebGPU in Chrome: memory, speed, word boundaries; whether the quantized
   matmul works in WGSL at all.
3. Test on the iPhone (needs the WebGPU crash fixed first; also whether GPU memory counts against
   the tab's limit in Safari).
On the CPU this does not help memory: flex unpacks q4 to one byte per value when loading, so only
the download gets smaller. Real 4-bit memory on the CPU in WebAssembly would need changes to flex
or kernels of our own — not planned.

## Later

- **Viterbi back-pointers with checkpoints.** Today they are 2 bits per entry
  (`voxalign/src/align/viterbi.rs`, `BackPointers`) but there are frames × states of them, so they
  grow with the square of the length: about 1.2 GB for 30 minutes (about 90 000 frames ×
  54 000 states). Precision cannot go lower (three choices per entry). Instead keep the alpha row
  every N frames (e.g. 1000) and, while tracing back, recompute one segment at a time with its
  back-pointers. Same path, memory of a few tens of MB, about twice the time of the Viterbi pass
  itself (small next to the model). Lifts the 30-minute limit of the page.
- Emissions in f16 or i8 (about 15 MB for 30 minutes in f32: small gain, low priority).
- Speed: Burn's fused `attention` instead of our own, `burn/fusion` for WebGPU, less context per
  window on phones, threads in WebAssembly (needs cross-origin isolation), WebGPU in Safari.
