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

## Next

1. **Quantized weights (q8, q4) next to the fp16 ones**, one config for all. Experiment in
   `voxalign/examples/quantize.rs`. Note: Burn's CPU backend (flex) keeps every quantized value
   as one byte, so q4 needs no less memory than q8 there; packing would only shrink the download.
2. **Read the model from OPFS straight into the module's memory**, without a copy in JavaScript.
3. **Audio**: keep samples as i16 and cut the windows on the fly instead of the padded copy and the
   copied windows in `cut()` (`voxalign/src/model/emissions.rs`); about 58 MB instead of about
   390 MB in the module for 30 minutes.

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
