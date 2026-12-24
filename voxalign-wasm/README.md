# voxalign for the browser

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording. This is the same library as a WebAssembly module with JavaScript bindings and TypeScript
types. Serve the files from your own site and import them:

```js
import init, { Aligner, WeightsBuffer } from "./voxalign_wasm.js";

await init();
const model = "https://huggingface.co/AxonPod/voxalign-xlsr-53-english/resolve/v1";
const config = await (await fetch(`${model}/voxalign.json`)).text();
const weights = new Uint8Array(await (await fetch(`${model}/model.bpk`)).arrayBuffer()); // 631 MB

const aligner = await Aligner.load(config, weights, { webgpu: true });
// Mono samples in [-1, 1] at any sample rate, for example from AudioContext.decodeAudioData.
const result = await aligner.align(samples, sampleRate, "Text of the recording.", {
  onProgress: (done, total) => console.log(`${Math.round((100 * done) / total)}%`),
});
// `result.elements` alternate timed words and the text between them (in Japanese and Chinese two timed
// words can follow each other directly); joined they give `result.source`.
for (const e of result.elements) {
  if (e.type === "aligned") console.log(e.start, e.end, e.text);
}
```

- Run it in a Web Worker, because it would block the page.
- With `webgpu: true` it runs on the GPU, and fails if the browser has no WebGPU. Without it, it runs
  on the CPU, which is slower. WebGPU works in Chrome and Firefox; in Safari it fails.
- The module can use at most 4 GB of memory, and a model takes about 2 GB. Recordings up to
  30 minutes are a safe limit.
- With `f16: true` the weights stay 16-bit as stored instead of being expanded to 32 bits: half the
  memory, and in our measurements the same word boundaries within 20 ms. It is tested on the CPU
  only, not with `webgpu`. If 16-bit numbers overflow, `align` fails and says so; load the model
  again without `f16`.
- To avoid holding a large model in JavaScript and copying it into the module, write it straight
  into the module's memory and load it from there; the buffer is consumed:

  ```js
  const response = await fetch(`${model}/model.bpk`);
  if (!response.ok) throw new Error(`model.bpk: HTTP ${response.status}`);
  const size = Number(response.headers.get("Content-Length"));
  if (!size) throw new Error("model.bpk: the server sent no Content-Length");
  const buffer = new WeightsBuffer(size);
  let at = 0;
  for await (const part of response.body) {
    if (at + part.length > buffer.len) throw new Error("model.bpk is longer than its Content-Length");
    // A view is valid only until the module allocates again: take a fresh one for every chunk,
    // and call nothing else in the module while filling.
    buffer.view(at, part.length).set(part);
    at += part.length;
  }
  if (at !== buffer.len) throw new Error("The download of model.bpk broke off");
  const aligner = await Aligner.loadBuffer(config, buffer, { f16: true });
  ```
- Models for other languages: <https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models>.

The page that uses this module is in
[`voxalign-wasm/web`](https://github.com/AxonPod/voxalign/tree/master/voxalign-wasm/web).
