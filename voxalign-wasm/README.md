# voxalign for the browser

[voxalign](https://github.com/AxonPod/voxalign) finds when each word of a text is spoken in a
recording. This is the same library as a WebAssembly module with JavaScript bindings and TypeScript
types. Serve the files from your own site and import them:

```js
import init, { Aligner } from "./voxalign_wasm.js";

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
- Models for other languages: <https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models>.

The page that uses this module is in
[`voxalign-wasm/web`](https://github.com/AxonPod/voxalign/tree/master/voxalign-wasm/web).
