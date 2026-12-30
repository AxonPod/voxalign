import { openDiary } from "./diary.js";
import { OPFS_DIR, opfsName } from "./model-store.js";

// Which build of the page this is (written by the release workflow); missing in a local copy.
const BUILD = await fetch("build.json", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);

const MODELS = await fetch("models.json").then((r) => r.json()).then((list) => list.models).catch((e) => {
  const note = document.getElementById("browser");
  note.textContent = "The list of models could not be loaded. Reload the page.";
  note.className = "bad";
  throw e;
});
const EXAMPLES = {
  English: { emma: "Emma, 9 s" },
  Polish: { iwona: "Iwona, 7 s", ryszard: "Ryszard, a long story, 85 s" },
};
const RATE = 16000;
const MAX_MINUTES = 30;
const PEAKS_PER_SECOND = 100;

const $ = (id) => document.getElementById(id);
const audio = $("audio");
// WebGPU was tried in these and works; in Safari it fails.
// An iPad says that it is a Mac, but a Mac has no touch screen.
const mobile = /Mobi|Android/.test(navigator.userAgent)
  || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
// Safari's engine, which every browser on an iPhone or iPad uses: its WebGPU loses the device when a
// whole forward pass is queued at once.
const webkit = /iPhone|iPad|iPod/.test(navigator.userAgent)
  || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)
  || (/Safari\//.test(navigator.userAgent) && !/Chrome\/|Chromium\/|Edg\//.test(navigator.userAgent));
const recommended = !mobile
  && (navigator.userAgentData?.brands.some((b) => b.brand === "Chromium") || /Firefox\//.test(navigator.userAgent));

let worker = null;
let recording = null; // { samples, peaks, duration }
let result = null;
let problem = "Choose a recording."; // Why there is no recording.
let started = 0; // Words whose start has been played.
let loads = 0; // Numbers the recordings, so that a slow one cannot replace a newer one.
// The diagnostic log. localStorage can be missing, or throw when it is merely touched (old Safari, private window).
const diary = openDiary((() => { try { return globalThis.localStorage ?? null; } catch { return null; } })());

const model = () => MODELS[$("model").selectedIndex];
/** The weights chosen for the model: the full file, or the compact (8-bit) one where there is one. */
const weights = () => ($("variant").value === "compact" && model().compact) || { weights: model().weights, size: model().size };

$("browser").textContent = mobile
  ? "Phones and tablets have little memory, so we recommend the compact model."
  : recommended ? "Your browser is a good choice. For the best experience we recommend Chrome or Firefox on a computer."
  : "For the best experience we recommend Chrome or Firefox on a computer. In other browsers this page may fail, especially with WebGPU.";
$("browser").className = recommended ? "" : "other";

// ---- Settings ----

for (const { name, id } of MODELS) $("model").add(new Option(name, id));
$("model").value = "AxonPod/voxalign-xlsr-53-english";

function showModel() {
  $("card").href = `https://huggingface.co/${model().id}`;
  $("variant-field").hidden = !model().compact;
  $("size").textContent = `${Math.round(weights().size / 1e6)} MB`;
  $("language-field").hidden = model().language !== null; // Other models know their language.
}
// Phones have little memory: the compact model.
$("variant").value = mobile ? "compact" : "full";
showModel();

const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
// Whether the GPU can compute in 16 bits (WebGPU's shader-f16).
const halfGpu = Boolean(adapter?.features.has("shader-f16"));
$("webgpu").disabled = !adapter;
$("webgpu").checked = Boolean(adapter) && recommended;

function showWebgpu() {
  $("webgpu-hint").textContent = !adapter ? "WebGPU is not available in this browser."
    : !$("webgpu").checked ? "Without WebGPU this is slower."
    : recommended ? ""
    : "WebGPU may fail in this browser. If it does, turn it off.";
  // 16 bits on the GPU need WebGPU with shader-f16.
  $("half").disabled = !$("webgpu").checked || !halfGpu;
  if ($("half").disabled) $("half").checked = false;
  if (!halfGpu) $("half-hint").textContent = "This GPU cannot compute in 16 bits (no shader-f16).";
}
showWebgpu();

$("model").onchange = () => { stop(); showModel(); };
$("variant").onchange = () => { stop(); showModel(); };
// A new device, so a new worker.
// A new GPU device, so a new worker.
$("memory").onchange = stop;
$("half").onchange = stop;
$("webgpu").onchange = () => { stop(); showWebgpu(); };
$("text").oninput = $("language").oninput = reset;

// ---- Messages ----

function show(message, { percent, error = false } = {}) {
  $("status").hidden = !message;
  $("status").classList.toggle("error", error);
  $("message").textContent = message;
  $("progress").hidden = error;
  if (percent === undefined) $("progress").removeAttribute("value");
  else $("progress").value = percent;
}

/** Ends the worker, which also frees the model's memory. */
function stop() {
  endWorker();
  reset();
}

function endWorker() {
  if (worker && diary.unfinished()) diary.finish("stopped");
  worker?.terminate();
  worker = null;
  lock(false);
}

/** While the model is downloading, changes to the recording and text would lose the download. */
function lock(on) {
  $("text").readOnly = $("language").readOnly = on;
  $("example").disabled = $("file").disabled = on;
}

/** Forgets the result; ends the worker only if it is busy. */
function reset() {
  if ($("align").disabled) {
    endWorker();
    $("align").disabled = false;
  }
  result = null;
  $("result").hidden = true;
  show("");
  draw();
}

// ---- Recording ----

async function loadRecording(blob, name) {
  const load = ++loads;
  audio.pause();
  reset();
  recording = null;
  $("player").hidden = true;
  $("file-name").textContent = name;
  problem = "Wait until the recording is loaded.";
  const refuse = (message) => { problem = message; show(message, { error: true }); };
  let decoded;
  try {
    decoded = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer());
  } catch {
    if (load === loads) refuse("This browser cannot read this file.");
    return;
  }
  if (load !== loads) return;
  if (decoded.duration > MAX_MINUTES * 60) {
    refuse(`This page accepts recordings up to ${MAX_MINUTES} minutes. For longer ones use the voxalign command-line program.`);
    return;
  }
  const samples = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c);
    for (let i = 0; i < samples.length; i++) samples[i] += channel[i] / decoded.numberOfChannels;
  }
  const step = RATE / PEAKS_PER_SECOND;
  const peaks = Float32Array.from({ length: Math.ceil(samples.length / step) }, (_, p) => {
    let peak = 0;
    for (const x of samples.subarray(p * step, (p + 1) * step)) peak = Math.max(peak, Math.abs(x));
    return peak;
  });
  const loudest = peaks.reduce((a, b) => Math.max(a, b), 0.01);
  recording = { samples, peaks: peaks.map((p) => p / loudest), duration: decoded.duration };
  URL.revokeObjectURL(audio.src);
  audio.src = URL.createObjectURL(blob);
  $("seek").max = decoded.duration;
  $("player").hidden = false;
  show("");
  draw();
}

function loadFile(file) {
  $("example").value = "";
  loadRecording(file, file.name);
}
$("file").onchange = () => { if ($("file").files[0]) loadFile($("file").files[0]); };
for (const [language, examples] of Object.entries(EXAMPLES)) {
  const group = document.createElement("optgroup");
  group.label = language;
  for (const [name, label] of Object.entries(examples)) group.append(new Option(label, name));
  $("example").append(group);
}
$("example").onchange = async () => {
  const name = $("example").value;
  const language = $("example").selectedOptions[0].parentElement.label;
  if (!name) return;
  try {
    const [sound, text] = await Promise.all(["wav", "txt"].map((e) => fetch(`examples/${name}.${e}`)));
    if (!sound.ok || !text.ok) throw new Error();
    const [blob, words] = [await sound.blob(), (await text.text()).trim()];
    if (name !== $("example").value) return;
    if (model().name !== language) {
      $("model").selectedIndex = MODELS.findIndex((m) => m.name === language);
      $("model").onchange();
    }
    $("text").value = words;
    $("file").value = "";
    await loadRecording(blob, `${name}.wav`);
  } catch {
    show("The example could not be loaded.", { error: true });
  }
};

let drags = 0; // Entering a child element comes before leaving its parent.
const hasFile = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (e) => { if (!hasFile(e)) return; drags++; document.body.classList.add("dragging"); });
addEventListener("dragleave", (e) => { if (hasFile(e) && --drags <= 0) endDrag(); });
addEventListener("dragover", (e) => { if (hasFile(e)) e.preventDefault(); });
addEventListener("drop", (e) => {
  if (!hasFile(e)) return; // Text dropped into the text field.
  e.preventDefault();
  endDrag();
  if ($("file").disabled) return;
  const file = e.dataTransfer.files[0];
  if (file) { $("file").value = ""; loadFile(file); }
});
function endDrag() { drags = 0; document.body.classList.remove("dragging"); }

// ---- Alignment ----

$("form").onsubmit = (e) => {
  e.preventDefault();
  if (!recording) return show(problem, { error: true });
  if (!$("text").value.trim()) return show("Enter the text of the recording.", { error: true });
  reset();
  $("align").disabled = true;
  show("Preparing…");
  startDiary();
  if (!worker) {
    worker = startWorker();
    lock(true);
  }
  const samples = recording.samples.slice();
  worker.postMessage({
    model: { config: model().config, weights: weights().weights, size: weights().size }, webgpu: $("webgpu").checked, f16: advanced().f16,
    // The Debug section: how often to wait for the device (and log the stage), the windows of audio.
    debug: advanced(),
    samples, text: $("text").value,
    language: $("language-field").hidden ? "" : $("language").value.trim(),
  }, [samples.buffer]);
};

function startWorker() {
  const webgpu = $("webgpu").checked;
  const started = new Worker("worker.js", { type: "module" });
  const fail = (message, fatal) => {
    if (fatal) endWorker();
    lock(false);
    $("align").disabled = false;
    show(message, { error: true });
  };
  started.onmessage = ({ data }) => {
    if (worker !== started) return;
    if (data.type === "log") {
      note(data.stage, data.detail);
      // The module is compiled with the commit it was built from: another one means a cached old file.
      if (data.stage === "init" && BUILD && !String(data.detail).includes(BUILD.commit.slice(0, 7))) {
        note("warning", "the module is from another build than the page (an old file in the cache?)");
      }
    }
    if (data.type === "progress") showProgress(data);
    if (data.type === "stored") showStorage();
    if (data.type === "result") {
      $("align").disabled = false; show(""); finishDiary("done"); showResult(data.result);
      dispatchEvent(new CustomEvent("voxalign:done", { detail: { result: data.result } }));
    }
    if (data.type === "error") {
      finishDiary(`error: ${data.message}`);
      const reason = data.crashed ? "The browser ran out of memory or the module crashed.\n"
        : data.fatal && webgpu ? "WebGPU failed in this browser, so the page switched back to the CPU. Try again.\n" : "";
      if (data.fatal && webgpu) safeSettings();
      fail(reason + data.message, data.fatal);
      dispatchEvent(new CustomEvent("voxalign:done", { detail: { error: data.message } }));
    }
  };
  started.onerror = (e) => {
    if (worker === started) finishDiary(`error: the worker crashed: ${e.message ?? ""}`);
    if (worker === started) {
      fail(`The browser ran out of memory or the module crashed.\n${e.message ?? ""}`, true);
      dispatchEvent(new CustomEvent("voxalign:done", { detail: { error: `the worker crashed: ${e.message ?? ""}` } }));
    }
  };
  return started;
}

function showProgress({ stage, done, total }) {
  if (stage !== "download") lock(false);
  const percent = Math.floor((100 * done) / total);
  if (stage === "download") show(`Downloading the model: ${percent}% of ${Math.round(total / 1e6)} MB`, { percent });
  if (stage === "load") show("Loading the model…");
  if (stage === "align") show(`Aligning: ${percent}%`, done ? { percent } : {});
}

// ---- Result ----

function showResult(aligned) {
  result = { ...aligned, segments: aligned.elements.filter((e) => e.type === "aligned") };
  started = 0;
  $("words").replaceChildren(...result.segments.flatMap((segment) => {
    const word = document.createElement("button");
    word.type = "button";
    word.textContent = segment.text;
    word.title = `${segment.start.toFixed(2)}–${segment.end.toFixed(2)} s`;
    word.onclick = () => { audio.currentTime = segment.start; audio.play(); };
    return [word, " "];
  }));
  const warnings = [];
  if (result.dropped.length) warnings.push(`Characters the model cannot spell were skipped: ${result.dropped.join(" ")}`);
  const unspelled = result.elements.filter((e) => e.type === "unaligned").flatMap((e) => e.text.split(/\s+/).filter(Boolean));
  if (unspelled.length) {
    warnings.push(`These units have nothing the model can spell (e.g. numbers) and get no own time span: ${unspelled.join(" ")}`);
  }
  $("warning").textContent = warnings.join(". ");
  $("result").hidden = false;
  draw();
}

$("download").onclick = () => {
  const { segments } = result;
  const text = result.source.split(/\r?\n/).join(" ").trim(); // As the command-line program does.
  const json = JSON.stringify({ text, segments: segments.map(({ start, end, text, score }) => ({ start, end, text, score })) }, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([json + "\n"], { type: "application/json" }));
  link.download = `${$("file-name").textContent.replace(/\.[^.]*$/, "")}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
};

// ---- Player ----

$("play").onclick = () => { if (audio.paused) audio.play(); else audio.pause(); };
$("seek").oninput = () => { audio.currentTime = $("seek").value; draw(); };
audio.onplay = () => { $("play").textContent = "Pause"; follow(); };
audio.onpause = () => { $("play").textContent = "Play"; };
audio.onseeked = draw;
new ResizeObserver(draw).observe($("strip"));

function follow() {
  draw();
  if (!audio.paused) requestAnimationFrame(follow);
}

const clock = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

/** Seconds shown, and the time at the left edge: the playhead stays in the middle. */
function view() {
  const seconds = Math.min($("strip").clientWidth / 170, recording.duration);
  const left = audio.currentTime - seconds / 2;
  return { seconds, left: Math.max(0, Math.min(left, recording.duration - seconds)) };
}

$("strip").onclick = (e) => {
  const { seconds, left } = view();
  audio.currentTime = left + (e.offsetX / $("strip").clientWidth) * seconds;
};

function draw() {
  if (!recording || $("player").hidden) return;
  const now = audio.currentTime;
  $("seek").value = now;
  $("time").textContent = `${clock(now)} / ${clock(recording.duration)}`;
  const spoken = result?.segments.findIndex((s) => s.start <= now && now < s.end) ?? -1;
  const sung = spoken < 0 ? 0 : (now - result.segments[spoken].start) / (result.segments[spoken].end - result.segments[spoken].start);
  const count = now > 0 ? (result?.segments.filter((s) => s.start <= now).length ?? 0) : 0;
  if (count !== started) {
    started = count;
    [...$("words").children].forEach((w, i) => w.classList.toggle("past", i < count));
  }
  document.querySelector("#words .spoken")?.classList.remove("spoken");
  const word = $("words").children[spoken];
  if (result && word) {
    word.classList.add("spoken");
    word.style.setProperty("--sung", `${100 * sung}%`);
    const box = $("words");
    if (!audio.paused && (word.offsetTop < box.offsetTop + box.scrollTop || word.offsetTop + word.offsetHeight > box.offsetTop + box.scrollTop + box.clientHeight)) {
      box.scrollTop = word.offsetTop - box.offsetTop - 8;
    }
  }

  const canvas = $("strip");
  const [width, height] = [canvas.clientWidth, canvas.clientHeight];
  canvas.width = width * devicePixelRatio;
  canvas.height = height * devicePixelRatio;
  const g = canvas.getContext("2d");
  g.scale(devicePixelRatio, devicePixelRatio);
  const { seconds, left } = view();
  const x = (time) => ((time - left) / seconds) * width;
  const wave = height - 48; // The words are below the sound.

  if (result && spoken >= 0) {
    const s = result.segments[spoken];
    g.fillStyle = "#ffd84a26";
    g.fillRect(x(s.start), 0, x(s.end) - x(s.start), wave);
  }
  for (let px = 0; px < width; px += 4) {
    const time = left + (px / width) * seconds;
    const from = Math.floor(time * PEAKS_PER_SECOND);
    const peak = Math.max(0.015, ...recording.peaks.subarray(from, from + Math.ceil((4 / width) * seconds * PEAKS_PER_SECOND)));
    const h = peak * (wave - 12);
    g.fillStyle = time < now ? "#b9dcec" : "#4f7d95";
    g.fillRect(px, (wave - h) / 2, 2.5, h);
  }
  g.font = `600 14px ${getComputedStyle(canvas).fontFamily}`;
  g.textBaseline = "middle";
  result?.segments.forEach((s, i) => {
    const [a, b] = [x(s.start), x(s.end)];
    if (b < 0 || a > width) return;
    g.save();
    g.beginPath();
    g.roundRect(a + 1, wave + 8, Math.max(2, b - a - 2), 32, 5);
    g.fillStyle = i === spoken ? "#fff0b5" : "#243442";
    g.fill();
    g.clip();
    if (i === spoken) {
      g.fillStyle = "#ffd84a";
      g.fillRect(a, wave + 8, (b - a) * sung, 32);
    }
    g.fillStyle = i === spoken ? "#13202b" : now > 0 && s.end <= now ? "#b9dcec" : "#e6edf2";
    const text = g.measureText(s.text).width;
    g.fillText(s.text, Math.max(a + 5, (a + b - text) / 2), wave + 25);
    g.restore();
  });
  g.fillStyle = "#ffd84a";
  g.fillRect(x(now) - 1, 0, 2, wave);
}

// ---- Downloaded models ----

/** The directory of the models in the origin private file system, or null. */
let storageCheck = []; // What the last look at the stored models found, for the diagnostic log.
const describe = (e) => `${e?.name}: ${e?.message}`;

async function opfsModels() {
  let root;
  try {
    root = await navigator.storage.getDirectory();
  } catch (e) {
    storageCheck.push(`OPFS root: ${describe(e)}`);
    return null; // No OPFS in this browser.
  }
  try {
    return await root.getDirectoryHandle(OPFS_DIR);
  } catch (e) {
    storageCheck.push(`OPFS ${OPFS_DIR}: ${describe(e)}`);
    return null; // Nothing stored.
  }
}

/** Whether the OPFS directory `name` holds a finished model: the config is written last. */
async function finished(dir, name) {
  let model;
  try {
    model = await dir.getDirectoryHandle(name);
  } catch {
    return false;
  }
  try {
    await model.getFileHandle("voxalign.json");
    storageCheck.push(`OPFS model ${decodeURIComponent(name).split("/")[4] ?? name}: finished`);
    return true;
  } catch (e) {
    storageCheck.push(`OPFS model ${decodeURIComponent(name).split("/")[4] ?? name}: no config (${e?.name})`);
    return false;
  }
}

/** URLs of the weights of the finished models, in OPFS and in Cache Storage. */
async function storedWeights() {
  storageCheck = [];
  const urls = new Set();
  // Opening a cache would create it. Storage can be missing (private window).
  try {
    if (await globalThis.caches?.has("voxalign-v1")) {
      for (const request of await (await caches.open("voxalign-v1")).keys()) {
        if (request.url.endsWith(".bpk")) urls.add(request.url);
      }
    }
  } catch (e) {
    storageCheck.push(`Cache Storage: ${describe(e)}`); // No Cache Storage here.
  }
  storageCheck.push(`Cache Storage: ${urls.size} model(s)`);
  const dir = await opfsModels();
  if (dir) {
    // Each known model by name: listing a directory may not work in older Safari.
    for (const url of MODELS.flatMap((m) => [m.weights, m.compact?.weights].filter(Boolean))) {
      if (await finished(dir, opfsName(url))) urls.add(url);
    }
    try {
      const names = [];
      for await (const name of dir.keys()) names.push(name);
      storageCheck.push(`OPFS listing: ${names.length} entr${names.length === 1 ? "y" : "ies"}`);
      for (const name of names) if (await finished(dir, name)) urls.add(decodeURIComponent(name));
    } catch (e) {
      storageCheck.push(`OPFS listing: ${describe(e)}`); // Models no longer in the list are only missed.
    }
  }
  return [...urls];
}

async function showStorage() {
  const models = (await storedWeights())
    .map((url) => {
      const m = MODELS.find((m) => m.weights === url);
      if (m) return m;
      const c = MODELS.find((m) => m.compact?.weights === url);
      return c ? { name: `${c.name} (compact)`, size: c.compact.size } : { name: "an older one", size: MODELS[0].size };
    });
  // A directory without a finished model is a download that did not finish; it takes space too.
  const unfinished = !models.length && Boolean(await opfsModels());
  const size = models.reduce((sum, m) => sum + m.size, 0);
  $("storage").hidden = !models.length && !unfinished;
  storageCheck.push(`shown: ${$("storage").hidden ? "nothing" : unfinished ? "an unfinished download" : models.map((m) => m.name).join(", ")}`);
  showDiary();
  if (!$("storage").hidden) $("cleared").hidden = true;
  $("stored").textContent = unfinished
    ? "Your browser keeps an unfinished download of a model on this computer's disk. Recordings and texts are not kept."
    : `Your browser keeps ${models.length === 1 ? "a model" : `${models.length} models`} on this computer's disk, so that the next visit starts faster: ${models.map((m) => m.name).join(", ")}, about ${(size / 1e9).toFixed(1)} GB. Recordings and texts are not kept.`;
}
// An exception here would otherwise go unnoticed: the log shows it.
showStorage().catch((e) => { storageCheck.push(`failed: ${describe(e)}`); showDiary(); });

$("clear").onclick = async () => {
  if ($("align").disabled) stop();
  else endWorker(); // Keeps the result.
  try {
    // Entry by entry: a browser may keep the files of a deleted cache while it is still open.
    if (globalThis.caches) {
      const cache = await caches.open("voxalign-v1");
      for (const request of await cache.keys()) await cache.delete(request);
      await caches.delete("voxalign-v1");
    }
  } catch {
    // No Cache Storage here; OPFS is still deleted below.
  }
  // The ended worker may hold a file open for a moment.
  for (let attempt = 0; attempt < 5 && (await opfsModels()); attempt++) {
    try {
      await (await navigator.storage.getDirectory()).removeEntry(OPFS_DIR, { recursive: true });
    } catch {
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
  }
  await showStorage();
  const left = (await storedWeights()).length > 0 || Boolean(await opfsModels());
  $("cleared").textContent = left
    ? "Some files could not be deleted: they are in use, probably by this page in another tab. Close the other tabs and try again."
    : "Deleted. The models are no longer on your computer.";
  $("cleared").classList.toggle("failed", left);
  $("cleared").hidden = false;
};

// ---- Diagnostic log ----

function showDiary() {
  const check = storageCheck.length ? `Stored models on this visit:\n${storageCheck.map((l) => `  ${l}`).join("\n")}\n\n` : "";
  const text = check + diary.text();
  $("diary").hidden = !text;
  $("diary-text").textContent = text;
}

function note(stage, detail) {
  diary.add(stage, detail);
  showDiary();
  // For the benchmark, which reads the numbers of each attempt from the log.
  dispatchEvent(new CustomEvent("voxalign:log", { detail: { stage, detail } }));
}

function finishDiary(outcome) {
  diary.finish(outcome);
  showDiary();
}

function startDiary() {
  $("unfinished").hidden = true;
  const memory = navigator.deviceMemory ? `, device memory ${navigator.deviceMemory} GB` : "";
  const page = BUILD ? `page ${BUILD.commit.slice(0, 7)} (${BUILD.ref}, built ${BUILD.built})` : "page: local build";
  diary.start(`${navigator.userAgent}${memory}`);
  note("build", page);
  const variant = weights().weights === model().weights ? "full" : "compact";
  // The name of an example, but not of the user's own file: the log may be shared.
  const source = $("example").value ? `example ${$("example").value}` : "own file";
  // Every choice of the form, so that the log says what was switched on.
  note("attempt", `${model().id} ${variant}, ${$("webgpu").checked ? "WebGPU" : "CPU"}, ${source}, ${recording.duration.toFixed(1)} s, ${worker ? "model already loaded" : "new worker"}`);
  note("settings", describeAdvanced());
  navigator.storage?.estimate?.()
    .then(({ usage, quota }) => note("storage", `${Math.round(usage / 1e6)} MB used of ${Math.round(quota / 1e6)} MB`))
    .catch(() => {});
}

async function copyDiary(button, from = "diary-text") {
  try {
    await navigator.clipboard.writeText($(from).textContent);
    button.textContent = "Copied";
    // Back after a moment: a later log would otherwise look copied too.
    clearTimeout(button.restore);
    button.restore = setTimeout(() => { button.textContent = button.dataset.label; }, 2000);
  } catch {
    // No clipboard: select the text so that it can be copied by hand.
    $(from).closest("details").open = true;
    getSelection().selectAllChildren($(from));
  }
}
for (const id of ["copy-diary", "copy-unfinished", "copy-bench"]) $(id).dataset.label = $(id).textContent;
$("copy-bench").onclick = () => copyDiary($("copy-bench"), "bench-text");
$("copy-diary").onclick = () => copyDiary($("copy-diary"));
$("copy-unfinished").onclick = () => copyDiary($("copy-unfinished"));

// The user closed the page: that is not a crash.
addEventListener("pagehide", () => { if (diary.unfinished()) diary.finish("page closed"); });

if (diary.unfinished()) {
  $("unfinished").hidden = false;
  $("diary").open = true;
}
showDiary();

// ---- Advanced settings ----

/** The settings that take effect, with "automatic" resolved for this browser and device. */
function advanced() {
  const gpu = $("webgpu").checked;
  // On WebGPU windows of 5 s with 1 s of context: Safari loses the device with 10 + 2 s whatever the
  // memory (benchmark on a Mac); on the CPU the defaults. On an iPhone or iPad Safari also needs
  // to be waited for every 8 stages.
  const phone = gpu && webkit && mobile;
  const pick = (id, auto) => ($(id).value === "auto" ? auto : Number($(id).value));
  return {
    sync: gpu ? pick("sync", phone ? 8 : 0) : 0,
    window: pick("window", gpu ? 5 : 10),
    context: pick("context", gpu ? 1 : 2),
    pieces: pick("pieces", 0),
    free: gpu && $("free").checked,
    // 16 bits only where the GPU computes in them: on the CPU WebAssembly has no 16-bit arithmetic.
    f16: gpu && halfGpu && $("half").checked,
    memory: $("memory").value,
  };
}

/** One line for the log: every advanced setting and whether it was chosen or automatic. */
function describeAdvanced() {
  const a = advanced();
  const how = (id) => ($(id).value === "auto" ? " (automatic)" : "");
  const parts = [
    `window ${a.window} s${how("window")}`,
    `context ${a.context} s${how("context")}`,
    a.pieces ? `convolutions in pieces of ${a.pieces} s${how("pieces")}` : `convolutions on the whole window${how("pieces")}`,
  ];
  if ($("webgpu").checked) {
    parts.push(a.sync ? `waiting every ${a.sync} stage(s)${how("sync")}` : `no waiting${how("sync")}`);
    parts.push(a.free ? "freeing GPU memory after each window" : "not freeing GPU memory");
    parts.push(`memory pages ${a.memory}`);
    parts.push(a.f16 ? "16-bit on the GPU" : `32-bit on the GPU${halfGpu ? "" : " (no shader-f16)"}`);
  }
  return parts.join(", ");
}

/** After WebGPU failed: the CPU and the automatic settings, which work everywhere. */
function safeSettings() {
  $("webgpu").checked = false;
  for (const id of ["sync", "window", "context", "pieces"]) $(id).value = "auto";
  $("memory").value = "adaptive";
  $("half").checked = false;
  showWebgpu();
  note("settings", "WebGPU failed: back to the CPU and the automatic settings");
}

// ---- Benchmark ----

// Every combination on the chosen recording, one after another, each in a new worker; the state is
// saved after every step, so that a page closed for lack of memory continues after a reload.
const BENCH = "voxalign-bench";
const benchStore = (() => { try { return globalThis.localStorage ?? null; } catch { return null; } })();
const loadBench = () => { try { return JSON.parse(benchStore?.getItem(BENCH) ?? "null"); } catch { return null; } };
const saveBench = (state) => { try { benchStore?.setItem(BENCH, JSON.stringify(state)); } catch { /* only in memory */ } };

function benchConfigs() {
  const configs = [{ variant: "compact", gpu: false, bits: 32, window: 10, context: 2, pieces: 0, sync: 0 }];
  if (adapter) {
    for (const variant of ["compact", "full"]) {
      for (const bits of halfGpu ? [32, 16] : [32]) {
        for (const [window, context] of [[5, 1], [10, 2]]) {
          configs.push({ variant, gpu: true, bits, window, context, pieces: 0, sync: 0 });
        }
      }
    }
    // Where between 5 + 1 s and 10 + 2 s the device is lost, and whether waiting changes it.
    const bits = halfGpu ? 16 : 32;
    for (const [window, context] of [[6, 1], [7, 1], [8, 1]]) {
      configs.push({ variant: "compact", gpu: true, bits, window, context, pieces: 0, sync: 0 });
    }
    configs.push({ variant: "compact", gpu: true, bits, window: 10, context: 2, pieces: 0, sync: 8 });
  }
  return configs;
}

const benchLabel = (c) => `${c.variant} ${c.gpu ? "WebGPU" : "CPU"} ${c.bits}-bit, window ${c.window}+${c.context} s`
  + `${c.pieces ? `, convolutions in ${c.pieces} s pieces` : ""}${c.sync ? `, waiting every ${c.sync} stages` : ""}`;

/** Sets the form to a combination; a new worker loads the model again. */
function applyBench(c) {
  stop();
  $("variant").value = c.variant;
  showModel();
  $("webgpu").checked = c.gpu;
  showWebgpu();
  $("window").value = String(c.window);
  $("context").value = String(c.context);
  $("pieces").value = String(c.pieces);
  $("sync").value = String(c.sync ?? 0);
  $("free").checked = true;
  $("memory").value = "adaptive";
  $("half").checked = c.bits === 16;
}

/** One alignment with the form as it is: the result or the error, and the log entries of it. */
function alignOnce() {
  return new Promise((resolve) => {
    const entries = [];
    const onLog = (e) => entries.push(e.detail);
    const onDone = (e) => {
      removeEventListener("voxalign:log", onLog);
      removeEventListener("voxalign:done", onDone);
      resolve({ ...e.detail, entries });
    };
    addEventListener("voxalign:log", onLog);
    addEventListener("voxalign:done", onDone);
    $("form").requestSubmit();
  });
}

/** The numbers of one attempt, from its log entries and its result. */
function summarizeBench(c, { result, error, entries }) {
  const find = (stage, re) => {
    const entry = entries.find((x) => x.stage === stage && re.test(String(x.detail)));
    return entry ? Number(String(entry.detail).match(re)[1]) : null;
  };
  const reserved = entries.flatMap((x) => [...String(x.detail ?? "").matchAll(/reserved (\d+) MB/g)].map((m) => Number(m[1])));
  return {
    label: benchLabel(c),
    error: error ?? null,
    load: find("load-end", /^(\d+) ms/),
    speed: find("align-end", /(\d+) ms per second of audio/),
    module: find("align-end", /memory (\d+) MB/) ?? find("load-end", /memory (\d+) MB/),
    gpuPeak: reserved.length ? Math.max(...reserved) : null,
    words: result
      ? result.elements.filter((e) => e.type === "aligned").map((e) => [e.text, Math.round(e.start * 1000), Math.round(e.end * 1000)])
      : null,
  };
}

/** Differences of word boundaries from the reference (the first combination), in milliseconds. */
function benchDiff(words, reference) {
  if (!words || !reference) return "—";
  if (words.length !== reference.length) return `${words.length} words vs ${reference.length}`;
  const d = words.flatMap((w, i) => [Math.abs(w[1] - reference[i][1]), Math.abs(w[2] - reference[i][2])]).sort((a, b) => a - b);
  const over = (100 * d.filter((x) => x > 20).length) / d.length;
  return `median ${d[Math.floor(d.length / 2)]} ms, max ${d.at(-1)} ms, ${over.toFixed(1)} % > 20 ms`;
}

function benchReport(state) {
  const reference = state.results[0]?.words;
  const lines = [
    `voxalign benchmark — page ${BUILD ? `${BUILD.commit.slice(0, 7)} (built ${BUILD.built})` : "local build"}`,
    navigator.userAgent,
    `GPU: ${state.gpu}`,
    `recording: example ${state.example}, ${state.duration} s; started ${state.started}`,
    "",
    "# | combination | result | load | per second of audio | GPU memory peak | module memory | word boundaries vs #1",
  ];
  state.configs.forEach((c, i) => {
    const r = state.results[i];
    const result = !r ? "not run" : r.crashed ? "the page was closed (out of memory?)" : r.error ? `error: ${r.error.split("\n")[0]}` : "ok";
    const n = (v, unit) => (v == null ? "—" : `${v} ${unit}`);
    lines.push(`${i + 1} | ${benchLabel(c)} | ${result} | ${n(r?.load, "ms")} | ${n(r?.speed, "ms")} | ${n(r?.gpuPeak, "MB")} | ${n(r?.module, "MB")} | ${i ? benchDiff(r?.words, reference) : "reference"}`);
  });
  lines.push("", "## Words (start–end in ms)");
  state.configs.forEach((c, i) => {
    const words = state.results[i]?.words;
    if (words) lines.push(`${i + 1}. ${benchLabel(c)}: ${words.map(([t, a, b]) => `${t} ${a}–${b}`).join(", ")}`);
  });
  return lines.join("\n");
}

function showBench(state) {
  $("bench").hidden = false;
  $("bench-text").textContent = benchReport(state);
}

async function runBench(state) {
  $("bench-run").disabled = true;
  for (; state.index < state.configs.length; state.index++) {
    const c = state.configs[state.index];
    $("bench-status").textContent = `Benchmark ${state.index + 1}/${state.configs.length}: ${benchLabel(c)}…`;
    state.running = true;
    saveBench(state);
    applyBench(c);
    state.results[state.index] = summarizeBench(c, await alignOnce());
    state.running = false;
    saveBench(state);
    showBench(state);
  }
  state.finished = true;
  saveBench(state);
  showBench(state);
  stop();
  $("bench-run").disabled = false;
  $("bench-status").textContent = "Benchmark finished: copy the report below.";
  $("bench").open = true;
}

$("bench-run").onclick = async () => {
  if (!recording || !$("example").value) {
    $("bench-status").textContent = "Choose an example first (best: Ryszard).";
    return;
  }
  const gpu = adapter ? `${adapter.info?.vendor ?? "?"} ${adapter.info?.architecture ?? ""}, max buffer ${Math.round(adapter.limits.maxBufferSize / 1e6)} MB, ${halfGpu ? "shader-f16" : "no shader-f16"}` : "no WebGPU";
  const state = {
    example: $("example").value, duration: recording.duration.toFixed(1), gpu, started: new Date().toISOString(),
    configs: benchConfigs(), results: [], index: 0, running: false, finished: false,
  };
  await runBench(state);
};

// A benchmark interrupted by the page being closed continues with the next combination.
{
  const state = loadBench();
  if (state && !state.finished) {
    if (state.running) {
      state.results[state.index] = { label: benchLabel(state.configs[state.index]), crashed: true };
      state.index++;
      state.running = false;
    }
    showBench(state);
    $("advanced").open = true;
    $("bench-status").textContent = `Continuing the benchmark after the page was closed (${state.index}/${state.configs.length} done)…`;
    $("example").value = state.example;
    $("example").onchange().then(() => (recording ? runBench(state) : null));
  } else if (state?.finished) {
    showBench(state);
  }
}
