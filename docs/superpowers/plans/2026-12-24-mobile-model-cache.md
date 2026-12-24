# Model download straight to the cache, and a diagnostic log — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The page stores the model in Cache Storage while it downloads, keeps a log of the last attempt that survives the tab being killed, and can be previewed on GitHub Pages from any branch.

**Architecture:** Two small ES modules next to the page: `model-store.js` (download → cache, used by the worker) and `diary.js` (the log in `localStorage`, used by the page). Both take their browser objects as arguments, so Node's built-in test runner tests them with fakes. The worker posts log entries; the page writes them.

**Tech Stack:** plain JavaScript ES modules, Web Streams, Cache Storage, `node --test` (Node ≥ 20, no dependencies), GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-24-mobile-model-cache-design.md`

## Global Constraints

- No change to the Rust crates or the model format; the release workflow only gains a preview job that never runs for tags.
- Cache name stays `voxalign-v1`; keys stay the model's `config` and `weights` URLs; weights are put before the config.
- Only the last attempt is logged, at most 300 entries; entries carry milliseconds since the attempt started.
- Page text in English, in the style of the existing page (short plain sentences).
- Tests live outside `voxalign-wasm/web` (that directory is deployed as is): `voxalign-wasm/web-tests/`.

## Review Focus

- The connection breaks mid-download: the partial weights must not stay in the cache (a later visit would load a truncated file). Test in Task 1.
- `cache.put` rejects (quota on an iPhone): the model is downloaded again into memory and the reason is logged; the page still works. Test in Task 1.
- A response without `Content-Length` (some proxies): today it is an error; keep it a clear error, never a cached file of unknown size. Test in Task 1.
- `localStorage` missing or full (private window in old Safari throws on `setItem`): logging must never break alignment. Test in Task 2.
- The tab dies between "load start" and the next entry: after reload the notice shows, and the next attempt replaces the old log. Test in Task 2.

---

### Task 1: Download straight to the cache

**Files:**
- Create: `voxalign-wasm/web/model-store.js`
- Create: `voxalign-wasm/web-tests/model-store.test.mjs`
- Modify: `voxalign-wasm/web/worker.js` (replace `fetchModel`, `get`, `download` by the module)
- Modify: `.github/workflows/ci.yml` (add `- run: node --test voxalign-wasm/web-tests/` to job `test`)

**Interfaces:**
- Produces: `export async function fetchModel({ config, weights }, { cache, fetch, progress, log }) → { config: string, weights: Uint8Array }`
  - `cache`: a `Cache` or `null`; `fetch`: like global `fetch`; `progress(done, total)`; `log(stage, detail?)` with stage strings `cache-hit`, `cache-miss`, `no-cache`, `store-start`, `store-end`, `store-failed`, `read-start`, `read-end`, `download-start`, `download-end`.
  - Errors thrown keep today's messages: `"The model could not be downloaded. Check the connection and try again."`, `` `The model could not be downloaded (HTTP ${status}).` ``, `"The download of the model broke off. Try again."`.
  - Posting `{ type: "stored" }` stays in the worker: `fetchModel` returns, and the worker posts it when the log shows `store-end` (pass a `log` that does both).

- [ ] **Step 1: Write the failing tests** in `model-store.test.mjs` with a fake cache (a `Map` from URL to the `Uint8Array` read from the put `Response`; `put` reads the whole body, `match` returns `new Response(bytes)` or `undefined`, `delete` removes) and a fake `fetch` returning `new Response(stream, { headers: { "Content-Length": n } })`:
  - `stores the weights while downloading and returns them`: miss → result bytes equal the served bytes; cache holds both URLs; `progress` last called with `(n, n)`; log stages include `store-start`, `store-end`, `read-end` in that order.
  - `uses the cache without downloading`: both stored → `fetch` never called; log has `cache-hit`.
  - `downloads again when only the weights are stored`: config missing → downloads.
  - `a broken download leaves nothing in the cache`: stream errors after half → rejects with the "broke off" message; `cache.has(weights) === false` and config not stored.
  - `a short download leaves nothing in the cache`: stream ends early (fewer bytes than `Content-Length`) → same.
  - `falls back to memory when storing fails`: `put` rejects with `DOMException("full", "QuotaExceededError")` → resolves with the bytes; `fetch` called twice for the weights; log has `store-failed` with detail containing `QuotaExceededError`.
  - `works without a cache`: `cache: null` → bytes returned; log has `no-cache`.
  - `rejects a response without Content-Length`: rejects with the "broke off" message; nothing stored.
  - `reports HTTP errors`: status 404 → rejects with `"The model could not be downloaded (HTTP 404)."`.

- [ ] **Step 2: Run** `node --test voxalign-wasm/web-tests/` — expected: FAIL, module not found.

- [ ] **Step 3: Implement `fetchModel`** in `model-store.js`. Store path: count bytes in a `TransformStream` piped from the body (calling `progress`), `cache.put(weights, new Response(counted, { headers: { "Content-Length": total } }))`, then if `done !== total` delete and throw; then put the config; then `match` the weights and read `arrayBuffer()` once. Memory path (no cache, or after `store-failed`): today's `download` into one preallocated `Uint8Array`. Any exception from the put that is not a broken stream is `store-failed` → memory path; a broken stream (the counted stream errored or ended short) is the "broke off" error after `cache.delete(weights)`.

- [ ] **Step 4: Run** `node --test voxalign-wasm/web-tests/` — expected: all pass.

- [ ] **Step 5: Use it in `worker.js`**: `import { fetchModel } from "./model-store.js";`, call with `cache` opened as today (`caches?.open("voxalign-v1").catch(() => null)`), global `fetch` wrapped to pass `{ cache: "no-store" }`.

- [ ] **Step 6: Check in a browser**: `wasm-pack build voxalign-wasm --profile wasm --target web --out-dir web/pkg -- --locked`, `python3 -m http.server -d voxalign-wasm/web 8000`, open `http://localhost:8000` in Chrome, align the Polish example "Iwona": the download progress moves, the result appears, DevTools → Application → Cache Storage → `voxalign-v1` holds both files; reload and align again: no download.

- [ ] **Step 7: Commit** `git commit -m "Page: the model goes straight from the network into the cache" -- voxalign-wasm/web/model-store.js voxalign-wasm/web/worker.js voxalign-wasm/web-tests/model-store.test.mjs .github/workflows/ci.yml`

### Task 2: The diagnostic log

**Files:**
- Create: `voxalign-wasm/web/diary.js`
- Create: `voxalign-wasm/web-tests/diary.test.mjs`
- Modify: `voxalign-wasm/web/worker.js`, `voxalign-wasm/web/app.js`, `voxalign-wasm/web/index.html`, `voxalign-wasm/web/style.css`

**Interfaces:**
- Consumes: the `log(stage, detail)` stages from Task 1.
- Produces: `export function openDiary(storage, now = Date.now) → { start(info), add(stage, detail), finish(outcome), unfinished(), text() }`, stored under key `voxalign-diary` as `{ started, finished: boolean, entries: [{ ms, stage, detail }] }`.
  - `start(info)` replaces the previous attempt and adds entry `start` with `info` (user agent, model id, WebGPU on/off, seconds of audio, `navigator.storage.estimate()` usage/quota in MB, `navigator.deviceMemory` if any).
  - `finish(outcome)` adds `outcome` (`done` or `error: …`) and sets `finished`.
  - `unfinished()` → the attempt if it was started and not finished, else `null`.
  - `text()` → one line per entry: `+12.345 s  stage  detail`.
  - Every method swallows storage exceptions.
- Worker messages: `{ type: "log", stage, detail }`. Worker stages beyond Task 1: `init`, `load-start`, `load-end`, `align-start`, `window` (detail `"<done>/<total> <ms> ms"`), `align-end` (detail `"<ms> ms, <ms per second of audio> ms/s"`), `error` (message, and for WebGPU the full message).

- [ ] **Step 1: Write the failing tests** in `diary.test.mjs` with a fake storage (object with `getItem`/`setItem`) and a fake clock:
  - `keeps the entries of the attempt with times`: `start`, clock +1500, `add("load-start")` → `text()` contains `+1.500 s  load-start`.
  - `a new attempt replaces the old one`.
  - `an attempt that was not finished is reported after a reload`: `start`, `add`, new `openDiary(sameStorage)` → `unfinished()` not null with both entries; after `finish("done")` → `null`.
  - `keeps at most 300 entries`: 400 `add` → 300 entries, the `start` entry and the last ones kept.
  - `survives storage that throws`: `setItem` throws → no method throws; `getItem` throws → `unfinished()` is `null`.

- [ ] **Step 2: Run** `node --test voxalign-wasm/web-tests/` — expected: FAIL for `diary`.

- [ ] **Step 3: Implement `openDiary`** in `diary.js`. Write to storage after every entry (the tab can die at any moment).

- [ ] **Step 4: Run** `node --test voxalign-wasm/web-tests/` — expected: all pass.

- [ ] **Step 5: Worker** posts the log messages listed above; the time per window comes from the `onProgress` callback (time between calls); errors are logged before the existing error message.

- [ ] **Step 6: Page.** In `index.html`, above the Align button inside `.settings`: `<div id="unfinished" hidden>` with the text "The previous attempt did not finish. The browser probably closed the page because it ran out of memory. If you report this, copy the log below." and a Copy button; at the end of `<main>`: `<details id="diary"><summary>Diagnostic log</summary><pre id="diary-text"></pre><button type="button" id="copy-diary">Copy</button></details>`, hidden while there is no log. In `app.js`: open the diary with `localStorage` (guarded: `globalThis.localStorage` may throw on access), show the notice and open the details if `unfinished()`, call `start` on submit, `add` on worker `log` and `progress` messages (download every 10 %), `finish` on result and error; the Copy buttons use `navigator.clipboard.writeText` and fall back to selecting the `<pre>`. Styles in `style.css` following the existing `.bad` note.

- [ ] **Step 7: Check in a browser** as in Task 1, Step 6: after an alignment the Diagnostic log lists the stages with times and `window` lines; close the tab during "Loading the model…", reopen: the notice is shown with the log; align again: the notice is gone and the log is new.

- [ ] **Step 8: Commit** `git commit -m "Page: a diagnostic log of the last attempt that survives a crash" -- <the files above>`

### Task 3: Preview on GitHub Pages

A hand-started workflow must already exist on the default branch, so the preview is a job of `release.yml` (which has `workflow_dispatch`); started on a branch, GitHub runs that branch's version of the file.

**Files:**
- Modify: `.github/workflows/release.yml`

- [ ] **Step 1: Add job `preview`** after job `pages`: `if: github.event_name == 'workflow_dispatch' && github.ref != 'refs/heads/master'`, `needs: wasm`, the same permissions, environment and steps as job `pages`. Update the comment at the top: "Started by hand, it only builds; started by hand on a branch other than master, it also publishes the page on GitHub Pages as a preview, until the next release."

- [ ] **Step 2: Allow branches in the environment** (agreed by the user): `gh api -X POST repos/AxonPod/voxalign/environments/github-pages/deployment-branch-policies -f name='*' -f type=branch`; check with `gh api repos/AxonPod/voxalign/environments/github-pages/deployment-branch-policies` that both `v[0-9]*` (tag) and `*` (branch) are listed.

- [ ] **Step 3: Commit, push and run**: commit `.github/workflows/release.yml`; `git push -u origin mobile-memory`; `gh workflow run release.yml --ref mobile-memory`; `gh run watch` until success (jobs `crates-io`, `pypi`, `github-release`, `pages`, `space` skipped); open `https://axonpod.github.io/voxalign/` and check that the Diagnostic log appears after an alignment.
