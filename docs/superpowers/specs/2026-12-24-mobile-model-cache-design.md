# Model download straight to the cache, and a diagnostic log (step 0 of mobile memory)

## Intent

On an iPhone the page downloads the model, then resets before the model is stored, so every visit
starts the 631 MB download again. We want to know where exactly iOS kills the tab, and stop the
download itself from costing memory, so that the model survives in the cache even if loading it
later fails. This is the first step towards running voxalign on phones (later: int8 weights next to
the fp16 ones, fewer copies of the audio, Viterbi with checkpoints, speed-ups).

## Goals

- The weights go from the network to Cache Storage as they arrive, never held whole in memory
  while they are being stored. Download progress is shown as before.
- If storage is missing (private window) or storing fails (quota), the page falls back to today's
  download into memory and says why in the log.
- A log of the last attempt, kept in `localStorage`, survives the tab being killed: device, free
  storage, model, cache hit or miss, download every 10 %, store start/end, read from cache, load
  start/end, align start/end with milliseconds per window and per second of audio, the WebGPU
  error if any, and any other error. Each entry carries the time since the attempt started.
- After a reload, an unfinished attempt is shown above the Align button with its log and a Copy
  button; the log of the last attempt is always available in a collapsed "Diagnostic log" section.
- A preview, started by hand on any branch (a job of `release.yml`), builds the module and deploys the page to
  GitHub Pages (people use the Hugging Face Space; Pages may show a preview).

## Non-goals

- No change to the Rust library, the model format or memory use during loading (that is int8).
- No release, no change to the Space.

## Approaches

- Preview on a separate Hugging Face Space, or Pages of a separate repository: production stays
  untouched, but a Space or repository has to be created. Not needed: the user said Pages may be
  overwritten by previews.
- **Chosen:** Pages of this repository from a hand-started workflow; the `github-pages`
  environment gets a branch rule `*` (agreed by the user).
- Local server over Wi-Fi: rejected, `http://192.168…` is not a secure context, so no Cache
  Storage.

## Decided

- Weights are stored before the config, so a model counts as stored only with both (as today).
- A stored size that differs from `Content-Length` is deleted and reported as a broken download.
- The log is written by the page (the worker posts entries), only the last attempt, at most a few
  hundred lines.

## Assumption to confirm on an iPhone

Chrome streams a `cache.put` body to disk. WebKit may instead read the whole body into memory in
the page's process before storing it; then the iPhone still holds about 631 MB during the store
(and again while reading it back, one after the other, never at once — the old code held both at
once). The log answers it: whether `store-end` is reached, or the tab dies between `store-start`
and `store-end`. The memory saving on iOS is not verified until then.

## Left to the builder

- Wording of the log entries and of the notice.
- How the timing per window is measured (in the worker, from the progress callback).
