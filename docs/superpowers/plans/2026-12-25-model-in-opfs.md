# The model in OPFS — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The worker stores the model in the origin private file system as it downloads; the page lists and deletes models there too.

**Architecture:** `model-store.js` gains an OPFS store in front of the Cache Storage one; it receives the OPFS root directory handle like it receives the cache. Node tests use a fake directory/file/sync-handle.

**Tech Stack:** plain JavaScript, File System API (OPFS, `FileSystemSyncAccessHandle`), `node --test`.

**Spec:** `docs/superpowers/specs/2026-12-25-model-in-opfs-design.md`

## Global Constraints

- OPFS layout: `voxalign-v1/<encodeURIComponent(weights URL)>/model.bpk` and `voxalign.json`; config written last.
- Cache Storage name and keys unchanged (`voxalign-v1`, the two URLs).
- Error messages unchanged (see `model-store.js`).

## Review Focus

- The tab dies during the download: a directory with a partial `model.bpk` and no config must be treated as not stored and overwritten (truncated) by the next download. Test in Task 1.
- OPFS present but `createSyncAccessHandle` missing or throwing (old browsers, main thread): fall back to Cache Storage. Test in Task 1.
- Writing fails midway (quota): no partial directory left, model downloaded into memory. Test in Task 1.
- "Delete downloaded models" while the worker holds the file open: the page ends the worker first (already does); deletion errors must not break the page. Checked in Task 2.
- A model stored in Cache Storage by the previous version is used without downloading. Test in Task 1.

---

### Task 1: OPFS store

**Files:**
- Modify: `voxalign-wasm/web/model-store.js`, `voxalign-wasm/web/worker.js`
- Test: `voxalign-wasm/web-tests/model-store.test.mjs`

**Interfaces:**
- Produces: `fetchModel(model, { opfs, cache, fetch, progress, log })` — `opfs` is the OPFS root `FileSystemDirectoryHandle` or null. Lookup stages: `opfs-hit`, `cache-hit`, `not-stored`, `no-storage`. Store stages: `store-start` (detail starts with `OPFS` or `Cache`), `store-end` (after the config is written), `store-failed` (detail starts with the storage name). Read stages unchanged.
- Exports `OPFS_DIR = "voxalign-v1"` and `opfsName(weightsUrl)` for the page.

- [ ] **Step 1: Tests first** with a fake OPFS (directories, files, sync handles with `write(buf, {at})`, `getSize`, `truncate`, `flush`, `close`, `getFile()`; `NotFoundError` for missing entries; switches for "no sync handle" and "write fails after N bytes"): stores into OPFS while downloading; uses OPFS without downloading; uses a Cache Storage model of the previous version; a broken download leaves nothing in OPFS; a short download leaves nothing in OPFS; a partial file without config is downloaded again; falls back to memory when writing to OPFS fails; falls back to Cache Storage when a sync handle cannot be opened; the model counts as stored before it is read back (OPFS). Existing Cache Storage tests keep `opfs: null`, stage names updated.
- [ ] **Step 2: Run** `node --test voxalign-wasm/web-tests/` — new tests fail.
- [ ] **Step 3: Implement**; worker passes `await navigator.storage?.getDirectory?.()` (null on failure).
- [ ] **Step 4: Run** — all pass.
- [ ] **Step 5: Commit.**

### Task 2: The page lists and deletes OPFS models; check and preview

**Files:**
- Modify: `voxalign-wasm/web/app.js`

- [ ] **Step 1:** `showStorage` collects weights URLs from Cache Storage keys (`.bpk`) and from the names of the directories under `OPFS_DIR` (decoded); `#clear` also removes `OPFS_DIR` recursively. Every OPFS call guarded.
- [ ] **Step 2: Check in headless Chrome** (fresh profile): first run stores in OPFS (`store-start OPFS`), second run `opfs-hit`; the storage note names the model; "Delete downloaded models" empties OPFS (`navigator.storage.getDirectory()` has no `voxalign-v1`).
- [ ] **Step 3: Commit, push, run the preview** (`gh workflow run release.yml --ref mobile-memory`).
