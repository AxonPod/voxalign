// Gets a model: from storage, or from the network straight into storage, so that a phone never
// holds the downloaded file and the copy being stored at once, and a stored model survives a crash
// while it is being loaded. Storage is the origin private file system (OPFS), written chunk by
// chunk; Safari cannot store a file this large in Cache Storage. Cache Storage is the fallback, and
// holds the models stored by the previous version of the page.
//
// The weights are never held whole in JavaScript: every path writes them chunk by chunk into memory
// the caller allocates (the WebAssembly module's own, so that it loads them without a copy).

const BROKEN = "The download of the model broke off. Try again.";
const ELSEWHERE = "The model is being downloaded in another tab. Try again when it finishes.";

/** The OPFS directory of the page; each model has a directory in it, see `opfsName`. */
export const OPFS_DIR = "voxalign-v1";
/** Name of the OPFS directory of the model with these weights. */
export const opfsName = (weightsUrl) => encodeURIComponent(weightsUrl);
const WEIGHTS_FILE = "model.bpk";
const CONFIG_FILE = "voxalign.json";

/** The download broke off or ended early: storing elsewhere would not help. */
class Broken extends Error {}
/** Storing failed for a reason other than the network (quota): download into memory instead. */
const MEMORY = Symbol("memory");
/** Bytes read from storage at a time. */
const CHUNK = 16 << 20;

/**
 * Returns the text of `voxalign.json` and the memory holding the bytes of `model.bpk`:
 * `{ config, weights }`, where `weights` is what `allocate(size)` returned. That object must have
 * `view(offset, length)`, which returns a `Uint8Array` to write those bytes into, valid only until
 * the next call (a fresh one is taken for every chunk), and may have `free()`, called when the bytes
 * turn out wrong and the memory is not returned. Only one allocation is alive at a time.
 * `opfs` is the OPFS root directory or null, `cache` a Cache or null; `log(stage, detail)` is
 * told every step; `chunk` is how many bytes are read from storage at a time.
 */
export async function fetchModel(model, { opfs, cache, fetch, progress, log, allocate, chunk = CHUNK }) {
  const sink = { allocate, chunk };
  const found = (await fromOpfs(opfs, model, log, sink)) ?? (await fromCache(cache, model, log, sink));
  if (found) return found;
  log(opfs || cache ? "not-stored" : "no-storage");
  const config = await text(fetch, model.config);
  let weights = null;
  if (opfs) weights = await intoOpfs(opfs, model, config, fetch, progress, log, sink);
  if (!weights && cache) weights = await intoCache(cache, model, config, fetch, progress, log, sink);
  if (weights && weights !== MEMORY) return { config, weights };
  return { config, weights: await download(fetch, model.weights, progress, log, sink) };
}

/** The model stored in OPFS, or null. */
async function fromOpfs(opfs, model, log, sink) {
  let config, handle, file;
  try {
    const dir = await (await opfs.getDirectoryHandle(OPFS_DIR)).getDirectoryHandle(opfsName(model.weights));
    // The config is written last: without it the weights may be a partial download.
    config = await (await (await dir.getFileHandle(CONFIG_FILE)).getFile()).text();
    handle = await dir.getFileHandle(WEIGHTS_FILE);
    file = await handle.getFile();
  } catch {
    return null; // No OPFS, or not stored.
  }
  if (outdated(model, file.size)) {
    log("opfs-outdated", `${file.size} bytes instead of ${model.size}`);
    await removeFromOpfs(opfs, model.weights);
    return null;
  }
  log("opfs-hit");
  const weights = await readFile(handle, file.size, log, sink);
  if (weights) return { config, weights };
  // The file changed while it was read: store it again.
  log("opfs-truncated");
  return null;
}

/**
 * Streams the weights into a file in OPFS, writes the config, and reads the weights back.
 * Null if OPFS cannot be written here (try Cache Storage), MEMORY if writing failed.
 */
async function intoOpfs(opfs, model, config, fetch, progress, log, sink) {
  const fail = async (e, more = "") => {
    await removeFromOpfs(opfs, model.weights);
    log("store-failed", `OPFS: ${e?.name}: ${e?.message}${more}`);
  };
  let dir, handle;
  try {
    dir = await (await opfs.getDirectoryHandle(OPFS_DIR, { create: true }))
      .getDirectoryHandle(opfsName(model.weights), { create: true });
    // A config left from before would mark a partial file as stored.
    await dir.removeEntry(CONFIG_FILE).catch(() => {});
    handle = await (await dir.getFileHandle(WEIGHTS_FILE, { create: true })).createSyncAccessHandle();
    // Awaited: older Safari returns promises from every method but write.
    await handle.truncate(0);
  } catch (e) {
    await handle?.close();
    // Another tab holds the file: its download must not be removed or repeated.
    if (e?.name === "NoModificationAllowedError") throw new Error(ELSEWHERE);
    await fail(e);
    return null;
  }
  let total;
  try {
    const response = await get(fetch, model.weights);
    total = length(response);
    log("store-start", `OPFS, ${mb(total)} MB`);
    await pump(response, total, progress, (part, at) => handle.write(part, { at }));
    await handle.flush();
    await handle.close();
  } catch (e) {
    await handle.close();
    if (!(e instanceof Broken) && total) {
      await fail(e, ` after ${mb(e?.done ?? 0)} MB`);
      return MEMORY;
    }
    await removeFromOpfs(opfs, model.weights);
    throw e instanceof Broken ? new Error(BROKEN) : e;
  }
  try {
    // Last, and before reading back: the page may die while reading.
    const configHandle = await (await dir.getFileHandle(CONFIG_FILE, { create: true })).createSyncAccessHandle();
    await configHandle.truncate(0);
    configHandle.write(new TextEncoder().encode(config), { at: 0 });
    await configHandle.flush();
    await configHandle.close();
  } catch (e) {
    await fail(e, " while writing the config");
    return MEMORY;
  }
  log("store-end");
  const weights = await readFile(await dir.getFileHandle(WEIGHTS_FILE), total, log, sink);
  if (weights) return weights;
  log("store-missing");
  await removeFromOpfs(opfs, model.weights);
  return MEMORY;
}

async function removeFromOpfs(opfs, weightsUrl) {
  try {
    await (await opfs.getDirectoryHandle(OPFS_DIR)).removeEntry(opfsName(weightsUrl), { recursive: true });
  } catch {
    // Already gone.
  }
}

/** The model stored in Cache Storage, or null. */
async function fromCache(cache, model, log, sink) {
  if (!cache) return null;
  const stored = await Promise.all([model.config, model.weights].map((url) => cache.match(url).catch(() => null)));
  if (!stored.every(Boolean)) return null;
  log("cache-hit");
  // Before the weights: a failure then leaves no memory allocated for them.
  const config = await stored[0].text();
  let response = stored[1];
  let total = size(response);
  if (!total) {
    // The previous version stored no size: count the bytes, then read them again.
    total = await count(response);
    response = await cache.match(model.weights).catch(() => null);
  }
  if (outdated(model, total)) {
    log("cache-outdated", `${total} bytes instead of ${model.size}`);
    await Promise.all([model.weights, model.config].map((url) => cache.delete(url).catch(() => {})));
    return null;
  }
  const weights = await readResponse(response, total, log, sink);
  if (weights) return { config, weights };
  log("cache-truncated");
  await cache.delete(model.weights).catch(() => {});
  return null;
}

/** Streams the weights into Cache Storage and reads them back; null if storing failed. */
async function intoCache(cache, model, config, fetch, progress, log, sink) {
  const total = await store(cache, fetch, model.weights, progress, log);
  if (!total) return null;
  // Last, and before reading back: a model counts as stored only with both files, and the
  // page may die while reading.
  await cache.put(model.config, new Response(config)).catch(() => {});
  const weights = await readResponse(await cache.match(model.weights).catch(() => null), total, log, sink);
  if (weights) return weights;
  // Evicted, or stored short: the next visit must not find it.
  log("store-missing");
  await Promise.all([model.weights, model.config].map((url) => cache.delete(url).catch(() => {})));
  return null;
}

/** Streams the weights into the cache and returns their size; 0 if storing failed for a reason other than the network. */
async function store(cache, fetch, url, progress, log) {
  const response = await get(fetch, url);
  const total = length(response);
  const reader = response.body.getReader();
  let done = 0;
  let broken = false;
  const counted = new ReadableStream({
    async pull(controller) {
      let part;
      try {
        part = await reader.read();
      } catch (e) {
        broken = true;
        controller.error(e);
        return;
      }
      if (part.done) return controller.close();
      done += part.value.length;
      if (done > total) {
        broken = true;
        controller.error(new Error(BROKEN));
        return;
      }
      progress(done, total);
      controller.enqueue(part.value);
    },
  });
  log("store-start", `Cache, ${mb(total)} MB`);
  try {
    await cache.put(url, new Response(counted, { headers: { "Content-Length": String(total) } }));
  } catch (e) {
    if (broken) {
      await cache.delete(url).catch(() => {});
      throw new Error(BROKEN);
    }
    reader.cancel().catch(() => {});
    await cache.delete(url).catch(() => {});
    log("store-failed", `Cache: ${e?.name}: ${e?.message} after ${mb(done)} MB`);
    return 0;
  }
  if (done !== total) {
    await cache.delete(url).catch(() => {});
    throw new Error(BROKEN);
  }
  log("store-end");
  return total;
}

/** Downloads straight into the allocated memory, so that the model is not held in memory twice. */
async function download(fetch, url, progress, log, { allocate }) {
  const response = await get(fetch, url);
  const total = length(response);
  log("download-start", `${mb(total)} MB`);
  let weights;
  try {
    weights = allocate(total);
  } catch (e) {
    response.body?.cancel().catch(() => {});
    throw e;
  }
  try {
    await pump(response, total, progress, (part, at) => weights.view(at, part.length).set(part));
  } catch (e) {
    weights.free?.();
    throw e instanceof Broken ? new Error(BROKEN) : e;
  }
  log("download-end");
  return weights;
}

/**
 * Hands every part of the body to `write(part, offset)`. Throws Broken if the download breaks off
 * or is not `total` bytes long; an error of `write` is thrown as it is, and the body cancelled.
 */
async function pump(response, total, progress, write) {
  const reader = response.body.getReader();
  let done = 0;
  for (;;) {
    let part;
    try {
      part = await reader.read();
    } catch {
      throw new Broken();
    }
    if (part.done) break;
    if (done + part.value.length > total) {
      reader.cancel().catch(() => {});
      throw new Broken();
    }
    try {
      write(part.value, done);
    } catch (e) {
      reader.cancel().catch(() => {});
      e.done = done;
      throw e;
    }
    done += part.value.length;
    progress(done, total);
  }
  if (done !== total) throw new Broken();
}

/**
 * Reads a file of `size` bytes in OPFS into new memory, `chunk` bytes at a time: with a sync access
 * handle straight into it, else through a stream. Null (and the memory freed) if the file is not
 * `size` bytes long.
 */
async function readFile(fileHandle, size, log, { allocate, chunk }) {
  log("read-start");
  let handle = null;
  try {
    handle = await fileHandle.createSyncAccessHandle();
  } catch (e) {
    // Another tab holds the file: its download must not be read half-written.
    if (e?.name === "NoModificationAllowedError") throw new Error(ELSEWHERE);
    // Else no sync handles here: read through a stream.
  }
  let weights;
  try {
    weights = allocate(size);
  } catch (e) {
    await handle?.close();
    throw e;
  }
  let done = 0;
  try {
    if (handle) {
      try {
        while (done < size) {
          // Awaited: older Safari returns promises from every method but write.
          const n = await handle.read(weights.view(done, Math.min(chunk, size - done)), { at: done });
          if (!n) break;
          done += n;
        }
        if (done === size && (await handle.getSize()) !== size) done = -1;
      } finally {
        await handle.close();
      }
    } else {
      done = await fill((await fileHandle.getFile()).stream(), size, weights);
    }
  } catch (e) {
    weights.free?.();
    throw e;
  }
  return finish(weights, done, size, log);
}

/** Streams a stored response of `size` bytes into new memory; null if missing or of another size. */
async function readResponse(response, size, log, { allocate }) {
  if (!response) return null;
  log("read-start");
  const weights = allocate(size);
  let done;
  try {
    done = await fill(response.body, size, weights);
  } catch (e) {
    weights.free?.();
    throw e;
  }
  return finish(weights, done, size, log);
}

function finish(weights, done, size, log) {
  log("read-end", `${mb(Math.max(done, 0))} MB`);
  if (done === size) return weights;
  weights.free?.();
  return null;
}

/**
 * Writes the parts of `stream` into `weights`, a fresh view for each. Returns how many bytes came,
 * or more than `size` as soon as there are too many (the stream is then cancelled).
 */
async function fill(stream, size, weights) {
  const reader = stream.getReader();
  let done = 0;
  for (;;) {
    const part = await reader.read();
    if (part.done) return done;
    if (done + part.value.length > size) {
      reader.cancel().catch(() => {});
      return done + part.value.length;
    }
    weights.view(done, part.value.length).set(part.value);
    done += part.value.length;
  }
}

/** The length of a body, read and dropped part by part. */
async function count(response) {
  const reader = response.body.getReader();
  let total = 0;
  for (;;) {
    const part = await reader.read();
    if (part.done) return total;
    total += part.value.length;
  }
}

/**
 * Whether stored weights of `size` bytes are not the file the list of models describes: the file
 * behind the URL was replaced (e.g. repacked). Lists without a size accept any.
 */
const outdated = (model, size) => Boolean(model.size) && size !== model.size;

/** The size stored with the weights; the previous version of the page stored none. */
const size = (response) => Number(response.headers.get("Content-Length")) || null;

async function text(fetch, url) {
  return (await get(fetch, url)).text();
}

async function get(fetch, url) {
  const response = await fetch(url).catch(() => {
    throw new Error("The model could not be downloaded. Check the connection and try again.");
  });
  if (!response.ok) throw new Error(`The model could not be downloaded (HTTP ${response.status}).`);
  return response;
}

/** The size the server announces; without it a broken download could not be told apart. */
function length(response) {
  const total = Number(response.headers.get("Content-Length"));
  if (!total) {
    response.body?.cancel().catch(() => {});
    throw new Error(BROKEN);
  }
  return total;
}

const mb = (bytes) => (bytes / 1e6).toFixed(1);
