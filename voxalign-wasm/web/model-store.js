// Gets a model: from storage, or from the network straight into storage, so that a phone never
// holds the downloaded file and the copy being stored at once, and a stored model survives a crash
// while it is being loaded. Storage is the origin private file system (OPFS), written chunk by
// chunk; Safari cannot store a file this large in Cache Storage. Cache Storage is the fallback, and
// holds the models stored by the previous version of the page.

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

/**
 * Returns the text of `voxalign.json` and the bytes of `model.bpk`.
 * `opfs` is the OPFS root directory or null, `cache` a Cache or null; `log(stage, detail)` is
 * told every step.
 */
export async function fetchModel(model, { opfs, cache, fetch, progress, log }) {
  const found = (await fromOpfs(opfs, model, log)) ?? (await fromCache(cache, model, log));
  if (found) return found;
  log(opfs || cache ? "not-stored" : "no-storage");
  const config = await text(fetch, model.config);
  let weights = null;
  if (opfs) weights = await intoOpfs(opfs, model, config, fetch, progress, log);
  if (!weights && cache) weights = await intoCache(cache, model, config, fetch, progress, log);
  if (weights instanceof Uint8Array) return { config, weights };
  return { config, weights: await download(fetch, model.weights, progress, log) };
}

/** The model stored in OPFS, or null. */
async function fromOpfs(opfs, model, log) {
  let config, file;
  try {
    const dir = await (await opfs.getDirectoryHandle(OPFS_DIR)).getDirectoryHandle(opfsName(model.weights));
    // The config is written last: without it the weights may be a partial download.
    config = await (await (await dir.getFileHandle(CONFIG_FILE)).getFile()).text();
    file = await (await dir.getFileHandle(WEIGHTS_FILE)).getFile();
  } catch {
    return null; // No OPFS, or not stored.
  }
  log("opfs-hit");
  return { config, weights: await read(file, log) };
}

/**
 * Streams the weights into a file in OPFS, writes the config, and reads the weights back.
 * Null if OPFS cannot be written here (try Cache Storage), MEMORY if writing failed.
 */
async function intoOpfs(opfs, model, config, fetch, progress, log) {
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
  const weights = await read(await (await dir.getFileHandle(WEIGHTS_FILE)).getFile(), log, total);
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
async function fromCache(cache, model, log) {
  if (!cache) return null;
  const stored = await Promise.all([model.config, model.weights].map((url) => cache.match(url).catch(() => null)));
  if (!stored.every(Boolean)) return null;
  log("cache-hit");
  const weights = await read(stored[1], log, size(stored[1]));
  if (weights) return { config: await stored[0].text(), weights };
  log("cache-truncated");
  await cache.delete(model.weights).catch(() => {});
  return null;
}

/** Streams the weights into Cache Storage and reads them back; null if storing failed. */
async function intoCache(cache, model, config, fetch, progress, log) {
  const total = await store(cache, fetch, model.weights, progress, log);
  if (!total) return null;
  // Last, and before reading back: a model counts as stored only with both files, and the
  // page may die while reading.
  await cache.put(model.config, new Response(config)).catch(() => {});
  const weights = await read(await cache.match(model.weights).catch(() => null), log, total);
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

/** Reads into one array, so that the model is not held in memory twice. */
async function download(fetch, url, progress, log) {
  const response = await get(fetch, url);
  const total = length(response);
  log("download-start", `${mb(total)} MB`);
  const bytes = new Uint8Array(total);
  try {
    await pump(response, total, progress, (part, at) => bytes.set(part, at));
  } catch (e) {
    throw e instanceof Broken ? new Error(BROKEN) : e;
  }
  log("download-end");
  return bytes;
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

/** The stored bytes, or null if they are missing or not `expected` bytes long. */
async function read(response, log, expected) {
  if (!response) return null;
  log("read-start");
  const bytes = new Uint8Array(await response.arrayBuffer());
  log("read-end", `${mb(bytes.length)} MB`);
  return expected && bytes.length !== expected ? null : bytes;
}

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
