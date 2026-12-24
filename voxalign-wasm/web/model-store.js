// Gets a model: from the cache, or from the network straight into the cache, so that a phone never
// holds the downloaded file and the copy being stored at once, and a stored model survives a crash
// while it is being loaded.

const BROKEN = "The download of the model broke off. Try again.";

/**
 * Returns the text of `voxalign.json` and the bytes of `model.bpk`.
 * `cache` is a Cache or null; `log(stage, detail)` is told every step.
 */
export async function fetchModel(model, { cache, fetch, progress, log }) {
  if (!cache) {
    log("no-cache");
    return { config: await text(fetch, model.config), weights: await download(fetch, model.weights, progress, log) };
  }
  const stored = await Promise.all([model.config, model.weights].map((url) => cache.match(url).catch(() => null)));
  if (stored.every(Boolean)) {
    log("cache-hit");
    const weights = await read(stored[1], log, size(stored[1]));
    if (weights) return { config: await stored[0].text(), weights };
    log("cache-truncated");
    await cache.delete(model.weights).catch(() => {});
  } else {
    log("cache-miss");
  }
  const config = await text(fetch, model.config);
  const total = await store(cache, fetch, model.weights, progress, log);
  if (total) {
    // Last, and before reading back: a model counts as stored only with both files, and the
    // page may die while reading.
    await cache.put(model.config, new Response(config)).catch(() => {});
    const weights = await read(await cache.match(model.weights).catch(() => null), log, total);
    if (weights) return { config, weights };
    // Evicted, or stored short: the next visit must not find it.
    log("store-missing");
    await Promise.all([model.weights, model.config].map((url) => cache.delete(url).catch(() => {})));
  }
  return { config, weights: await download(fetch, model.weights, progress, log) };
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
  log("store-start", `${mb(total)} MB`);
  try {
    await cache.put(url, new Response(counted, { headers: { "Content-Length": String(total) } }));
  } catch (e) {
    if (broken) {
      await cache.delete(url).catch(() => {});
      throw new Error(BROKEN);
    }
    reader.cancel().catch(() => {});
    await cache.delete(url).catch(() => {});
    log("store-failed", `${e?.name}: ${e?.message} after ${mb(done)} MB`);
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
  let done = 0;
  const reader = response.body.getReader();
  for (;;) {
    const part = await reader.read().catch(() => { throw new Error(BROKEN); });
    if (part.done) break;
    if (done + part.value.length > total) throw new Error(BROKEN);
    bytes.set(part.value, done);
    done += part.value.length;
    progress(done, total);
  }
  if (done !== total) throw new Error(BROKEN);
  log("download-end");
  return bytes;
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
