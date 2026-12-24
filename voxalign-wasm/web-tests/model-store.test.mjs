// Tests of the download of a model into the cache. Run with `node --test voxalign-wasm/web-tests/`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { OPFS_DIR, fetchModel, opfsName } from "../web/model-store.js";

const MODEL = { config: "https://hub/m/voxalign.json", weights: "https://hub/m/model.bpk" };
const CONFIG = '{"format_version":1}';
const WEIGHTS = Uint8Array.from({ length: 1000 }, (_, i) => i % 251);

/** Cache Storage that keeps bytes; `put` reads the whole body, as a browser does. */
class FakeCache {
  entries = new Map();
  headers = new Map();
  failPut = null;
  forgetPuts = false; // The browser evicts an entry right after storing it.
  async put(url, response) {
    if (this.failPut) throw this.failPut;
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (this.forgetPuts) return;
    this.entries.set(url, bytes);
    this.headers.set(url, Object.fromEntries(response.headers));
  }
  async match(url) {
    const bytes = this.entries.get(url);
    return bytes && new Response(bytes, { headers: this.headers.get(url) ?? {} });
  }
  async delete(url) {
    return this.entries.delete(url);
  }
  has(url) {
    return this.entries.has(url);
  }
}

/** Serves the model; `weights` can break off after `breakAt` bytes or end early. */
function server({ status = 200, breakAt = null, endAt = null, length = WEIGHTS.length } = {}) {
  const calls = [];
  const fetch = async (url) => {
    calls.push(url);
    if (status !== 200) return new Response("", { status });
    if (url === MODEL.config) return new Response(CONFIG);
    const stop = breakAt ?? endAt ?? WEIGHTS.length;
    const body = new ReadableStream({
      start(controller) {
        for (let i = 0; i < stop; i += 100) controller.enqueue(WEIGHTS.slice(i, Math.min(i + 100, stop)));
        if (breakAt !== null) controller.error(new TypeError("network error"));
        else controller.close();
      },
    });
    const headers = length === null ? {} : { "Content-Length": String(length) };
    return new Response(body, { headers });
  };
  return { fetch, calls, weightCalls: () => calls.filter((u) => u === MODEL.weights).length };
}

function recorder() {
  const stages = [];
  const progress = [];
  return {
    stages,
    progress,
    log: (stage, detail) => stages.push({ stage, detail }),
    onProgress: (done, total) => progress.push([done, total]),
    names: () => stages.map((s) => s.stage),
  };
}

const run = (cache, net, rec, opfs = null) =>
  fetchModel(MODEL, { opfs, cache, fetch: net.fetch, progress: rec.onProgress, log: rec.log });

test("stores the weights while downloading and returns them", async () => {
  const cache = new FakeCache();
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.equal(model.config, CONFIG);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(cache.has(MODEL.weights) && cache.has(MODEL.config));
  assert.deepEqual(rec.progress.at(-1), [WEIGHTS.length, WEIGHTS.length]);
  const names = rec.names();
  assert.ok(names.includes("not-stored"));
  const order = ["store-start", "store-end", "read-end"].map((s) => names.indexOf(s));
  assert.ok(order.every((i) => i >= 0) && order[0] < order[1] && order[1] < order[2], names.join(","));
});

test("uses the cache without downloading", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS);
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.equal(net.calls.length, 0);
  assert.equal(model.config, CONFIG);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(rec.names().includes("cache-hit"));
});

test("downloads again when only the weights are stored", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.weights, WEIGHTS);
  const net = server();
  await run(cache, net, recorder());
  assert.equal(net.weightCalls(), 1);
  assert.ok(cache.has(MODEL.config));
});

test("a broken download leaves nothing in the cache", async () => {
  const cache = new FakeCache();
  await assert.rejects(run(cache, server({ breakAt: 500 }), recorder()), { message: "The download of the model broke off. Try again." });
  assert.equal(cache.has(MODEL.weights), false);
  assert.equal(cache.has(MODEL.config), false);
});

test("a short download leaves nothing in the cache", async () => {
  const cache = new FakeCache();
  await assert.rejects(run(cache, server({ endAt: 500 }), recorder()), { message: "The download of the model broke off. Try again." });
  assert.equal(cache.has(MODEL.weights), false);
  assert.equal(cache.has(MODEL.config), false);
});

test("falls back to memory when storing fails", async () => {
  const cache = new FakeCache();
  cache.failPut = new DOMException("full", "QuotaExceededError");
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.equal(net.weightCalls(), 2);
  const failed = rec.stages.find((s) => s.stage === "store-failed");
  assert.match(String(failed?.detail), /QuotaExceededError/);
});

test("works without a cache", async () => {
  const rec = recorder();
  const model = await run(null, server(), rec);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(rec.names().includes("no-storage"));
});

test("rejects a response without Content-Length", async () => {
  const cache = new FakeCache();
  await assert.rejects(run(cache, server({ length: null }), recorder()), { message: "The download of the model broke off. Try again." });
  assert.equal(cache.has(MODEL.weights), false);
});

test("reports HTTP errors", async () => {
  await assert.rejects(run(new FakeCache(), server({ status: 404 }), recorder()), { message: "The model could not be downloaded (HTTP 404)." });
});

test("falls back to memory when the stored weights vanish", async () => {
  const cache = new FakeCache();
  cache.forgetPuts = true;
  const rec = recorder();
  const model = await run(cache, server(), rec);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(rec.names().includes("store-missing"), rec.names().join(","));
});

test("downloads again when the stored weights are shorter than stored size", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS.slice(0, 500));
  cache.headers.set(MODEL.weights, { "content-length": String(WEIGHTS.length) });
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.equal(net.weightCalls(), 1);
  assert.deepEqual(cache.entries.get(MODEL.weights), WEIGHTS);
  assert.ok(rec.names().includes("cache-truncated"), rec.names().join(","));
});

test("uses weights stored by the previous version, which have no size", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS);
  const net = server();
  const model = await run(cache, net, recorder());
  assert.equal(net.calls.length, 0);
  assert.deepEqual(model.weights, WEIGHTS);
});

test("the model counts as stored before it is read back", async () => {
  // The tab can die while the stored weights are read: the next visit must find the model.
  const cache = new FakeCache();
  const match = cache.match.bind(cache);
  cache.match = async (url) => {
    const response = await match(url);
    if (url === MODEL.weights && response) response.arrayBuffer = () => Promise.reject(new RangeError("out of memory"));
    return response;
  };
  await assert.rejects(run(cache, server(), recorder()), RangeError);
  assert.ok(cache.has(MODEL.weights) && cache.has(MODEL.config));
});

// ---- The origin private file system ----

const notFound = () => new DOMException("not found", "NotFoundError");

/** OPFS in memory: directories of files, with sync access handles as in a worker. */
class FakeDir {
  constructor(fs) { this.fs = fs; this.entries = new Map(); this.kind = "directory"; }
  async getDirectoryHandle(name, { create = false } = {}) {
    let entry = this.entries.get(name);
    if (!entry && create) this.entries.set(name, (entry = new FakeDir(this.fs)));
    if (!(entry instanceof FakeDir)) throw notFound();
    return entry;
  }
  async getFileHandle(name, { create = false } = {}) {
    let entry = this.entries.get(name);
    if (!entry && create) this.entries.set(name, (entry = new FakeFile(this.fs)));
    if (!(entry instanceof FakeFile)) throw notFound();
    return entry;
  }
  async removeEntry(name) {
    if (!this.entries.delete(name)) throw notFound();
  }
  async *keys() { yield* this.entries.keys(); }
}

class FakeFile {
  constructor(fs) { this.fs = fs; this.bytes = new Uint8Array(0); this.kind = "file"; this.open = false; }
  async createSyncAccessHandle() {
    if (this.fs.noSyncHandles) throw new TypeError("createSyncAccessHandle is not a function");
    // One handle at a time, as in browsers: another tab may be writing the file.
    if (this.open) throw new DOMException("locked", "NoModificationAllowedError");
    this.open = true;
    const file = this;
    // Older Safari: every method but write returns a promise.
    const later = (f) => (file.fs.promiseHandles ? new Promise((resolve) => setTimeout(() => resolve(f()), 1)) : f());
    return {
      write(buffer, { at = 0 } = {}) {
        const data = new Uint8Array(buffer.buffer ?? buffer, buffer.byteOffset ?? 0, buffer.byteLength);
        if (file.fs.failWritesAfter !== null && at + data.length > file.fs.failWritesAfter) {
          throw new DOMException("full", "QuotaExceededError");
        }
        if (at + data.length > file.bytes.length) {
          const grown = new Uint8Array(at + data.length);
          grown.set(file.bytes);
          file.bytes = grown;
        }
        file.bytes.set(data, at);
        return data.length;
      },
      getSize: () => later(() => file.bytes.length),
      truncate: (size) => later(() => { file.bytes = file.bytes.slice(0, size); }),
      flush: () => later(() => {}),
      close: () => later(() => { file.open = false; }),
    };
  }
  async getFile() {
    if (this.open) throw new DOMException("locked", "NoModificationAllowedError");
    const bytes = this.bytes.slice();
    return { size: bytes.length, arrayBuffer: async () => bytes.buffer, text: async () => new TextDecoder().decode(bytes) };
  }
}

class FakeOpfs extends FakeDir {
  constructor() { super(null); this.fs = this; this.noSyncHandles = false; this.failWritesAfter = null; this.promiseHandles = false; }
  /** The files of the model's directory, by name, or null if there is no directory. */
  model() {
    const dir = this.entries.get(OPFS_DIR)?.entries.get(opfsName(MODEL.weights));
    return dir ? Object.fromEntries([...dir.entries].map(([name, file]) => [name, file.bytes])) : null;
  }
  async put(name, bytes) {
    const top = await this.getDirectoryHandle(OPFS_DIR, { create: true });
    const dir = await top.getDirectoryHandle(opfsName(MODEL.weights), { create: true });
    const file = await dir.getFileHandle(name, { create: true });
    file.bytes = bytes;
    return file;
  }
}

const stored = (opfs) => {
  const files = opfs.model();
  return Boolean(files?.["model.bpk"] && files["voxalign.json"]);
};

test("stores the model in OPFS while downloading and returns it", async () => {
  const opfs = new FakeOpfs();
  const cache = new FakeCache();
  const rec = recorder();
  const model = await run(cache, server(), rec, opfs);
  assert.equal(model.config, CONFIG);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.deepEqual(opfs.model()["model.bpk"], WEIGHTS);
  assert.equal(new TextDecoder().decode(opfs.model()["voxalign.json"]), CONFIG);
  assert.equal(cache.entries.size, 0);
  assert.deepEqual(rec.progress.at(-1), [WEIGHTS.length, WEIGHTS.length]);
  const start = rec.stages.find((s) => s.stage === "store-start");
  assert.match(String(start?.detail), /^OPFS/);
  const names = rec.names();
  const order = ["store-start", "store-end", "read-end"].map((s) => names.indexOf(s));
  assert.ok(order.every((i) => i >= 0) && order[0] < order[1] && order[1] < order[2], names.join(","));
});

test("uses the model in OPFS without downloading", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", WEIGHTS);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  const net = server();
  const rec = recorder();
  const model = await run(new FakeCache(), net, rec, opfs);
  assert.equal(net.calls.length, 0);
  assert.equal(model.config, CONFIG);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(rec.names().includes("opfs-hit"));
});

test("uses a model the previous version stored in Cache Storage", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS);
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec, new FakeOpfs());
  assert.equal(net.calls.length, 0);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(rec.names().includes("cache-hit"));
});

test("a broken download leaves nothing in OPFS", async () => {
  const opfs = new FakeOpfs();
  await assert.rejects(run(new FakeCache(), server({ breakAt: 500 }), recorder(), opfs), { message: "The download of the model broke off. Try again." });
  assert.equal(opfs.model(), null);
});

test("a short download leaves nothing in OPFS", async () => {
  const opfs = new FakeOpfs();
  await assert.rejects(run(new FakeCache(), server({ endAt: 500 }), recorder(), opfs), { message: "The download of the model broke off. Try again." });
  assert.equal(opfs.model(), null);
});

test("a partial file without its config is downloaded again", async () => {
  // The tab died during the previous download.
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", Uint8Array.from({ length: 1500 }, () => 7));
  const net = server();
  const model = await run(new FakeCache(), net, recorder(), opfs);
  assert.equal(net.weightCalls(), 1);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.deepEqual(opfs.model()["model.bpk"], WEIGHTS);
  assert.ok(stored(opfs));
});

test("falls back to memory when writing to OPFS fails", async () => {
  const opfs = new FakeOpfs();
  opfs.failWritesAfter = 500;
  const cache = new FakeCache();
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec, opfs);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.equal(net.weightCalls(), 2);
  assert.equal(opfs.model(), null);
  assert.equal(cache.entries.size, 0);
  const failed = rec.stages.find((s) => s.stage === "store-failed");
  assert.match(String(failed?.detail), /^OPFS.*QuotaExceededError/);
});

test("falls back to Cache Storage when OPFS cannot be written", async () => {
  const opfs = new FakeOpfs();
  opfs.noSyncHandles = true;
  const cache = new FakeCache();
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec, opfs);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.equal(net.weightCalls(), 1);
  assert.ok(cache.has(MODEL.weights) && cache.has(MODEL.config));
  const failed = rec.stages.find((s) => s.stage === "store-failed");
  assert.match(String(failed?.detail), /^OPFS/);
  const start = rec.stages.findLast((s) => s.stage === "store-start");
  assert.match(String(start?.detail), /^Cache/);
});

test("the model counts as stored in OPFS before it is read back", async () => {
  const opfs = new FakeOpfs();
  const getFile = FakeFile.prototype.getFile;
  FakeFile.prototype.getFile = async function () {
    const file = await getFile.call(this);
    if (file.size === WEIGHTS.length) file.arrayBuffer = () => Promise.reject(new RangeError("out of memory"));
    return file;
  };
  try {
    await assert.rejects(run(new FakeCache(), server(), recorder(), opfs), RangeError);
  } finally {
    FakeFile.prototype.getFile = getFile;
  }
  assert.ok(stored(opfs));
});

test("leaves alone a download in another tab", async () => {
  const opfs = new FakeOpfs();
  const partial = Uint8Array.from({ length: 300 }, () => 7);
  (await opfs.put("model.bpk", partial)).open = true; // The other tab's worker writes it.
  const cache = new FakeCache();
  const net = server();
  await assert.rejects(run(cache, net, recorder(), opfs), { message: "The model is being downloaded in another tab. Try again when it finishes." });
  assert.deepEqual(opfs.model()["model.bpk"], partial);
  assert.equal(net.weightCalls(), 0);
  assert.equal(cache.entries.size, 0);
});

test("works with the handles of older Safari, whose methods return promises", async () => {
  const opfs = new FakeOpfs();
  opfs.promiseHandles = true;
  const model = await run(new FakeCache(), server(), recorder(), opfs);
  assert.deepEqual(model.weights, WEIGHTS);
  assert.ok(stored(opfs));
});
