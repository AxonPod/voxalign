// Tests of the download of a model into the cache. Run with `node --test voxalign-wasm/web-tests/`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { OPFS_DIR, fetchModel, opfsName } from "../web/model-store.js";

const MODEL = { config: "https://hub/m/voxalign.json", weights: "https://hub/m/model.bpk" };
const CONFIG = '{"format_version":1}';
const WEIGHTS = Uint8Array.from({ length: 1000 }, (_, i) => i % 251);

/** Whole-file reads of stored weights (`arrayBuffer()`, `blob()`): no path may make one. */
let wholeReads = 0;
const counted = (target) => {
  for (const name of ["arrayBuffer", "blob"]) {
    const original = target[name].bind(target);
    target[name] = (...args) => {
      wholeReads++;
      return original(...args);
    };
  }
  return target;
};

/**
 * Memory for the weights, like the module's WeightsBuffer. A view is valid only until the next
 * call: each one is a temporary array copied in on the next call, so bytes written into an old
 * view are lost, as they would be after the module's memory grew.
 */
function memory() {
  const mem = { allocations: [], live: 0, maxLive: 0, views: 0, fail: null };
  mem.allocate = (size) => {
    if (mem.fail) throw mem.fail;
    const bytes = new Uint8Array(size);
    let pending = null;
    let freed = false;
    const commit = () => {
      if (pending) bytes.set(pending.view, pending.offset);
      pending = null;
    };
    mem.live++;
    mem.maxLive = Math.max(mem.maxLive, mem.live);
    const buffer = {
      len: size,
      view(offset, length) {
        assert.ok(!freed, "view of a freed buffer");
        assert.ok(offset >= 0 && length >= 0 && offset + length <= size, `view ${offset}+${length} of ${size}`);
        commit();
        mem.views++;
        pending = { offset, view: new Uint8Array(length) };
        return pending.view;
      },
      free() {
        assert.ok(!freed, "freed twice");
        freed = true;
        mem.live--;
      },
      get bytes() {
        commit();
        return bytes;
      },
      get freed() {
        return freed;
      },
    };
    mem.allocations.push(buffer);
    return buffer;
  };
  return mem;
}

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
    return bytes && counted(new Response(bytes, { headers: this.headers.get(url) ?? {} }));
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
    mem: memory(),
    log: (stage, detail) => stages.push({ stage, detail }),
    onProgress: (done, total) => progress.push([done, total]),
    names: () => stages.map((s) => s.stage),
  };
}

/** Runs `fetchModel` and checks what every path must do with the memory for the weights. */
async function run(cache, net, rec, opfs = null, chunk = undefined, listed = MODEL) {
  wholeReads = 0;
  const { mem } = rec;
  const model = await fetchModel(listed, {
    opfs, cache, fetch: net.fetch, progress: rec.onProgress, log: rec.log, allocate: mem.allocate, chunk,
  }).finally(() => {
    assert.equal(wholeReads, 0, "the stored weights were read whole");
    assert.ok(mem.maxLive <= 1, "two buffers for the weights at once");
  });
  assert.equal(model.weights, mem.allocations.at(-1), "the weights are not in the last buffer");
  assert.equal(mem.live, 1);
  assert.equal(model.weights.len, WEIGHTS.length);
  return model;
}

test("stores the weights while downloading and returns them", async () => {
  const cache = new FakeCache();
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.equal(model.config, CONFIG);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(net.weightCalls(), 2);
  const failed = rec.stages.find((s) => s.stage === "store-failed");
  assert.match(String(failed?.detail), /QuotaExceededError/);
});

test("works without a cache", async () => {
  const rec = recorder();
  const model = await run(null, server(), rec);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
});

test("the model counts as stored before it is read back", async () => {
  // The tab can die while the stored weights are read: the next visit must find the model.
  const cache = new FakeCache();
  const rec = recorder();
  rec.mem.fail = new RangeError("out of memory");
  await assert.rejects(run(cache, server(), rec), RangeError);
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
      read(buffer, { at = 0 } = {}) {
        file.fs.syncReads++;
        const end = Math.min(file.bytes.length, file.fs.shortReadsAt ?? Infinity, at + buffer.byteLength);
        const part = file.bytes.subarray(Math.min(at, end), end);
        return later(() => {
          buffer.set(part);
          return part.length;
        });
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
    const blob = new Blob([bytes]);
    return counted({
      size: bytes.length,
      arrayBuffer: async () => bytes.buffer,
      blob: async () => blob,
      stream: () => {
        this.fs.streamReads++;
        return blob.stream();
      },
      text: async () => new TextDecoder().decode(bytes),
    });
  }
}

class FakeOpfs extends FakeDir {
  constructor() { super(null); this.fs = this; this.noSyncHandles = false; this.failWritesAfter = null; this.promiseHandles = false;
    this.shortReadsAt = null; this.syncReads = 0; this.streamReads = 0; }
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(net.weightCalls(), 1);
  assert.ok(cache.has(MODEL.weights) && cache.has(MODEL.config));
  const failed = rec.stages.find((s) => s.stage === "store-failed");
  assert.match(String(failed?.detail), /^OPFS/);
  const start = rec.stages.findLast((s) => s.stage === "store-start");
  assert.match(String(start?.detail), /^Cache/);
});

test("the model counts as stored in OPFS before it is read back", async () => {
  const opfs = new FakeOpfs();
  const rec = recorder();
  rec.mem.fail = new RangeError("out of memory");
  await assert.rejects(run(new FakeCache(), server(), rec, opfs), RangeError);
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
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.ok(stored(opfs));
});

// ---- The memory the weights are written into ----

test("reads the model from OPFS straight into the buffer, chunk by chunk", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", WEIGHTS);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  const rec = recorder();
  const model = await run(new FakeCache(), server(), rec, opfs, 300);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(opfs.syncReads, 4); // 300 + 300 + 300 + 100 bytes
  assert.equal(rec.mem.views, 4);
  assert.equal(opfs.entries.get(OPFS_DIR).entries.get(opfsName(MODEL.weights)).entries.get("model.bpk").open, false);
});

test("reads the model from OPFS through a stream where sync handles are missing", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", WEIGHTS);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  opfs.noSyncHandles = true;
  const net = server();
  const model = await run(new FakeCache(), net, recorder(), opfs, 300);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(net.calls.length, 0);
  assert.equal(opfs.streamReads, 1);
});

test("the stored file is read back into the buffer after storing it in OPFS", async () => {
  const opfs = new FakeOpfs();
  const rec = recorder();
  const model = await run(new FakeCache(), server(), rec, opfs, 256);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(rec.mem.allocations.length, 1);
  assert.equal(opfs.syncReads, 4);
});

test("a file in OPFS that reads short is downloaded into memory, one buffer at a time", async () => {
  const opfs = new FakeOpfs();
  opfs.shortReadsAt = 700; // The file shrank under us.
  const net = server();
  const rec = recorder();
  const model = await run(new FakeCache(), net, rec, opfs, 300);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(net.weightCalls(), 2);
  assert.equal(rec.mem.allocations.length, 2);
  assert.ok(rec.mem.allocations[0].freed);
  assert.ok(rec.names().includes("store-missing"), rec.names().join(","));
  assert.equal(opfs.model(), null);
});

test("a stored model in OPFS that reads short is downloaded again", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", WEIGHTS);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  opfs.shortReadsAt = 500;
  const net = server();
  const rec = recorder();
  // The download stores the file again, and it reads short again: then into memory.
  const model = await run(new FakeCache(), net, rec, opfs);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.ok(rec.mem.allocations.slice(0, -1).every((b) => b.freed));
});

test("the cache streams the weights into the buffer", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS);
  cache.headers.set(MODEL.weights, { "content-length": String(WEIGHTS.length) });
  const rec = recorder();
  const model = await run(cache, server(), rec);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(rec.mem.allocations.length, 1);
});

test("weights stored in the cache longer than their stored size are downloaded again", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, Uint8Array.from({ length: 1200 }, () => 7));
  cache.headers.set(MODEL.weights, { "content-length": String(WEIGHTS.length) });
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.ok(rec.names().includes("cache-truncated"), rec.names().join(","));
  assert.ok(rec.mem.allocations[0].freed);
});

test("a download into memory writes the network chunks into the buffer", async () => {
  const rec = recorder();
  const model = await run(null, server(), rec);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.equal(rec.mem.views, 10); // The server sends 100-byte chunks.
});

test("a broken download into memory frees the buffer", async () => {
  const rec = recorder();
  await assert.rejects(run(null, server({ breakAt: 500 }), rec), { message: "The download of the model broke off. Try again." });
  assert.equal(rec.mem.live, 0);
});

test("the cached config is read before the buffer for the weights is filled", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, WEIGHTS);
  cache.headers.set(MODEL.weights, { "content-length": String(WEIGHTS.length) });
  const match = cache.match.bind(cache);
  cache.match = async (url) => {
    const response = await match(url);
    if (url === MODEL.config && response) response.text = () => Promise.reject(new TypeError("gone"));
    return response;
  };
  const rec = recorder();
  await assert.rejects(
    fetchModel(MODEL, { opfs: null, cache, fetch: server().fetch, progress: rec.onProgress, log: rec.log, allocate: rec.mem.allocate }),
    TypeError,
  );
  assert.equal(rec.mem.live, 0, "the buffer for the weights was left allocated");
});

test("a stored model in OPFS locked by another tab is left alone", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  const file = await opfs.put("model.bpk", WEIGHTS);
  const create = file.createSyncAccessHandle.bind(file);
  // Another tab holds a sync handle on the file (getFile still works).
  file.createSyncAccessHandle = async () => {
    throw new DOMException("locked", "NoModificationAllowedError");
  };
  const net = server();
  const rec = recorder();
  await assert.rejects(
    fetchModel(MODEL, { opfs, cache: null, fetch: net.fetch, progress: rec.onProgress, log: rec.log, allocate: rec.mem.allocate }),
    { message: "The model is being downloaded in another tab. Try again when it finishes." },
  );
  assert.equal(opfs.streamReads, 0);
  assert.equal(net.calls.length, 0);
  assert.equal(rec.mem.live, 0);
  assert.ok(stored(opfs));
  file.createSyncAccessHandle = create;
});

// The file behind a URL was replaced (e.g. by a repacked one): the size in the list of models differs.
const LISTED = { ...MODEL, size: WEIGHTS.length };
const OLD = Uint8Array.from({ length: WEIGHTS.length - 64 }, () => 9);

test("a model stored in OPFS with another size than listed is downloaded again", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", OLD);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  const net = server();
  const rec = recorder();
  const model = await run(new FakeCache(), net, rec, opfs, undefined, LISTED);
  assert.equal(net.weightCalls(), 1);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.deepEqual(opfs.model()["model.bpk"], WEIGHTS);
  assert.ok(rec.names().includes("opfs-outdated"), rec.names().join(","));
});

test("a model in Cache Storage with another size than listed is downloaded again", async () => {
  const cache = new FakeCache();
  cache.entries.set(MODEL.config, new TextEncoder().encode(CONFIG));
  cache.entries.set(MODEL.weights, OLD);
  cache.headers.set(MODEL.weights, { "content-length": String(OLD.length) });
  const net = server();
  const rec = recorder();
  const model = await run(cache, net, rec, null, undefined, LISTED);
  assert.equal(net.weightCalls(), 1);
  assert.deepEqual(model.weights.bytes, WEIGHTS);
  assert.ok(rec.names().includes("cache-outdated"), rec.names().join(","));
});

test("a stored model of the listed size is used without downloading", async () => {
  const opfs = new FakeOpfs();
  await opfs.put("model.bpk", WEIGHTS);
  await opfs.put("voxalign.json", new TextEncoder().encode(CONFIG));
  const net = server();
  await run(new FakeCache(), net, recorder(), opfs, undefined, LISTED);
  assert.equal(net.calls.length, 0);
});
