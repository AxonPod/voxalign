// Tests of the download of a model into the cache. Run with `node --test voxalign-wasm/web-tests/`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { fetchModel } from "../web/model-store.js";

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

const run = (cache, net, rec) => fetchModel(MODEL, { cache, fetch: net.fetch, progress: rec.onProgress, log: rec.log });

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
  assert.ok(names.includes("cache-miss"));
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
  assert.ok(rec.names().includes("no-cache"));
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
