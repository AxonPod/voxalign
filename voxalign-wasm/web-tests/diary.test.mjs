// Tests of the log of the last attempt. Run with `node --test voxalign-wasm/web-tests/`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { openDiary } from "../web/diary.js";

class FakeStorage {
  items = new Map();
  getItem(key) { return this.items.get(key) ?? null; }
  setItem(key, value) { this.items.set(key, String(value)); }
}

function clock(start = 1_000_000) {
  const c = { t: start, now: () => c.t };
  return c;
}

test("keeps the entries of the attempt with times", () => {
  const c = clock();
  const diary = openDiary(new FakeStorage(), c.now);
  diary.start("iPhone, Polish");
  c.t += 1500;
  diary.add("load-start");
  c.t += 20;
  diary.add("window", "1/9 812 ms");
  const text = diary.text();
  assert.match(text, /^\+0\.000 s {2}start {2}iPhone, Polish$/m);
  assert.match(text, /^\+1\.500 s {2}load-start$/m);
  assert.match(text, /^\+1\.520 s {2}window {2}1\/9 812 ms$/m);
});

test("a new attempt replaces the old one", () => {
  const storage = new FakeStorage();
  const diary = openDiary(storage, clock().now);
  diary.start("first");
  diary.add("old-stage");
  diary.start("second");
  assert.doesNotMatch(diary.text(), /old-stage|first/);
  assert.match(diary.text(), /second/);
});

test("an attempt that was not finished is reported after a reload", () => {
  const storage = new FakeStorage();
  const before = openDiary(storage, clock().now);
  before.start("info");
  before.add("load-start");
  const after = openDiary(storage, clock().now);
  const attempt = after.unfinished();
  assert.ok(attempt);
  assert.deepEqual(attempt.entries.map((e) => e.stage), ["start", "load-start"]);
  assert.match(after.text(), /load-start/);
  after.finish("done");
  assert.equal(after.unfinished(), null);
  assert.equal(openDiary(storage, clock().now).unfinished(), null);
});

test("nothing is unfinished before the first attempt", () => {
  assert.equal(openDiary(new FakeStorage(), clock().now).unfinished(), null);
  assert.equal(openDiary(new FakeStorage(), clock().now).text(), "");
});

test("keeps at most 300 entries", () => {
  const diary = openDiary(new FakeStorage(), clock().now);
  diary.start("info");
  for (let i = 0; i < 400; i++) diary.add("window", String(i));
  const lines = diary.text().split("\n");
  assert.equal(lines.length, 300);
  assert.match(lines[0], /start {2}info/);
  assert.match(lines.at(-1), /window {2}399$/);
});

test("survives storage that throws", () => {
  const throwing = { getItem() { throw new Error("denied"); }, setItem() { throw new Error("full"); } };
  const diary = openDiary(throwing, clock().now);
  diary.start("info");
  diary.add("stage");
  diary.finish("done");
  assert.equal(diary.unfinished(), null);
  assert.equal(typeof diary.text(), "string");
});

test("works without storage", () => {
  const diary = openDiary(null, clock().now);
  diary.start("info");
  diary.add("stage");
  assert.match(diary.text(), /stage/);
});
