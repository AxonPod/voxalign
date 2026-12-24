// A log of the last attempt to align, kept in localStorage after every entry: when a phone runs out
// of memory the browser closes the page without warning, and the log says how far it got.

const KEY = "voxalign-diary";
const MAX_ENTRIES = 300;

/** `storage` is localStorage or null; its failures never reach the caller. */
export function openDiary(storage, now = Date.now) {
  let attempt = load(storage);

  function save() {
    try {
      storage?.setItem(KEY, JSON.stringify(attempt));
    } catch {
      // Full or forbidden: the log is only kept in memory.
    }
  }

  function add(stage, detail) {
    if (!attempt) return;
    const entry = { ms: now() - attempt.started, stage };
    if (detail !== undefined && detail !== "") entry.detail = String(detail);
    attempt.entries.push(entry);
    // The first entry describes the device; the last ones say where it stopped.
    if (attempt.entries.length > MAX_ENTRIES) attempt.entries.splice(1, attempt.entries.length - MAX_ENTRIES);
    save();
  }

  return {
    start(info) {
      attempt = { started: now(), finished: false, entries: [] };
      add("start", info);
    },
    add,
    finish(outcome) {
      if (!attempt) return;
      add(outcome);
      attempt.finished = true;
      save();
    },
    unfinished: () => (attempt && !attempt.finished ? attempt : null),
    text: () => (attempt?.entries ?? [])
      .map(({ ms, stage, detail }) => `+${(ms / 1000).toFixed(3)} s  ${stage}${detail === undefined ? "" : `  ${detail}`}`)
      .join("\n"),
  };
}

function load(storage) {
  try {
    const attempt = JSON.parse(storage?.getItem(KEY) ?? "null");
    return Array.isArray(attempt?.entries) ? attempt : null;
  } catch {
    return null;
  }
}
