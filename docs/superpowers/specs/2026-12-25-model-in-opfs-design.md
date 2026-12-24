# The model in the origin private file system (step 0b of mobile memory)

## Intent

The first preview showed that Safari on an iPhone refuses to store the 631 MB weights in Cache
Storage: `cache.put` streams the whole body and then rejects with `TypeError: Internal error`
(quota was 41 GB, so not a quota error). The page then downloads the model again into memory and
the tab dies while loading (an iPhone tab may use about 1.5 GB; the loaded model takes 1.9 GB —
that is for int8 later). The user wants at least the download to survive: a second visit must not
download the model again, even if loading still fails.

## Goals

- The worker writes the weights into a file in the origin private file system (OPFS) chunk by
  chunk as they arrive, through `createSyncAccessHandle()`, so nothing is held whole in memory.
- One directory per model under `voxalign-v1/`, named `encodeURIComponent(weights URL)`, with
  `model.bpk` and `voxalign.json`. The config is written last, after the size of `model.bpk`
  matched `Content-Length`; a model counts as stored only with both, so a model is found before it
  is read back, and a broken or short download leaves nothing behind.
- Order of lookup: OPFS, then Cache Storage (models stored by the previous version keep working),
  then the network. Order of storing: OPFS; if it cannot be opened, Cache Storage as today; if
  writing fails (quota), the download into memory.
- The list of stored models and "Delete downloaded models" cover OPFS too.
- Same path in every browser.
- The log says which storage was used and why another failed.

## Non-goals

- No resuming of broken downloads, no reading straight into the module's memory, no int8 (later).
- No change to the Rust crates.

## Approaches

- Keep Cache Storage and split the weights into parts of a few tens of MB: works around the
  failure, but every part is a separate request or a client-side split, and reading means joining.
- IndexedDB with chunks: transactions and reassembly by hand, slower for large binaries.
- **Chosen:** OPFS with a sync access handle in the worker: a real file written as it arrives,
  supported since iOS 15.2, the storage WebLLM offers for large models.

## Left to the builder

- Names of the log stages.
