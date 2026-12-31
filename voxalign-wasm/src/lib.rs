//! JavaScript bindings of voxalign. Empty except on WebAssembly.
#![cfg(target_family = "wasm")]

use std::cell::RefCell;

use js_sys::Function;
use serde::{Deserialize, Serialize};
use voxalign::model::Precision;
use voxalign::{AlignOptions, Device, MemoryConfiguration};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export interface LoadOptions {
  /** Run on the GPU through WebGPU. An error if the browser has none. Default: false. */
  webgpu?: boolean;
  /**
   * Keep the weights as stored in the file (16-bit) instead of expanding them to 32 bits: half
   * the memory, and in our measurements the same word boundaries within 20 ms. Tested on the CPU
   * only; 16-bit computation on WebGPU is untested. If 16-bit numbers overflow, `align` fails
   * saying so: load the model again without `f16`. Default: false.
   */
  f16?: boolean;
  /**
   * Operations of the model per submission to the GPU (WebGPU only). Default 1: the browser can
   * draw the page between them, but every operation is its own command buffer. Taken when the
   * first model is loaded on WebGPU in this module; later loads share that device.
   */
  tasksMax?: number;
  /**
   * How WebGPU memory is reserved (WebGPU only): "adaptive" (default) carves allocations out of
   * large pages, "exclusive" gives each allocation a page of its own. Taken with `tasksMax`.
   */
  memory?: "adaptive" | "exclusive";
}

export interface AlignOptions {
  /** Language of the text, e.g. "pl". Only needed for multilingual models. */
  language?: string;
  /** Called with the number of finished windows of audio and of all windows. */
  onProgress?: (done: number, total: number) => void;
  /** Length of a window of audio in seconds (default 10). Shorter windows need less memory. */
  windowSeconds?: number;
  /** Context on each side of a window in seconds (default 2). */
  contextSeconds?: number;
  /**
   * Wait for the device after every this many stages of the model (default 0: never). Safari on
   * an iPhone loses the GPU device when the whole model is queued at once.
   */
  syncEvery?: number;
  /**
   * Run the convolutional feature encoder on pieces of this many seconds of each window (default:
   * the whole window). Same result; the largest operations get smaller, and with them the peak
   * of GPU memory.
   */
  convChunkSeconds?: number;
  /**
   * Called after each stage of the model ("convolution 1/7", …, "layer 24/24 feed-forward",
   * "output") once the device has computed it: a device that fails shows where. Much slower.
   */
  onTrace?: (stage: string) => void;
}

export type AlignElement =
  /** A word with its time in seconds. */
  | { type: "aligned"; text: string; start: number; end: number; score: number }
  /** Text between words that has no time: spaces, punctuation, numbers. */
  | { type: "unaligned"; text: string };

export interface AlignResult {
  /** The transcript as it was given. */
  source: string;
  /** Alternate aligned and unaligned; their texts joined give `source`. */
  elements: AlignElement[];
  /** Whether the text was romanized because the model cannot spell it. */
  romanized: boolean;
  /** Characters the model cannot spell; they were skipped. */
  dropped: string[];
}
"#;

#[derive(Default, Deserialize)]
#[serde(default)]
#[serde(rename_all = "camelCase")]
struct LoadOptions {
    webgpu: bool,
    f16: bool,
    tasks_max: Option<usize>,
    memory: Option<String>,
}

impl LoadOptions {
    fn precision(&self) -> Precision {
        if self.f16 {
            Precision::Stored
        } else {
            Precision::F32
        }
    }

    async fn device(&self) -> Result<Device, JsError> {
        if self.webgpu {
            let memory = match self.memory.as_deref() {
                None | Some("adaptive") => MemoryConfiguration::default(),
                Some("exclusive") => MemoryConfiguration::ExclusivePages,
                Some(other) => {
                    return Err(JsError::new(&format!("unknown memory option {other:?}")));
                }
            };
            webgpu(self.tasks_max.unwrap_or(1).max(1), memory).await
        } else {
            Ok(Device::flex())
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct JsAlignOptions {
    language: Option<String>,
    #[serde(with = "serde_wasm_bindgen::preserve")]
    on_progress: JsValue,
    window_seconds: Option<f64>,
    context_seconds: Option<f64>,
    sync_every: Option<usize>,
    conv_chunk_seconds: Option<f64>,
    #[serde(with = "serde_wasm_bindgen::preserve")]
    on_trace: JsValue,
}

#[derive(Serialize)]
struct AlignResult {
    source: String,
    elements: Vec<Element>,
    romanized: bool,
    dropped: Vec<char>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Element {
    Aligned {
        text: String,
        start: f64,
        end: f64,
        score: f64,
    },
    Unaligned {
        text: String,
    },
}

unsafe extern "C" {
    /// Runs the constructors of the module (made by the linker): the registries of the shader
    /// compiler, thousands of entries.
    fn __wasm_call_ctors();
}

#[wasm_bindgen(start)]
fn start() {
    // Without this call the linker puts one at the top of every exported function, so that every
    // call from JavaScript (several per GPU operation) ran all the constructors again: about 2 s
    // per window of audio.
    // SAFETY: the linker defines it with this signature; the constructors only add entries to
    // registries and can run again.
    unsafe { __wasm_call_ctors() };
    console_error_panic_hook::set_once();
}

/// Which build of the module this is: its version and what the build set in `VOXALIGN_BUILD`
/// (the release workflow: the commit and the profile), e.g. to tell a cached old module apart.
#[wasm_bindgen(js_name = buildInfo)]
pub fn build_info() -> String {
    format!(
        "{} {}",
        env!("CARGO_PKG_VERSION"),
        option_env!("VOXALIGN_BUILD").unwrap_or("local build")
    )
}

/// Memory inside the module for the bytes of `model.bpk`, so that a large model is written
/// there once, piece by piece, instead of being held whole in JavaScript and copied in.
///
/// Fill it through `view(offset, length)` and hand it to `Aligner.loadBuffer`. A view is valid
/// only until the module allocates memory again (growing the memory detaches it): take a fresh
/// view for every chunk you write, write it at once, and call nothing else in the module while
/// filling.
#[wasm_bindgen]
pub struct WeightsBuffer {
    bytes: Vec<u8>,
}

#[wasm_bindgen]
#[allow(clippy::len_without_is_empty)]
impl WeightsBuffer {
    /// Allocates `len` zero bytes. An error if the module cannot get that much memory.
    #[wasm_bindgen(constructor)]
    pub fn new(len: usize) -> Result<WeightsBuffer, JsError> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| JsError::new(&format!("not enough memory for {len} bytes of weights")))?;
        bytes.resize(len, 0);
        Ok(Self { bytes })
    }

    /// Its size in bytes.
    #[wasm_bindgen(getter)]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// A `Uint8Array` over bytes `offset..offset + length` of the buffer, to write into. It is
    /// valid until the next call into the module; take a new one for every chunk.
    pub fn view(&mut self, offset: usize, length: usize) -> Result<js_sys::Uint8Array, JsError> {
        let range = offset
            .checked_add(length)
            .filter(|&end| end <= self.bytes.len())
            .map(|end| offset..end)
            .ok_or_else(|| {
                JsError::new(&format!(
                    "bytes {offset}+{length} are outside the buffer of {}",
                    self.bytes.len()
                ))
            })?;
        // The address of the range inside the module's memory: a plain number, so the view is
        // made without unsafe code, over the current `ArrayBuffer` of that memory.
        let start = self.bytes[range].as_mut_ptr() as usize;
        let memory: js_sys::WebAssembly::Memory = wasm_bindgen::memory().unchecked_into();
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| JsError::new("address beyond 4 GB"));
        Ok(js_sys::Uint8Array::new_with_byte_offset_and_length(
            &memory.buffer(),
            to_u32(start)?,
            to_u32(length)?,
        ))
    }
}

/// Aligns transcripts to speech. Load it once and reuse it for many recordings.
#[wasm_bindgen]
pub struct Aligner(voxalign::Aligner);

#[wasm_bindgen]
impl Aligner {
    /// Loads a model: the text of `voxalign.json` and the bytes of `model.bpk`. The bytes are
    /// copied into the module; for large models `loadBuffer` avoids the copy.
    pub async fn load(
        config: &str,
        weights: Vec<u8>,
        #[wasm_bindgen(unchecked_optional_param_type = "LoadOptions")] options: JsValue,
    ) -> Result<Aligner, JsError> {
        Self::load_vec(config, weights, options).await
    }

    /// Loads a model from the text of `voxalign.json` and a `WeightsBuffer` filled with the
    /// bytes of `model.bpk`. The buffer is consumed (not copied) and cannot be used again.
    #[wasm_bindgen(js_name = "loadBuffer")]
    pub async fn load_buffer(
        config: &str,
        buffer: WeightsBuffer,
        #[wasm_bindgen(unchecked_optional_param_type = "LoadOptions")] options: JsValue,
    ) -> Result<Aligner, JsError> {
        Self::load_vec(config, buffer.bytes, options).await
    }

    /// Aligns `text` to mono `samples` in [-1, 1] at any sample rate.
    #[wasm_bindgen(unchecked_return_type = "AlignResult")]
    pub async fn align(
        &self,
        samples: Vec<f32>,
        #[wasm_bindgen(js_name = "sampleRate")] sample_rate: u32,
        text: &str,
        #[wasm_bindgen(unchecked_optional_param_type = "AlignOptions")] options: JsValue,
    ) -> Result<JsValue, JsError> {
        let js: JsAlignOptions = parse(options)?;
        let on_progress = js.on_progress.dyn_into::<Function>().ok();
        let on_trace = js.on_trace.dyn_into::<Function>().ok();
        let mut options = AlignOptions {
            language: js.language,
            ..Default::default()
        };
        if let Some(window) = js.window_seconds {
            options.emissions.window_s = window;
        }
        if let Some(context) = js.context_seconds {
            options.emissions.context_s = context;
        }
        if let Some(every) = js.sync_every {
            options.emissions.sync_every = every;
        }
        if let Some(chunk) = js.conv_chunk_seconds {
            options.emissions.conv_chunk_s = chunk;
        }
        let progress = |done: usize, total: usize| {
            if let Some(f) = &on_progress {
                // An exception in the callback must not stop the alignment.
                let _ = f.call2(&JsValue::NULL, &done.into(), &total.into());
            }
        };
        let out = match &on_trace {
            Some(f) => {
                let trace = |stage: &str| {
                    // An exception in the callback must not stop the alignment.
                    let _ = f.call1(&JsValue::NULL, &stage.into());
                };
                self.0
                    .align_async_traced(&samples, sample_rate, text, &options, progress, trace)
                    .await?
            }
            None => {
                self.0
                    .align_async(&samples, sample_rate, text, &options, progress)
                    .await?
            }
        };
        let elements = out
            .elements
            .iter()
            .map(|e| {
                let text = out.text(e).to_owned();
                match *e {
                    voxalign::Element::Aligned {
                        start, end, score, ..
                    } => Element::Aligned {
                        text,
                        start,
                        end,
                        score,
                    },
                    voxalign::Element::Unaligned { .. } => Element::Unaligned { text },
                }
            })
            .collect();
        let result = AlignResult {
            source: out.source.into(),
            elements,
            romanized: out.romanized,
            dropped: out.dropped.into_iter().collect(),
        };
        Ok(serde_wasm_bindgen::to_value(&result)?)
    }

    /// What the device's memory pools hold, e.g. "in use 420 MB, reserved 610 MB, 1834
    /// allocations"; undefined on a device that does not report it (the CPU).
    #[wasm_bindgen(js_name = "memoryUsage")]
    pub fn memory_usage(&self) -> Option<String> {
        let usage = self.0.model().device().memory_pool_usage()?;
        let mb = |bytes: u64| bytes / 1_000_000;
        Some(format!(
            "in use {} MB, reserved {} MB, {} allocations",
            mb(usage.bytes_in_use),
            mb(usage.bytes_reserved),
            usage.number_allocs
        ))
    }

    /// Returns the device's unused memory pages to the system, e.g. between windows of audio.
    /// Freeing is up to the allocator; nothing is guaranteed to be freed.
    #[wasm_bindgen(js_name = "freeMemory")]
    pub fn free_memory(&self) {
        self.0.model().device().memory_cleanup();
    }
}

impl Aligner {
    async fn load_vec(config: &str, weights: Vec<u8>, options: JsValue) -> Result<Self, JsError> {
        let options: LoadOptions = parse(options)?;
        let device = options.device().await?;
        Ok(Self(voxalign::Aligner::load_bytes_with(
            config,
            weights,
            &device,
            options.precision(),
        )?))
    }
}

/// Options may be left out.
fn parse<T: Default + for<'a> Deserialize<'a>>(options: JsValue) -> Result<T, JsError> {
    if options.is_undefined() || options.is_null() {
        return Ok(T::default());
    }
    Ok(serde_wasm_bindgen::from_value(options)?)
}

/// The GPU. Burn can set it up only once, so it is kept for the next model.
async fn webgpu(tasks_max: usize, memory: MemoryConfiguration) -> Result<Device, JsError> {
    thread_local!(static DEVICE: RefCell<Option<Device>> = const { RefCell::new(None) });
    if let Some(device) = DEVICE.with_borrow(Clone::clone) {
        return Ok(device);
    }
    // By default one operation per submission, so that the system can draw the screen in between.
    let device = Device::wgpu_options()
        .tasks_max(tasks_max)
        .memory_config(memory)
        .init_async()
        .await
        .map_err(|e| JsError::new(&format!("WebGPU: {e}")))?;
    DEVICE.set(Some(device.clone()));
    Ok(device)
}
