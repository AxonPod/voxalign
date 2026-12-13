//! JavaScript bindings of voxalign. Empty except on WebAssembly.
#![cfg(target_family = "wasm")]

use std::cell::RefCell;

use js_sys::Function;
use serde::{Deserialize, Serialize};
use voxalign::{AlignOptions, Device};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export interface LoadOptions {
  /** Run on the GPU through WebGPU. An error if the browser has none. Default: false. */
  webgpu?: boolean;
}

export interface AlignOptions {
  /** Language of the text, e.g. "pl". Only needed for multilingual models. */
  language?: string;
  /** Called with the number of finished windows of audio and of all windows. */
  onProgress?: (done: number, total: number) => void;
}

export interface AlignResult {
  text: string;
  /** Times in seconds. */
  segments: { start: number; end: number; text: string; score: number }[];
  /** Whether the text was romanized because the model cannot spell it. */
  romanized: boolean;
  /** Characters the model cannot spell; they were skipped. */
  dropped: string[];
  /** Indices into `segments` of words the model cannot spell at all, e.g. numbers. */
  unspelled: number[];
}
"#;

#[derive(Default, Deserialize)]
#[serde(default)]
struct LoadOptions {
    webgpu: bool,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct JsAlignOptions {
    language: Option<String>,
    #[serde(with = "serde_wasm_bindgen::preserve")]
    on_progress: JsValue,
}

#[derive(Serialize)]
struct AlignResult {
    text: String,
    segments: Vec<Segment>,
    romanized: bool,
    dropped: Vec<char>,
    unspelled: Vec<usize>,
}

#[derive(Serialize)]
struct Segment {
    start: f64,
    end: f64,
    text: String,
    score: f64,
}

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

/// Aligns transcripts to speech. Load it once and reuse it for many recordings.
#[wasm_bindgen]
pub struct Aligner(voxalign::Aligner);

#[wasm_bindgen]
impl Aligner {
    /// Loads a model: the text of `voxalign.json` and the bytes of `model.bpk`.
    pub async fn load(
        config: &str,
        weights: Vec<u8>,
        #[wasm_bindgen(unchecked_optional_param_type = "LoadOptions")] options: JsValue,
    ) -> Result<Aligner, JsError> {
        let options: LoadOptions = parse(options)?;
        let device = if options.webgpu {
            webgpu().await?
        } else {
            Device::flex()
        };
        Ok(Self(voxalign::Aligner::load_bytes(
            config, weights, &device,
        )?))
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
        let options = AlignOptions {
            language: js.language,
            ..Default::default()
        };
        let progress = |done: usize, total: usize| {
            if let Some(f) = &on_progress {
                // An exception in the callback must not stop the alignment.
                let _ = f.call2(&JsValue::NULL, &done.into(), &total.into());
            }
        };
        let out = self
            .0
            .align_async(&samples, sample_rate, text, &options, progress)
            .await?;
        let result = AlignResult {
            text: out.text,
            segments: out
                .segments
                .into_iter()
                .map(|s| Segment {
                    start: s.start,
                    end: s.end,
                    text: s.text,
                    score: s.score,
                })
                .collect(),
            romanized: out.romanized,
            dropped: out.dropped.into_iter().collect(),
            unspelled: out.unspelled,
        };
        Ok(serde_wasm_bindgen::to_value(&result)?)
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
async fn webgpu() -> Result<Device, JsError> {
    thread_local!(static DEVICE: RefCell<Option<Device>> = const { RefCell::new(None) });
    if let Some(device) = DEVICE.with_borrow(Clone::clone) {
        return Ok(device);
    }
    // One operation per submission, so that the system can draw the screen in between.
    let device = Device::wgpu_options()
        .tasks_max(1)
        .init_async()
        .await
        .map_err(|e| JsError::new(&format!("WebGPU: {e}")))?;
    DEVICE.set(Some(device.clone()));
    Ok(device)
}
