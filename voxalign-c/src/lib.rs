//! C bindings of voxalign. `build.rs` makes `include/voxalign.h` out of this file.
// The comments are for C programmers, who know that pointers must be valid.
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Mutex;

use voxalign::model::EmissionOptions;
use voxalign::text::Romanizer;

/// A loaded model. Load it once and reuse it for many recordings, also from several threads at
/// the same time.
pub struct Aligner(voxalign::Aligner);

/// Where the model runs.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum Device {
    /// The processor.
    Cpu = 0,
    /// Any GPU, through Metal, Vulkan or DirectX 12.
    Gpu = 1,
    /// An Apple GPU with native shaders. Only in a library built with the feature `metal`.
    #[cfg(feature = "metal")]
    Metal = 2,
    /// An NVIDIA GPU. Only in a library built with the feature `cuda`.
    #[cfg(feature = "cuda")]
    Cuda = 3,
}

/// Options of an alignment. Start with `voxalign_default_options`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AlignOptions {
    /// Language of the text, e.g. "pl" or "pol"; NULL for the language of the model. Only needed
    /// for multilingual models, mainly for Japanese and Chinese, which are timed per character.
    pub language: *const c_char,
    /// Romanize with uroman, best for non-Latin scripts. An error if the library was built
    /// without the feature `uroman`.
    pub uroman: bool,
    /// Window length in seconds for the model.
    pub window_size: f64,
    /// Context added on both sides of each window, in seconds.
    pub context_size: f64,
    /// Windows per forward pass.
    pub batch_size: usize,
    /// Glue words whose gap is shorter than this many seconds.
    pub merge_threshold: f64,
}

/// A timed word (a character in Japanese and Chinese).
#[repr(C)]
pub struct Segment {
    /// Start time in seconds.
    pub start: f64,
    /// End time in seconds.
    pub end: f64,
    /// The word as written in the text.
    pub text: *const c_char,
    /// Mean log-probability of the word: at most 0, and closer to 0 is better.
    pub score: f64,
}

/// Result of an alignment. Everything in it is valid until `voxalign_result_free`.
#[repr(C)]
pub struct AlignResult {
    /// The text, with line breaks replaced by spaces.
    pub text: *const c_char,
    /// Timed words, in the order of the text.
    pub segments: *const Segment,
    /// Number of `segments`.
    pub num_segments: usize,
    /// Whether the text was romanized because the model cannot spell it.
    pub romanized: bool,
    /// Characters the model cannot spell; they were skipped.
    pub dropped: *const c_char,
    /// Indices into `segments` of words the model cannot spell at all, e.g. numbers. Their times
    /// are only a placeholder next to the preceding word.
    pub unspelled: *const usize,
    /// Number of `unspelled`.
    pub num_unspelled: usize,
}

/// What an [`AlignResult`] points to. It comes first, so a pointer to it is a pointer to this.
#[repr(C)]
struct OwnedResult {
    result: AlignResult,
    _text: CString,
    _words: Vec<CString>,
    _segments: Vec<Segment>,
    _dropped: CString,
    _unspelled: Vec<usize>,
}

impl OwnedResult {
    fn new(out: voxalign::AlignOutput) -> Self {
        let text = c_string(out.text);
        let dropped = c_string(out.dropped.into_iter().collect());
        let mut words = Vec::with_capacity(out.segments.len());
        let mut segments = Vec::with_capacity(out.segments.len());
        for segment in out.segments {
            let word = c_string(segment.text);
            segments.push(Segment {
                start: segment.start,
                end: segment.end,
                text: word.as_ptr(),
                score: segment.score,
            });
            words.push(word);
        }
        Self {
            result: AlignResult {
                text: text.as_ptr(),
                segments: segments.as_ptr(),
                num_segments: segments.len(),
                romanized: out.romanized,
                dropped: dropped.as_ptr(),
                unspelled: out.unspelled.as_ptr(),
                num_unspelled: out.unspelled.len(),
            },
            _text: text,
            _words: words,
            _segments: segments,
            _dropped: dropped,
            _unspelled: out.unspelled,
        }
    }
}

/// Version of the library, e.g. "0.3.0".
#[unsafe(no_mangle)]
pub extern "C" fn voxalign_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Why the last call in this thread that returned NULL failed. Valid until the next such call in
/// this thread.
#[unsafe(no_mangle)]
pub extern "C" fn voxalign_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|error| error.as_ptr())
}

/// The default options: window 10 s, context 2 s, one window per forward pass.
#[unsafe(no_mangle)]
pub extern "C" fn voxalign_default_options() -> AlignOptions {
    let emissions = EmissionOptions::default();
    AlignOptions {
        language: ptr::null(),
        uroman: false,
        window_size: emissions.window_s,
        context_size: emissions.context_s,
        batch_size: emissions.batch_size,
        merge_threshold: 0.0,
    }
}

/// Loads a model directory with the files `voxalign.json` and `model.bpk`. Returns NULL on error,
/// see `voxalign_last_error`. All strings in this library are UTF-8, also paths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_load(
    model_dir: *const c_char,
    // The header says `voxalign_device`, but C can pass any number.
    device: MaybeUninit<Device>,
) -> *mut Aligner {
    or_null(|| {
        let model_dir = unsafe { string(model_dir, "model_dir") }?;
        into_aligner(voxalign::Aligner::load(model_dir, &select_device(device)?))
    })
}

/// Like `voxalign_load`, but takes the configuration (`voxalign.json`) and the weights
/// (`model.bpk`) separately, wherever they are and whatever their names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_load_files(
    config: *const c_char,
    weights: *const c_char,
    device: MaybeUninit<Device>,
) -> *mut Aligner {
    or_null(|| {
        let config = unsafe { string(config, "config") }?;
        let weights = unsafe { string(weights, "weights") }?;
        let device = select_device(device)?;
        into_aligner(voxalign::Aligner::load_files(config, weights, &device))
    })
}

/// Frees a model. NULL is allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_free(aligner: *mut Aligner) {
    if !aligner.is_null() {
        free(unsafe { Box::from_raw(aligner) });
    }
}

/// Aligns `text` to `num_samples` mono samples in [-1, 1] at any sample rate. `options` may be
/// NULL for the defaults. Returns when the result is ready, or NULL on error, see
/// `voxalign_last_error`. Free the result with `voxalign_result_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_align(
    aligner: *const Aligner,
    samples: *const f32,
    num_samples: usize,
    sample_rate: u32,
    text: *const c_char,
    options: *const AlignOptions,
) -> *mut AlignResult {
    or_null(|| {
        let aligner = unsafe { aligner.as_ref() }.ok_or("aligner is NULL")?;
        let samples = match num_samples {
            0 => &[],
            _ if samples.is_null() => return Err("samples is NULL".into()),
            _ => unsafe { std::slice::from_raw_parts(samples, num_samples) },
        };
        let text = unsafe { string(text, "text") }?;
        let options = unsafe { align_options(options) }?;
        into_result(aligner.0.align(samples, sample_rate, text, &options))
    })
}

/// Like `voxalign_align`, but reads an audio file: WAV, FLAC, MP3, Ogg Vorbis, M4A, AIFF, CAF or
/// Matroska. Only in a library built with the feature `decode`.
#[cfg(feature = "decode")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_align_file(
    aligner: *const Aligner,
    audio: *const c_char,
    text: *const c_char,
    options: *const AlignOptions,
) -> *mut AlignResult {
    or_null(|| {
        let aligner = unsafe { aligner.as_ref() }.ok_or("aligner is NULL")?;
        let audio = unsafe { string(audio, "audio") }?;
        let text = unsafe { string(text, "text") }?;
        let options = unsafe { align_options(options) }?;
        into_result(aligner.0.align_file(audio, text, &options))
    })
}

/// Frees a result. NULL is allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn voxalign_result_free(result: *mut AlignResult) {
    if !result.is_null() {
        free(unsafe { Box::from_raw(result.cast::<OwnedResult>()) });
    }
}

thread_local!(static LAST_ERROR: RefCell<CString> = RefCell::default());

/// Runs `f`; an error or a panic, which must not reach C, becomes NULL and the last error.
fn or_null<T>(f: impl FnOnce() -> Result<*mut T, String>) -> *mut T {
    let error = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(pointer)) => return pointer,
        Ok(Err(error)) => error,
        Err(panic) => match panic.downcast::<String>() {
            Ok(message) => *message,
            Err(panic) => match panic.downcast_ref::<&str>() {
                Some(message) => (*message).to_owned(),
                None => "internal error".to_owned(),
            },
        },
    };
    LAST_ERROR.set(c_string(error));
    ptr::null_mut()
}

/// Drops `value`. A panic must not reach C, and there is nobody to report it to.
fn free<T>(value: Box<T>) {
    let _ = catch_unwind(AssertUnwindSafe(|| drop(value)));
}

fn into_aligner(
    aligner: Result<voxalign::Aligner, voxalign::Error>,
) -> Result<*mut Aligner, String> {
    let aligner = aligner.map_err(|e| e.to_string())?;
    Ok(Box::into_raw(Box::new(Aligner(aligner))))
}

fn into_result(
    out: Result<voxalign::AlignOutput, voxalign::Error>,
) -> Result<*mut AlignResult, String> {
    let owned = OwnedResult::new(out.map_err(|e| e.to_string())?);
    Ok(Box::into_raw(Box::new(owned)).cast())
}

/// C strings end at the first zero, so there can be none inside.
fn c_string(text: String) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

/// `name` says in errors which argument it is.
unsafe fn string<'a>(text: *const c_char, name: &str) -> Result<&'a str, String> {
    if text.is_null() {
        return Err(format!("{name} is NULL"));
    }
    unsafe { CStr::from_ptr(text) }
        .to_str()
        .map_err(|_| format!("{name} is not UTF-8"))
}

unsafe fn align_options(options: *const AlignOptions) -> Result<voxalign::AlignOptions, String> {
    let Some(options) = (unsafe { options.as_ref() }) else {
        return Ok(voxalign::AlignOptions::default());
    };
    let language = match options.language.is_null() {
        true => None,
        false => Some(unsafe { string(options.language, "language") }?.to_owned()),
    };
    let romanizer = match options.uroman {
        false => Romanizer::Deunicode,
        #[cfg(feature = "uroman")]
        true => Romanizer::Uroman,
        #[cfg(not(feature = "uroman"))]
        true => return Err("this library was built without uroman".into()),
    };
    Ok(voxalign::AlignOptions {
        language,
        romanizer,
        emissions: EmissionOptions {
            window_s: options.window_size,
            context_s: options.context_size,
            batch_size: options.batch_size,
        },
        merge_threshold: options.merge_threshold,
    })
}

fn select_device(device: MaybeUninit<Device>) -> Result<voxalign::Device, String> {
    // SAFETY: a C enum has the size of an int, and C initializes its arguments.
    match unsafe { device.as_ptr().cast::<i32>().read() } {
        d if d == Device::Cpu as i32 => Ok(voxalign::Device::flex()),
        d if d == Device::Gpu as i32 => gpu(),
        #[cfg(feature = "metal")]
        d if d == Device::Metal as i32 => Ok(voxalign::Device::metal(Default::default())),
        #[cfg(feature = "cuda")]
        d if d == Device::Cuda as i32 => Ok(voxalign::Device::cuda(0)),
        d => Err(format!("unknown device {d}")),
    }
}

/// The GPU. Burn can set it up only once, so it is kept for the next model.
fn gpu() -> Result<voxalign::Device, String> {
    static GPU: Mutex<Option<voxalign::Device>> = Mutex::new(None);
    let mut gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = &*gpu {
        return Ok(device.clone());
    }
    // One operation per submission, so that the system can draw the screen in between.
    let device = voxalign::Device::wgpu_options()
        .tasks_max(1)
        .init()
        .map_err(|e| format!("GPU: {e}"))?;
    Ok(gpu.insert(device).clone())
}

#[cfg(test)]
mod tests;
