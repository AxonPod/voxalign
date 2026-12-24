//! Python bindings of voxalign. maturin makes the type stubs out of this file.

use pyo3::prelude::*;

/// The part of voxalign written in Rust.
#[pymodule]
mod _voxalign {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::PathBuf;
    use std::sync::Mutex;

    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
    use pyo3::inspect::{PyStaticConstant, PyStaticExpr};
    use pyo3::prelude::*;
    use pyo3::{Borrowed, type_hint_identifier, type_hint_subscript, type_hint_union};
    use voxalign::model::EmissionOptions;

    /// Version of the model format, which is also the tag of models on Hugging Face.
    #[pymodule_export]
    const FORMAT_VERSION: u32 = voxalign::model::FORMAT_VERSION;

    /// A timed word (a character in Japanese and Chinese).
    #[pyclass(frozen, get_all, module = "voxalign")]
    struct Aligned {
        /// The word as written in the text.
        text: String,
        /// Start time in seconds.
        start: f64,
        /// End time in seconds.
        end: f64,
        /// Mean log-probability of the word: at most 0, and closer to 0 is better.
        score: f64,
    }

    #[pymethods]
    impl Aligned {
        #[new]
        fn new(text: String, start: f64, end: f64, score: f64) -> Self {
            Self {
                text,
                start,
                end,
                score,
            }
        }

        fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
            let text = (&self.text).into_pyobject(py)?.repr()?;
            Ok(format!(
                "Aligned(text={text}, start={}, end={}, score={})",
                self.start, self.end, self.score
            ))
        }
    }

    /// The text between timed words: spaces, punctuation, line breaks, and words the model cannot
    /// spell, e.g. numbers. It has no times.
    #[pyclass(frozen, get_all, module = "voxalign")]
    struct Unaligned {
        /// The text as written in the transcript.
        text: String,
    }

    #[pymethods]
    impl Unaligned {
        #[new]
        fn new(text: String) -> Self {
            Self { text }
        }

        fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
            let text = (&self.text).into_pyobject(py)?.repr()?;
            Ok(format!("Unaligned(text={text})"))
        }
    }

    /// An element of the result: `Aligned` or `Unaligned`.
    #[derive(IntoPyObject, IntoPyObjectRef)]
    enum Element {
        Aligned(Py<Aligned>),
        Unaligned(Py<Unaligned>),
    }

    /// Result of an alignment.
    #[pyclass(frozen, get_all, module = "voxalign")]
    struct AlignResult {
        /// The text, exactly as it was given.
        source: String,
        /// The text split into timed words and the text between them, in order. Their texts
        /// joined give `source`.
        elements: Vec<Element>,
        /// Whether the text was romanized because the model cannot spell it.
        romanized: bool,
        /// Characters the model cannot spell; they were skipped.
        dropped: Vec<char>,
    }

    /// Finds when each word of a text is spoken in a recording. Load it once and reuse it for many
    /// recordings, also from several threads at the same time.
    #[pyclass(frozen, module = "voxalign")]
    // Boxed: it needs 64-byte alignment, and Python objects are aligned to 16 bytes.
    struct Aligner(Box<voxalign::Aligner>);

    #[pymethods]
    impl Aligner {
        /// Loads `model`: a directory with the files `voxalign.json` and `model.bpk`, or else the
        /// name of a model on Hugging Face, e.g. "AxonPod/voxalign-xlsr-53-english". That model is
        /// taken from the local Hugging Face cache, and downloaded there if it is missing.
        /// `device` is "cpu", or "gpu" for any GPU.
        #[new]
        #[pyo3(signature = (model, device=Device::Cpu))]
        fn new(py: Python<'_>, model: PathBuf, device: Device) -> PyResult<Self> {
            // Written in Python, because it uses the Python package huggingface_hub.
            let hub = py.import("voxalign._hub")?;
            let directory: PathBuf = hub.call_method1("find_model", (model,))?.extract()?;
            run(py, || {
                voxalign::Aligner::load(directory, &device.select()?).map_err(error)
            })
            .map(|aligner| Self(Box::new(aligner)))
        }

        /// Loads a model from its configuration (`voxalign.json`) and weights (`model.bpk`),
        /// wherever they are and whatever their names.
        #[staticmethod]
        #[pyo3(signature = (config, weights, device=Device::Cpu))]
        fn load_files(
            py: Python<'_>,
            config: PathBuf,
            weights: PathBuf,
            device: Device,
        ) -> PyResult<Self> {
            run(py, || {
                voxalign::Aligner::load_files(config, weights, &device.select()?).map_err(error)
            })
            .map(|aligner| Self(Box::new(aligner)))
        }

        /// Aligns `text` to `samples`: mono, float32, in [-1, 1], at any sample rate, e.g. a NumPy
        /// array. Other threads can run in the meantime.
        ///
        /// `language` is the language of the text, e.g. "pl". It is only needed for multilingual
        /// models, mainly for Japanese and Chinese, which are timed per character. The model sees
        /// windows of `window_size` seconds with `context_size` seconds more on both sides,
        /// `batch_size` windows at once. Words whose gap is shorter than `merge_threshold` seconds
        /// are glued together.
        #[pyo3(signature = (
            samples, sample_rate, text, *, language=None, romanizer=Romanizer::Deunicode,
            window_size=10.0, context_size=2.0, batch_size=1, merge_threshold=0.0,
        ))]
        #[allow(clippy::too_many_arguments)]
        fn align(
            &self,
            py: Python<'_>,
            samples: Samples,
            sample_rate: u32,
            text: &str,
            language: Option<String>,
            romanizer: Romanizer,
            window_size: f64,
            context_size: f64,
            batch_size: usize,
            merge_threshold: f64,
        ) -> PyResult<AlignResult> {
            let emissions = EmissionOptions {
                window_s: window_size,
                context_s: context_size,
                batch_size,
            };
            let options = options(language, romanizer, emissions, merge_threshold);
            let out = run(py, || {
                let samples = samples.0;
                self.0
                    .align(&samples, sample_rate, text, &options)
                    .map_err(error)
            })?;
            AlignResult::new(py, out)
        }
    }

    // Not in the block above, because the type stubs would have it without the feature too.
    #[cfg(feature = "decode")]
    #[pymethods]
    impl Aligner {
        /// Like `align`, but reads an audio file: WAV, FLAC, MP3, Ogg Vorbis, M4A, AIFF, CAF or
        /// Matroska.
        #[pyo3(signature = (
            audio, text, *, language=None, romanizer=Romanizer::Deunicode,
            window_size=10.0, context_size=2.0, batch_size=1, merge_threshold=0.0,
        ))]
        #[allow(clippy::too_many_arguments)]
        fn align_file(
            &self,
            py: Python<'_>,
            audio: PathBuf,
            text: &str,
            language: Option<String>,
            romanizer: Romanizer,
            window_size: f64,
            context_size: f64,
            batch_size: usize,
            merge_threshold: f64,
        ) -> PyResult<AlignResult> {
            let emissions = EmissionOptions {
                window_s: window_size,
                context_s: context_size,
                batch_size,
            };
            let options = options(language, romanizer, emissions, merge_threshold);
            let out = run(py, || {
                self.0.align_file(audio, text, &options).map_err(error)
            })?;
            AlignResult::new(py, out)
        }
    }

    fn options(
        language: Option<String>,
        romanizer: Romanizer,
        emissions: EmissionOptions,
        merge_threshold: f64,
    ) -> voxalign::AlignOptions {
        voxalign::AlignOptions {
            language,
            romanizer: match romanizer {
                Romanizer::Deunicode => voxalign::text::Romanizer::Deunicode,
                #[cfg(feature = "uroman")]
                Romanizer::Uroman => voxalign::text::Romanizer::Uroman,
            },
            emissions,
            merge_threshold,
        }
    }

    impl AlignResult {
        fn new(py: Python<'_>, out: voxalign::AlignOutput) -> PyResult<Self> {
            let elements = out
                .elements
                .iter()
                .map(|element| {
                    let text = out.text(element).to_owned();
                    Ok(match *element {
                        voxalign::Element::Aligned {
                            start, end, score, ..
                        } => Element::Aligned(Py::new(
                            py,
                            Aligned {
                                text,
                                start,
                                end,
                                score,
                            },
                        )?),
                        voxalign::Element::Unaligned { .. } => {
                            Element::Unaligned(Py::new(py, Unaligned { text })?)
                        }
                    })
                })
                .collect::<PyResult<_>>()?;
            Ok(Self {
                source: out.source.into(),
                elements,
                romanized: out.romanized,
                dropped: out.dropped.into_iter().collect(),
            })
        }
    }

    /// Audio samples from any object with a buffer: a NumPy array, `array.array`...
    struct Samples(Vec<f32>);

    impl FromPyObject<'_, '_> for Samples {
        type Error = PyErr;
        // NumPy says that its arrays are buffers only from Python 3.12.
        const INPUT_TYPE: PyStaticExpr = type_hint_union!(
            type_hint_identifier!("typing_extensions", "Buffer"),
            type_hint_identifier!("numpy", "ndarray")
        );

        fn extract(object: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
            let error = |_| PyTypeError::new_err("samples must be a float32 array");
            let buffer = PyBuffer::<f32>::get(&object).map_err(error)?;
            if buffer.dimensions() != 1 {
                return Err(PyTypeError::new_err(
                    "samples must be mono: an array with one dimension",
                ));
            }
            Ok(Self(buffer.to_vec(object.py())?))
        }
    }

    const fn literal(value: &'static str) -> PyStaticExpr {
        PyStaticExpr::Constant {
            value: PyStaticConstant::Str(value),
        }
    }

    /// An argument that is one of a few strings, with the same strings in the type stubs.
    macro_rules! choice {
        ($name:ident, $argument:literal: $($(#[$meta:meta])* $variant:ident = $text:literal),+ $(,)?) => {
            #[derive(Clone, Copy)]
            enum $name { $($(#[$meta])* $variant),+ }

            impl $name {
                const TEXTS: &[&str] = &[$($(#[$meta])* $text),+];
            }

            impl FromPyObject<'_, '_> for $name {
                type Error = PyErr;
                const INPUT_TYPE: PyStaticExpr = type_hint_subscript!(
                    type_hint_identifier!("typing", "Literal"),
                    PyStaticExpr::Tuple { elts: &[$($(#[$meta])* literal($text)),+] }
                );

                fn extract(object: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
                    match object.extract::<String>()?.as_str() {
                        $($(#[$meta])* $text => Ok(Self::$variant),)+
                        other => Err(PyValueError::new_err(format!(
                            "{} must be one of {:?}, not {other:?}", $argument, Self::TEXTS
                        ))),
                    }
                }
            }
        };
    }

    choice!(Device, "device":
        Cpu = "cpu",
        Gpu = "gpu",
        #[cfg(feature = "metal")]
        Metal = "metal",
        #[cfg(feature = "cuda")]
        Cuda = "cuda",
    );

    choice!(Romanizer, "romanizer":
        Deunicode = "deunicode",
        #[cfg(feature = "uroman")]
        Uroman = "uroman",
    );

    impl Device {
        fn select(self) -> PyResult<voxalign::Device> {
            match self {
                Self::Cpu => Ok(voxalign::Device::flex()),
                Self::Gpu => gpu(),
                #[cfg(feature = "metal")]
                Self::Metal => Ok(voxalign::Device::metal(Default::default())),
                #[cfg(feature = "cuda")]
                Self::Cuda => Ok(voxalign::Device::cuda(0)),
            }
        }
    }

    /// The GPU. Burn can set it up only once, so it is kept for the next model.
    fn gpu() -> PyResult<voxalign::Device> {
        static GPU: Mutex<Option<voxalign::Device>> = Mutex::new(None);
        let mut gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(device) = &*gpu {
            return Ok(device.clone());
        }
        // One operation per submission, so that the system can draw the screen in between.
        let device = voxalign::Device::wgpu_options()
            .tasks_max(1)
            .init()
            .map_err(|e| PyRuntimeError::new_err(format!("GPU: {e}")))?;
        Ok(gpu.insert(device).clone())
    }

    fn error(error: voxalign::Error) -> PyErr {
        match error {
            voxalign::Error::InvalidOptions(_) | voxalign::Error::Align(_) => {
                PyValueError::new_err(error.to_string())
            }
            _ => PyRuntimeError::new_err(error.to_string()),
        }
    }

    /// Runs `f` while other Python threads can run. A panic, e.g. of the GPU driver, becomes a
    /// `RuntimeError`: the exception of PyO3 is not an `Exception` and would end the program.
    fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> PyResult<T> + Send) -> PyResult<T> {
        py.detach(|| catch_unwind(AssertUnwindSafe(f)))
            .unwrap_or_else(|panic| {
                let message = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("internal error");
                Err(PyRuntimeError::new_err(message.to_owned()))
            })
    }
}
