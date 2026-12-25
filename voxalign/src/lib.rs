//! voxalign — CTC forced alignment of text to speech audio.
//!
//! Give it a recording and the text of what is said in it, and you get the start and end time
//! of every word. Port of
//! [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner). The pipeline is:
//! audio → CTC emissions (wav2vec2/MMS on Burn) → text tokens → Viterbi forced alignment →
//! word timestamps.
//!
//! # Aligning
//!
//! Start with [`Aligner`], which runs the whole pipeline. Load it once and reuse it for many
//! recordings, also from several threads at once:
//!
//! ```no_run
//! use voxalign::{AlignOptions, Aligner, Device, Element};
//!
//! # fn main() -> Result<(), voxalign::Error> {
//! let aligner = Aligner::load("models/my-model", &Device::default())?;
//! # let (samples, sample_rate) = (vec![0.0f32; 16_000], 16_000);
//! let output = aligner.align(&samples, sample_rate, "Wtedy ujrzałem ranę.", &AlignOptions::default())?;
//! for element in &output.elements {
//!     if let Element::Aligned { start, end, .. } = element {
//!         println!("{start:.2}–{end:.2} {}", output.text(element));
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! [`Aligner::align`] takes mono `f32` samples in [-1, 1] at any sample rate; for several channels
//! see [`audio::downmix`]. With the `decode` feature, [`Aligner::align_file`] reads WAV, FLAC,
//! MP3, Ogg Vorbis, M4A (AAC/ALAC), AIFF, CAF and Matroska itself; the example
//! [`align_file`](https://github.com/AxonPod/voxalign/blob/master/voxalign/examples/align_file.rs)
//! uses it. [`Aligner::align_async`] does the same without blocking, which a browser needs, and
//! reports its progress.
//!
//! [`AlignOptions`] sets the language (only needed for the multilingual models, mainly for
//! Japanese and Chinese, which are timed per character), the romanizer for letters the model
//! does not know, and the size of the pieces of sound the model takes at once.
//!
//! # The result
//!
//! [`AlignOutput::source`] is the text exactly as it was given, and [`AlignOutput::elements`]
//! split it, in order and without gaps:
//!
//! - [`Element::Aligned`]: a word with its start and end in seconds and its score. Punctuation
//!   belongs to its word, also when written apart ("ça va ?"); an opening quote or bracket to
//!   the next word.
//! - [`Element::Unaligned`]: the text between words — spaces, line breaks, and words the model
//!   cannot spell, such as numbers.
//!
//! The two kinds alternate, except that in Japanese and Chinese, where every character is a
//! word, two `Aligned` elements can follow each other. An element holds a byte range of the
//! source; [`AlignOutput::text`] gives its text. Joined, the texts of all elements give the
//! source again, so a program can rebuild the text with its own layout around the times.
//!
//! [`phrases`] groups the elements into short phrases at line breaks, sentence ends and pauses:
//! what subtitles are made of.
//!
//! # Models and devices
//!
//! The library never touches the network. [`Aligner::load`] takes a model directory
//! (`voxalign.json` and `model.bpk`), [`Aligner::load_files`] the two files wherever they are,
//! and [`Aligner::load_bytes`] the same from memory ([`Aligner::load_bytes_with`] can keep the
//! 16-bit weights as stored, see [`model::Precision`]). Ready models are on
//! [Hugging Face](https://huggingface.co/collections/AxonPod/voxalign-forced-alignment-models);
//! other wav2vec2 CTC checkpoints are converted by the `voxalign-convert` program.
//!
//! The [`Device`] chooses where the model runs. Each kind is a Cargo feature: `flex` (CPU, on by
//! default), `cpu`, `wgpu` (any GPU through Metal, Vulkan or DirectX 12, also WebGPU in a
//! browser), `metal`, `vulkan` and `cuda`. voxalign gives the GPU its work in short pieces, so
//! that the screen does not stutter; the size of one submission is chosen when the device is
//! created:
//!
//! ```ignore
//! // Feature `wgpu`: one operation per submission, as the command-line program does.
//! let device = voxalign::Device::wgpu_options().tasks_max(1).init()?;
//! ```
//!
//! # The stages
//!
//! The stages of the pipeline are public too: [`audio`], [`model`], [`text`] and [`align`]
//! (the latter works on any CTC log-probability matrix).
//!
//! # Features
//!
//! - `decode`: [`Aligner::align_file`] and [`audio::decode_file`], with Symphonia (MPL-2.0).
//! - `uroman`: the uroman romanizer, as used to train the MMS models (Apache-2.0, about 4 MB
//!   of tables).
//! - `flex`, `cpu`, `wgpu`, `metal`, `vulkan`, `cuda`: the devices, see above.

pub mod align;
mod aligner;
pub mod audio;
mod error;
pub mod model;
pub mod phrases;
pub mod text;

pub use aligner::{AlignOptions, AlignOutput, Aligner, Element};
/// The Burn device type (selects the backend at runtime, e.g. `Device::flex()`).
pub use burn::tensor::Device;
/// How a WebGPU device reserves memory (see `Device::wgpu_options().memory_config(…)`).
#[cfg(feature = "wgpu")]
pub use burn::tensor::wgpu::MemoryConfiguration;
pub use error::{AlignError, Error};
