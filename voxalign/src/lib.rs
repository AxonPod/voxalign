//! voxalign — CTC forced alignment of text to speech audio.
//!
//! Port of [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner).
//! The pipeline is: audio → CTC emissions (wav2vec2/MMS on Burn) → text tokens →
//! Viterbi forced alignment → word/segment timestamps.
//!
//! Start with [`Aligner`], which runs the whole pipeline. The stages are public too:
//! [`audio`], [`model`], [`text`] and [`align`] (the latter works on any CTC
//! log-probability matrix). Hugging Face checkpoints are converted by the
//! `voxalign-convert` program.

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
pub use error::{AlignError, Error};
