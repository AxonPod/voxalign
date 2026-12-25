//! The high-level API: audio + transcript in, timed words out.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::Range;
use std::path::Path;

use crate::align::{AlignUnit, TimedUnit, UnitKind, align_units};
use crate::audio::resample;
use crate::model::{AlignmentModel, EmissionOptions, Emissions, Precision};
use crate::text::{Preprocessed, Romanizer, preprocess};
use crate::{Device, Error};

/// Options of [`Aligner::align`].
#[derive(Debug, Clone, Default)]
pub struct AlignOptions {
    /// Language of the text, e.g. `pol` or `pl`; by default the language of the model. Only
    /// needed for multilingual models, mainly for Japanese and Chinese, which are timed per
    /// character.
    pub language: Option<String>,
    /// How to romanize letters that the model does not know.
    pub romanizer: Romanizer,
    /// Windowing and batch size of the model.
    pub emissions: EmissionOptions,
    /// Glue units whose gap is shorter than this many seconds.
    pub merge_threshold: f64,
}

impl AlignOptions {
    /// Default options with the given [`language`](Self::language).
    pub fn for_language(language: impl Into<String>) -> Self {
        Self {
            language: Some(language.into()),
            ..Default::default()
        }
    }
}

/// A piece of the transcript: a timed word or the text between words.
///
/// Both kinds hold a byte range of [`AlignOutput::source`]. Two `Aligned` elements can follow
/// each other when nothing lies between the two words (Japanese and Chinese).
#[derive(Debug, Clone, PartialEq)]
pub enum Element {
    /// A word (a character in Japanese and Chinese) with its time in the audio.
    Aligned {
        /// Byte range of the word in the source.
        source: Range<usize>,
        /// Start time in seconds.
        start: f64,
        /// End time in seconds (exclusive).
        end: f64,
        /// Mean per-frame log-probability (≤ 0; closer to 0 is better).
        score: f64,
    },
    /// Text without a time: spaces, line breaks, punctuation on its own, and words the model
    /// cannot spell (e.g. numbers).
    Unaligned {
        /// Byte range of the text in the source.
        source: Range<usize>,
    },
}

impl Element {
    /// Byte range of the element in [`AlignOutput::source`].
    pub fn source(&self) -> Range<usize> {
        match self {
            Self::Aligned { source, .. } | Self::Unaligned { source } => source.clone(),
        }
    }
}

/// Result of an alignment.
///
/// The elements follow each other without gaps and together rebuild
/// [`source`](Self::source) exactly. They alternate between `Aligned` and `Unaligned`, except
/// that two `Aligned` elements follow each other when nothing lies between the two words
/// (Japanese and Chinese, where every character is a word). No `Unaligned` element is empty.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignOutput {
    /// The transcript, exactly as it was given.
    pub source: Box<str>,
    /// The transcript split into timed words and the text between them, in order.
    pub elements: Box<[Element]>,
    /// Whether the text was romanized because the model cannot spell it.
    pub romanized: bool,
    /// Characters the model cannot spell; they were skipped.
    pub dropped: BTreeSet<char>,
}

impl AlignOutput {
    /// The part of the source that `element` covers.
    pub fn text(&self, element: &Element) -> &str {
        &self.source[element.source()]
    }
}

/// Splits a transcript of `len` bytes into alternating `Unaligned` and `Aligned` elements.
/// `words` has one item per text unit: the unit, its byte range and its time. A unit without
/// tokens has no time of its own, so it stays in the `Unaligned` element around it.
fn elements<'a>(
    len: usize,
    words: impl Iterator<Item = ((&'a AlignUnit, &'a Range<usize>), TimedUnit)>,
) -> Box<[Element]> {
    let mut out = Vec::new();
    // Start of the text not yet in any element.
    let mut pos = 0;
    for ((unit, range), timed) in words {
        if unit.tokens.is_empty() {
            continue;
        }
        let start = range.start.max(pos);
        if pos < start {
            out.push(Element::Unaligned { source: pos..start });
        }
        out.push(Element::Aligned {
            source: start..range.end.max(start),
            start: timed.start,
            end: timed.end,
            score: timed.score,
        });
        pos = range.end.max(start);
    }
    if pos < len {
        out.push(Element::Unaligned { source: pos..len });
    }
    out.into()
}

/// Aligns transcripts to speech. Load it once and reuse it for many recordings.
///
/// ```no_run
/// use voxalign::{AlignOptions, Aligner, Device, Element};
///
/// # fn main() -> Result<(), voxalign::Error> {
/// let aligner = Aligner::load("models/mms-300m", &Device::default())?;
/// let options = AlignOptions::default();
/// // Mono samples in [-1, 1] at any sample rate, from your own decoder or recorder.
/// let (samples, sample_rate): (Vec<f32>, u32) = (vec![0.0; 48_000], 48_000);
/// let output = aligner.align(&samples, sample_rate, "Wtedy ujrzałem ranę.", &options)?;
/// for element in &output.elements {
///     if let Element::Aligned { start, end, .. } = element {
///         println!("{start:.2}–{end:.2} {}", output.text(element));
///     }
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Aligner {
    model: AlignmentModel,
}

/// Text and audio ready for the model.
struct Input<'a> {
    text: Preprocessed,
    samples: Cow<'a, [f32]>,
}

impl Aligner {
    /// Loads a model directory: `voxalign.json` and `model.bpk`.
    pub fn load(model_dir: impl AsRef<Path>, device: &Device) -> Result<Self, Error> {
        Ok(Self::from_model(AlignmentModel::load(model_dir, device)?))
    }

    /// Loads a model from its configuration (`voxalign.json`) and weights (`model.bpk`),
    /// wherever they are.
    pub fn load_files(
        config: impl AsRef<Path>,
        weights: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Self, Error> {
        Ok(Self::from_model(AlignmentModel::load_files(
            config, weights, device,
        )?))
    }

    /// Loads a model from memory: the text of `voxalign.json` and the bytes of `model.bpk`.
    pub fn load_bytes(config: &str, weights: Vec<u8>, device: &Device) -> Result<Self, Error> {
        Ok(Self::from_model(AlignmentModel::load_bytes(
            config, weights, device,
        )?))
    }

    /// Like [`Aligner::load_bytes`], with the weights in the given precision.
    pub fn load_bytes_with(
        config: &str,
        weights: Vec<u8>,
        device: &Device,
        precision: Precision,
    ) -> Result<Self, Error> {
        Ok(Self::from_model(AlignmentModel::load_bytes_with(
            config, weights, device, precision,
        )?))
    }

    /// Wraps an already loaded model.
    pub fn from_model(model: AlignmentModel) -> Self {
        Self { model }
    }

    /// The underlying model.
    pub fn model(&self) -> &AlignmentModel {
        &self.model
    }

    /// Aligns `text` to mono `samples` in [-1, 1]; any sample rate is accepted and
    /// resampled. For multi-channel audio see [`crate::audio::downmix`].
    pub fn align(
        &self,
        samples: &[f32],
        sample_rate: u32,
        text: &str,
        options: &AlignOptions,
    ) -> Result<AlignOutput, Error> {
        let input = self.prepare(samples, sample_rate, text, options)?;
        let emissions = self.model.emissions(&input.samples, &options.emissions)?;
        self.finish(input, &emissions, text, options)
    }

    /// Like [`align`](Self::align), but does not block while it waits for the device, which
    /// a browser does not allow. `progress` receives the number of finished windows and of
    /// all windows (see [`EmissionOptions`]): first `(0, total)`, then after each forward
    /// pass.
    pub async fn align_async(
        &self,
        samples: &[f32],
        sample_rate: u32,
        text: &str,
        options: &AlignOptions,
        progress: impl FnMut(usize, usize),
    ) -> Result<AlignOutput, Error> {
        let input = self.prepare(samples, sample_rate, text, options)?;
        let emissions = self
            .model
            .emissions_async(&input.samples, &options.emissions, progress)
            .await?;
        self.finish(input, &emissions, text, options)
    }

    /// Like [`align_async`](Self::align_async), but the model waits for the device after each of
    /// its stages and reports the stage to `trace` ("convolution 1/7", …, "layer 24/24
    /// feed-forward", "output"), so that a device that fails shows where. Same result, much
    /// slower.
    pub async fn align_async_traced(
        &self,
        samples: &[f32],
        sample_rate: u32,
        text: &str,
        options: &AlignOptions,
        progress: impl FnMut(usize, usize),
        trace: impl FnMut(&str),
    ) -> Result<AlignOutput, Error> {
        let input = self.prepare(samples, sample_rate, text, options)?;
        let emissions = self
            .model
            .emissions_async_traced(&input.samples, &options.emissions, progress, trace)
            .await?;
        self.finish(input, &emissions, text, options)
    }

    /// Everything before the model runs.
    fn prepare<'a>(
        &self,
        samples: &'a [f32],
        sample_rate: u32,
        text: &str,
        options: &AlignOptions,
    ) -> Result<Input<'a>, Error> {
        if sample_rate == 0 {
            return Err(Error::InvalidOptions("sample rate is 0".into()));
        }
        let meta = self.model.metadata();

        // Text first: it is cheap, and its errors should not cost a model run.
        let language = options.language.as_ref().or(meta.language.as_ref());
        let text = preprocess(
            text,
            &meta.vocab,
            meta.star_id(),
            language.map(String::as_str),
            options.romanizer,
        );
        let words = || text.units.iter().filter(|u| u.kind == UnitKind::Text);
        if words().next().is_none() {
            return Err(Error::InvalidOptions("the transcript is empty".into()));
        }
        if words().all(|u| u.tokens.is_empty()) {
            return Err(Error::InvalidOptions(
                "the transcript has nothing the model can spell".into(),
            ));
        }

        let samples = if sample_rate == meta.sample_rate {
            samples.into()
        } else {
            resample(samples, sample_rate, meta.sample_rate)?.into()
        };
        Ok(Input { text, samples })
    }

    /// Everything after the model has run.
    fn finish(
        &self,
        input: Input<'_>,
        emissions: &Emissions,
        text: &str,
        options: &AlignOptions,
    ) -> Result<AlignOutput, Error> {
        let timed = align_units(
            emissions.view(),
            &input.text.units,
            self.model.metadata().blank_id,
            emissions.stride_ms(),
            options.merge_threshold,
        )?;
        let words = input.text.units.iter().filter(|u| u.kind == UnitKind::Text);
        let spelled = words.zip(&input.text.ranges).zip(timed);
        Ok(AlignOutput {
            elements: elements(text.len(), spelled),
            source: text.into(),
            romanized: input.text.romanized,
            dropped: input.text.dropped,
        })
    }

    /// Decodes an audio file and aligns `text` to it (feature `decode`).
    #[cfg(feature = "decode")]
    pub fn align_file(
        &self,
        audio: impl AsRef<Path>,
        text: &str,
        options: &AlignOptions,
    ) -> Result<AlignOutput, Error> {
        let audio = crate::audio::decode_file(audio)?;
        self.align(&audio.samples, audio.sample_rate, text, options)
    }
}
