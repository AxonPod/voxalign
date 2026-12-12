//! The high-level API: audio + transcript in, timed words out.

use std::collections::BTreeSet;
use std::path::Path;

use crate::align::{TimedUnit, align_units};
use crate::audio::resample;
use crate::model::{AlignmentModel, EmissionOptions};
use crate::text::{Romanizer, preprocess};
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

/// Result of an alignment.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignOutput {
    /// The transcript, with line breaks replaced by spaces.
    pub text: String,
    /// Timed words (characters in Japanese and Chinese), in transcript order.
    pub segments: Vec<TimedUnit>,
    /// Whether the text was romanized because the model cannot spell it.
    pub romanized: bool,
    /// Characters the model cannot spell; they were skipped.
    pub dropped: BTreeSet<char>,
    /// Indices into `segments` of units the model cannot spell at all (e.g. numbers).
    /// Their times are only a placeholder next to the preceding unit.
    pub unspelled: Vec<usize>,
}

/// Aligns transcripts to speech. Load it once and reuse it for many recordings.
///
/// ```no_run
/// use voxalign::{AlignOptions, Aligner, Device};
///
/// # fn main() -> Result<(), voxalign::Error> {
/// let aligner = Aligner::load("models/mms-300m", &Device::default())?;
/// let options = AlignOptions::default();
/// // Mono samples in [-1, 1] at any sample rate, from your own decoder or recorder.
/// let (samples, sample_rate): (Vec<f32>, u32) = (vec![0.0; 48_000], 48_000);
/// let output = aligner.align(&samples, sample_rate, "Wtedy ujrzałem ranę.", &options)?;
/// for word in &output.segments {
///     println!("{:.2}–{:.2} {}", word.start, word.end, word.text);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Aligner {
    model: AlignmentModel,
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
        if sample_rate == 0 {
            return Err(Error::InvalidOptions("sample rate is 0".into()));
        }
        let meta = self.model.metadata();

        // Text first: it is cheap, and its errors should not cost a model run.
        let language = options.language.as_ref().or(meta.language.as_ref());
        let prepared = preprocess(
            text,
            &meta.vocab,
            meta.star_id(),
            language.map(String::as_str),
            options.romanizer,
        );
        let words = || {
            prepared
                .units
                .iter()
                .filter(|u| u.kind == crate::align::UnitKind::Text)
        };
        if words().next().is_none() {
            return Err(Error::InvalidOptions("the transcript is empty".into()));
        }
        let unspelled: Vec<usize> = words()
            .enumerate()
            .filter(|(_, u)| u.tokens.is_empty())
            .map(|(i, _)| i)
            .collect();
        if unspelled.len() == words().count() {
            return Err(Error::InvalidOptions(
                "the transcript has nothing the model can spell".into(),
            ));
        }

        let resampled;
        let samples = if sample_rate == meta.sample_rate {
            samples
        } else {
            resampled = resample(samples, sample_rate, meta.sample_rate)?;
            &resampled
        };
        let emissions = self.model.emissions(samples, &options.emissions)?;
        let segments = align_units(
            emissions.view(),
            &prepared.units,
            meta.blank_id,
            emissions.stride_ms(),
            options.merge_threshold,
        )?;
        Ok(AlignOutput {
            text: text.lines().collect::<Vec<_>>().join(" ").trim().to_owned(),
            segments,
            romanized: prepared.romanized,
            dropped: prepared.dropped,
            unspelled,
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
