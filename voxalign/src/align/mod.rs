//! Forced alignment of a token sequence to CTC emissions, and conversion of the
//! resulting frame path into timed text units.
//!
//! Mirrors `forced_align`, `merge_repeats`, `get_spans` and `postprocess_results`
//! of ctc-forced-aligner, but works on token ids instead of token strings.

mod postprocess;
mod spans;
mod viterbi;

pub use postprocess::{TimedUnit, merge_close_units, postprocess};
pub use spans::{Segment, get_spans, merge_repeats};
pub use viterbi::{AlignedFrame, forced_align};

use crate::AlignError;

/// Read-only view of a row-major `[num_frames, num_classes]` matrix of per-frame
/// log-probabilities (the output of `log_softmax`, plus the `<star>` column).
#[derive(Debug, Clone, Copy)]
pub struct EmissionsView<'a> {
    data: &'a [f32],
    num_classes: usize,
}

impl<'a> EmissionsView<'a> {
    /// Wraps a flat row-major buffer of `num_frames * num_classes` values.
    pub fn new(data: &'a [f32], num_classes: usize) -> Result<Self, AlignError> {
        if num_classes == 0 || !data.len().is_multiple_of(num_classes) {
            return Err(AlignError::BadEmissionsShape {
                len: data.len(),
                num_classes,
            });
        }
        Ok(Self { data, num_classes })
    }

    /// Number of frames (rows).
    pub fn num_frames(&self) -> usize {
        self.data.len() / self.num_classes
    }

    /// Number of classes (columns).
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Log-probability of `class` at `frame`.
    #[inline]
    pub fn get(&self, frame: usize, class: u32) -> f32 {
        self.data[frame * self.num_classes + class as usize]
    }

    /// The underlying flat buffer.
    pub fn as_slice(&self) -> &'a [f32] {
        self.data
    }
}

/// Whether a unit is a real piece of the transcript or a `<star>` wildcard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    /// A word, sentence or character of the transcript.
    Text,
    /// A `<star>` wildcard that absorbs speech not covered by the transcript.
    Star,
}

/// One unit of the transcript to align: its original text and the token ids
/// it is spelled with. Produced by the text preprocessing stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignUnit {
    /// Text or star.
    pub kind: UnitKind,
    /// Original (not normalized) text, reported back in the results.
    pub text: String,
    /// Token ids of the normalized/romanized spelling. May be empty when
    /// normalization removed everything (e.g. a number).
    pub tokens: Vec<u32>,
}

/// Runs the whole alignment stage: Viterbi over `emissions`, then timing of
/// every [`UnitKind::Text`] unit.
///
/// `stride_ms` is the duration of one emission frame (20 ms for wav2vec2 at 16 kHz).
/// Units closer than `merge_threshold` seconds are glued together (see
/// [`merge_close_units`]).
pub fn align_units(
    emissions: EmissionsView<'_>,
    units: &[AlignUnit],
    blank: u32,
    stride_ms: f64,
    merge_threshold: f64,
) -> Result<Vec<TimedUnit>, AlignError> {
    let targets: Vec<u32> = units
        .iter()
        .flat_map(|u| u.tokens.iter().copied())
        .collect();
    let path = forced_align(emissions, &targets, blank)?;
    let segments = merge_repeats(&path);
    let spans = get_spans(units, &segments, blank)?;
    let mut timed = postprocess(units, &spans, stride_ms, &path)?;
    merge_close_units(&mut timed, merge_threshold);
    Ok(timed)
}
