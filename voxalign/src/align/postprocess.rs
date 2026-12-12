//! Converting spans into timed transcript units.

use super::{AlignUnit, AlignedFrame, Segment, UnitKind};
use crate::AlignError;

/// A transcript unit with its time range in the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedUnit {
    /// Start time in seconds.
    pub start: f64,
    /// End time in seconds (exclusive).
    pub end: f64,
    /// Original text of the unit.
    pub text: String,
    /// Mean per-frame log-probability over the span (≤ 0; closer to 0 is better).
    pub score: f64,
}

/// Times every [`UnitKind::Text`] unit from its span (stars are dropped).
///
/// `spans` must come from [`get_spans`](super::get_spans) for the same `units`;
/// `path` is the alignment the spans were cut from; `stride_ms` is the frame duration.
pub fn postprocess(
    units: &[AlignUnit],
    spans: &[Vec<Segment>],
    stride_ms: f64,
    path: &[AlignedFrame],
) -> Result<Vec<TimedUnit>, AlignError> {
    if units.len() != spans.len() {
        return Err(AlignError::SpanMismatch(format!(
            "{} spans for {} units",
            spans.len(),
            units.len()
        )));
    }
    let mut out = Vec::with_capacity(units.len());
    for (unit, span) in units.iter().zip(spans) {
        if unit.kind == UnitKind::Star {
            continue;
        }
        let (Some(first), Some(last)) = (span.first(), span.last()) else {
            return Err(AlignError::SpanMismatch(format!(
                "empty span for {:?}",
                unit.text
            )));
        };
        let (seg_start, seg_end) = (first.start, last.end + 1);
        let frames = path.get(seg_start..seg_end).ok_or_else(|| {
            AlignError::SpanMismatch(format!(
                "span {seg_start}..{seg_end} outside of {} frames",
                path.len()
            ))
        })?;
        let score = frames.iter().map(|f| f64::from(f.score)).sum::<f64>() / frames.len() as f64;
        out.push(TimedUnit {
            start: seg_start as f64 * stride_ms / 1000.0,
            end: seg_end as f64 * stride_ms / 1000.0,
            text: unit.text.clone(),
            score,
        });
    }
    Ok(out)
}

/// Where the gap between consecutive units is smaller than `threshold` seconds
/// (or they overlap), moves the start of the later unit to the end of the earlier one.
pub fn merge_close_units(units: &mut [TimedUnit], threshold: f64) {
    for i in 1..units.len() {
        if units[i].start - units[i - 1].end < threshold {
            units[i].start = units[i - 1].end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_glues_small_gaps_only() {
        let mk = |start, end| TimedUnit {
            start,
            end,
            text: String::new(),
            score: 0.0,
        };
        let mut units = vec![mk(0.0, 1.0), mk(1.05, 2.0), mk(2.5, 3.0)];
        merge_close_units(&mut units, 0.1);
        assert_eq!(units[1].start, 1.0);
        assert_eq!(units[2].start, 2.5);
    }
}
