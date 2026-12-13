//! Turning a frame path into segments and per-unit spans.

use super::{AlignUnit, AlignedFrame};
use crate::AlignError;

/// A run of identical labels in the frame path. `start` and `end` are frame indices,
/// both **inclusive** (as in ctc-forced-aligner).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Class id (target or blank).
    pub label: u32,
    /// First frame.
    pub start: usize,
    /// Last frame (inclusive).
    pub end: usize,
}

/// Collapses consecutive frames of the same class into segments.
pub fn merge_repeats(path: &[AlignedFrame]) -> Vec<Segment> {
    let mut start = 0;
    path.chunk_by(|a, b| a.class == b.class)
        .map(|run| {
            let segment = Segment {
                label: run[0].class,
                start,
                end: start + run.len() - 1,
            };
            start += run.len();
            segment
        })
        .collect()
}

/// Blank frames (20 ms each) that still belong to a unit before its first and after its last
/// token: the model marks a sound a little after it starts, and not at all while it fades.
/// Chosen by comparison with word starts given by a speech synthesizer and with loudness.
const FRAMES_BEFORE: usize = 2;
const FRAMES_AFTER: usize = 4;

/// Assigns segments to units: one span per unit (stars included, same order as
/// `units`). Each span is the unit's own segments with a small margin of neighbouring blank
/// time, at most half of a blank shared by two units. The rest of the blank is a pause and
/// belongs to no unit (ctc-forced-aligner splits all of it between the neighbours).
///
/// A unit with no tokens gets the last segment of the preceding unit, as in the
/// reference implementation.
pub fn get_spans(
    units: &[AlignUnit],
    segments: &[Segment],
    blank: u32,
) -> Result<Vec<Vec<Segment>>, AlignError> {
    let mut ltr_idx = 0;
    let mut unit_idx = 0;
    let mut start = 0;
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(units.len());

    for (seg_idx, seg) in segments.iter().enumerate() {
        if unit_idx == units.len() {
            if seg_idx != segments.len() - 1 || seg.label != blank {
                return Err(AlignError::SpanMismatch(format!(
                    "unexpected segment {seg:?} after the last unit"
                )));
            }
            continue;
        }
        if seg.label == blank {
            continue;
        }
        let tokens = &units[unit_idx].tokens;
        let Some(&expected) = tokens.get(ltr_idx) else {
            return Err(AlignError::SpanMismatch(format!(
                "unit {unit_idx} ({:?}) has no tokens to match segment {seg:?}",
                units[unit_idx].text
            )));
        };
        if seg.label != expected {
            return Err(AlignError::SpanMismatch(format!(
                "segment {seg:?} does not match token {expected} of unit {unit_idx}"
            )));
        }
        if ltr_idx == 0 {
            start = seg_idx;
        }
        if ltr_idx == tokens.len() - 1 {
            ltr_idx = 0;
            unit_idx += 1;
            intervals.push((start, seg_idx));
            while unit_idx < units.len() && units[unit_idx].tokens.is_empty() {
                intervals.push((seg_idx, seg_idx));
                unit_idx += 1;
            }
        } else {
            ltr_idx += 1;
        }
    }
    if intervals.len() != units.len() {
        return Err(AlignError::SpanMismatch(format!(
            "matched {} of {} units",
            intervals.len(),
            units.len()
        )));
    }

    let last = intervals.len() - 1;
    let spans = intervals
        .iter()
        .enumerate()
        .map(|(idx, &(start, end))| {
            let mut span = segments[start..=end].to_vec();
            if start > 0 {
                let prev = segments[start - 1];
                if prev.label == blank {
                    let limit = if idx == 0 {
                        prev.start
                    } else {
                        (prev.start + prev.end) / 2
                    };
                    let pad_start = limit.max(span[0].start.saturating_sub(FRAMES_BEFORE));
                    span.insert(
                        0,
                        Segment {
                            label: blank,
                            start: pad_start,
                            end: span[0].start,
                        },
                    );
                }
            }
            if end + 1 < segments.len() {
                let next = segments[end + 1];
                if next.label == blank {
                    let limit = if idx == last {
                        next.end
                    } else {
                        (next.start + next.end) / 2
                    };
                    let span_end = span[span.len() - 1].end;
                    let pad_end = limit.min(span_end + FRAMES_AFTER);
                    span.push(Segment {
                        label: blank,
                        start: span_end,
                        end: pad_end,
                    });
                }
            }
            span
        })
        .collect();
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::UnitKind;

    fn seg(label: u32, start: usize, end: usize) -> Segment {
        Segment { label, start, end }
    }

    fn segments(classes: &[u32]) -> Vec<Segment> {
        let path: Vec<AlignedFrame> = classes
            .iter()
            .map(|&class| AlignedFrame { class, score: 0.0 })
            .collect();
        merge_repeats(&path)
    }

    fn unit(tokens: &[u32]) -> AlignUnit {
        AlignUnit {
            kind: UnitKind::Text,
            text: String::new(),
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn merge_repeats_runs() {
        assert_eq!(segments(&[]), vec![]);
        assert_eq!(
            segments(&[0, 0, 1, 1, 1, 0, 2]),
            vec![seg(0, 0, 1), seg(1, 2, 4), seg(0, 5, 5), seg(2, 6, 6)]
        );
    }

    #[test]
    fn spans_split_blanks_between_units() {
        // blank=0; units [1], [2]; path: 0 0 1 0 0 0 0 2 0 0
        let segments = segments(&[0, 0, 1, 0, 0, 0, 0, 2, 0, 0]);
        let spans = get_spans(&[unit(&[1]), unit(&[2])], &segments, 0).unwrap();
        // first unit gets the whole leading blank (two frames) and half of the middle one
        assert_eq!(spans[0], vec![seg(0, 0, 2), seg(1, 2, 2), seg(0, 2, 4)]);
        // second unit starts two frames early and takes the whole trailing blank
        assert_eq!(spans[1], vec![seg(0, 5, 7), seg(2, 7, 7), seg(0, 7, 9)]);
    }

    #[test]
    fn pauses_belong_to_no_unit() {
        // Ten blank frames before, between and after the units [1] and [2].
        let mut path = [0; 32];
        (path[10], path[21]) = (1, 2);
        let spans = get_spans(&[unit(&[1]), unit(&[2])], &segments(&path), 0).unwrap();
        assert_eq!(
            spans[0],
            vec![seg(0, 8, 10), seg(1, 10, 10), seg(0, 10, 14)]
        );
        assert_eq!(
            spans[1],
            vec![seg(0, 19, 21), seg(2, 21, 21), seg(0, 21, 25)]
        );
    }

    #[test]
    fn empty_unit_reuses_previous_segment() {
        let segments = segments(&[1, 0, 2]);
        let spans = get_spans(&[unit(&[1]), unit(&[]), unit(&[2])], &segments, 0).unwrap();
        assert_eq!(spans[1], vec![seg(1, 0, 0), seg(0, 0, 1)]);
    }

    #[test]
    fn mismatch_is_an_error() {
        let segments = segments(&[1, 0, 2]);
        assert!(get_spans(&[unit(&[1]), unit(&[3])], &segments, 0).is_err());
        assert!(get_spans(&[unit(&[]), unit(&[1, 2])], &segments, 0).is_err());
    }
}
