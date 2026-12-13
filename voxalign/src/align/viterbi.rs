//! CTC Viterbi forced alignment.
//!
//! A port of `forced_align_impl.cpp` from ctc-forced-aligner (itself derived from
//! torchaudio / flashlight), including the pruning of the active state band, so that
//! paths match the reference whenever the reference is right.
//!
//! Differences from the C++ reference:
//! - ties between the best predecessors are resolved so that the path is always
//!   optimal (the reference can pick a worse predecessor when "advance" and "skip" tie);
//! - back-pointer storage grows as needed; the reference allocates `(S+1)*(T-L)` entries
//!   and overflows when the alignment is tight (e.g. `T == L`);
//! - a single frame (`T == 1`) and other degenerate inputs are handled or rejected
//!   with an error instead of reading out of bounds.

use super::EmissionsView;
use crate::AlignError;

/// One frame of the path found by [`forced_align`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignedFrame {
    /// Class chosen for the frame (a target or the blank).
    pub class: u32,
    /// Log-probability of that class in the frame.
    pub score: f32,
}

/// Aligns `targets` to `emissions` with the CTC Viterbi algorithm. Returns exactly one
/// element per frame of `emissions`.
///
/// `emissions` holds per-frame log-probabilities; `targets` must not contain `blank`.
/// Needs at least `targets.len() + repeats` frames, where `repeats` counts adjacent
/// equal targets (they must be separated by a blank frame).
pub fn forced_align(
    emissions: EmissionsView<'_>,
    targets: &[u32],
    blank: u32,
) -> Result<Vec<AlignedFrame>, AlignError> {
    let num_frames = emissions.num_frames();
    let num_classes = emissions.num_classes();
    if num_frames == 0 {
        return Err(AlignError::EmptyEmissions);
    }
    if targets.is_empty() {
        return Err(AlignError::EmptyTargets);
    }
    if blank as usize >= num_classes {
        return Err(AlignError::BlankOutOfRange { blank, num_classes });
    }
    for (position, &target) in targets.iter().enumerate() {
        if target == blank {
            return Err(AlignError::TargetIsBlank { position, blank });
        }
        if target as usize >= num_classes {
            return Err(AlignError::TargetOutOfRange {
                target,
                position,
                num_classes,
            });
        }
    }

    let t_len = num_frames;
    let l = targets.len();
    let r = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if t_len < l + r {
        return Err(AlignError::TooFewFrames {
            num_frames,
            required: l + r,
            num_targets: l,
            num_repeats: r,
        });
    }

    // States: even = blank, odd = targets[i / 2].
    let s = 2 * l + 1;
    let label = |state: usize| {
        if state.is_multiple_of(2) {
            blank
        } else {
            targets[state / 2]
        }
    };
    let neg_inf = f32::NEG_INFINITY;

    // Two rolling rows of alphas: row (t % 2) holds frame t.
    let mut alphas = vec![neg_inf; 2 * s];
    let mut back_ptrs = BackPointers::default();
    // Per frame t >= 1 (stored at t - 1): first back-pointer index and band start.
    let mut bp_seek = vec![0usize; t_len - 1];
    let mut bp_offset = vec![0usize; t_len - 1];

    let mut start = if t_len > l + r { 0 } else { 1 };
    let mut end = if s == 1 { 1 } else { 2 };
    for (i, alpha) in alphas.iter_mut().enumerate().take(end).skip(start) {
        *alpha = emissions.get(0, label(i));
    }

    let mut seek = 0usize;
    for t in 1..t_len {
        if t_len - t <= l + r {
            if start % 2 == 1 && start / 2 + 1 < l && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= l + r {
            if end % 2 == 0 && end < 2 * l && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        debug_assert!(start < end && end <= s);

        let cur = (t % 2) * s;
        let prev = ((t - 1) % 2) * s;
        alphas[cur..cur + s].fill(neg_inf);
        bp_seek[t - 1] = seek;
        bp_offset[t - 1] = start;

        let mut start_loop = start;
        if start == 0 {
            alphas[cur] = alphas[prev] + emissions.get(t, blank);
            start_loop += 1;
            seek = advance(seek, 1)?; // back-pointer 0 ("stay") for state 0
        }
        let next_seek = advance(seek, end - start_loop)?;
        back_ptrs.ensure_len(next_seek)?;

        for i in start_loop..end {
            let x0 = alphas[prev + i];
            let x1 = alphas[prev + i - 1];
            // Skipping the blank between two different labels.
            let x2 = if i % 2 == 1 && i != 1 && targets[i / 2] != targets[i / 2 - 1] {
                alphas[prev + i - 2]
            } else {
                neg_inf
            };
            // Ties prefer stay (x0), then advance (x1), then skip (x2). The reference uses
            // strict comparisons only, so for `x1 == x2 > x0` it wrongly takes `x0` and
            // returns a suboptimal path; everywhere else the choice is identical.
            let best = if x0 >= x1 && x0 >= x2 {
                x0
            } else if x1 >= x2 {
                back_ptrs.set(seek + i - start_loop, 1);
                x1
            } else {
                back_ptrs.set(seek + i - start_loop, 2);
                x2
            };
            alphas[cur + i] = best + emissions.get(t, label(i));
        }
        seek = next_seek;
    }

    let last = ((t_len - 1) % 2) * s;
    let mut state = if alphas[last + s - 1] > alphas[last + s - 2] {
        s - 1
    } else {
        s - 2
    };

    let mut path = vec![
        AlignedFrame {
            class: blank,
            score: 0.0
        };
        t_len
    ];
    for t in (0..t_len).rev() {
        let class = label(state);
        path[t] = AlignedFrame {
            class,
            score: emissions.get(t, class),
        };
        if t > 0 {
            let idx = (bp_seek[t - 1] + state)
                .checked_sub(bp_offset[t - 1])
                .ok_or_else(|| {
                    AlignError::SpanMismatch(format!("back-trace left the state band at frame {t}"))
                })?;
            state = state
                .checked_sub(back_ptrs.get(idx) as usize)
                .ok_or_else(|| {
                    AlignError::SpanMismatch(format!("back-trace underflow at frame {t}"))
                })?;
        }
    }

    Ok(path)
}

/// Moves the back-pointer index, which can outgrow the 32 bits of `usize` on WebAssembly.
fn advance(seek: usize, by: usize) -> Result<usize, AlignError> {
    seek.checked_add(by).ok_or(AlignError::OutOfMemory)
}

/// Back-pointers packed at 2 bits per entry: 0 = stay, 1 = advance, 2 = skip blank.
#[derive(Default)]
struct BackPointers {
    words: Vec<u64>,
}

impl BackPointers {
    const PER_WORD: usize = 32;

    fn ensure_len(&mut self, entries: usize) -> Result<(), AlignError> {
        let words = entries.div_ceil(Self::PER_WORD);
        if words > self.words.len() {
            let grown = words.max(self.words.len() * 2);
            self.words
                .try_reserve_exact(grown - self.words.len())
                .map_err(|_| AlignError::OutOfMemory)?;
            self.words.resize(grown, 0);
        }
        Ok(())
    }

    #[inline]
    fn set(&mut self, idx: usize, value: u8) {
        let shift = (idx % Self::PER_WORD) * 2;
        let word = &mut self.words[idx / Self::PER_WORD];
        *word = (*word & !(0b11 << shift)) | ((value as u64 & 0b11) << shift);
    }

    #[inline]
    fn get(&self, idx: usize) -> u8 {
        let shift = (idx % Self::PER_WORD) * 2;
        self.words
            .get(idx / Self::PER_WORD)
            .map_or(0, |w| ((w >> shift) & 0b11) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(data: &[f32], classes: usize) -> EmissionsView<'_> {
        EmissionsView::new(data, classes).unwrap()
    }

    fn classes_of(path: &[AlignedFrame]) -> Vec<u32> {
        path.iter().map(|f| f.class).collect()
    }

    #[test]
    fn too_many_back_pointers_is_an_error() {
        assert_eq!(
            BackPointers::default().ensure_len(usize::MAX),
            Err(AlignError::OutOfMemory)
        );
    }

    #[test]
    fn single_frame_single_target() {
        let em = [-1.0, -0.1, -2.0];
        let a = forced_align(view(&em, 3), &[1], 0).unwrap();
        assert_eq!(
            a,
            [AlignedFrame {
                class: 1,
                score: -0.1
            }]
        );
    }

    #[test]
    fn tight_alignment_without_slack() {
        // T == L: every frame must be a target; the C++ reference overflows here.
        let em = [
            -5.0, -0.1, -3.0, //
            -5.0, -3.0, -0.1, //
            -5.0, -0.1, -3.0,
        ];
        let a = forced_align(view(&em, 3), &[1, 2, 1], 0).unwrap();
        assert_eq!(classes_of(&a), [1, 2, 1]);
    }

    #[test]
    fn repeat_needs_a_blank_between() {
        // "aa" needs a, blank, a.
        let em = [
            -0.1, -0.5, //
            -0.5, -0.1, //
            -0.1, -0.5,
        ];
        let a = forced_align(view(&em, 2), &[0, 0], 1).unwrap();
        assert_eq!(classes_of(&a), [0, 1, 0]);
        let err = forced_align(view(&em[..4], 2), &[0, 0], 1).unwrap_err();
        assert!(matches!(err, AlignError::TooFewFrames { required: 3, .. }));
    }

    #[test]
    fn picks_the_obvious_path() {
        // blank=0, targets [1, 2]; frames: blank, 1, 1, blank, 2
        let em = [
            -0.1, -3.0, -3.0, //
            -3.0, -0.1, -3.0, //
            -3.0, -0.1, -3.0, //
            -0.1, -3.0, -3.0, //
            -3.0, -3.0, -0.1,
        ];
        let a = forced_align(view(&em, 3), &[1, 2], 0).unwrap();
        assert_eq!(classes_of(&a), [0, 1, 1, 0, 2]);
        assert!(a.iter().all(|f| f.score == -0.1));
    }

    #[test]
    fn rejects_bad_input() {
        let em = [0.0; 6];
        assert_eq!(
            forced_align(view(&em, 3), &[], 0),
            Err(AlignError::EmptyTargets)
        );
        assert!(matches!(
            forced_align(view(&em, 3), &[0], 0),
            Err(AlignError::TargetIsBlank { .. })
        ));
        assert!(matches!(
            forced_align(view(&em, 3), &[3], 0),
            Err(AlignError::TargetOutOfRange { .. })
        ));
        assert!(matches!(
            forced_align(view(&em, 3), &[1], 3),
            Err(AlignError::BlankOutOfRange { .. })
        ));
        assert!(EmissionsView::new(&em, 4).is_err());
    }

    /// Exhaustive search over every frame labelling that collapses to `targets`.
    fn brute_force_best(em: &[f32], classes: usize, targets: &[u32], blank: u32) -> f32 {
        let frames = em.len() / classes;
        let mut alphabet: Vec<u32> = targets.to_vec();
        alphabet.push(blank);
        alphabet.sort_unstable();
        alphabet.dedup();
        let mut best = f32::NEG_INFINITY;
        let mut digits = vec![0usize; frames];
        loop {
            let path: Vec<u32> = digits.iter().map(|&d| alphabet[d]).collect();
            if collapses_to(&path, targets, blank) {
                let score: f32 = path
                    .iter()
                    .enumerate()
                    .map(|(t, &c)| em[t * classes + c as usize])
                    .sum();
                best = best.max(score);
            }
            // next combination
            let mut i = 0;
            while i < frames && digits[i] + 1 == alphabet.len() {
                digits[i] = 0;
                i += 1;
            }
            if i == frames {
                return best;
            }
            digits[i] += 1;
        }
    }

    fn collapses_to(path: &[u32], targets: &[u32], blank: u32) -> bool {
        let mut out = Vec::new();
        let mut prev = None;
        for &c in path {
            if Some(c) != prev && c != blank {
                out.push(c);
            }
            prev = Some(c);
        }
        out == targets
    }

    #[test]
    fn path_is_optimal_versus_exhaustive_search() {
        // Small deterministic pseudo-random cases; integer-valued emissions make ties common.
        let mut seed: u64 = 0x5eed;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let mut suboptimal = Vec::new();
        for case in 0..400 {
            let classes = 2 + next(3) as usize; // 2..=4
            let blank = 0u32;
            let num_targets = 1 + next(3) as usize;
            let targets: Vec<u32> = (0..num_targets)
                .map(|_| 1 + next(classes as u64 - 1) as u32)
                .collect();
            let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
            let frames = num_targets + repeats + next(4) as usize;
            let tie_heavy = case % 2 == 0;
            let em: Vec<f32> = (0..frames * classes)
                .map(|_| {
                    if tie_heavy {
                        -(next(3) as f32)
                    } else {
                        -(next(1000) as f32) / 100.0
                    }
                })
                .collect();
            let a = forced_align(view(&em, classes), &targets, blank).unwrap();
            assert!(
                collapses_to(&classes_of(&a), &targets, blank),
                "case {case}: invalid path"
            );
            let got: f32 = a.iter().map(|f| f.score).sum();
            let best = brute_force_best(&em, classes, &targets, blank);
            if got < best - 1e-4 {
                suboptimal.push((case, got, best));
            }
        }
        assert!(suboptimal.is_empty(), "suboptimal paths: {suboptimal:?}");
    }

    #[test]
    fn back_pointers_pack() {
        let mut bp = BackPointers::default();
        bp.ensure_len(100).unwrap();
        for i in 0..100 {
            bp.set(i, (i % 3) as u8);
        }
        for i in 0..100 {
            assert_eq!(bp.get(i), (i % 3) as u8);
        }
    }
}
