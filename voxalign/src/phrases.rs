//! Groups the elements of an [`AlignOutput`] into phrases, the units of a subtitle cue.
//!
//! A phrase is a run of elements that starts and ends with an `Aligned` element. Line breaks,
//! dialogue dashes and long pauses end a phrase; phrases that are still too long are split at
//! the place with the strongest punctuation, then the longest pause.

use std::ops::Range;

use crate::aligner::{AlignOutput, Element};
use crate::text::DASHES;

/// How strongly the punctuation between two words separates them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Break {
    /// No punctuation.
    None,
    /// A comma, semicolon, colon or dash.
    Clause,
    /// The end of a sentence: `. ! ? …`, optionally followed by closing quotes or brackets.
    Sentence,
}

/// Limits for a phrase. `None` means no limit.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhraseOptions {
    /// Most `Aligned` elements (words) in a phrase.
    pub max_words: Option<usize>,
    /// Most characters in a phrase; a run of whitespace counts as one.
    pub max_chars: Option<usize>,
    /// Longest pause in seconds inside a phrase; a longer pause ends it.
    pub max_gap: Option<f64>,
}

const SENTENCE_END: &[char] = &['.', '!', '?', '…', '。', '！', '？'];
const CLAUSE_END: &[char] = &[',', ';', ':', '、', '，', '；', '：'];
const CLOSING: &[char] = &['"', '”', '’', '»', ')', ']', '」', '』'];

/// Classifies the end of `text`: closing quotes and brackets are skipped, then the last
/// character decides.
fn classify_end(text: &str) -> Break {
    // A mid-line dash joins the previous word ("Tak. –"): look past it for a sentence end.
    let bare = text.trim_end_matches(|c: char| c.is_whitespace() || DASHES.contains(&c));
    if bare.len() < text.len() && classify_end_plain(bare) == Break::Sentence {
        return Break::Sentence;
    }
    classify_end_plain(text)
}

fn classify_end_plain(text: &str) -> Break {
    match text.trim_end_matches(CLOSING).chars().next_back() {
        Some(c) if SENTENCE_END.contains(&c) => Break::Sentence,
        Some(c) if CLAUSE_END.contains(&c) || DASHES.contains(&c) => Break::Clause,
        _ => Break::None,
    }
}

/// Punctuation between the `Aligned` element `word` and the next word: the end of its text,
/// then the start of the `Unaligned` element after it.
///
/// Returns [`Break::None`] if `word` is not an `Aligned` element.
pub fn break_after(output: &AlignOutput, word: usize) -> Break {
    let Some(element @ Element::Aligned { .. }) = output.elements.get(word) else {
        return Break::None;
    };
    let mut result = classify_end(output.text(element));
    if let Some(next @ Element::Unaligned { .. }) = output.elements.get(word + 1) {
        // The punctuation stands right after the word: up to the first space.
        let lead = output.text(next).trim_start();
        let lead = lead.split(char::is_whitespace).next().unwrap_or("");
        result = result.max(classify_end(lead));
    }
    result
}

/// Ranges of element indices; each starts and ends with an `Aligned` element.
pub fn phrases(output: &AlignOutput, options: &PhraseOptions) -> Vec<Range<usize>> {
    let words: Vec<usize> = (0..output.elements.len())
        .filter(|&i| matches!(output.elements[i], Element::Aligned { .. }))
        .collect();
    let mut result = Vec::new();
    let mut start = 0;
    for i in 1..=words.len() {
        if i == words.len() || ends_before(output, options, words[i - 1], words[i]) {
            split(output, options, &words[start..i], &mut result);
            start = i;
        }
    }
    result
}

fn time(output: &AlignOutput, element: usize) -> (f64, f64) {
    match output.elements[element] {
        Element::Aligned { start, end, .. } => (start, end),
        Element::Unaligned { .. } => unreachable!("only words have a time"),
    }
}

/// Whether a phrase must end between the words `a` and `b` (element indices).
fn ends_before(output: &AlignOutput, options: &PhraseOptions, a: usize, b: usize) -> bool {
    let between = output.elements[a].source().end..output.elements[b].source().start;
    if between.start < between.end && output.source[between].contains(['\n', '\r']) {
        return true;
    }
    let mut chars = output.text(&output.elements[b]).chars();
    if chars
        .next()
        .is_some_and(|c| DASHES.contains(&c) && chars.next().is_some_and(char::is_whitespace))
    {
        return true;
    }
    options
        .max_gap
        .is_some_and(|max| time(output, b).0 - time(output, a).1 > max)
}

/// Number of characters of the text from word `first` to word `last`, whitespace runs as one.
fn char_count(output: &AlignOutput, first: usize, last: usize) -> usize {
    let text =
        &output.source[output.elements[first].source().start..output.elements[last].source().end];
    let mut count = 0;
    let mut space = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !space {
                count += 1;
            }
            space = true;
        } else {
            count += 1;
            space = false;
        }
    }
    count
}

/// Pushes `words` (element indices of one run) as one phrase, or splits it until the limits hold.
fn split(
    output: &AlignOutput,
    options: &PhraseOptions,
    words: &[usize],
    result: &mut Vec<Range<usize>>,
) {
    let (Some(&first), Some(&last)) = (words.first(), words.last()) else {
        return;
    };
    let too_long = options.max_words.is_some_and(|max| words.len() > max)
        || options
            .max_chars
            .is_some_and(|max| char_count(output, first, last) > max);
    if !too_long || words.len() < 2 {
        result.push(first..last + 1);
        return;
    }
    // Place `k` lies between words[k - 1] and words[k].
    let places = 1..words.len();
    let no_leftover = |k: &usize| *k >= 2 && words.len() - *k >= 2;
    let best = |candidates: &mut dyn Iterator<Item = usize>| {
        candidates.max_by(|&x, &y| {
            let key = |k: usize| {
                let pause = time(output, words[k]).0 - time(output, words[k - 1]).1;
                (break_after(output, words[k - 1]), pause)
            };
            let (bx, px) = key(x);
            let (by, py) = key(y);
            // Equal places: the one nearest the middle wins.
            let middle = |k: usize| (2 * k).abs_diff(words.len());
            bx.cmp(&by)
                .then(px.total_cmp(&py))
                .then(middle(y).cmp(&middle(x)))
        })
    };
    let k = best(&mut places.clone().filter(no_leftover))
        .or_else(|| best(&mut places.clone()))
        .expect("a run of two words or more has a place");
    split(output, options, &words[..k], result);
    split(output, options, &words[k..], result);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an output from pieces of the source; a piece with a time is an `Aligned` element.
    fn output(pieces: &[(&str, Option<(f64, f64)>)]) -> AlignOutput {
        let mut source = String::new();
        let mut elements = Vec::new();
        for (text, time) in pieces {
            let range = source.len()..source.len() + text.len();
            source.push_str(text);
            elements.push(match time {
                Some((start, end)) => Element::Aligned {
                    source: range,
                    start: *start,
                    end: *end,
                    score: -0.1,
                },
                None => Element::Unaligned { source: range },
            });
        }
        AlignOutput {
            source: source.into(),
            elements: elements.into(),
            romanized: false,
            dropped: Default::default(),
        }
    }

    /// Words one second long, each followed by `gap` seconds of pause; `words` are separated by
    /// spaces, and a word that ends with `\n` is followed by no space.
    fn spoken(words: &[&str], gaps: &[f64]) -> AlignOutput {
        let mut pieces = Vec::new();
        let mut t = 0.0;
        for (i, word) in words.iter().enumerate() {
            pieces.push((*word, Some((t, t + 1.0))));
            t += 1.0 + gaps.get(i).copied().unwrap_or(0.0);
            if i + 1 < words.len() {
                pieces.push((" ", None));
            }
        }
        output(&pieces)
    }

    fn texts<'a>(output: &'a AlignOutput, options: &PhraseOptions) -> Vec<&'a str> {
        phrases(output, options)
            .into_iter()
            .map(|r| {
                let start = output.elements[r.start].source().start;
                let end = output.elements[r.end - 1].source().end;
                &output.source[start..end]
            })
            .collect()
    }

    #[test]
    fn line_breaks_end_phrases() {
        let out = output(&[
            ("Raz", Some((0.0, 1.0))),
            (" ", None),
            ("dwa", Some((1.0, 2.0))),
            ("\r\n", None),
            ("trzy", Some((2.0, 3.0))),
        ]);
        assert_eq!(texts(&out, &PhraseOptions::default()), ["Raz dwa", "trzy"]);
    }

    #[test]
    fn dialogue_dash_starts_a_phrase() {
        let out = output(&[
            ("Tak.", Some((0.0, 1.0))),
            (" ", None),
            ("– Nie", Some((1.0, 2.0))),
        ]);
        assert_eq!(texts(&out, &PhraseOptions::default()), ["Tak.", "– Nie"]);
    }

    #[test]
    fn long_pause_ends_a_phrase() {
        let options = PhraseOptions {
            max_gap: Some(2.0),
            ..Default::default()
        };
        assert_eq!(texts(&spoken(&["a", "b"], &[2.5]), &options), ["a", "b"]);
        assert_eq!(texts(&spoken(&["a", "b"], &[1.5]), &options), ["a b"]);
    }

    #[test]
    fn sentence_end_beats_comma_beats_pause() {
        let out = spoken(
            &["a", "b,", "c", "d.", "e", "f"],
            &[0.0, 5.0, 0.0, 0.0, 0.0],
        );
        let options = PhraseOptions {
            max_words: Some(4),
            ..Default::default()
        };
        assert_eq!(texts(&out, &options), ["a b, c d.", "e f"]);
    }

    #[test]
    fn no_single_word_leftover() {
        let out = spoken(&["a", "b", "c", "d", "e"], &[3.0, 0.0, 0.0, 0.0]);
        let options = PhraseOptions {
            max_words: Some(4),
            ..Default::default()
        };
        let result = texts(&out, &options);
        assert_ne!(result, ["a", "b c d e"]);
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|text| text.contains(' ')));
    }

    #[test]
    fn japanese_full_stop_in_unaligned() {
        let out = output(&[
            ("日", Some((0.0, 1.0))),
            ("本", Some((1.0, 2.0))),
            ("。", None),
            ("本", Some((2.0, 3.0))),
            ("日", Some((3.0, 4.0))),
        ]);
        let options = PhraseOptions {
            max_chars: Some(3),
            ..Default::default()
        };
        assert_eq!(texts(&out, &options), ["日本", "本日"]);
        assert_eq!(break_after(&out, 1), Break::Sentence);
        assert_eq!(break_after(&out, 0), Break::None);
    }

    #[test]
    fn only_numbers_line_has_no_phrase() {
        let out = output(&[("2026\n", None), ("Raz", Some((0.0, 1.0)))]);
        assert_eq!(texts(&out, &PhraseOptions::default()), ["Raz"]);
        let out = output(&[("♪\n", None)]);
        assert!(phrases(&out, &PhraseOptions::default()).is_empty());
    }

    #[test]
    fn split_terminates_without_punctuation() {
        let words = ["ab"; 20];
        let out = spoken(&words, &[0.5; 20]);
        let options = PhraseOptions {
            max_chars: Some(10),
            ..Default::default()
        };
        let result = phrases(&out, &options);
        assert!(result.len() > 1);
        for range in &result {
            assert!(!range.is_empty());
            let words = (range.start..range.end)
                .filter(|&i| matches!(out.elements[i], Element::Aligned { .. }))
                .count();
            let start = out.elements[range.start].source().start;
            let end = out.elements[range.end - 1].source().end;
            assert!(words == 1 || out.source[start..end].chars().count() <= 10);
        }
    }

    #[test]
    fn break_after_reads_closing_quotes_and_unaligned_start() {
        let out = spoken(&["Tak.”", "a,", "b"], &[]);
        assert_eq!(break_after(&out, 0), Break::Sentence);
        assert_eq!(break_after(&out, 2), Break::Clause);
        let out = output(&[
            ("a", Some((0.0, 1.0))),
            (", ", None),
            ("b", Some((1.0, 2.0))),
        ]);
        assert_eq!(break_after(&out, 0), Break::Clause);
        assert_eq!(break_after(&out, 1), Break::None);
    }

    #[test]
    fn trailing_dash_looks_past_to_sentence_end() {
        let out = spoken(&["Tak. –", "kot –"], &[]);
        assert_eq!(break_after(&out, 0), Break::Sentence);
        assert_eq!(break_after(&out, 2), Break::Clause);
    }
}
