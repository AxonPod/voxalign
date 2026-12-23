//! Transcript → words spelled with the letters of the model.
//!
//! Letters that the model does not know are romanized (MMS knows only a–z and `'`); what is
//! still unknown after that is skipped.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

use crate::align::{AlignUnit, UnitKind};

/// How to romanize letters that the model does not know.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Romanizer {
    /// `deunicode` (default): small; good for Latin scripts with diacritics.
    #[default]
    Deunicode,
    /// uroman (feature `uroman`), as used to train the MMS models; best for non-Latin scripts.
    #[cfg(feature = "uroman")]
    Uroman,
}

/// Result of [`preprocess`].
#[derive(Debug, Clone)]
pub struct Preprocessed {
    /// Words to align, with a `<star>` at both ends.
    pub units: Vec<AlignUnit>,
    /// Byte range of the transcript for each `UnitKind::Text` unit, in order.
    pub ranges: Vec<Range<usize>>,
    /// Whether any of the text was romanized.
    pub romanized: bool,
    /// Letters that the model cannot spell; they were skipped.
    pub dropped: BTreeSet<char>,
}

/// Romanizes `text` to the letters `a–z` and `'`.
fn romanize(text: &str, romanizer: Romanizer, language: Option<&str>) -> String {
    let romanized = match romanizer {
        Romanizer::Deunicode => {
            let _ = language;
            deunicode::deunicode(text)
        }
        #[cfg(feature = "uroman")]
        Romanizer::Uroman => {
            use std::sync::OnceLock;
            static UROMAN: OnceLock<uroman::Uroman> = OnceLock::new();
            UROMAN
                .get_or_init(uroman::Uroman::new)
                .romanize_string::<uroman::rom_format::Str>(text, language)
                .to_string()
        }
    };
    romanized
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || *c == '\'')
        .collect()
}

pub(crate) const DASHES: &[char] = &['-', '–', '—', '―', '−'];

/// Splits `text` into words, keeping free-standing dashes with the word they belong to:
/// at the start of a line (a dialogue turn, "– Hello") with the next word, elsewhere
/// ("a cat – an animal") with the previous one. Dashes inside words are left alone.
///
/// Returns the byte range of each word in `text`; a word with a dash from the next line
/// spans the line break.
fn split_words(text: &str) -> Vec<Range<usize>> {
    let mut words: Vec<Range<usize>> = Vec::new();
    let mut line_start = 0;
    for line in text.split_inclusive('\n') {
        // Start of the dashes that wait for the next word, and the end of the last of them.
        let mut opening: Option<usize> = None;
        let mut opening_end = 0;
        let mut line_started = false;
        let mut rest = line.char_indices().peekable();
        while let Some((i, c)) = rest.next() {
            if c.is_whitespace() {
                continue;
            }
            let mut end = i + c.len_utf8();
            while let Some(&(j, next)) = rest.peek() {
                if next.is_whitespace() {
                    break;
                }
                end = j + next.len_utf8();
                rest.next();
            }
            let word = line_start + i..line_start + end;
            if !text[word.clone()].chars().all(|c| DASHES.contains(&c)) {
                let start = opening.take().unwrap_or(word.start);
                words.push(start..word.end);
                line_started = true;
            } else if let (true, Some(previous)) = (line_started, words.last_mut()) {
                previous.end = word.end;
            } else {
                opening.get_or_insert(word.start);
                opening_end = word.end;
            }
        }
        // A line of dashes only.
        if let (Some(_), Some(previous)) = (opening, words.last_mut()) {
            previous.end = opening_end;
        }
        line_start += line.len();
    }
    words
}

/// Lower-cases a word and keeps only what is pronounced: letters, digits, and hyphens and
/// apostrophes inside the word.
fn clean(word: &str) -> String {
    let chars: Vec<char> = word.nfkc().flat_map(char::to_lowercase).collect();
    let spoken = |c: &char| c.is_alphanumeric() || is_combining_mark(*c);
    let inside = |i: usize| i > 0 && spoken(&chars[i - 1]) && chars.get(i + 1).is_some_and(spoken);
    (0..chars.len())
        .filter_map(|i| match chars[i] {
            c if spoken(&c) => Some(c),
            '-' if inside(i) => Some('-'),
            '\'' | '’' | '‘' if inside(i) => Some('\''),
            _ => None,
        })
        .collect()
}

/// The ISO 639-3 code of a language given as a two-letter code or already as a
/// three-letter one, e.g. `pl` → `pol`. `None` for two-letter codes not in the list.
pub fn language_code(code: &str) -> Option<&str> {
    const CODES: &[(&str, &str)] = &[
        ("ar", "ara"),
        ("cs", "ces"),
        ("da", "dan"),
        ("de", "deu"),
        ("el", "ell"),
        ("en", "eng"),
        ("es", "spa"),
        ("fa", "fas"),
        ("fi", "fin"),
        ("fr", "fra"),
        ("he", "heb"),
        ("hu", "hun"),
        ("it", "ita"),
        ("ja", "jpn"),
        ("jv", "jav"),
        ("ko", "kor"),
        ("mn", "mon"),
        ("nl", "nld"),
        ("pl", "pol"),
        ("pt", "por"),
        ("ro", "ron"),
        ("ru", "rus"),
        ("sk", "slk"),
        ("sv", "swe"),
        ("th", "tha"),
        ("tr", "tur"),
        ("uk", "ukr"),
        ("zh", "zho"),
    ];
    if code.len() == 3 {
        return Some(code);
    }
    CODES
        .iter()
        .find(|(two, _)| *two == code)
        .map(|(_, three)| *three)
}

/// Splits `text` into the longest runs of characters for which `known` is the same.
fn runs(text: &str, known: impl Fn(char) -> bool) -> impl Iterator<Item = (&str, bool)> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let first = known(rest.chars().next()?);
        let end = rest.find(|c| known(c) != first).unwrap_or(rest.len());
        let (run, tail) = rest.split_at(end);
        rest = tail;
        Some((run, first))
    })
}

/// Turns a transcript into alignment units for a model with vocabulary `vocab`
/// (lower-case token → id) and `<star>` id `star_id`.
///
/// `language` (e.g. `pol` or `pl`) matters for Japanese and Chinese, which are split into
/// characters, and helps uroman.
pub fn preprocess(
    text: &str,
    vocab: &BTreeMap<String, u32>,
    star_id: u32,
    language: Option<&str>,
    romanizer: Romanizer,
) -> Preprocessed {
    let language = language.and_then(language_code);
    // Written without spaces between words.
    let ranges: Vec<Range<usize>> = if matches!(language, Some("jpn" | "chi" | "zho" | "cmn")) {
        let characters = text.char_indices().filter(|(_, c)| !c.is_whitespace());
        characters.map(|(i, c)| i..i + c.len_utf8()).collect()
    } else {
        split_words(text)
    };
    // Dashes that were separated by white space are joined with one space.
    let words: Vec<String> = ranges
        .iter()
        .map(|r| {
            text[r.clone()]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    let id = |c: char| vocab.get(c.encode_utf8(&mut [0u8; 4]) as &str).copied();
    let mut romanized = false;
    let mut dropped = BTreeSet::new();
    let mut spell = |word: &str| {
        let mut tokens = Vec::new();
        // Only what the model cannot spell: "quiche" must not cost a Polish model the "ż"
        // of other words.
        for (run, known) in runs(&clean(word), |c| id(c).is_some()) {
            if known {
                tokens.extend(run.chars().filter_map(id));
                continue;
            }
            for c in romanize(run, romanizer, language).chars() {
                match id(c) {
                    Some(id) => {
                        tokens.push(id);
                        romanized = true;
                    }
                    None => {
                        dropped.insert(c);
                    }
                }
            }
        }
        tokens
    };

    let star = || AlignUnit {
        kind: UnitKind::Star,
        text: "<star>".into(),
        tokens: vec![star_id],
    };
    let mut units = vec![star()];
    units.extend(words.into_iter().map(|text| AlignUnit {
        kind: UnitKind::Text,
        tokens: spell(&text),
        text,
    }));
    units.push(star());
    Preprocessed {
        units,
        ranges,
        romanized,
        dropped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mms_vocab() -> BTreeMap<String, u32> {
        "abcdefghijklmnopqrstuvwxyz'"
            .chars()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32 + 1))
            .collect()
    }

    fn prepare(text: &str, vocab: &BTreeMap<String, u32>) -> Preprocessed {
        preprocess(text, vocab, 99, None, Romanizer::default())
    }

    fn spell(units: &[AlignUnit], vocab: &BTreeMap<String, u32>) -> Vec<String> {
        let inv: BTreeMap<u32, &String> = vocab.iter().map(|(k, &id)| (id, k)).collect();
        units
            .iter()
            .filter(|u| u.kind == UnitKind::Text)
            .map(|u| u.tokens.iter().map(|id| inv[id].as_str()).collect())
            .collect()
    }

    #[test]
    fn polish_with_mms_is_romanized() {
        let v = mms_vocab();
        let p = prepare("Zażółć gęślą jaźń, „OK”...", &v);
        assert!(p.romanized);
        assert_eq!(spell(&p.units, &v), ["zazolc", "gesla", "jazn", "ok"]);
        assert_eq!(p.units.first().unwrap().kind, UnitKind::Star);
        assert_eq!(p.units.last().unwrap().kind, UnitKind::Star);
    }

    #[test]
    fn polish_vocab_is_used_directly() {
        let mut v = mms_vocab();
        for (i, c) in "ąćęłńóśźż".chars().enumerate() {
            v.insert(c.to_string(), 100 + i as u32);
        }
        let p = prepare("Zażółć gęślą", &v);
        assert!(!p.romanized);
        assert_eq!(spell(&p.units, &v), ["zażółć", "gęślą"]);
    }

    #[test]
    fn dashes_stay_with_their_word() {
        let polish = vocab_of("-aąbcćdeęfghijklłmnńoóprsśtuwyzźż");
        let text = "– Cześć!\nKot – to zwierzę.\n- polsko-czeski\n—\n";
        let p = prepare(text, &polish);
        let words: Vec<&str> = p.units.iter().map(|u| u.text.as_str()).collect();
        assert_eq!(
            words[1..words.len() - 1],
            ["– Cześć!", "Kot –", "to", "zwierzę.", "- polsko-czeski —"]
        );
        assert_eq!(
            spell(&p.units, &polish),
            ["cześć", "kot", "to", "zwierzę", "polsko-czeski"]
        );
        assert!(p.dropped.is_empty());
    }

    #[test]
    fn ranges_point_into_the_transcript() {
        let v = mms_vocab();
        let text = "  Mam 3\r\nkoty,\n– psy.\n\n";
        let p = prepare(text, &v);
        let words: Vec<&str> = p.ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(words, ["Mam", "3", "koty,", "– psy."]);
        let texts: Vec<&str> = p
            .units
            .iter()
            .filter(|u| u.kind == UnitKind::Text)
            .map(|u| u.text.as_str())
            .collect();
        assert_eq!(texts, words);
    }

    #[test]
    fn ranges_of_characters_in_japanese() {
        let vocab = vocab_of("日本");
        let text = "日本。\n本";
        let p = preprocess(text, &vocab, 99, Some("ja"), Romanizer::default());
        let chars: Vec<&str> = p.ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(chars, ["日", "本", "。", "本"]);
    }

    #[test]
    fn only_pronounced_characters_are_kept() {
        for (word, want) in [
            ("„Don’t!”", "don't"),
            ("'O'Neill'", "o'neill"),
            ("polsko-czeski", "polsko-czeski"),
            ("♪", ""),
            ("50€", "50"),
        ] {
            assert_eq!(clean(word), want);
        }
    }

    #[test]
    fn language_codes() {
        assert_eq!(language_code("pl"), Some("pol"));
        assert_eq!(language_code("pol"), Some("pol"));
        assert_eq!(language_code("xx"), None);
        let vocab = vocab_of("日本");
        let p = preprocess("日 本", &vocab, 99, Some("ja"), Romanizer::default());
        assert_eq!(p.units.len(), 4);
    }

    /// Vocabulary of a model for one language: its own letters only.
    fn vocab_of(letters: &str) -> BTreeMap<String, u32> {
        letters.chars().map(|c| c.to_string()).zip(1..).collect()
    }

    #[test]
    fn letters_the_model_knows_survive_foreign_ones() {
        let polish = vocab_of("aąbcćdeęfghijklłmnńoóprsśtuwyzźż");
        let p = prepare("Żółw je quiche", &polish);
        assert_eq!(spell(&p.units, &polish), ["żółw", "je", "uiche"]);
        let russian = vocab_of("абвгдежзийклмнопрстуфхцчшщъыьэюяё");
        let p = prepare("Мой iPhone", &russian);
        assert_eq!(spell(&p.units, &russian), ["мой", ""]);
    }

    #[test]
    fn numbers_get_no_tokens_but_stay_in_output() {
        let v = mms_vocab();
        let p = prepare("Mam 3 koty", &v);
        assert_eq!(spell(&p.units, &v), ["mam", "", "koty"]);
        assert_eq!(p.units[2].text, "3");
    }
}
