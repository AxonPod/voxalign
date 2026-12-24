//! Subtitle files (SRT, WebVTT, ASS) from the phrases of an alignment.

use clap::ValueEnum;
use voxalign::phrases::{PhraseOptions, phrases};
use voxalign::{AlignOutput, Element};

/// A piece of a cue.
pub struct Part {
    pub text: String,
    /// Start and end in seconds; only for `Aligned` words.
    pub time: Option<(f64, f64)>,
}

/// One subtitle: shown from `start` to `end` (seconds).
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub parts: Vec<Part>,
}

/// Where the text stands on the screen.
#[derive(Clone, Copy, ValueEnum)]
pub enum Position {
    Bottom,
    Middle,
    Top,
}

/// Look of the ASS subtitles.
pub struct AssStyle {
    pub highlight: [u8; 3],
    pub text: [u8; 3],
    pub font: String,
    pub font_size: u32,
    pub position: Position,
    pub resolution: (u32, u32),
}

/// Longest time a cue stays after its last word.
const LINGER: f64 = 0.5;
/// Shortest time a cue is shown, unless the next cue comes sooner.
const MINIMUM: f64 = 0.7;

/// Whitespace runs as one space.
fn collapse(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !space {
                result.push(' ');
            }
            space = true;
        } else {
            result.push(c);
            space = false;
        }
    }
    result
}

/// Cues of the phrases of `out` (or of its words), never overlapping.
pub fn cues(out: &AlignOutput, options: &PhraseOptions, words: bool) -> Vec<Cue> {
    let part = |element: &Element| Part {
        text: collapse(out.text(element)),
        time: match element {
            Element::Aligned { start, end, .. } => Some((*start, *end)),
            Element::Unaligned { .. } => None,
        },
    };
    let mut cues: Vec<Cue> = if words {
        out.elements
            .iter()
            .filter(|e| matches!(e, Element::Aligned { .. }))
            .map(|e| {
                let part = part(e);
                let (start, end) = part.time.unwrap_or_default();
                Cue {
                    start,
                    end,
                    parts: vec![part],
                }
            })
            .collect()
    } else {
        phrases(out, options)
            .into_iter()
            .map(|range| {
                let parts: Vec<Part> = out.elements[range].iter().map(part).collect();
                let times = || parts.iter().filter_map(|p| p.time);
                Cue {
                    start: times().next().map_or(0.0, |t| t.0),
                    end: times().next_back().map_or(0.0, |t| t.1),
                    parts,
                }
            })
            .collect()
    };
    for i in 0..cues.len() {
        let next = cues.get(i + 1).map_or(f64::INFINITY, |c| c.start);
        let cue = &mut cues[i];
        let end = (cue.end + LINGER).max(cue.start + MINIMUM);
        cue.end = end.min(next).max(cue.start);
    }
    cues
}

/// Cue times rounded to ticks (`per_second` of them in a second): every cue lasts at least one
/// tick and starts no sooner than the previous one ends.
fn ticks(cues: &[Cue], per_second: f64) -> Vec<(i64, i64)> {
    let round = |t: f64| (t * per_second).round() as i64;
    let mut previous = i64::MIN;
    cues.iter()
        .map(|cue| {
            let start = round(cue.start).max(previous);
            let end = round(cue.end).max(start + 1);
            previous = end;
            (start, end)
        })
        .collect()
}

/// `hh:mm:ss` and the fraction of `digits` digits after `separator`.
fn clock(ticks: i64, per_second: i64, digits: usize, separator: char) -> String {
    let ticks = ticks.max(0);
    let seconds = ticks / per_second;
    format!(
        "{:02}:{:02}:{:02}{separator}{:0digits$}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        ticks % per_second
    )
}

/// The text of a cue.
fn plain(cue: &Cue) -> String {
    cue.parts.iter().map(|p| p.text.as_str()).collect()
}

/// SubRip file.
pub fn srt(cues: &[Cue]) -> String {
    let mut result = String::new();
    for (i, (cue, (start, end))) in cues.iter().zip(ticks(cues, 1000.0)).enumerate() {
        result += &format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            clock(start, 1000, 3, ','),
            clock(end, 1000, 3, ','),
            plain(cue)
        );
    }
    result
}

/// WebVTT file; every word but the first has a timestamp tag.
pub fn vtt(cues: &[Cue]) -> String {
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let mut result = String::from("WEBVTT\n\n");
    for (cue, (start, end)) in cues.iter().zip(ticks(cues, 1000.0)) {
        result += &format!(
            "{} --> {}\n",
            clock(start, 1000, 3, '.'),
            clock(end, 1000, 3, '.')
        );
        let mut first = true;
        for part in &cue.parts {
            if let Some((from, _)) = part.time {
                if !first {
                    let tick = ((from * 1000.0).round() as i64).clamp(start, end);
                    result += &format!("<{}>", clock(tick, 1000, 3, '.'));
                }
                first = false;
            }
            result += &escape(&part.text);
        }
        result += "\n\n";
    }
    result
}

/// `&H00BBGGRR` of a color.
fn bgr(color: [u8; 3]) -> String {
    format!("&H00{:02X}{:02X}{:02X}", color[2], color[1], color[0])
}

/// ASS shows the text literally: no override blocks and no `\N`.
fn ass_escape(text: &str) -> String {
    text.replace('{', "｛")
        .replace('}', "｝")
        .replace('\\', "\\\u{2060}")
}

/// `h:mm:ss.cc`.
fn ass_clock(ticks: i64) -> String {
    let clock = clock(ticks, 100, 2, '.');
    clock.strip_prefix('0').unwrap_or(&clock).to_owned()
}

/// ASS file: with `highlight`, one `Dialogue` per word, in which that word is highlighted;
/// without, one plain `Dialogue` per cue.
pub fn ass(cues: &[Cue], style: &AssStyle, highlight: bool) -> String {
    let alignment = match style.position {
        Position::Bottom => 2,
        Position::Middle => 5,
        Position::Top => 8,
    };
    let (width, height) = style.resolution;
    let mut result = format!(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n\
         ScaledBorderAndShadow: yes\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, \
         BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, \
         BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,{},{},{text},{text},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,\
         {alignment},10,10,{},1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        style.font.replace(',', " "),
        style.font_size,
        height / 30,
        text = bgr(style.text),
    );
    let on = format!("{{\\1c{}&}}", bgr(style.highlight));
    for (cue, (start, end)) in cues.iter().zip(ticks(cues, 100.0)) {
        if !highlight {
            let text: String = cue.parts.iter().map(|p| ass_escape(&p.text)).collect();
            result += &format!(
                "Dialogue: 0,{},{},Default,,0,0,0,,{text}\n",
                ass_clock(start),
                ass_clock(end)
            );
            continue;
        }
        // Start of every word, no sooner than the previous one and inside the cue.
        let mut starts: Vec<i64> = Vec::new();
        for (from, _) in cue.parts.iter().filter_map(|p| p.time) {
            let tick = ((from * 100.0).round() as i64).clamp(start, end);
            starts.push(starts.last().map_or(start, |&last| tick.max(last)));
        }
        let mut word = 0;
        for part in &cue.parts {
            if part.time.is_none() {
                continue;
            }
            let from = starts[word];
            let to = starts.get(word + 1).copied().unwrap_or(end);
            word += 1;
            if from >= to {
                continue;
            }
            let mut text = String::new();
            for p in &cue.parts {
                if std::ptr::eq(p, part) {
                    text += &format!("{on}{}{{\\r}}", ass_escape(&p.text));
                } else {
                    text += &ass_escape(&p.text);
                }
            }
            result += &format!(
                "Dialogue: 0,{},{},Default,,0,0,0,,{text}\n",
                ass_clock(from),
                ass_clock(to)
            );
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "Raz dwa\n{trzy} <&>\n";

    fn aligned(source: std::ops::Range<usize>, start: f64, end: f64) -> Element {
        Element::Aligned {
            source,
            start,
            end,
            score: -0.1,
        }
    }

    /// `"Raz dwa\n{trzy} <&>\n"`.
    fn sample() -> AlignOutput {
        AlignOutput {
            source: SOURCE.into(),
            elements: vec![
                aligned(0..3, 0.5, 1.0),
                Element::Unaligned { source: 3..4 },
                aligned(4..7, 1.25, 2.0),
                Element::Unaligned { source: 7..8 },
                aligned(8..14, 3.0, 3.4),
                Element::Unaligned { source: 14..15 },
                aligned(15..18, 3.4, 3.6),
                Element::Unaligned { source: 18..19 },
            ]
            .into(),
            romanized: false,
            dropped: Default::default(),
        }
    }

    /// Words given as `(text, start, end)`, one per line.
    fn lines(words: &[(&str, f64, f64)]) -> AlignOutput {
        let mut source = String::new();
        let mut elements = Vec::new();
        for &(text, start, end) in words {
            let from = source.len();
            source.push_str(text);
            elements.push(aligned(from..source.len(), start, end));
            let from = source.len();
            source.push('\n');
            elements.push(Element::Unaligned {
                source: from..source.len(),
            });
        }
        AlignOutput {
            source: source.into(),
            elements: elements.into(),
            romanized: false,
            dropped: Default::default(),
        }
    }

    fn options() -> PhraseOptions {
        PhraseOptions {
            max_words: Some(7),
            max_chars: Some(42),
            max_gap: Some(2.0),
        }
    }

    fn style() -> AssStyle {
        AssStyle {
            highlight: [0xFF, 0xD7, 0x00],
            text: [0xFF, 0xFF, 0xFF],
            font: "Arial".into(),
            font_size: 72,
            position: Position::Bottom,
            resolution: (1920, 1080),
        }
    }

    #[test]
    fn srt_exact() {
        let cues = cues(&sample(), &options(), false);
        assert_eq!(
            srt(&cues),
            "1\n00:00:00,500 --> 00:00:02,500\nRaz dwa\n\n\
             2\n00:00:03,000 --> 00:00:04,100\n{trzy} <&>\n\n"
        );
    }

    #[test]
    fn vtt_exact() {
        let cues = cues(&sample(), &options(), false);
        assert_eq!(
            vtt(&cues),
            "WEBVTT\n\n\
             00:00:00.500 --> 00:00:02.500\nRaz <00:00:01.250>dwa\n\n\
             00:00:03.000 --> 00:00:04.100\n{trzy} <00:00:03.400>&lt;&amp;&gt;\n\n"
        );
    }

    #[test]
    fn ass_exact() {
        let cues = cues(&sample(), &options(), false);
        let expected = "[Script Info]\n\
ScriptType: v4.00+\n\
PlayResX: 1920\n\
PlayResY: 1080\n\
ScaledBorderAndShadow: yes\n\
\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,2,10,10,36,1\n\
\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:00.50,0:00:01.25,Default,,0,0,0,,{\\1c&H0000D7FF&}Raz{\\r} dwa\n\
Dialogue: 0,0:00:01.25,0:00:02.50,Default,,0,0,0,,Raz {\\1c&H0000D7FF&}dwa{\\r}\n\
Dialogue: 0,0:00:03.00,0:00:03.40,Default,,0,0,0,,{\\1c&H0000D7FF&}｛trzy｝{\\r} <&>\n\
Dialogue: 0,0:00:03.40,0:00:04.10,Default,,0,0,0,,｛trzy｝ {\\1c&H0000D7FF&}<&>{\\r}\n";
        assert_eq!(ass(&cues, &style(), true), expected);
    }

    #[test]
    fn ass_words_exact() {
        let cues = cues(&sample(), &options(), true);
        let expected = "[Script Info]\n\
ScriptType: v4.00+\n\
PlayResX: 1920\n\
PlayResY: 1080\n\
ScaledBorderAndShadow: yes\n\
\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,72,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,2,10,10,36,1\n\
\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:00.50,0:00:01.25,Default,,0,0,0,,Raz\n\
Dialogue: 0,0:00:01.25,0:00:02.50,Default,,0,0,0,,dwa\n\
Dialogue: 0,0:00:03.00,0:00:03.40,Default,,0,0,0,,｛trzy｝\n\
Dialogue: 0,0:00:03.40,0:00:04.10,Default,,0,0,0,,<&>\n";
        assert_eq!(ass(&cues, &style(), false), expected);
    }

    #[test]
    fn cues_never_overlap() {
        // The first phrase ends exactly where the second starts, a word of 0.3 s follows, and
        // some times round to the same millisecond and centisecond.
        let out = lines(&[
            ("A", 0.0, 1.0004),
            ("B", 1.0004, 1.3),
            ("C", 1.3001, 1.3002),
            ("D", 1.3003, 1.3004),
        ]);
        let cues = cues(&out, &options(), false);
        assert_eq!(cues.len(), 4);
        assert!(cues[0].end <= cues[1].start);
        for pair in cues.windows(2) {
            assert!(pair[0].end <= pair[1].start);
        }
        for per_second in [1000.0, 100.0] {
            let t = ticks(&cues, per_second);
            for &(start, end) in &t {
                assert!(start < end);
            }
            for pair in t.windows(2) {
                assert!(pair[0].1 <= pair[1].0);
            }
        }
    }

    #[test]
    fn escaping() {
        let found = cues(&sample(), &options(), false);
        let text = ass(&found, &style(), true);
        assert!(text.contains("｛trzy｝"));
        assert!(!text.contains("{trzy}"));
        let out = lines(&[("a\\Nb}", 0.0, 1.0), ("<b>&", 2.0, 3.0)]);
        let found = cues(&out, &options(), false);
        let text = ass(&found, &style(), true);
        assert!(text.contains("a\\\u{2060}Nb｝"));
        assert!(!text.contains("\\N"));
        let web = vtt(&found);
        assert!(web.contains("&lt;b&gt;&amp;"));
        assert!(!web.contains("<b>"));
    }

    #[test]
    fn words_mode() {
        let cues = cues(&sample(), &options(), true);
        let texts: Vec<_> = cues
            .iter()
            .map(|c| c.parts.iter().map(|p| p.text.as_str()).collect::<String>())
            .collect();
        assert_eq!(texts, ["Raz", "dwa", "{trzy}", "<&>"]);
        assert_eq!(cues[0].start, 0.5);
        assert_eq!(cues[0].end, 1.25);
        for pair in cues.windows(2) {
            assert!(pair[0].end <= pair[1].start);
        }
    }

    #[test]
    fn number_only_line_is_skipped() {
        let out = AlignOutput {
            source: "2026\nRaz".into(),
            elements: vec![Element::Unaligned { source: 0..5 }, aligned(5..8, 0.0, 1.0)].into(),
            romanized: false,
            dropped: Default::default(),
        };
        let cues = cues(&out, &options(), false);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].parts.len(), 1);
        assert_eq!(cues[0].parts[0].text, "Raz");
    }
}
