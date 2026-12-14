//! The sound of the recording with its words below, moving past the playhead.

use std::sync::Arc;

use eframe::egui::{
    Align2, Button, Color32, CursorIcon, FontId, Galley, Rect, RichText, Sense, Ui, Vec2, pos2,
    vec2,
};
use voxalign::align::TimedUnit;

/// The times above, then the sound, then the words.
const HEIGHT: f32 = 140.0;
const TIMES_HEIGHT: f32 = 14.0;
const WORDS_HEIGHT: f32 = 34.0;
/// How wide a second is at first, and at most, in points.
pub const ZOOM: f32 = 170.0;
const CLOSEST: f32 = 400.0;
/// How much one click on a button changes it.
const ZOOM_STEP: f32 = 1.5;
const PEAKS_PER_SECOND: f64 = 100.0;
/// A seek lands on a sample, which may be a bit before the second asked for.
const SEEK_ERROR: f64 = 0.01;

const BACKGROUND: Color32 = Color32::from_rgb(0x10, 0x17, 0x1f);
const YELLOW: Color32 = Color32::from_rgb(0xff, 0xd8, 0x4a);
const PALE_YELLOW: Color32 = Color32::from_rgb(0xff, 0xf0, 0xb5);
const PLAYED: Color32 = Color32::from_rgb(0xb9, 0xdc, 0xec);
const AHEAD: Color32 = Color32::from_rgb(0x4f, 0x7d, 0x95);
const BOX: Color32 = Color32::from_rgb(0x24, 0x34, 0x42);
const INK: Color32 = Color32::from_rgb(0xe6, 0xed, 0xf2);
const SOFT: Color32 = Color32::from_rgb(0x94, 0xa7, 0xb5);
const DARK_INK: Color32 = Color32::from_rgb(0x13, 0x20, 0x2b);

/// How loud the recording is over time.
pub struct Waveform {
    /// 100 per second, from 0 to 1, the loudest.
    peaks: Vec<f32>,
    /// In seconds.
    pub duration: f64,
}

impl Waveform {
    pub fn new(samples: &[f32], rate: u32) -> Self {
        let rate = f64::from(rate);
        let step = rate / PEAKS_PER_SECOND;
        let count = (samples.len() as f64 / step).ceil() as usize;
        let at = |peak: usize| ((peak as f64 * step) as usize).min(samples.len());
        let mut peaks: Vec<f32> = (0..count)
            .map(|i| {
                let part = &samples[at(i)..at(i + 1)];
                part.iter().fold(0.0, |a, x| x.abs().max(a))
            })
            .collect();
        let loudest = peaks.iter().fold(0.01, |a: f32, &b| a.max(b));
        peaks.iter_mut().for_each(|peak| *peak /= loudest);
        Self {
            peaks,
            duration: samples.len() as f64 / rate,
        }
    }

    /// How loud it is between two times. Over a long time this is the average: some moment is
    /// always loud, so the loudest one would look the same everywhere.
    fn loudness(&self, from: f64, to: f64) -> f32 {
        let at = |time: f64| (time * PEAKS_PER_SECOND) as usize;
        let count = (at(to) - at(from)).max(1);
        let peaks = self.peaks.iter().skip(at(from)).take(count);
        peaks.sum::<f32>() / count as f32
    }
}

/// The part of the recording that is seen.
struct View {
    /// The time at the left edge.
    left: f64,
    seconds: f64,
    width: f64,
}

impl View {
    /// The playhead stays in the middle, except near the ends of the recording.
    /// `zoom` is the width of a second.
    fn new(now: f64, duration: f64, width: f32, zoom: f32) -> Self {
        let seconds = f64::from(width / zoom).min(duration).max(0.01);
        Self {
            left: (now - seconds / 2.0).min(duration - seconds).max(0.0),
            seconds,
            width: f64::from(width),
        }
    }

    fn x(&self, time: f64) -> f32 {
        ((time - self.left) / self.seconds * self.width) as f32
    }

    fn time(&self, x: f32) -> f64 {
        self.left + f64::from(x) / self.width * self.seconds
    }
}

/// `zoom` changed by `factor`: from the whole recording in `width` to [`CLOSEST`].
fn zoomed(zoom: f32, factor: f32, duration: f64, width: f32) -> f32 {
    let whole = width / duration.max(0.01) as f32;
    (zoom * factor).clamp(whole, CLOSEST.max(whole))
}

/// The buttons that change the zoom of the strip, which is `width` wide; from right to left.
pub fn zoom_buttons(ui: &mut Ui, zoom: &mut f32, duration: f64, width: f32) {
    let now = zoomed(*zoom, 1.0, duration, width);
    for (sign, factor, hint) in [
        ("+", ZOOM_STEP, "Show it larger"),
        ("−", 1.0 / ZOOM_STEP, "Show more of the recording"),
    ] {
        let next = zoomed(now, factor, duration, width);
        let button = Button::new(RichText::new(sign).size(18.0)).min_size(vec2(36.0, 36.0));
        let button = ui.add_enabled(next != now, button);
        if button.on_hover_text(hint).clicked() {
            *zoom = next;
        }
    }
}

/// How many seconds are between two written times, so that these do not touch.
fn mark_every(zoom: f32) -> u32 {
    const ROOM: f32 = 38.0;
    let steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
    let fits = |step: &u32| *step as f32 * zoom >= ROOM;
    steps.into_iter().find(fits).unwrap_or(600)
}

/// Where a scroll by `delta` leads from `now`: down or to the right goes on.
fn scrolled(now: f64, delta: Vec2, zoom: f32, duration: f64) -> Option<f64> {
    let delta = delta.x + delta.y;
    // At the very end the player would stop.
    let end = (duration - 0.1).max(0.0);
    (delta != 0.0).then(|| (now - f64::from(delta / zoom)).clamp(0.0, end))
}

/// The word that is spoken at `now`.
fn spoken(words: &[TimedUnit], now: f64) -> Option<usize> {
    let now = now + SEEK_ERROR;
    words.iter().position(|w| w.start <= now && now < w.end)
}

/// The strip, over the whole width. Returns the time to go to: a clicked word starts again, a
/// click on the sound goes to that moment, and so does scrolling.
pub fn show(
    ui: &mut Ui,
    sound: &Waveform,
    words: &[TimedUnit],
    now: f64,
    zoom: f32,
) -> Option<f64> {
    let size = vec2(ui.available_width(), HEIGHT);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6, BACKGROUND);
    if sound.duration <= 0.0 {
        return None;
    }
    let zoom = zoomed(zoom, 1.0, sound.duration, rect.width());
    let view = View::new(now, sound.duration, rect.width(), zoom);
    let right = view.left + view.seconds;
    let x = |time: f64| rect.left() + view.x(time);
    let wave = Rect::from_min_max(
        rect.left_top() + vec2(0.0, TIMES_HEIGHT),
        rect.right_bottom() - vec2(0.0, WORDS_HEIGHT),
    );
    let spoken = spoken(words, now).map(|i| &words[i]);

    if let Some(word) = spoken {
        let back = Rect::from_x_y_ranges(x(word.start)..=x(word.end), wave.y_range());
        painter.rect_filled(back, 0, YELLOW.gamma_multiply(0.15));
    }

    let every = mark_every(zoom);
    for mark in view.left as u32 / every..=right as u32 / every {
        let second = mark * every;
        let left = x(f64::from(second)).round();
        let line = Rect::from_x_y_ranges(left..=left + 1.0, rect.top()..=wave.bottom());
        painter.rect_filled(line, 0, SOFT.gamma_multiply(0.3));
        painter.text(
            pos2(left + 3.0, rect.top() + 1.0),
            Align2::LEFT_TOP,
            format!("{}:{:02}", second / 60, second % 60),
            FontId::proportional(10.0),
            SOFT,
        );
    }

    // The bars stand at fixed times, so they move with the sound instead of flickering.
    let step = 4.0 * view.seconds / view.width;
    for bar in (view.left / step) as u64..=(right / step) as u64 {
        let time = bar as f64 * step;
        let height = sound.loudness(time, time + step).max(0.015) * (wave.height() - 4.0);
        let middle = pos2(x(time) + 1.25, wave.center().y);
        let color = if time < now { PLAYED } else { AHEAD };
        painter.rect_filled(Rect::from_center_size(middle, vec2(2.5, height)), 0, color);
    }

    let box_of = |word: &TimedUnit| {
        let (from, to) = (x(word.start) + 0.5, x(word.end) - 0.5);
        let size = vec2((to - from).max(1.5), WORDS_HEIGHT - 8.0);
        Rect::from_min_size(pos2(from, wave.bottom() + 4.0), size)
    };
    let text_of = |word: &TimedUnit, color| {
        painter.layout_no_wrap(word.text.clone(), FontId::proportional(14.0), color)
    };
    let write = |text: Arc<Galley>, place: Rect, color| {
        // A long word starts at the left edge of its box and is cut off.
        let left = (place.center().x - text.size().x / 2.0).max(place.left() + 3.0);
        let at = pos2(left, place.center().y - text.size().y / 2.0);
        let inside = painter.with_clip_rect(place.intersect(rect));
        inside.galley(at, text, color);
    };
    for word in words {
        let place = box_of(word);
        if !place.intersects(rect) {
            continue;
        }
        painter.rect_filled(place, 4, BOX);
        let color = if word.end <= now { PLAYED } else { INK };
        let text = text_of(word, color);
        // Zoomed out, most boxes are too narrow to read anything.
        if place.width() >= text.size().x.min(16.0) + 4.0 {
            write(text, place, color);
        }
    }
    if let Some(word) = spoken {
        // Above its neighbours and wide enough to be read, at any zoom.
        let text = text_of(word, DARK_INK);
        let place = box_of(word);
        let width = place.width().max(text.size().x + 8.0);
        let place = Rect::from_center_size(place.center(), vec2(width, place.height()));
        let part = ((now - word.start) / (word.end - word.start)).clamp(0.0, 1.0) as f32;
        let mut done = place;
        done.set_width(width * part);
        painter.rect_filled(place, 4, PALE_YELLOW);
        painter
            .with_clip_rect(done.intersect(rect))
            .rect_filled(place, 4, YELLOW);
        write(text, place, DARK_INK);
    }
    let head = Rect::from_center_size(pos2(x(now), wave.center().y), vec2(2.0, wave.height()));
    painter.rect_filled(head, 0, YELLOW);

    if response.contains_pointer() {
        let delta = ui.input(|i| i.smooth_scroll_delta());
        if let Some(time) = scrolled(now, delta, zoom, sound.duration) {
            return Some(time);
        }
    }
    let pointer = response.hover_pos()?;
    let word = words.iter().find(|word| box_of(word).contains(pointer));
    let mut response = response.on_hover_cursor(CursorIcon::PointingHand);
    if let Some(word) = word {
        let hint = format!("{}\n{:.2}–{:.2} s", word.text, word.start, word.end);
        response = response.on_hover_text_at_pointer(hint);
    }
    response.clicked().then(|| match word {
        Some(word) => word.start,
        None => view.time(pointer.x - rect.left()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f64, end: f64) -> TimedUnit {
        TimedUnit {
            text: text.into(),
            start,
            end,
            score: 0.0,
        }
    }

    #[test]
    fn peaks_are_relative_to_the_loudest() {
        // One second at 1 kHz: silence, then 0.5, then -0.25 in the last tenth.
        let mut samples = vec![0.0; 1000];
        samples[500..600].fill(0.5);
        samples[900..].fill(-0.25);
        let sound = Waveform::new(&samples, 1000);
        assert_eq!(sound.duration, 1.0);
        assert_eq!(sound.peaks.len(), 100);
        assert_eq!(
            (sound.peaks[0], sound.peaks[55], sound.peaks[95]),
            (0.0, 1.0, 0.5)
        );
    }

    #[test]
    fn a_rate_that_does_not_divide_keeps_the_time() {
        let mut samples = vec![0.0; 22_050 * 60];
        let at = 22_050 * 59;
        samples[at..at + 220].fill(1.0);
        let sound = Waveform::new(&samples, 22_050);
        assert_eq!(sound.peaks.len(), 6000);
        assert_eq!(sound.peaks[5900], 1.0);
        assert_eq!(sound.peaks[5898], 0.0);
    }

    #[test]
    fn silence_and_nothing_are_fine() {
        assert_eq!(Waveform::new(&[0.0; 10], 1000).peaks, [0.0]);
        assert!(Waveform::new(&[], 1000).peaks.is_empty());
    }

    #[test]
    fn an_empty_recording_can_be_drawn() {
        let sound = Waveform::new(&[], 16_000);
        assert_eq!(sound.duration, 0.0);
        let mut output = eframe::egui::Context::default().run_ui(Default::default(), |ui| {
            assert_eq!(show(ui, &sound, &[], 0.0, ZOOM), None);
        });
        output.textures_delta.clear(); // egui insists.
    }

    #[test]
    fn a_wide_bar_shows_how_loud_it_is_on_the_whole() {
        let sound = Waveform {
            peaks: vec![1.0, 0.0, 0.5, 0.5],
            duration: 0.04,
        };
        assert_eq!(sound.loudness(0.0, 0.001), 1.0);
        assert_eq!(sound.loudness(0.0, 0.04), 0.5);
        assert_eq!(sound.loudness(5.0, 6.0), 0.0, "after the end");
    }

    #[test]
    fn the_playhead_is_in_the_middle_except_at_the_ends() {
        let view = |now| View::new(now, 100.0, 1700.0, 170.0);
        assert_eq!((view(50.0).left, view(50.0).seconds), (45.0, 10.0));
        assert_eq!(view(1.0).left, 0.0);
        assert_eq!(view(99.0).left, 90.0);
        assert_eq!(view(50.0).time(850.0), 50.0);
        assert_eq!(view(50.0).x(50.0), 850.0);
        // A short recording fills the width.
        let short = View::new(1.0, 4.0, 1700.0, 170.0);
        assert_eq!((short.left, short.seconds), (0.0, 4.0));
    }

    #[test]
    fn zooms_between_the_whole_recording_and_close_up() {
        // 200 s on 1000 points: the whole recording is 5 points per second.
        assert_eq!(zoomed(50.0, 2.0, 200.0, 1000.0), 100.0);
        assert_eq!(zoomed(50.0, 0.01, 200.0, 1000.0), 5.0);
        assert_eq!(zoomed(50.0, 100.0, 200.0, 1000.0), CLOSEST);
        // A recording shorter than the closest view fills the width.
        assert_eq!(zoomed(50.0, 1.0, 1.0, 1000.0), 1000.0);
    }

    #[test]
    fn marks_have_room_for_their_times() {
        assert_eq!(mark_every(170.0), 1);
        assert_eq!(mark_every(20.0), 2);
        assert_eq!(mark_every(6.0), 10);
        assert_eq!(mark_every(0.01), 600, "an hours long recording");
    }

    #[test]
    fn scrolling_moves_through_the_recording() {
        // Down or to the right goes on, by as much as the strip moves.
        assert_eq!(scrolled(10.0, vec2(0.0, -120.0), 60.0, 100.0), Some(12.0));
        assert_eq!(scrolled(10.0, vec2(60.0, 0.0), 60.0, 100.0), Some(9.0));
        assert_eq!(scrolled(1.0, vec2(0.0, 600.0), 60.0, 100.0), Some(0.0));
        assert_eq!(scrolled(99.5, vec2(0.0, -600.0), 60.0, 100.0), Some(99.9));
        assert_eq!(scrolled(10.0, vec2(0.0, 0.0), 60.0, 100.0), None);
    }

    #[test]
    fn the_word_being_spoken() {
        let words = [
            word("raz", 1.0, 1.4),
            word("dwa", 1.5, 2.0),
            word("–", 2.0, 2.0),
        ];
        assert_eq!(spoken(&words, 0.5), None);
        assert_eq!(spoken(&words, 1.2), Some(0));
        assert_eq!(spoken(&words, 1.45), None, "a pause belongs to no word");
        assert_eq!(
            spoken(&words, 1.4999),
            Some(1),
            "a seek may land just before the word"
        );
        assert_eq!(spoken(&words, 3.0), None);
    }
}
