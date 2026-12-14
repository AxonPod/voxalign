//! Plays the recording.

use std::num::NonZero;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use eframe::egui::{Button, RichText, Slider, Ui};
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Source};
use voxalign::audio::Audio;

/// The place for the position with the length.
const CLOCK_WIDTH: f32 = 125.0;

/// What the window and the sound card share.
struct State {
    audio: Arc<Audio>,
    /// The next sample to play.
    position: AtomicUsize,
    playing: AtomicBool,
}

impl State {
    fn position(&self) -> f64 {
        self.position.load(Ordering::Relaxed) as f64 / f64::from(self.audio.sample_rate)
    }

    fn seek(&self, seconds: f64) {
        let sample = (seconds * f64::from(self.audio.sample_rate)).round() as usize;
        let sample = sample.min(self.audio.samples.len());
        self.position.store(sample, Ordering::Relaxed);
    }

    /// At the end, starts over.
    fn play(&self) {
        if self.position.load(Ordering::Relaxed) >= self.audio.samples.len() {
            self.seek(0.0);
        }
        self.playing.store(true, Ordering::Relaxed);
    }

    fn pause(&self) {
        self.playing.store(false, Ordering::Relaxed);
    }

    fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }
}

/// The recording for the sound card: silence while it is paused.
struct Sound(Arc<State>);

impl Iterator for Sound {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if !self.0.is_playing() {
            return Some(0.0);
        }
        let position = self.0.position.load(Ordering::Relaxed);
        let Some(&sample) = self.0.audio.samples.get(position) else {
            self.0.pause();
            return Some(0.0);
        };
        // Unless the window has moved it meanwhile.
        let next = position + 1;
        let order = Ordering::Relaxed;
        let _ = (self.0.position).compare_exchange(position, next, order, order);
        Some(sample)
    }
}

impl Source for Sound {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> NonZero<u16> {
        NonZero::<u16>::MIN
    }

    fn sample_rate(&self) -> NonZero<u32> {
        NonZero::new(self.0.audio.sample_rate).unwrap_or(NonZero::<u32>::MIN)
    }

    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

/// Plays one recording.
pub struct Player {
    state: Arc<State>,
    /// Opened when it is first needed; aligning works without a sound card.
    output: Option<MixerDeviceSink>,
}

impl Player {
    pub fn new(audio: Arc<Audio>) -> Self {
        Self {
            state: Arc::new(State {
                audio,
                position: AtomicUsize::new(0),
                playing: AtomicBool::new(false),
            }),
            output: None,
        }
    }

    /// In seconds.
    pub fn position(&self) -> f64 {
        self.state.position()
    }

    pub fn seek(&self, seconds: f64) {
        self.state.seek(seconds);
    }

    fn play(&mut self) -> Result<(), String> {
        if self.output.is_none() {
            let mut output = DeviceSinkBuilder::open_default_sink()
                .map_err(|e| format!("No audio output device: {e}"))?;
            output.log_on_drop(false);
            output.mixer().add(Sound(self.state.clone()));
            self.output = Some(output);
        }
        self.state.play();
        Ok(())
    }

    /// The button that plays and pauses.
    pub fn button(&mut self, ui: &mut Ui) -> Result<(), String> {
        let playing = self.state.is_playing();
        // U+FE0E: the plain signs, not the emoji.
        let label = if playing {
            "⏸\u{FE0E} Pause"
        } else {
            "▶\u{FE0E} Play"
        };
        let label = RichText::new(label).size(16.0);
        let button = Button::new(label).min_size([90.0, 36.0].into());
        if ui.add(button).clicked() {
            if playing {
                self.state.pause();
            } else {
                self.play()?;
            }
        }
        if self.state.is_playing() {
            ui.ctx().request_repaint();
        }
        Ok(())
    }

    /// The slider and the clock, over the rest of the row.
    pub fn slider(&self, ui: &mut Ui) {
        let duration = self.state.audio.duration();
        let mut position = self.position();
        ui.spacing_mut().slider_width = (ui.available_width() - CLOCK_WIDTH).max(60.0);
        let slider = Slider::new(&mut position, 0.0..=duration).show_value(false);
        if ui.add(slider).changed() {
            self.seek(position);
        }
        ui.label(format!("{} / {}", clock(position), clock(duration)));
    }
}

/// With tenths, to find the exact moment.
fn clock(seconds: f64) -> String {
    let tenths = (seconds * 10.0) as u64;
    format!("{}:{:02}.{}", tenths / 600, tenths / 10 % 60, tenths % 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sound() -> Sound {
        Sound(Arc::new(State {
            audio: Arc::new(Audio {
                samples: vec![0.1, 0.2, 0.3, 0.4],
                sample_rate: 2,
            }),
            position: AtomicUsize::new(0),
            playing: AtomicBool::new(false),
        }))
    }

    #[test]
    fn a_paused_sound_is_silent_and_stands_still() {
        let mut sound = sound();
        assert_eq!(sound.next(), Some(0.0));
        assert_eq!(sound.0.position(), 0.0);
    }

    #[test]
    fn plays_from_the_position() {
        let mut sound = sound();
        sound.0.seek(1.0);
        sound.0.play();
        assert_eq!(sound.next(), Some(0.3));
        assert_eq!(sound.0.position(), 1.5);
    }

    #[test]
    fn stops_at_the_end_and_starts_over() {
        let mut sound = sound();
        sound.0.seek(100.0);
        assert_eq!(sound.0.position(), 2.0);
        sound.0.seek(1.5);
        sound.0.play();
        assert_eq!(sound.next(), Some(0.4));
        assert_eq!(sound.next(), Some(0.0));
        assert!(!sound.0.is_playing());
        assert_eq!(sound.0.position(), 2.0);
        sound.0.play();
        assert_eq!(sound.next(), Some(0.1));
    }

    #[test]
    fn clock_shows_minutes_and_tenths() {
        assert_eq!(clock(185.0), "3:05.0");
        assert_eq!(clock(59.99), "0:59.9");
    }
}
