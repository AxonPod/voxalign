//! `voxalign-gui`: a window to try voxalign.

// No console next to the window on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod player;
mod strip;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use eframe::egui::{self, CentralPanel, Panel, TextEdit, Ui};
use voxalign::audio::decode_file;

use player::Player;
use strip::Waveform;

const EXTENSIONS: [&str; 13] = [
    "wav", "flac", "mp3", "ogg", "m4a", "aac", "aiff", "aif", "caf", "mkv", "mka", "mp4", "mov",
];

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 620.0])
            .with_min_inner_size([640.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native("voxalign", options, Box::new(|_| Ok(Box::new(App::new()))))
}

struct Recording {
    name: String,
    sound: Waveform,
    player: Player,
}

struct App {
    recording: Option<Recording>,
    /// The file that is being read.
    loading: Option<Receiver<Result<Recording, String>>>,
    text: String,
    error: Option<String>,
}

impl App {
    fn new() -> Self {
        Self {
            recording: None,
            loading: None,
            text: String::new(),
            error: None,
        }
    }

    /// Reads a recording in the background, instead of the present one.
    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (sender, receiver) = channel();
        self.recording = None;
        self.error = None;
        self.loading = Some(receiver);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let recording = decode_file(&path).map(|audio| {
                let name = path.file_name().unwrap_or_default();
                let name = name.to_string_lossy().into_owned();
                let sound = Waveform::new(&audio.samples, audio.sample_rate);
                let player = Player::new(Arc::new(audio));
                Recording {
                    name,
                    sound,
                    player,
                }
            });
            // Nobody waits for it when another file was chosen meanwhile.
            let _ = sender.send(recording.map_err(|e| e.to_string()));
            ctx.request_repaint();
        });
    }

    /// Takes what the background has finished.
    fn receive(&mut self) {
        let Some(loading) = &self.loading else {
            return;
        };
        match loading.try_recv() {
            Ok(Ok(recording)) => self.recording = Some(recording),
            Ok(Err(error)) => self.error = Some(error),
            Err(TryRecvError::Disconnected) => self.error = Some("Cannot read this file.".into()),
            Err(TryRecvError::Empty) => return,
        }
        self.loading = None;
    }

    fn recording_row(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label("Recording");
            if ui.button("Choose file…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Audio", &EXTENSIONS)
                    .pick_file()
            {
                self.open(path, ui.ctx());
            }
            if self.loading.is_some() {
                ui.spinner();
            } else if let Some(recording) = &self.recording {
                ui.label(&recording.name);
            } else {
                ui.weak("or drop it on this window");
            }
        });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.receive();
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()));
        if let Some(path) = dropped {
            self.open(path, ctx);
        }
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        Panel::top("settings").show(ui, |ui| self.recording_row(ui));
        if let Some(recording) = &mut self.recording {
            Panel::bottom("player").show(ui, |ui| {
                let now = recording.player.position();
                if let Some(time) = strip::show(ui, &recording.sound, &[], now) {
                    recording.player.seek(time);
                }
                if let Err(error) = recording.player.ui(ui) {
                    self.error = Some(error);
                }
            });
        }
        Panel::bottom("status").show(ui, |ui| {
            if let Some(error) = &self.error {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
        });
        CentralPanel::default().show(ui, |ui| {
            let text = TextEdit::multiline(&mut self.text)
                .hint_text("What is said in the recording, word for word");
            egui::ScrollArea::vertical().show(ui, |ui| ui.add_sized(ui.available_size(), text));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A WAV file with `seconds` of silence, in the temporary directory.
    fn wav(name: &str, seconds: u32) -> PathBuf {
        const RATE: u32 = 16_000;
        let size = seconds * RATE * 2;
        let mut file = Vec::new();
        file.extend(b"RIFF");
        file.extend((36 + size).to_le_bytes());
        file.extend(b"WAVEfmt ");
        file.extend(16u32.to_le_bytes());
        file.extend(1u16.to_le_bytes()); // PCM
        file.extend(1u16.to_le_bytes()); // mono
        file.extend(RATE.to_le_bytes());
        file.extend((RATE * 2).to_le_bytes());
        file.extend(2u16.to_le_bytes());
        file.extend(16u16.to_le_bytes());
        file.extend(b"data");
        file.extend(size.to_le_bytes());
        file.resize(file.len() + size as usize, 0);
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, file).unwrap();
        path
    }

    /// Until nothing is loading.
    fn wait(app: &mut App) {
        let started = Instant::now();
        while app.loading.is_some() {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(5));
            app.receive();
        }
    }

    #[test]
    fn reads_a_recording() {
        let mut app = App::new();
        app.open(wav("voxalign-gui-one.wav", 1), &Default::default());
        wait(&mut app);
        let recording = app.recording.unwrap();
        assert_eq!(recording.name, "voxalign-gui-one.wav");
        assert_eq!(recording.sound.duration, 1.0);
    }

    #[test]
    fn a_file_that_is_not_audio_is_an_error() {
        let path = std::env::temp_dir().join("voxalign-gui-broken.wav");
        std::fs::write(&path, "not audio").unwrap();
        let mut app = App::new();
        app.open(path, &Default::default());
        wait(&mut app);
        assert!(app.recording.is_none());
        assert!(app.error.is_some());
    }

    #[test]
    fn the_last_chosen_file_wins() {
        let mut app = App::new();
        app.open(wav("voxalign-gui-long.wav", 600), &Default::default());
        app.open(wav("voxalign-gui-short.wav", 1), &Default::default());
        wait(&mut app);
        assert_eq!(app.recording.unwrap().name, "voxalign-gui-short.wav");
    }
}
