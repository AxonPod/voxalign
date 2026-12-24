//! `voxalign-gui`: a window to try voxalign.

// No console next to the window on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

// Shared with `voxalign-cli`, which uses more of it.
#[allow(dead_code)]
mod hub;
mod job;
mod player;
mod strip;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use eframe::egui::{
    self, Align, CentralPanel, Color32, ComboBox, Layout, Panel, ProgressBar, RichText, TextEdit,
    Ui,
};
use voxalign::align::TimedUnit;
use voxalign::audio::{Audio, decode_file};
use voxalign::{AlignOutput, Element};

use job::{DeviceChoice, Event, Model, Request, Worker};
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
    audio: Arc<Audio>,
    sound: Waveform,
    player: Player,
}

struct App {
    recording: Option<Recording>,
    /// The file that is being read.
    loading: Option<Receiver<Result<Recording, String>>>,
    /// How wide a second of the recording is.
    zoom: f32,
    text: String,
    models: Vec<Model>,
    /// The chosen one of `models`.
    model: usize,
    /// Only for a model of many languages.
    language: String,
    device: DeviceChoice,
    /// Keeps the model in memory.
    worker: Option<Worker>,
    /// What the worker is doing; `None` when it is idle.
    status: Option<Event>,
    result: Option<AlignOutput>,
    /// The `Aligned` elements of `result`, for the strip.
    words: Vec<TimedUnit>,
    error: Option<String>,
}

impl App {
    fn new() -> Self {
        let models = job::models();
        Self {
            recording: None,
            loading: None,
            zoom: strip::ZOOM,
            text: String::new(),
            model: models.iter().position(|m| m.name == "English").unwrap_or(0),
            models,
            language: String::new(),
            device: DeviceChoice::ALL[0],
            worker: None,
            status: None,
            result: None,
            words: Vec::new(),
            error: None,
        }
    }

    /// The recording, text or a setting is another one: forgets the words.
    fn changed(&mut self) {
        self.result = None;
        self.words.clear();
        self.error = None;
    }

    /// Reads a recording in the background, instead of the present one.
    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (sender, receiver) = channel();
        self.recording = None;
        self.changed();
        self.loading = Some(receiver);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let recording = decode_file(&path).map(|audio| {
                let name = path.file_name().unwrap_or_default();
                let audio = Arc::new(audio);
                Recording {
                    name: name.to_string_lossy().into_owned(),
                    sound: Waveform::new(&audio.samples, audio.sample_rate),
                    player: Player::new(audio.clone()),
                    audio,
                }
            });
            // Nobody waits for it when another file was chosen meanwhile.
            let _ = sender.send(recording.map_err(|e| e.to_string()));
            ctx.request_repaint();
        });
    }

    fn language(&self) -> Option<String> {
        let language = self.language.trim();
        let needed = self.models[self.model].language.is_none() && !language.is_empty();
        needed.then(|| language.to_owned())
    }

    fn align(&mut self, ctx: &egui::Context) {
        self.changed();
        let Some(recording) = &self.recording else {
            self.error = Some(match self.loading {
                Some(_) => "Wait until the recording is loaded.".into(),
                None => "Choose a recording.".into(),
            });
            return;
        };
        if self.text.trim().is_empty() {
            self.error = Some("Enter the text of the recording.".into());
            return;
        }
        let request = Request {
            model: self.models[self.model].id.clone(),
            device: self.device,
            audio: recording.audio.clone(),
            text: self.text.clone(),
            language: self.language(),
        };
        self.worker
            .get_or_insert_with(|| Worker::start(ctx.clone()))
            .send(request);
        self.status = Some(Event::Loading);
    }

    /// Takes what the background has finished.
    fn receive(&mut self) {
        let read = self.loading.as_ref().and_then(|l| match l.try_recv() {
            Ok(read) => Some(read),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("Cannot read this file.".into())),
        });
        if let Some(read) = read {
            self.loading = None;
            match read {
                Ok(recording) => {
                    self.recording = Some(recording);
                    self.error = None; // It may say to wait.
                }
                Err(error) => self.error = Some(error),
            }
        }
        while self.status.is_some()
            && let Some(event) = self.worker.as_ref().and_then(Worker::poll)
        {
            match event {
                Event::Done(result) => {
                    self.status = None;
                    match result {
                        Ok(result) => {
                            self.words = words(&result);
                            self.result = Some(result);
                        }
                        Err(error) => {
                            self.error = Some(error);
                            // It may be broken; the next try gets a new one.
                            self.worker = None;
                        }
                    }
                }
                event => self.status = Some(event),
            }
        }
    }

    fn settings_row(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let before = (self.model, self.device);
            let title = |model: &Model| {
                format!("{} ({} MB)", model.name, (model.size as f64 / 1e6).round())
            };
            ui.label("Model");
            ComboBox::from_id_salt("model")
                .width(180.0)
                .height(400.0)
                .selected_text(title(&self.models[self.model]))
                .show_ui(ui, |ui| {
                    for (i, model) in self.models.iter().enumerate() {
                        ui.selectable_value(&mut self.model, i, title(model))
                            .on_hover_text(&model.id);
                    }
                });
            ui.label("Device");
            ComboBox::from_id_salt("device")
                .selected_text(self.device.name())
                .show_ui(ui, |ui| {
                    for &device in DeviceChoice::ALL {
                        ui.selectable_value(&mut self.device, device, device.name());
                    }
                });
            let mut changed = (self.model, self.device) != before;
            if self.models[self.model].language.is_none() {
                ui.label("Language code");
                let field = TextEdit::singleline(&mut self.language)
                    .desired_width(60.0)
                    .hint_text("e.g. en");
                let field = ui.add(field);
                changed |= field.changed();
                field.on_hover_text("Needed for Japanese and Chinese.");
            }
            if changed {
                self.changed();
            }
        });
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

    /// Proposes the name of the recording with another extension.
    fn ask_where_to_save(&self, extension: &str) -> Option<PathBuf> {
        let name = self.recording.as_ref().map_or("", |r| &r.name);
        let name = PathBuf::from(name).with_extension(extension);
        rfd::FileDialog::new()
            .add_filter(extension.to_uppercase(), &[extension])
            .set_file_name(name.to_string_lossy())
            .save_file()
    }

    fn align_row(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            // Large and in the colors of the page.
            let (back, ink) = if ui.visuals().dark_mode {
                (
                    Color32::from_rgb(0x7f, 0xc4, 0xe6),
                    Color32::from_rgb(0x07, 0x20, 0x2c),
                )
            } else {
                (Color32::from_rgb(0x0f, 0x56, 0x73), Color32::WHITE)
            };
            let button = egui::Button::new(RichText::new("Align").size(18.0).color(ink))
                .fill(back)
                .corner_radius(8)
                .min_size([140.0, 44.0].into());
            if ui.add_enabled(self.status.is_none(), button).clicked() {
                self.align(ui.ctx());
            }
            if let Some(status) = &self.status {
                ui.spinner();
                let (label, part) = describe(status);
                ui.label(label);
                if let Some(part) = part {
                    ui.add(ProgressBar::new(part));
                }
            }
            if let Some(result) = &self.result {
                for (label, extension, format) in [
                    ("Save JSON…", "json", json as fn(&AlignOutput) -> String),
                    ("Save TXT…", "txt", txt),
                ] {
                    let button = egui::Button::new(label).min_size([0.0, 36.0].into());
                    if ui.add(button).clicked()
                        && let Some(path) = self.ask_where_to_save(extension)
                        && let Err(error) = std::fs::write(&path, format(result))
                    {
                        self.error = Some(format!("{}: {error}", path.display()));
                    }
                }
            }
        });
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        for warning in self.result.iter().flat_map(warnings) {
            ui.colored_label(ui.visuals().warn_fg_color, warning);
        }
    }
}

/// What the worker is doing, and which part of it is done.
fn describe(status: &Event) -> (String, Option<f32>) {
    let part = |done: f64, total: f64| if total > 0.0 { done / total } else { 0.0 };
    let percent = |part: f64| (100.0 * part) as u32;
    match *status {
        Event::Downloading { done, total } => {
            let part = part(done as f64, total as f64);
            let (percent, size) = (percent(part), (total as f64 / 1e6).round());
            let label = format!("Downloading the model: {percent}% of {size} MB");
            (label, Some(part as f32))
        }
        Event::Aligning { done, total } => {
            let part = part(done as f64, total as f64);
            (format!("Aligning: {}%", percent(part)), Some(part as f32))
        }
        Event::Loading | Event::Done(_) => ("Loading the model…".into(), None),
    }
}

/// The timed words: the `Aligned` elements.
fn words(result: &AlignOutput) -> Vec<TimedUnit> {
    result
        .elements
        .iter()
        .filter_map(|e| match *e {
            Element::Aligned {
                start, end, score, ..
            } => Some(TimedUnit {
                start,
                end,
                text: result.text(e).to_owned(),
                score,
            }),
            Element::Unaligned { .. } => None,
        })
        .collect()
}

/// The times in the format of `voxalign --format json`.
fn json(result: &AlignOutput) -> String {
    let segments = words(result).into_iter().map(
        |w| serde_json::json!({ "start": w.start, "end": w.end, "text": w.text, "score": w.score }),
    );
    let text = result.source.lines().collect::<Vec<_>>().join(" ");
    let json = serde_json::json!({
        "text": text.trim(),
        "segments": segments.collect::<Vec<_>>(),
    });
    format!("{json:#}\n")
}

/// The times in the format of `voxalign --format txt`.
fn txt(result: &AlignOutput) -> String {
    words(result)
        .iter()
        .map(|w| format!("{}-{}: {}\n", w.start, w.end, w.text))
        .collect()
}

fn warnings(result: &AlignOutput) -> Vec<String> {
    let mut warnings = Vec::new();
    if !result.dropped.is_empty() {
        let letters: Vec<String> = result.dropped.iter().map(char::to_string).collect();
        warnings.push(format!(
            "Characters the model cannot spell were skipped: {}",
            letters.join(" ")
        ));
    }
    let unspelled: Vec<&str> = result
        .elements
        .iter()
        .filter(|e| matches!(e, Element::Unaligned { .. }))
        .flat_map(|e| result.text(e).split_whitespace())
        .collect();
    if !unspelled.is_empty() {
        warnings.push(format!(
            "These units have nothing the model can spell (e.g. numbers) and get no own time span: {}",
            unspelled.join(" ")
        ));
    }
    warnings
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.receive();
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()));
        if let Some(path) = dropped
            && self.status.is_none()
        {
            self.open(path, ctx);
        }
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        let idle = self.status.is_none();
        Panel::top("settings").show(ui, |ui| {
            ui.add_enabled_ui(idle, |ui| {
                self.settings_row(ui);
                self.recording_row(ui);
            });
        });
        if let Some(recording) = &mut self.recording {
            Panel::bottom("player").show(ui, |ui| {
                let words = &self.words;
                let now = recording.player.position();
                let (sound, player) = (&recording.sound, &mut recording.player);
                if let Some(time) = strip::show(ui, sound, words, now, self.zoom) {
                    player.seek(time);
                }
                let width = ui.available_width();
                ui.horizontal(|ui| {
                    if let Err(error) = player.button(ui) {
                        self.error = Some(error);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        strip::zoom_buttons(ui, &mut self.zoom, sound.duration, width);
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            player.slider(ui);
                        });
                    });
                });
            });
        }
        Panel::bottom("align").show(ui, |ui| self.align_row(ui));
        CentralPanel::default().show(ui, |ui| {
            let text = TextEdit::multiline(&mut self.text)
                .hint_text("What is said in the recording, word for word");
            let text = egui::ScrollArea::vertical().show(ui, |ui| {
                let size = ui.available_size();
                ui.add_enabled_ui(idle, |ui| ui.add_sized(size, text)).inner
            });
            if text.inner.changed() {
                self.changed();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A WAV file with `seconds` of silence, in the temporary directory. Tests run at the same
    /// time, so each needs a name of its own.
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

    fn app_with_recording(name: &str) -> App {
        let mut app = App::new();
        app.open(wav(name, 1), &Default::default());
        wait(&mut app);
        assert!(app.recording.is_some());
        app
    }

    #[test]
    fn says_what_is_missing() {
        let mut app = App::new();
        app.align(&Default::default());
        assert_eq!(app.error.as_deref(), Some("Choose a recording."));
        let mut app = app_with_recording("voxalign-gui-missing.wav");
        app.text = "  \n".into();
        app.align(&Default::default());
        let missing = "Enter the text of the recording.";
        assert_eq!(app.error.as_deref(), Some(missing));
        assert!(app.status.is_none());
    }

    #[test]
    fn the_loaded_recording_ends_the_wait() {
        let mut app = App::new();
        app.open(wav("voxalign-gui-wait.wav", 1), &Default::default());
        app.align(&Default::default());
        let wait_for_it = "Wait until the recording is loaded.";
        assert_eq!(app.error.as_deref(), Some(wait_for_it));
        wait(&mut app);
        assert!(app.recording.is_some());
        assert_eq!(app.error, None);
    }

    /// The formats of the command-line program.
    #[test]
    fn saves_the_times() {
        let result = AlignOutput {
            source: "Raz, dwa".into(),
            elements: [
                Element::Aligned {
                    source: 0..4,
                    start: 0.5,
                    end: 1.0,
                    score: -0.5,
                },
                Element::Unaligned { source: 4..5 },
                Element::Aligned {
                    source: 5..8,
                    start: 1.25,
                    end: 2.0,
                    score: -0.5,
                },
            ]
            .into(),
            romanized: false,
            dropped: Default::default(),
        };
        assert_eq!(txt(&result), "0.5-1: Raz,\n1.25-2: dwa\n");
        let json: serde_json::Value = serde_json::from_str(&json(&result)).unwrap();
        assert_eq!(json["text"], "Raz, dwa");
        assert_eq!(json["segments"].as_array().unwrap().len(), 2);
        let word = serde_json::json!({ "start": 0.5, "end": 1.0, "text": "Raz,", "score": -0.5 });
        assert_eq!(json["segments"][0], word);
    }

    #[test]
    fn a_change_forgets_the_words() {
        let mut app = app_with_recording("voxalign-gui-change.wav");
        app.result = Some(AlignOutput {
            source: "raz".into(),
            elements: [Element::Aligned {
                source: 0..3,
                start: 0.0,
                end: 1.0,
                score: -0.5,
            }]
            .into(),
            romanized: false,
            dropped: Default::default(),
        });
        app.words = vec![TimedUnit {
            start: 0.0,
            end: 1.0,
            text: "raz".into(),
            score: -0.5,
        }];
        app.changed();
        assert!(app.result.is_none());
        assert!(app.words.is_empty());
    }

    #[test]
    fn the_language_is_only_for_the_multilingual_model() {
        let mut app = App::new();
        app.language = " ja ".into();
        assert_eq!(app.models[app.model].name, "English");
        assert_eq!(app.language(), None);
        app.model = app
            .models
            .iter()
            .position(|m| m.language.is_none())
            .unwrap();
        assert_eq!(app.language().as_deref(), Some("ja"));
        app.language = " ".into();
        assert_eq!(app.language(), None);
    }

    #[test]
    fn a_failed_worker_is_replaced() {
        let mut app = app_with_recording("voxalign-gui-failed.wav");
        app.worker = Some(Worker::with(Default::default(), |_, _| panic!("test")));
        app.text = "raz".into();
        app.align(&Default::default());
        assert!(app.status.is_some());
        let started = Instant::now();
        while app.status.is_some() {
            assert!(started.elapsed() < Duration::from_secs(10));
            app.receive();
        }
        assert!(app.error.is_some());
        assert!(app.worker.is_none());
    }
}
