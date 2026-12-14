//! Downloads the model and aligns, away from the thread that draws the window.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use eframe::egui;
use serde::Deserialize;
use voxalign::audio::Audio;
use voxalign::{AlignOptions, AlignOutput, Aligner, Device};

use crate::hub;

/// A model on Hugging Face.
#[derive(Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    /// `None`: many languages.
    pub language: Option<String>,
    /// In bytes.
    pub size: u64,
}

pub fn models() -> Vec<Model> {
    #[derive(Deserialize)]
    struct List {
        models: Vec<Model>,
    }
    let list: List =
        serde_json::from_str(include_str!("../models.json")).expect("the list is tested");
    list.models
}

/// Where the model runs.
#[derive(Clone, Copy, PartialEq)]
pub enum DeviceChoice {
    #[cfg(feature = "wgpu")]
    Gpu,
    #[cfg(feature = "metal")]
    Metal,
    #[cfg(feature = "cuda")]
    Cuda,
    Cpu,
}

impl DeviceChoice {
    /// Those that are built in; the first is the default.
    pub const ALL: &[Self] = &[
        #[cfg(feature = "wgpu")]
        Self::Gpu,
        #[cfg(feature = "metal")]
        Self::Metal,
        #[cfg(feature = "cuda")]
        Self::Cuda,
        Self::Cpu,
    ];

    pub fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Gpu => "GPU",
            #[cfg(feature = "metal")]
            Self::Metal => "Metal",
            #[cfg(feature = "cuda")]
            Self::Cuda => "CUDA",
            Self::Cpu => "CPU",
        }
    }

    fn open(self) -> Result<Device, String> {
        Ok(match self {
            #[cfg(feature = "wgpu")]
            Self::Gpu => {
                // Burn sets up the GPU only once in a program.
                static GPU: std::sync::OnceLock<Device> = std::sync::OnceLock::new();
                if let Some(gpu) = GPU.get() {
                    return Ok(gpu.clone());
                }
                // One operation per submission, so that the window is drawn in between.
                let gpu = Device::wgpu_options()
                    .tasks_max(1)
                    .init()
                    .map_err(|e| e.to_string())?;
                GPU.get_or_init(|| gpu).clone()
            }
            #[cfg(feature = "metal")]
            Self::Metal => Device::metal(Default::default()),
            #[cfg(feature = "cuda")]
            Self::Cuda => Device::cuda(0),
            Self::Cpu => Device::flex(),
        })
    }
}

/// What to align.
pub struct Request {
    /// Its name on Hugging Face.
    pub model: String,
    pub device: DeviceChoice,
    pub audio: Arc<Audio>,
    pub text: String,
    pub language: Option<String>,
}

pub enum Event {
    /// In bytes.
    Downloading {
        done: u64,
        total: u64,
    },
    Loading,
    /// In windows of the recording.
    Aligning {
        done: usize,
        total: usize,
    },
    Done(Result<AlignOutput, String>),
}

/// Sends an event and wakes the window.
type Emit = Arc<dyn Fn(Event) + Send + Sync>;

/// The background thread. It ends when this is dropped, after the present request.
pub struct Worker {
    requests: Sender<Request>,
    events: Receiver<Event>,
}

impl Worker {
    pub fn start(ctx: egui::Context) -> Self {
        // Kept for the next request, as loading takes a while.
        let mut loaded = None;
        Self::with(ctx, move |request, emit| align(request, &mut loaded, emit))
    }

    /// A thread that answers every request with `run`.
    pub fn with(
        ctx: egui::Context,
        mut run: impl FnMut(Request, &Emit) -> Result<AlignOutput, String> + Send + 'static,
    ) -> Self {
        let (requests, received) = channel();
        let (sender, events) = channel();
        let emit: Emit = Arc::new(move |event| {
            let _ = sender.send(event);
            ctx.request_repaint();
        });
        std::thread::spawn(move || {
            for request in received {
                let result = run(request, &emit);
                emit(Event::Done(result));
            }
        });
        Self { requests, events }
    }

    pub fn send(&self, request: Request) {
        // If the thread has died, `poll` tells.
        let _ = self.requests.send(request);
    }

    /// The next event. The graphics driver can bring the thread down; that is an error too.
    pub fn poll(&self) -> Option<Event> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Event::Done(Err(
                "Aligning failed unexpectedly. Try again, or choose another device.".into(),
            ))),
        }
    }
}

/// A model in the memory of a device.
struct Loaded {
    model: String,
    device: DeviceChoice,
    aligner: Aligner,
}

fn align(
    request: Request,
    loaded: &mut Option<Loaded>,
    emit: &Emit,
) -> Result<AlignOutput, String> {
    let Request { model, device, .. } = request;
    // Another one leaves the memory before the next is loaded.
    let present = loaded
        .take()
        .filter(|l| l.model == model && l.device == device);
    let Loaded { aligner, .. } = loaded.insert(match present {
        Some(present) => present,
        None => {
            let on_download = emit.clone();
            let files = hub::download_model(&model, move |done, total| {
                on_download(Event::Downloading { done, total });
            })?;
            emit(Event::Loading);
            let aligner = Aligner::load_files(files.config, files.weights, &device.open()?)
                .map_err(|e| e.to_string())?;
            Loaded {
                model,
                device,
                aligner,
            }
        }
    });
    let options = AlignOptions {
        language: request.language,
        ..Default::default()
    };
    let Audio {
        samples,
        sample_rate,
    } = &*request.audio;
    let progress = |done, total| emit(Event::Aligning { done, total });
    // The async version tells the progress; this thread has nothing else to do.
    pollster::block_on(aligner.align_async(
        samples,
        *sample_rate,
        &request.text,
        &options,
        progress,
    ))
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Request {
        Request {
            model: "AxonPod/none".into(),
            device: DeviceChoice::Cpu,
            audio: Arc::new(Audio {
                samples: Vec::new(),
                sample_rate: 16_000,
            }),
            text: "raz".into(),
            language: None,
        }
    }

    fn next(worker: &Worker) -> Event {
        std::iter::repeat_with(|| worker.poll())
            .flatten()
            .next()
            .unwrap()
    }

    #[test]
    fn the_list_has_every_model() {
        let models = models();
        assert_eq!(models.len(), 17);
        assert!(
            models
                .iter()
                .any(|m| m.id == "AxonPod/voxalign-xlsr-53-english")
        );
        assert_eq!(models.iter().filter(|m| m.language.is_none()).count(), 1);
    }

    /// Proves something only where there is a GPU.
    #[cfg(feature = "wgpu")]
    #[test]
    fn the_gpu_can_be_opened_again() {
        if DeviceChoice::Gpu.open().is_ok() {
            assert_eq!(DeviceChoice::Gpu.open().err(), None);
        }
    }

    #[test]
    fn events_come_in_order() {
        let worker = Worker::with(Default::default(), |request, emit| {
            emit(Event::Loading);
            Err(request.text)
        });
        worker.send(request());
        assert!(matches!(next(&worker), Event::Loading));
        assert!(matches!(next(&worker), Event::Done(Err(e)) if e == "raz"));
    }

    #[test]
    fn a_thread_that_dies_is_an_error() {
        let worker = Worker::with(Default::default(), |_, _| panic!("out of memory"));
        worker.send(request());
        assert!(matches!(next(&worker), Event::Done(Err(_))));
    }
}
