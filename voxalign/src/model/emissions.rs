//! CTC emissions over audio of any length, computed in overlapping windows
//! (port of `generate_emissions` from ctc-forced-aligner).

use burn::tensor::activation::log_softmax;
use burn::tensor::{DType, Tensor, TensorData};

use super::{AlignmentModel, Pieces};
use crate::Error;
use crate::align::EmissionsView;

/// How audio is cut into windows for the model.
#[derive(Debug, Clone, PartialEq)]
pub struct EmissionOptions {
    /// Window length in seconds (default 10). Longer windows are slightly faster, but keep a
    /// GPU busy for longer at a time, which can make the screen stutter.
    pub window_s: f64,
    /// Extra context on each side of a window, in seconds (default 2). Frames computed
    /// from the context are discarded; it only gives the model surrounding audio.
    pub context_s: f64,
    /// Windows per forward pass (default 1). More windows at once have the same drawback.
    pub batch_size: usize,
    /// Wait for the device after every this many stages of the model (default 0: never; see
    /// [`Wav2Vec2ForCtc::forward_synced`](super::Wav2Vec2ForCtc::forward_synced)). Without
    /// waiting the whole forward pass is queued at once, which made Safari on an iPhone lose
    /// the GPU device; waiting keeps each piece of GPU work short and frees its buffers.
    pub sync_every: usize,
    /// Run the convolutional feature encoder on pieces of this many seconds of a window instead
    /// of the whole window at once (default 0: whole). The result is the same (see
    /// [`Pieces`](super::Pieces)); the largest operations, and with them the peak of GPU memory,
    /// get smaller.
    pub conv_chunk_s: f64,
}

impl Default for EmissionOptions {
    fn default() -> Self {
        Self {
            window_s: 10.0,
            context_s: 2.0,
            batch_size: 1,
            sync_every: 0,
            conv_chunk_s: 0.0,
        }
    }
}

/// Per-frame log-probabilities `[frames, vocab + 1]`; the last column is the `<star>`
/// wildcard with log-probability 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Emissions {
    data: Vec<f32>,
    num_classes: usize,
    stride_ms: f64,
}

impl Emissions {
    /// Wraps a row-major `[frames, num_classes]` buffer.
    pub fn new(data: Vec<f32>, num_classes: usize, stride_ms: f64) -> Result<Self, Error> {
        EmissionsView::new(&data, num_classes)?;
        Ok(Self {
            data,
            num_classes,
            stride_ms,
        })
    }

    /// Borrowed view for the aligner.
    pub fn view(&self) -> EmissionsView<'_> {
        EmissionsView::new(&self.data, self.num_classes).expect("validated in constructor")
    }

    /// Number of frames.
    pub fn num_frames(&self) -> usize {
        self.data.len() / self.num_classes
    }

    /// Number of classes including `<star>`.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Frame duration in milliseconds.
    pub fn stride_ms(&self) -> f64 {
        self.stride_ms
    }

    /// The flat buffer.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }
}

/// Audio cut into windows of equal length.
struct Windows {
    chunks: Vec<Vec<f32>>,
    /// Frames of context at the start of each window, and frames to keep after it.
    context_frames: usize,
    window_frames: usize,
    /// Frames at the end of the last window that only cover zero padding.
    padding_frames: usize,
}

impl AlignmentModel {
    /// Computes emissions for 16 kHz mono `samples` in [-1, 1].
    pub fn emissions(
        &self,
        samples: &[f32],
        options: &EmissionOptions,
    ) -> Result<Emissions, Error> {
        let windows = self.cut(samples, options)?;
        let mut log_probs = Vec::new();
        for batch in windows.chunks.chunks(options.batch_size.max(1)) {
            let logits = self.forward(batch, options);
            let data = self.log_probs(logits, &windows).try_into_data();
            log_probs.extend(self.finite(values(data)?)?);
        }
        self.join(log_probs, &windows)
    }

    /// Like [`emissions`](Self::emissions), but does not block while it waits for the device,
    /// which a browser does not allow. `progress` receives the number of finished windows
    /// and of all windows: first `(0, total)`, then after each forward pass.
    pub async fn emissions_async(
        &self,
        samples: &[f32],
        options: &EmissionOptions,
        progress: impl FnMut(usize, usize),
    ) -> Result<Emissions, Error> {
        self.emissions_async_inner(samples, options, progress, None)
            .await
    }

    /// Like [`emissions_async`](Self::emissions_async), but every forward pass waits for the
    /// device after each stage of the model and reports it to `trace` (see
    /// [`Wav2Vec2ForCtc::forward_traced`](super::Wav2Vec2ForCtc::forward_traced)). Much slower;
    /// to find where a device fails.
    pub async fn emissions_async_traced(
        &self,
        samples: &[f32],
        options: &EmissionOptions,
        progress: impl FnMut(usize, usize),
        mut trace: impl FnMut(&str),
    ) -> Result<Emissions, Error> {
        self.emissions_async_inner(samples, options, progress, Some(&mut trace))
            .await
    }

    async fn emissions_async_inner(
        &self,
        samples: &[f32],
        options: &EmissionOptions,
        mut progress: impl FnMut(usize, usize),
        mut trace: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Emissions, Error> {
        let windows = self.cut(samples, options)?;
        let total = windows.chunks.len();
        let mut done = 0;
        progress(done, total);
        let mut log_probs = Vec::new();
        for batch in windows.chunks.chunks(options.batch_size.max(1)) {
            // A trace needs the device waited for; without one, only if asked for.
            let every = match trace {
                Some(_) => options.sync_every.max(1),
                None => options.sync_every,
            };
            let pieces = self.pieces(batch, options);
            let logits = match (every, trace.as_deref_mut()) {
                (0, _) => self.forward(batch, options),
                (every, Some(trace)) => {
                    self.model
                        .forward_synced_in_pieces(self.input(batch), pieces, every, trace)
                        .await?
                }
                (every, None) => {
                    self.model
                        .forward_synced_in_pieces(self.input(batch), pieces, every, &mut |_| {})
                        .await?
                }
            };
            let data = self.log_probs(logits, &windows).into_data_async().await;
            log_probs.extend(self.finite(values(data)?)?);
            done += batch.len();
            progress(done, total);
        }
        self.join(log_probs, &windows)
    }

    /// Cuts audio into windows, each with extra context on both sides.
    fn cut(&self, samples: &[f32], options: &EmissionOptions) -> Result<Windows, Error> {
        let config = &self.metadata.config;
        let rate = f64::from(self.metadata.sample_rate);
        let ratio = config.inputs_to_logits_ratio();
        let window = (options.window_s * rate) as usize;
        let mut context = (options.context_s * rate) as usize;
        if window == 0 || !window.is_multiple_of(ratio) || !context.is_multiple_of(ratio) {
            return Err(Error::InvalidOptions(format!(
                "window and context must be positive multiples of the model stride ({} s)",
                ratio as f64 / rate
            )));
        }

        let mut extension = 0;
        let chunk_len;
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        if samples.len() < window {
            context = 0;
            chunk_len = samples.len();
            chunks.push(samples.to_vec());
        } else {
            extension = samples.len().div_ceil(window) * window - samples.len();
            let mut padded = vec![0.0f32; context];
            padded.extend_from_slice(samples);
            padded.resize(padded.len() + context + extension, 0.0);
            chunk_len = window + 2 * context;
            let count = (samples.len() + extension) / window;
            chunks.extend((0..count).map(|i| padded[i * window..i * window + chunk_len].to_vec()));
        }
        if config.num_frames(chunk_len) == 0 {
            return Err(Error::InvalidOptions(format!(
                "audio too short: {} samples",
                samples.len()
            )));
        }
        Ok(Windows {
            chunks,
            context_frames: context / ratio,
            window_frames: window / ratio,
            padding_frames: extension / ratio,
        })
    }

    /// One forward pass: `[windows, frames, vocab]` without the context.
    /// The model's input for a batch of windows, in the dtype of the weights (f16 when loaded
    /// with `Precision::Stored`), taken from a matrix that is never quantized.
    /// The model on a batch of windows, its feature encoder on pieces if the options ask for it.
    fn forward(&self, batch: &[Vec<f32>], options: &EmissionOptions) -> Tensor<3> {
        match self.pieces(batch, options) {
            Some((frames, pieces)) => {
                self.model
                    .forward_in_pieces(self.input(batch), frames, pieces)
            }
            None => self.model.forward(self.input(batch)),
        }
    }

    /// The pieces for the feature encoder (see [`EmissionOptions::conv_chunk_s`]) with the
    /// number of output frames of a window, or `None` for the whole window.
    fn pieces(&self, batch: &[Vec<f32>], options: &EmissionOptions) -> Option<(usize, Pieces)> {
        if options.conv_chunk_s <= 0.0 {
            return None;
        }
        let config = &self.metadata.config;
        let stride = config.inputs_to_logits_ratio();
        let rate = f64::from(self.metadata.sample_rate);
        let frames = ((options.conv_chunk_s * rate / stride as f64).round() as usize).max(1);
        Some((
            config.num_frames(batch[0].len()),
            Pieces {
                frames,
                stride,
                field: config.receptive_field(),
            },
        ))
    }

    fn input(&self, batch: &[Vec<f32>]) -> Tensor<2> {
        let shape = [batch.len(), batch[0].len()];
        let input = Tensor::<2>::from_data(TensorData::new(batch.concat(), shape), &self.device);
        input.cast(self.model.lm_head.weight.val().dtype())
    }

    /// Log-probabilities `[windows, frames, vocab]` without the context, in f32.
    fn log_probs(&self, logits: Tensor<3>, windows: &Windows) -> Tensor<3> {
        let mut logits = logits.cast(DType::F32);
        if windows.context_frames > 0 {
            logits = logits.narrow(1, windows.context_frames, windows.window_frames);
        }
        log_softmax(logits, 2)
    }

    /// The log-probabilities if all are finite. 16-bit computation can overflow (the residual
    /// stream of the model is never normalised, and a variance or an attention score can exceed
    /// 65504); that is an error, not alignments of garbage.
    fn finite(&self, log_probs: Vec<f32>) -> Result<Vec<f32>, Error> {
        if self.model.lm_head.weight.val().dtype() != DType::F32
            && !log_probs.iter().all(|p| p.is_finite())
        {
            return Err(Error::Model(
                "16-bit computation overflowed; load the model with Precision::F32".into(),
            ));
        }
        Ok(log_probs)
    }

    /// Joins the windows and adds the `<star>` column.
    fn join(&self, log_probs: Vec<f32>, windows: &Windows) -> Result<Emissions, Error> {
        let vocab = self.metadata.config.vocab_size;
        let mut frames = log_probs.len() / vocab;
        // Drop frames that only cover the zero padding of the last window. (The reference
        // drops nothing at all when the padding is shorter than one frame, by accident of
        // `x[:-0]` being empty; we keep the frames instead.)
        frames -= windows.padding_frames.min(frames);

        let mut data = Vec::with_capacity(frames * (vocab + 1));
        for row in log_probs.chunks_exact(vocab).take(frames) {
            data.extend_from_slice(row);
            data.push(0.0); // <star>
        }
        Emissions::new(data, vocab + 1, self.metadata.stride_ms())
    }
}

fn values(data: Result<TensorData, impl std::fmt::Debug>) -> Result<Vec<f32>, Error> {
    let error = |e: &dyn std::fmt::Debug| Error::Model(format!("reading emissions: {e:?}"));
    data.map_err(|e| error(&e))?
        .try_to_vec::<f32>()
        .map_err(|e| error(&e))
}
