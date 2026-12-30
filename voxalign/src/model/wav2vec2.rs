//! wav2vec2 for CTC (the "stable layer norm" variant used by MMS), inference only.
//!
//! Field names mirror the Hugging Face checkpoint keys (`wav2vec2.encoder.layers.0...`),
//! so weights load without renaming. The positional convolution is stored with its
//! weight normalization already folded into a plain weight.

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Tensor};

use super::config::Wav2Vec2Config;
use crate::Error;

/// wav2vec2 encoder with a linear CTC head.
#[derive(Module, Debug)]
pub struct Wav2Vec2ForCtc {
    /// Encoder.
    pub wav2vec2: Wav2Vec2Model,
    /// Linear projection to the CTC vocabulary.
    pub lm_head: Linear,
}

/// The wav2vec2 encoder.
#[derive(Module, Debug)]
pub struct Wav2Vec2Model {
    /// Convolutional feature encoder over raw audio.
    pub feature_extractor: FeatureEncoder,
    /// Projection of conv features to the transformer width.
    pub feature_projection: FeatureProjection,
    /// Transformer encoder.
    pub encoder: Encoder,
}

/// Stack of strided 1-D convolutions, each followed by layer norm and GELU.
#[derive(Module, Debug)]
pub struct FeatureEncoder {
    /// Convolution layers.
    pub conv_layers: Vec<ConvLayer>,
}

/// One feature-encoder layer.
#[derive(Module, Debug)]
pub struct ConvLayer {
    /// Convolution.
    pub conv: Conv1d,
    /// Layer norm over channels.
    pub layer_norm: LayerNorm,
}

/// Layer norm + linear projection.
#[derive(Module, Debug)]
pub struct FeatureProjection {
    /// Layer norm over conv channels.
    pub layer_norm: LayerNorm,
    /// Projection to `hidden_size`.
    pub projection: Linear,
}

/// Transformer encoder with pre-layer-norm ("stable layer norm") blocks.
#[derive(Module, Debug)]
pub struct Encoder {
    /// Convolutional positional embedding.
    pub pos_conv_embed: PositionalConvEmbedding,
    /// Final layer norm.
    pub layer_norm: LayerNorm,
    /// Transformer blocks.
    pub layers: Vec<EncoderLayer>,
}

/// Grouped convolution over time, added to the input as positional information.
#[derive(Module, Debug)]
pub struct PositionalConvEmbedding {
    /// Grouped convolution (weight normalization folded in).
    pub conv: Conv1d,
}

/// Pre-norm transformer block.
#[derive(Module, Debug)]
pub struct EncoderLayer {
    /// Self-attention.
    pub attention: Attention,
    /// Norm before attention.
    pub layer_norm: LayerNorm,
    /// Feed-forward network.
    pub feed_forward: FeedForward,
    /// Norm before the feed-forward network.
    pub final_layer_norm: LayerNorm,
}

/// Multi-head self-attention.
#[derive(Module, Debug)]
pub struct Attention {
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Output projection.
    pub out_proj: Linear,
    /// Number of heads.
    pub num_heads: usize,
}

/// Two-layer feed-forward network with GELU.
#[derive(Module, Debug)]
pub struct FeedForward {
    /// Expansion.
    pub intermediate_dense: Linear,
    /// Contraction.
    pub output_dense: Linear,
}

impl Wav2Vec2ForCtc {
    /// Creates a model with uninitialized (lazily random) weights, to be loaded from a store.
    pub fn new(config: &Wav2Vec2Config, device: &Device) -> Self {
        let hidden = config.hidden_size;
        let ln = |d: usize, eps: f64| LayerNormConfig::new(d).with_epsilon(eps).init(device);

        let mut conv_layers = Vec::with_capacity(config.conv_dim.len());
        let mut channels_in = 1;
        for ((&dim, &kernel), &stride) in config
            .conv_dim
            .iter()
            .zip(&config.conv_kernel)
            .zip(&config.conv_stride)
        {
            conv_layers.push(ConvLayer {
                conv: Conv1dConfig::new(channels_in, dim, kernel)
                    .with_stride(stride)
                    .with_bias(config.conv_bias)
                    .init(device),
                // PyTorch nn.LayerNorm default epsilon.
                layer_norm: ln(dim, 1e-5),
            });
            channels_in = dim;
        }
        let conv_out = channels_in;

        let k = config.num_conv_pos_embeddings;
        let pos_conv = Conv1dConfig::new(hidden, hidden, k)
            .with_groups(config.num_conv_pos_embedding_groups)
            .with_padding(PaddingConfig1d::Explicit(k / 2, k / 2))
            .init(device);

        let layers = (0..config.num_hidden_layers)
            .map(|_| EncoderLayer {
                attention: Attention {
                    q_proj: LinearConfig::new(hidden, hidden).init(device),
                    k_proj: LinearConfig::new(hidden, hidden).init(device),
                    v_proj: LinearConfig::new(hidden, hidden).init(device),
                    out_proj: LinearConfig::new(hidden, hidden).init(device),
                    num_heads: config.num_attention_heads,
                },
                layer_norm: ln(hidden, config.layer_norm_eps),
                feed_forward: FeedForward {
                    intermediate_dense: LinearConfig::new(hidden, config.intermediate_size)
                        .init(device),
                    output_dense: LinearConfig::new(config.intermediate_size, hidden).init(device),
                },
                final_layer_norm: ln(hidden, config.layer_norm_eps),
            })
            .collect();

        Self {
            wav2vec2: Wav2Vec2Model {
                feature_extractor: FeatureEncoder { conv_layers },
                feature_projection: FeatureProjection {
                    layer_norm: ln(conv_out, config.layer_norm_eps),
                    projection: LinearConfig::new(conv_out, hidden).init(device),
                },
                encoder: Encoder {
                    pos_conv_embed: PositionalConvEmbedding { conv: pos_conv },
                    layer_norm: ln(hidden, config.layer_norm_eps),
                    layers,
                },
            },
            lm_head: LinearConfig::new(hidden, config.vocab_size).init(device),
        }
    }

    /// Raw audio `[batch, samples]` → CTC logits `[batch, frames, vocab]`.
    pub fn forward(&self, samples: Tensor<2>) -> Tensor<3> {
        let hidden = self.wav2vec2.forward(samples);
        self.lm_head.forward(hidden)
    }

    /// Like [`forward`](Self::forward), with the same result, but the convolutional feature encoder
    /// runs on pieces of the audio (see [`Pieces`]); `frames` is the number of output frames.
    pub fn forward_in_pieces(
        &self,
        samples: Tensor<2>,
        frames: usize,
        pieces: Pieces,
    ) -> Tensor<3> {
        let model = &self.wav2vec2;
        let features =
            model
                .feature_extractor
                .forward_in_pieces(samples.unsqueeze_dim(1), frames, pieces);
        let hidden = model.feature_projection.forward(features.swap_dims(1, 2));
        self.lm_head.forward(model.encoder.forward(hidden))
    }

    /// Like [`forward`](Self::forward), with the same operations and result, but waits for the
    /// device after every stage and then calls `trace` with its name ("convolution 1/7",
    /// "projection", "positional convolution", "layer 1/24 attention", "layer 1/24
    /// feed-forward", …, "encoder norm", "output"): a device that fails shows at which stage.
    /// Much slower.
    pub async fn forward_traced(
        &self,
        samples: Tensor<2>,
        trace: &mut dyn FnMut(&str),
    ) -> Result<Tensor<3>, Error> {
        self.forward_synced(samples, 1, trace).await
    }

    /// Like [`forward`](Self::forward), with the same operations and result, but waits for the
    /// device after every `every` stages (counted over the whole pass, see
    /// [`forward_traced`](Self::forward_traced) for the stages) and after the last one, and
    /// reports each stage it waited for to `trace`. `every` 0 is taken as 1.
    pub async fn forward_synced(
        &self,
        samples: Tensor<2>,
        every: usize,
        trace: &mut dyn FnMut(&str),
    ) -> Result<Tensor<3>, Error> {
        self.forward_synced_in_pieces(samples, None, every, trace)
            .await
    }

    /// [`forward_synced`](Self::forward_synced) with the feature encoder on pieces of the audio
    /// (see [`forward_in_pieces`](Self::forward_in_pieces)): `pieces` is `(frames, pieces)`. Each
    /// piece is one stage, "convolutions 1/n", instead of the seven convolutions.
    pub async fn forward_synced_in_pieces(
        &self,
        samples: Tensor<2>,
        pieces: Option<(usize, Pieces)>,
        every: usize,
        trace: &mut dyn FnMut(&str),
    ) -> Result<Tensor<3>, Error> {
        let mut sync = Sync {
            every: every.max(1),
            stage: 0,
            trace,
        };
        let model = &self.wav2vec2;
        let x = match pieces {
            None => {
                let convolutions = model.feature_extractor.conv_layers.len();
                let mut x = samples.unsqueeze_dim(1);
                for (i, layer) in model.feature_extractor.conv_layers.iter().enumerate() {
                    x = layer.conv.forward(x);
                    x = layer.layer_norm.forward(x.swap_dims(1, 2)).swap_dims(1, 2);
                    x = gelu(x);
                    sync.stage(&x, &format!("convolution {}/{convolutions}", i + 1))
                        .await?;
                }
                x
            }
            Some((frames, pieces)) => {
                let input = samples.unsqueeze_dim(1);
                let ranges = pieces.ranges(frames);
                let count = ranges.len();
                let mut parts = Vec::with_capacity(count);
                for (i, range) in ranges.into_iter().enumerate() {
                    let part = model.feature_extractor.forward(input.clone().narrow(
                        2,
                        range.start,
                        range.len(),
                    ));
                    sync.stage(&part, &format!("convolutions {}/{count}", i + 1))
                        .await?;
                    parts.push(part);
                }
                Tensor::cat(parts, 2)
            }
        };
        let hidden = model.feature_projection.forward(x.swap_dims(1, 2));
        sync.stage(&hidden, "projection").await?;
        let encoder = &model.encoder;
        let mut x = hidden.clone() + encoder.pos_conv_embed.forward(hidden);
        sync.stage(&x, "positional convolution").await?;
        let layers = encoder.layers.len();
        for (i, layer) in encoder.layers.iter().enumerate() {
            x = x.clone() + layer.attention.forward(layer.layer_norm.forward(x));
            sync.stage(&x, &format!("layer {}/{layers} attention", i + 1))
                .await?;
            x = x.clone()
                + layer
                    .feed_forward
                    .forward(layer.final_layer_norm.forward(x));
            sync.stage(&x, &format!("layer {}/{layers} feed-forward", i + 1))
                .await?;
        }
        let x = encoder.layer_norm.forward(x);
        sync.stage(&x, "encoder norm").await?;
        let logits = self.lm_head.forward(x);
        // The last stage is always waited for.
        settle(&logits, "output", sync.trace).await?;
        Ok(logits)
    }
}

/// Counts the stages of a forward pass and waits for the device after every `every`th.
struct Sync<'a> {
    every: usize,
    stage: usize,
    trace: &'a mut dyn FnMut(&str),
}

impl Sync<'_> {
    async fn stage(&mut self, x: &Tensor<3>, name: &str) -> Result<(), Error> {
        self.stage += 1;
        if self.stage.is_multiple_of(self.every) {
            settle(x, name, self.trace).await?;
        }
        Ok(())
    }
}

/// Waits until the device has computed `x` (by reading one value of it), then reports `stage`.
async fn settle(x: &Tensor<3>, stage: &str, trace: &mut dyn FnMut(&str)) -> Result<(), Error> {
    // The sum makes a tensor of its own: a narrowed view can start at an offset that WebGPU
    // cannot map for reading (with fusion, "the staging buffer could not be mapped").
    x.clone()
        .narrow(0, 0, 1)
        .narrow(1, 0, 1)
        .narrow(2, 0, 1)
        .sum()
        .into_data_async()
        .await
        .map_err(|e| Error::Model(format!("{stage}: {e}")))?;
    trace(stage);
    Ok(())
}

impl Wav2Vec2Model {
    /// Raw audio `[batch, samples]` → hidden states `[batch, frames, hidden]`.
    pub fn forward(&self, samples: Tensor<2>) -> Tensor<3> {
        let features = self.feature_extractor.forward(samples.unsqueeze_dim(1));
        let hidden = self.feature_projection.forward(features.swap_dims(1, 2));
        self.encoder.forward(hidden)
    }
}

/// How to cut the audio of a window for the convolutional feature encoder: every output frame
/// depends only on `field` samples starting at a multiple of `stride` (the convolutions have no
/// padding and the layer norms work per frame), so pieces of `frames` output frames, each with
/// the samples they need, give exactly the frames of the whole window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pieces {
    /// Output frames per piece (at least 1).
    pub frames: usize,
    /// Samples per output frame (320 for wav2vec2).
    pub stride: usize,
    /// Samples one output frame depends on (400 for wav2vec2).
    pub field: usize,
}

impl Pieces {
    /// The ranges of samples for `total` output frames: `(first frame, samples)` per piece.
    fn ranges(&self, total: usize) -> Vec<std::ops::Range<usize>> {
        let frames = self.frames.max(1);
        (0..total)
            .step_by(frames)
            .map(|a| {
                let b = (a + frames).min(total);
                a * self.stride..(b - 1) * self.stride + self.field
            })
            .collect()
    }
}

impl FeatureEncoder {
    /// `[batch, 1, samples]` → `[batch, channels, frames]`.
    pub fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for layer in &self.conv_layers {
            x = layer.conv.forward(x);
            x = layer.layer_norm.forward(x.swap_dims(1, 2)).swap_dims(1, 2);
            x = gelu(x);
        }
        x
    }

    /// Like [`forward`](Self::forward), with the same result, but on pieces of the audio (see
    /// [`Pieces`]) joined in time: no operation works on the whole window at once, which lowers
    /// the peak of memory on a GPU. `frames` is the number of output frames of the whole input.
    pub fn forward_in_pieces(&self, x: Tensor<3>, frames: usize, pieces: Pieces) -> Tensor<3> {
        let parts: Vec<Tensor<3>> = pieces
            .ranges(frames)
            .into_iter()
            .map(|range| self.forward(x.clone().narrow(2, range.start, range.len())))
            .collect();
        Tensor::cat(parts, 2)
    }
}

impl FeatureProjection {
    /// `[batch, frames, channels]` → `[batch, frames, hidden]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.projection.forward(self.layer_norm.forward(x))
    }
}

impl PositionalConvEmbedding {
    /// `[batch, frames, hidden]` → positional embedding of the same shape.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, frames, _] = x.dims();
        let y = self.conv.forward(x.swap_dims(1, 2));
        // An even kernel with padding k/2 yields one extra frame; drop it (SamePad).
        let y = y.narrow(2, 0, frames);
        gelu(y).swap_dims(1, 2)
    }
}

impl Encoder {
    /// `[batch, frames, hidden]` → `[batch, frames, hidden]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mut x = x.clone() + self.pos_conv_embed.forward(x);
        for layer in &self.layers {
            x = layer.forward(x);
        }
        self.layer_norm.forward(x)
    }
}

impl EncoderLayer {
    /// Pre-norm attention and feed-forward blocks with residuals.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = x.clone() + self.attention.forward(self.layer_norm.forward(x));
        x.clone() + self.feed_forward.forward(self.final_layer_norm.forward(x))
    }
}

impl Attention {
    /// Unmasked scaled dot-product self-attention.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, frames, hidden] = x.dims();
        let head_dim = hidden / self.num_heads;
        let split = |t: Tensor<3>| {
            t.reshape([batch, frames, self.num_heads, head_dim])
                .swap_dims(1, 2)
        };
        let q = split(self.q_proj.forward(x.clone())).mul_scalar((head_dim as f64).powf(-0.5));
        let k = split(self.k_proj.forward(x.clone()));
        let v = split(self.v_proj.forward(x));
        let weights = softmax(q.matmul(k.swap_dims(2, 3)), 3);
        let out = weights
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, frames, hidden]);
        self.out_proj.forward(out)
    }
}

impl FeedForward {
    /// Linear → GELU → linear.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.output_dense
            .forward(gelu(self.intermediate_dense.forward(x)))
    }
}
