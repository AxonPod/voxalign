//! Model configuration and metadata stored next to the weights.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Architecture hyper-parameters of a wav2vec2 CTC model (the subset of the Hugging Face
/// `config.json` that inference needs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Wav2Vec2Config {
    /// Output channels of each feature-encoder convolution.
    pub conv_dim: Vec<usize>,
    /// Kernel size of each feature-encoder convolution.
    pub conv_kernel: Vec<usize>,
    /// Stride of each feature-encoder convolution.
    pub conv_stride: Vec<usize>,
    /// Whether the feature-encoder convolutions have a bias.
    pub conv_bias: bool,
    /// Transformer width.
    pub hidden_size: usize,
    /// Number of transformer layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Feed-forward width.
    pub intermediate_size: usize,
    /// Kernel size of the convolutional positional embedding.
    pub num_conv_pos_embeddings: usize,
    /// Groups of the convolutional positional embedding.
    pub num_conv_pos_embedding_groups: usize,
    /// Epsilon of the transformer layer norms.
    pub layer_norm_eps: f64,
    /// Number of output classes (CTC vocabulary, without `<star>`).
    pub vocab_size: usize,
}

impl Wav2Vec2Config {
    /// Number of audio samples per output frame (product of conv strides; 320 for wav2vec2).
    pub fn inputs_to_logits_ratio(&self) -> usize {
        self.conv_stride.iter().product()
    }

    /// Number of input samples that one output frame depends on (400 for wav2vec2).
    pub fn receptive_field(&self) -> usize {
        let mut field = 1;
        let mut stride = 1;
        for (&k, &s) in self.conv_kernel.iter().zip(&self.conv_stride) {
            field += (k - 1) * stride;
            stride *= s;
        }
        field
    }

    /// Number of output frames for `num_samples` input samples.
    pub fn num_frames(&self, num_samples: usize) -> usize {
        self.conv_kernel
            .iter()
            .zip(&self.conv_stride)
            .fold(
                num_samples,
                |len, (&k, &s)| {
                    if len < k { 0 } else { (len - k) / s + 1 }
                },
            )
    }

    /// Checks internal consistency.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.conv_dim.len();
        if n == 0 || self.conv_kernel.len() != n || self.conv_stride.len() != n {
            return Err(
                "conv_dim, conv_kernel and conv_stride must be non-empty and of equal length"
                    .into(),
            );
        }
        if self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err("hidden_size must be divisible by num_attention_heads".into());
        }
        if self.num_conv_pos_embedding_groups == 0
            || !self
                .hidden_size
                .is_multiple_of(self.num_conv_pos_embedding_groups)
        {
            return Err("hidden_size must be divisible by num_conv_pos_embedding_groups".into());
        }
        Ok(())
    }
}

/// Current version of the on-disk model format.
pub const FORMAT_VERSION: u32 = 1;

/// File name of the metadata inside a model directory.
pub const METADATA_FILE: &str = "voxalign.json";
/// File name of the weights inside a model directory.
pub const WEIGHTS_FILE: &str = "model.bpk";

/// Contents of `voxalign.json` in a converted model directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// On-disk format version ([`FORMAT_VERSION`]).
    pub format_version: u32,
    /// Architecture identifier; currently always `"wav2vec2-ctc"`.
    pub architecture: String,
    /// Model hyper-parameters.
    pub config: Wav2Vec2Config,
    /// Token → class id (lower-cased, as ctc-forced-aligner does).
    pub vocab: BTreeMap<String, u32>,
    /// CTC blank class id.
    pub blank_id: u32,
    /// Language of a single-language model as an ISO 639-3 code (e.g. `pol`); `None` for
    /// multilingual models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Audio sample rate the model expects.
    pub sample_rate: u32,
    /// Where the weights came from.
    #[serde(default)]
    pub source: Option<ModelSource>,
}

/// Provenance of converted weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSource {
    /// Hugging Face repo id or local path that was converted.
    pub origin: String,
    /// Revision (commit) if known.
    #[serde(default)]
    pub revision: Option<String>,
    /// License of the weights if known (e.g. `cc-by-nc-4.0`).
    #[serde(default)]
    pub license: Option<String>,
}

impl ModelMetadata {
    /// Id of the `<star>` wildcard class, appended after the model's own vocabulary.
    pub fn star_id(&self) -> u32 {
        self.config.vocab_size as u32
    }

    /// Duration of one emission frame in milliseconds.
    pub fn stride_ms(&self) -> f64 {
        self.config.inputs_to_logits_ratio() as f64 * 1000.0 / f64::from(self.sample_rate)
    }
}
