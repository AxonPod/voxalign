//! Saves a tiny model with random weights, to test programs that use voxalign without
//! downloading a real one: `cargo run -p voxalign --example tiny_model -- DIRECTORY`.

use voxalign::model::{
    AlignmentModel, FORMAT_VERSION, ModelMetadata, Wav2Vec2Config, Wav2Vec2ForCtc,
};
use voxalign::{Aligner, Device};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args()
        .nth(1)
        .ok_or("usage: tiny_model DIRECTORY")?;
    Ok(tiny_aligner().model().save(directory)?)
}

/// Its timings are meaningless, but their structure is not.
pub fn tiny_aligner() -> Aligner {
    let vocab: std::collections::BTreeMap<String, u32> = std::iter::once("<blank>".to_string())
        .chain("abcdefghijklmnopqrstuvwxyz'".chars().map(String::from))
        .zip(0..)
        .collect();
    let config = Wav2Vec2Config {
        conv_dim: vec![8; 7],
        conv_kernel: vec![10, 3, 3, 3, 3, 2, 2],
        conv_stride: vec![5, 2, 2, 2, 2, 2, 2],
        conv_bias: true,
        hidden_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        intermediate_size: 64,
        num_conv_pos_embeddings: 16,
        num_conv_pos_embedding_groups: 4,
        layer_norm_eps: 1e-5,
        vocab_size: vocab.len(),
    };
    let device = Device::flex();
    let metadata = ModelMetadata {
        format_version: FORMAT_VERSION,
        architecture: "wav2vec2-ctc".into(),
        config: config.clone(),
        vocab,
        blank_id: 0,
        language: None,
        sample_rate: 16_000,
        source: None,
    };
    Aligner::from_model(AlignmentModel::from_parts(
        Wav2Vec2ForCtc::new(&config, &device),
        metadata,
        device,
    ))
}
