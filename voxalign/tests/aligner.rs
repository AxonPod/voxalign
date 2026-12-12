//! The public API end to end on a tiny wav2vec2 with random weights: no downloads, so it
//! runs everywhere. Timings are meaningless here, but their structure is not.
#![cfg(feature = "flex")]

use voxalign::model::{
    AlignmentModel, FORMAT_VERSION, ModelMetadata, WEIGHTS_FILE, Wav2Vec2Config, Wav2Vec2ForCtc,
};
use voxalign::{AlignError, AlignOptions, Aligner, Device, Error};

fn tiny_aligner() -> Aligner {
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

fn noise(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| ((i * 7919) % 2003) as f32 / 2003.0 - 0.5)
        .collect()
}

#[test]
fn can_be_shared_between_threads() {
    fn check<T: Send + Sync>() {}
    check::<Aligner>();
}

#[test]
fn every_word_is_timed_in_order_at_any_sample_rate() {
    let aligner = tiny_aligner();
    let options = AlignOptions::for_language("pol");
    for rate in [16_000u32, 44_100] {
        let out = aligner
            .align(
                &noise(3 * rate as usize),
                rate,
                "Zażółć gęślą\njaźń, 7 razy!",
                &options,
            )
            .unwrap();
        assert_eq!(out.text, "Zażółć gęślą jaźń, 7 razy!");
        let words: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(words, ["Zażółć", "gęślą", "jaźń,", "7", "razy!"]);
        assert!(out.romanized);
        assert_eq!(out.unspelled, [3]);
        for pair in out.segments.windows(2) {
            assert!(pair[0].end <= pair[1].start, "{pair:?}");
        }
        assert!(
            out.segments
                .iter()
                .all(|s| s.start <= s.end && s.end <= 3.0)
        );
    }
}

#[test]
fn several_windows_cover_long_audio() {
    let aligner = tiny_aligner();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    options.emissions.batch_size = 2;
    let samples = noise(5 * 16_000 + 100);
    let emissions = aligner
        .model()
        .emissions(&samples, &options.emissions)
        .unwrap();
    assert_eq!(emissions.num_frames(), 251);
    let out = aligner
        .align(&samples, 16_000, "ala ma kota", &options)
        .unwrap();
    assert_eq!(out.segments.len(), 3);
}

#[test]
fn saved_model_loads_again() {
    let dir = std::env::temp_dir().join(format!("voxalign-tiny-{}", std::process::id()));
    let aligner = tiny_aligner();
    aligner.model().save(&dir).unwrap();
    let weights = dir.join(WEIGHTS_FILE);
    let loaded = Aligner::load(&dir, &Device::flex()).unwrap();
    // A damaged weights file is an error. Then the loaded model must work without its files.
    let bytes = std::fs::read(&weights).unwrap();
    std::fs::write(&weights, &bytes[..bytes.len() / 2]).unwrap();
    assert!(matches!(
        Aligner::load(&dir, &Device::flex()),
        Err(Error::Model(_))
    ));
    std::fs::remove_dir_all(&dir).unwrap();
    let run = |a: &Aligner| {
        a.align(
            &noise(16_000),
            16_000,
            "ala ma kota",
            &AlignOptions::default(),
        )
        .unwrap()
    };
    // Saving rounds the weights to 16 bits, so scores change slightly.
    for (a, b) in run(&aligner).segments.iter().zip(run(&loaded).segments) {
        assert_eq!(a.text, b.text);
        assert!((a.score - b.score).abs() < 0.01, "{a:?} {b:?}");
    }
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let aligner = tiny_aligner();
    let options = AlignOptions::default();
    let audio = noise(16_000);
    let run = |samples: &[f32], rate, text| aligner.align(samples, rate, text, &options);
    assert!(matches!(
        run(&audio, 16_000, " \n "),
        Err(Error::InvalidOptions(_))
    ));
    assert!(matches!(
        run(&audio, 16_000, "123 456"),
        Err(Error::InvalidOptions(_))
    ));
    assert!(matches!(
        run(&audio, 0, "ala"),
        Err(Error::InvalidOptions(_))
    ));
    assert!(matches!(
        run(&[], 16_000, "ala"),
        Err(Error::InvalidOptions(_))
    ));
    assert!(matches!(
        run(&audio[..1_600], 16_000, "zdecydowanie za długi tekst"),
        Err(Error::Align(AlignError::TooFewFrames { .. }))
    ));
}
