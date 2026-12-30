//! The public API end to end on a tiny wav2vec2 with random weights: no downloads, so it
//! runs everywhere. Timings are meaningless here, but their structure is not.
#![cfg(feature = "flex")]

use burn::store::ModuleSnapshot;
use burn::tensor::DType;
use voxalign::model::{AlignmentModel, METADATA_FILE, Precision, WEIGHTS_FILE, Wav2Vec2ForCtc};
use voxalign::{AlignError, AlignOptions, Aligner, Device, Element, Error};

#[allow(dead_code)]
#[path = "../examples/tiny_model.rs"]
mod tiny_model;
use tiny_model::tiny_aligner;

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
        let text = " Zażółć gęślą\r\njaźń, 7 razy!\n";
        let out = aligner
            .align(&noise(3 * rate as usize), rate, text, &options)
            .unwrap();
        assert_eq!(&*out.source, text);
        let all: String = out.elements.iter().map(|e| out.text(e)).collect();
        assert_eq!(all, text);
        let pieces: Vec<(bool, &str)> = out
            .elements
            .iter()
            .map(|e| (matches!(e, Element::Aligned { .. }), out.text(e)))
            .collect();
        assert_eq!(
            pieces,
            [
                (false, " "),
                (true, "Zażółć"),
                (false, " "),
                (true, "gęślą"),
                (false, "\r\n"),
                (true, "jaźń,"),
                (false, " 7 "),
                (true, "razy!"),
                (false, "\n"),
            ]
        );
        assert!(out.romanized);
        let times: Vec<(f64, f64)> = out
            .elements
            .iter()
            .filter_map(|e| match e {
                Element::Aligned { start, end, .. } => Some((*start, *end)),
                Element::Unaligned { .. } => None,
            })
            .collect();
        for pair in times.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "{pair:?}");
        }
        assert!(times.iter().all(|&(s, e)| s <= e && e <= 3.0));
    }
}

/// Aligns `text` and returns its (aligned?, text) pieces, after checking that they rebuild it.
fn pieces(text: &str, language: &str) -> Vec<(bool, String)> {
    let options = AlignOptions::for_language(language);
    let out = tiny_aligner()
        .align(&noise(3 * 16_000), 16_000, text, &options)
        .unwrap();
    assert_eq!(&*out.source, text);
    let all: String = out.elements.iter().map(|e| out.text(e)).collect();
    assert_eq!(all, text);
    out.elements
        .iter()
        .map(|e| (matches!(e, Element::Aligned { .. }), out.text(e).to_owned()))
        .collect()
}

fn expected(items: &[(bool, &str)]) -> Vec<(bool, String)> {
    items.iter().map(|&(a, t)| (a, t.to_owned())).collect()
}

#[test]
fn unspellable_first_and_last_words_stay_unaligned() {
    assert_eq!(
        pieces("7 razy dwa 8", "pol"),
        expected(&[
            (false, "7 "),
            (true, "razy"),
            (false, " "),
            (true, "dwa"),
            (false, " 8"),
        ])
    );
}

#[test]
fn dialogue_dashes_stay_in_the_text() {
    // A dash joins the word after it at the start of a line, and the word before it on a
    // line of its own.
    assert_eq!(
        pieces("– Cześć\nKot\n—\n", "pol"),
        expected(&[
            (true, "– Cześć"),
            (false, "\n"),
            (true, "Kot\n—"),
            (false, "\n"),
        ])
    );
    // A dash with no word before it on its line and none after it belongs to no word.
    assert_eq!(
        pieces("—\nKot", "pol"),
        expected(&[(false, "—\n"), (true, "Kot")])
    );
}

#[test]
fn japanese_is_timed_per_character() {
    // The tiny model cannot spell Japanese, but Latin letters take the same path.
    assert_eq!(
        pieces("kot ma", "ja"),
        expected(&[
            (true, "k"),
            (true, "o"),
            (true, "t"),
            (false, " "),
            (true, "m"),
            (true, "a"),
        ])
    );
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
    let words = out
        .elements
        .iter()
        .filter(|e| matches!(e, Element::Aligned { .. }))
        .count();
    assert_eq!(words, 3);
}

/// Runs a future that never really waits, as on the CPU.
fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut context) {
            return out;
        }
        std::thread::yield_now();
    }
}

#[test]
fn async_gives_the_same_result() {
    let aligner = tiny_aligner();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    options.emissions.batch_size = 2;
    let samples = noise(5 * 16_000 + 100);
    let text = "ala ma kota";

    let mut steps = Vec::new();
    let progress = |done, total| steps.push((done, total));
    let out = block_on(aligner.align_async(&samples, 16_000, text, &options, progress)).unwrap();
    assert_eq!(
        out,
        aligner.align(&samples, 16_000, text, &options).unwrap()
    );
    assert_eq!(steps, [(0, 3), (2, 3), (3, 3)]);

    // A text too long for the recording is an error, and the model stays usable.
    let long = "zdecydowanie za długi tekst";
    let failed =
        block_on(aligner.align_async(&samples[..1_600], 16_000, long, &options, |_, _| {}));
    assert!(matches!(
        failed,
        Err(Error::Align(AlignError::TooFewFrames { .. }))
    ));
    assert!(aligner.align(&samples, 16_000, text, &options).is_ok());
}

#[test]
fn traced_alignment_names_every_stage_and_gives_the_same_result() {
    let aligner = tiny_aligner();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    options.emissions.batch_size = 2;
    let samples = noise(5 * 16_000 + 100);
    let text = "ala ma kota";

    let mut stages = Vec::new();
    let out = block_on(aligner.align_async_traced(
        &samples,
        16_000,
        text,
        &options,
        |_, _| {},
        |stage: &str| stages.push(stage.to_owned()),
    ))
    .unwrap();
    assert_eq!(
        out,
        aligner.align(&samples, 16_000, text, &options).unwrap()
    );
    // The tiny model: 7 convolutions, 2 transformer layers; 3 windows in 2 forward passes.
    let pass: Vec<String> = (1..=7)
        .map(|i| format!("convolution {i}/7"))
        .chain(["projection".into(), "positional convolution".into()])
        .chain((1..=2).flat_map(|i| {
            [
                format!("layer {i}/2 attention"),
                format!("layer {i}/2 feed-forward"),
            ]
        }))
        .chain(["encoder norm".into(), "output".into()])
        .collect();
    assert_eq!(stages, [pass.clone(), pass].concat());
}

#[test]
fn waiting_every_few_stages_gives_the_same_result() {
    let aligner = tiny_aligner();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    let samples = noise(3 * 16_000);
    let text = "ala ma kota";
    let expected = aligner.align(&samples, 16_000, text, &options).unwrap();

    // The tiny model has 15 stages per forward pass; with `sync_every` 4 the device is waited
    // for after stages 4, 8 (projection), 12 and after the last one.
    options.emissions.sync_every = 4;
    let mut stages = Vec::new();
    let out = block_on(aligner.align_async_traced(
        &samples,
        16_000,
        text,
        &options,
        |_, _| {},
        |stage: &str| stages.push(stage.to_owned()),
    ))
    .unwrap();
    assert_eq!(out, expected);
    let pass = [
        "convolution 4/7",
        "projection",
        "layer 2/2 attention",
        "output",
    ];
    assert_eq!(stages, [pass, pass].concat());

    // Without a trace, waiting still gives the same result.
    let out = block_on(aligner.align_async(&samples, 16_000, text, &options, |_, _| {})).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn convolutions_in_pieces_give_the_same_result() {
    let aligner = tiny_aligner();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    let samples = noise(5 * 16_000 + 100);
    let text = "ala ma kota";
    let expected = aligner.align(&samples, 16_000, text, &options).unwrap();
    // Pieces that do not divide the window, and pieces smaller than the receptive field's stride.
    // Times are identical; a score may differ in the 7th digit, as matrices of another size are
    // summed in another order.
    let same = |out: &voxalign::AlignOutput, what: &str| {
        assert_eq!(out.elements.len(), expected.elements.len(), "{what}");
        for (got, want) in out.elements.iter().zip(&expected.elements) {
            match (got, want) {
                (
                    Element::Aligned {
                        source,
                        start,
                        end,
                        score,
                    },
                    Element::Aligned {
                        source: s2,
                        start: st2,
                        end: e2,
                        score: sc2,
                    },
                ) => {
                    assert_eq!((source, start, end), (s2, st2, e2), "{what}");
                    assert!((score - sc2).abs() < 1e-5, "{what}: score {score} vs {sc2}");
                }
                _ => assert_eq!(got, want, "{what}"),
            }
        }
    };
    for chunk in [0.5, 0.3, 0.02] {
        options.emissions.conv_chunk_s = chunk;
        let out = aligner.align(&samples, 16_000, text, &options).unwrap();
        same(&out, &format!("pieces of {chunk} s"));
        let traced = block_on(aligner.align_async_traced(
            &samples,
            16_000,
            text,
            &options,
            |_, _| {},
            |_: &str| {},
        ))
        .unwrap();
        same(&traced, &format!("pieces of {chunk} s, traced"));
    }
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
    let (a, b) = (run(&aligner), run(&loaded));
    assert_eq!(a.elements.len(), b.elements.len());
    for (x, y) in a.elements.iter().zip(b.elements.iter()) {
        assert_eq!(a.text(x), b.text(y));
        if let (Element::Aligned { score: s, .. }, Element::Aligned { score: t, .. }) = (x, y) {
            assert!((s - t).abs() < 0.01, "{x:?} {y:?}");
        }
    }
}

#[test]
fn model_loads_from_memory() {
    let dir = std::env::temp_dir().join(format!("voxalign-memory-{}", std::process::id()));
    tiny_aligner().model().save(&dir).unwrap();
    let device = Device::flex();
    let from_files = Aligner::load(&dir, &device).unwrap();
    let config = std::fs::read_to_string(dir.join(METADATA_FILE)).unwrap();
    let weights = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    let loaded = Aligner::load_bytes(&config, weights.clone(), &device).unwrap();
    let run = |a: &Aligner| {
        let options = AlignOptions::default();
        a.align(&noise(16_000), 16_000, "ala ma kota", &options)
            .unwrap()
    };
    assert_eq!(run(&loaded), run(&from_files));

    let half = weights[..weights.len() / 2].to_vec();
    assert!(matches!(
        Aligner::load_bytes(&config, half, &device),
        Err(Error::Model(_))
    ));
    assert!(matches!(
        Aligner::load_bytes("{", weights, &device),
        Err(Error::Json(_))
    ));
}

/// The dtypes of every parameter of the loaded model.
fn parameter_dtypes(aligner: &Aligner) -> Vec<DType> {
    let tensors = aligner.model().module().collect(None, None, false);
    assert!(!tensors.is_empty());
    tensors.iter().map(|t| t.dtype).collect()
}

#[test]
fn stored_precision_keeps_the_weights_16_bit() {
    let dir = std::env::temp_dir().join(format!("voxalign-precision-{}", std::process::id()));
    tiny_aligner().model().save(&dir).unwrap();
    let config = std::fs::read_to_string(dir.join(METADATA_FILE)).unwrap();
    let weights = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let device = Device::flex();

    assert_eq!(Precision::default(), Precision::F32);
    let expanded = Aligner::load_bytes(&config, weights.clone(), &device).unwrap();
    assert!(parameter_dtypes(&expanded).iter().all(|&d| d == DType::F32));
    let also_expanded =
        Aligner::load_bytes_with(&config, weights.clone(), &device, Precision::F32).unwrap();
    assert!(
        parameter_dtypes(&also_expanded)
            .iter()
            .all(|&d| d == DType::F32)
    );
    // The saved file holds 16-bit floats, and `Stored` keeps them so.
    let stored = Aligner::load_bytes_with(&config, weights, &device, Precision::Stored).unwrap();
    assert!(parameter_dtypes(&stored).iter().all(|&d| d == DType::F16));

    // Computing in 16 bits moves boundaries by at most one frame.
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    let samples = noise(5 * 16_000);
    let text = "ala ma kota kot ma ale";
    let (a, b) = (
        expanded.align(&samples, 16_000, text, &options).unwrap(),
        stored.align(&samples, 16_000, text, &options).unwrap(),
    );
    let emissions = stored.model().emissions(&samples, &options.emissions);
    assert_eq!(emissions.unwrap().num_frames(), 250);
    let frame = expanded.model().metadata().stride_ms() / 1000.0;
    let times = |out: &voxalign::AlignOutput| -> Vec<(f64, f64)> {
        out.elements
            .iter()
            .filter_map(|e| match e {
                Element::Aligned { start, end, .. } => Some((*start, *end)),
                Element::Unaligned { .. } => None,
            })
            .collect()
    };
    let (ta, tb) = (times(&a), times(&b));
    assert_eq!(ta.len(), 6);
    assert_eq!(ta.len(), tb.len());
    for (x, y) in ta.iter().zip(&tb) {
        assert!((x.0 - y.0).abs() <= frame + 1e-9, "{x:?} {y:?}");
        assert!((x.1 - y.1).abs() <= frame + 1e-9, "{x:?} {y:?}");
    }
}

/// Saves `model` with `metadata` and returns the text of its config and the bytes of its weights.
fn saved(model: Wav2Vec2ForCtc, metadata: &voxalign::model::ModelMetadata) -> (String, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!(
        "voxalign-saved-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    AlignmentModel::from_parts(model, metadata.clone(), Device::flex())
        .save(&dir)
        .unwrap();
    let config = std::fs::read_to_string(dir.join(METADATA_FILE)).unwrap();
    let weights = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    (config, weights)
}

/// The start and end of every aligned word.
fn word_times(out: &voxalign::AlignOutput) -> Vec<(f64, f64)> {
    out.elements
        .iter()
        .filter_map(|e| match e {
            Element::Aligned { start, end, .. } => Some((*start, *end)),
            Element::Unaligned { .. } => None,
        })
        .collect()
}

#[test]
fn an_overflow_in_16_bits_is_an_error() {
    // Logits beyond the largest 16-bit float (65504) from weights that still fit in it.
    let tiny = tiny_aligner();
    let mut module = tiny.model().module().clone();
    module.lm_head.weight = module.lm_head.weight.map(|w| w * 3e5);
    let (config, weights) = saved(module, tiny.model().metadata());
    let device = Device::flex();
    let options = AlignOptions::default();
    let samples = noise(2 * 16_000);

    let f32 = Aligner::load_bytes_with(&config, weights.clone(), &device, Precision::F32).unwrap();
    assert!(f32.align(&samples, 16_000, "ala ma kota", &options).is_ok());
    let f16 = Aligner::load_bytes_with(&config, weights, &device, Precision::Stored).unwrap();
    match f16.align(&samples, 16_000, "ala ma kota", &options) {
        Err(Error::Model(message)) => assert!(message.contains("Precision::F32"), "{message}"),
        other => panic!("expected an overflow error, got {other:?}"),
    }
    let failed = block_on(f16.align_async(&samples, 16_000, "ala", &options, |_, _| {}));
    assert!(matches!(failed, Err(Error::Model(_))), "{failed:?}");
}

/// 8-bit weights per block of 32 with 16-bit scales, as `examples/quantize.rs` writes them.
fn quantize_linear(mut linear: burn::nn::Linear) -> burn::nn::Linear {
    use burn::tensor::quantization::{
        Calibration, QuantScheme, QuantValue, ScaleDtype, compute_q_params, compute_range,
    };
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .per_block([32], ScaleDtype::F16);
    linear.weight = linear.weight.map(|tensor| {
        let range = compute_range(&scheme, &tensor, &Calibration::MinMax);
        tensor.quantize(&scheme, compute_q_params(&scheme, range))
    });
    linear
}

#[test]
fn quantized_weights_load_with_either_precision() {
    let tiny = tiny_aligner();
    let mut module = tiny.model().module().clone();
    for layer in &mut module.wav2vec2.encoder.layers {
        let a = &mut layer.attention;
        a.q_proj = quantize_linear(a.q_proj.clone());
        a.k_proj = quantize_linear(a.k_proj.clone());
        a.v_proj = quantize_linear(a.v_proj.clone());
        a.out_proj = quantize_linear(a.out_proj.clone());
        let f = &mut layer.feed_forward;
        f.intermediate_dense = quantize_linear(f.intermediate_dense.clone());
        f.output_dense = quantize_linear(f.output_dense.clone());
    }
    let (config, weights) = saved(module, tiny.model().metadata());
    let device = Device::flex();
    let mut options = AlignOptions::default();
    options.emissions.window_s = 2.0;
    options.emissions.context_s = 0.4;
    let samples = noise(5 * 16_000);
    let text = "ala ma kota kot ma ale";
    let reference = word_times(&tiny.align(&samples, 16_000, text, &options).unwrap());
    assert_eq!(reference.len(), 6);
    let frame = tiny.model().metadata().stride_ms() / 1000.0;
    for precision in [Precision::F32, Precision::Stored] {
        let aligner =
            Aligner::load_bytes_with(&config, weights.clone(), &device, precision).unwrap();
        let dtypes = parameter_dtypes(&aligner);
        assert!(
            dtypes.iter().any(|d| matches!(d, DType::QFloat(_))),
            "{precision:?}: {dtypes:?}"
        );
        let times = word_times(&aligner.align(&samples, 16_000, text, &options).unwrap());
        assert_eq!(times.len(), reference.len(), "{precision:?}");
        for (x, y) in reference.iter().zip(&times) {
            assert!(
                (x.0 - y.0).abs() <= frame + 1e-9 && (x.1 - y.1).abs() <= frame + 1e-9,
                "{precision:?}: {x:?} {y:?}"
            );
        }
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
