//! The public API end to end on a tiny wav2vec2 with random weights: no downloads, so it
//! runs everywhere. Timings are meaningless here, but their structure is not.
#![cfg(feature = "flex")]

use burn::store::ModuleSnapshot;
use burn::tensor::DType;
use voxalign::model::{METADATA_FILE, Precision, WEIGHTS_FILE};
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
