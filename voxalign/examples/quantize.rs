//! Experiment: int8/int4 weights for the transformer of a model, and how much they change the
//! alignments.
//!
//! `quantize convert SRC DST q8|q4` writes a model whose encoder matrices are quantized, on the
//! device `QUANT_DEVICE=metal|wgpu|cpu` (a GPU one by default: only it packs the values into
//! `u32`, which the GPU backends need; the CPU backend reads both).
//! `quantize eval REFERENCE BASE VARIANT...` aligns the reference recordings with every model and
//! prints statistics: differences from BASE, and errors against independent word times. A model
//! written `f16:DIR` is loaded with its weights as stored (16-bit). REFERENCE holds `audio/*.wav`
//! with `.txt` and `.tts.json` (word times from the speech synthesizer) and `truth/*.wav` with
//! `.json` (word starts); a multilingual BASE needs `EVAL_LANG` (e.g. `pol`).
//! `quantize f16 MODEL REFERENCE SAMPLE.wav` aligns one recording 16-bit (`F32=1`: 32-bit) and
//! prints the first words, to compare memory and time with `/usr/bin/time -l`.
//!
//! `eval` also reads: `EVAL_WINDOW` and `EVAL_CONTEXT` (seconds; default 10 and 2),
//! `EVAL_DEVICE=cpu|metal|wgpu` (default `cpu`; the others need their features),
//! `EVAL_RUNS=N` (align all recordings N times and print the time of each pass; the first one on
//! a GPU includes the compilation of its kernels), `EVAL_SAVE=FILE` (write the words of the first
//! model as JSON) and `EVAL_BASE=FILE` (compare every model with the words saved there instead of
//! with BASE, so that one model per process can be compared with a base aligned elsewhere; then a
//! single model may be given; without either, a single model is only measured).

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::nn::Linear;
use burn::tensor::quantization::{
    Calibration, QuantScheme, QuantValue, ScaleDtype, compute_q_params, compute_range,
};
use voxalign::model::{AlignmentModel, Precision, Wav2Vec2ForCtc};
use voxalign::{AlignOptions, Aligner, Device, Element};

type Error = Box<dyn std::error::Error>;

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("convert") if args.len() == 4 => convert(&args[1], &args[2], &args[3]),
        Some("eval") if args.len() >= 3 => eval(Path::new(&args[1]), &args[2..]),
        Some("f16") if args.len() == 4 => f16_check(&args[1], Path::new(&args[2]), &args[3]),
        _ => Err(
            "usage: quantize convert SRC DST q8|q4 | quantize eval REFERENCE BASE VARIANT..."
                .into(),
        ),
    }
}

fn scheme(kind: &str) -> Result<QuantScheme, Error> {
    let value = match kind {
        "q8" => QuantValue::Q8S,
        "q4" => QuantValue::Q4S,
        _ => return Err(format!("unknown kind {kind}").into()),
    };
    Ok(QuantScheme::default()
        .with_value(value)
        .per_block([32], ScaleDtype::F16))
}

fn quantize_linear(mut linear: Linear, scheme: &QuantScheme) -> Linear {
    linear.weight = linear.weight.map(|tensor| {
        let range = compute_range(scheme, &tensor, &Calibration::MinMax);
        let params = compute_q_params(scheme, range);
        tensor.quantize(scheme, params)
    });
    linear
}

/// Quantizes the matrices of the transformer layers; everything else stays as it is.
fn quantize(mut model: Wav2Vec2ForCtc, scheme: &QuantScheme) -> Wav2Vec2ForCtc {
    let layers = std::mem::take(&mut model.wav2vec2.encoder.layers);
    model.wav2vec2.encoder.layers = layers
        .into_iter()
        .map(|mut layer| {
            let a = &mut layer.attention;
            a.q_proj = quantize_linear(a.q_proj.clone(), scheme);
            a.k_proj = quantize_linear(a.k_proj.clone(), scheme);
            a.v_proj = quantize_linear(a.v_proj.clone(), scheme);
            a.out_proj = quantize_linear(a.out_proj.clone(), scheme);
            let f = &mut layer.feed_forward;
            f.intermediate_dense = quantize_linear(f.intermediate_dense.clone(), scheme);
            f.output_dense = quantize_linear(f.output_dense.clone(), scheme);
            layer
        })
        .collect();
    model
}

/// The device named by `QUANT_DEVICE` (default `metal` when compiled in, else `wgpu`, else `cpu`).
///
/// The CPU backend keeps each quantized value in a byte (`QuantStore::Native`), and saves it so;
/// the GPU backends (CubeCL) cannot read that file, since WGSL has no `i8`. A GPU device packs the
/// values into `u32` (`QuantStore::PackedU32`), which every backend reads.
fn quant_device() -> Result<(Device, &'static str), Error> {
    let name = std::env::var("QUANT_DEVICE").unwrap_or_else(|_| {
        if cfg!(feature = "metal") {
            "metal"
        } else if cfg!(feature = "wgpu") {
            "wgpu"
        } else {
            "cpu"
        }
        .to_owned()
    });
    match name.as_str() {
        "cpu" => Ok((Device::flex(), "cpu (values stored one per byte: not for GPU backends)")),
        #[cfg(feature = "metal")]
        "metal" => Ok((Device::metal(Default::default()), "metal (packed in u32)")),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok((Device::wgpu(Default::default()), "wgpu (packed in u32)")),
        other => Err(format!(
            "QUANT_DEVICE={other}: unknown or not compiled in (cpu, metal, wgpu with their features)"
        )
        .into()),
    }
}

fn convert(src: &str, dst: &str, kind: &str) -> Result<(), Error> {
    let (device, device_name) = quant_device()?;
    println!("quantizing on {device_name}");
    let aligner = Aligner::load(src, &device)?;
    let model = aligner.model();
    let quantized = quantize(model.module().clone(), &scheme(kind)?);
    AlignmentModel::from_parts(quantized, model.metadata().clone(), device).save(dst)?;
    let size = std::fs::metadata(Path::new(dst).join("model.bpk"))?.len();
    println!("{dst}: model.bpk {:.1} MB", size as f64 / 1e6);
    Ok(())
}

/// A recording with its transcript and independent word times (start, optional end).
struct Sample {
    name: String,
    wav: PathBuf,
    text: String,
    reference: Vec<(String, f64, Option<f64>)>,
    source: &'static str,
}

fn samples(dir: &Path, language: &str) -> Result<Vec<Sample>, Error> {
    let prefix = match language {
        "pol" => "pl_",
        "eng" => "en_",
        other => return Err(format!("no samples for {other}").into()),
    };
    let mut out = Vec::new();
    // Fish TTS: its own word times, start and end, approximate.
    for entry in std::fs::read_dir(dir.join("audio"))? {
        let path = entry?.path();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        if !name.starts_with(prefix) || path.extension().is_none_or(|e| e != "wav") {
            continue;
        }
        let text = std::fs::read_to_string(path.with_extension("txt"))?;
        let tts: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.with_extension("tts.json"))?)?;
        let mut reference = Vec::new();
        for timing in tts["timings"].as_array().into_iter().flatten() {
            let offset = timing["chunk_audio_offset_sec"].as_f64().unwrap_or(0.0);
            for s in timing["alignment"]["segments"]
                .as_array()
                .into_iter()
                .flatten()
            {
                reference.push((
                    s["text"].as_str().unwrap_or("").to_owned(),
                    offset + s["start"].as_f64().unwrap_or(0.0),
                    s["end"].as_f64().map(|e| offset + e),
                ));
            }
        }
        out.push(Sample {
            name,
            wav: path,
            text,
            reference,
            source: "fish",
        });
    }
    // Apple TTS: word starts as spoken by the synthesizer.
    for entry in std::fs::read_dir(dir.join("truth"))? {
        let path = entry?.path();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        if !name.starts_with(prefix) || path.extension().is_none_or(|e| e != "wav") {
            continue;
        }
        let truth: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.with_extension("json"))?)?;
        let reference = truth["words"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|w| {
                (
                    w["text"].as_str().unwrap_or("").to_owned(),
                    w["start"].as_f64().unwrap_or(0.0),
                    None,
                )
            })
            .collect();
        out.push(Sample {
            name: format!("{name} (apple)"),
            wav: path,
            text: truth["text"].as_str().unwrap_or("").to_owned(),
            reference,
            source: "apple",
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

type Words = Vec<(String, f64, f64, f64)>;

fn words(
    aligner: &Aligner,
    sample: &Sample,
    audio: &voxalign::audio::Audio,
) -> Result<Words, Error> {
    // A multilingual model needs the language of the text.
    let mut options = std::env::var("EVAL_LANG")
        .map_or_else(|_| AlignOptions::default(), AlignOptions::for_language);
    // Windows of audio in seconds, e.g. EVAL_WINDOW=5 EVAL_CONTEXT=1.
    if let Some(window) = std::env::var("EVAL_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        options.emissions.window_s = window;
    }
    if let Some(context) = std::env::var("EVAL_CONTEXT")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        options.emissions.context_s = context;
    }
    let out = aligner.align(&audio.samples, audio.sample_rate, &sample.text, &options)?;
    Ok(out
        .elements
        .iter()
        .filter_map(|e| match *e {
            Element::Aligned {
                start, end, score, ..
            } => Some((out.text(e).to_owned(), start, end, score)),
            Element::Unaligned { .. } => None,
        })
        .collect())
}

/// Median, 90th and 99th percentile and maximum of absolute values, in milliseconds.
fn stats(mut values: Vec<f64>) -> String {
    if values.is_empty() {
        return "no words".into();
    }
    values.iter_mut().for_each(|v| *v = v.abs() * 1000.0);
    values.sort_by(f64::total_cmp);
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    let over =
        |ms: f64| 100.0 * values.iter().filter(|&&v| v > ms).count() as f64 / values.len() as f64;
    format!(
        "n={} median={:.1} p90={:.1} p99={:.1} max={:.1} ms; >20ms {:.1}%, >50ms {:.1}%, >100ms {:.1}%",
        values.len(),
        at(0.5),
        at(0.9),
        at(0.99),
        values[values.len() - 1],
        over(20.0),
        over(50.0),
        over(100.0)
    )
}

/// The device named by `EVAL_DEVICE`.
fn eval_device() -> Result<(Device, &'static str), Error> {
    match std::env::var("EVAL_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Ok((Device::flex(), "CPU")),
        #[cfg(feature = "metal")]
        Ok("metal") => Ok((Device::metal(Default::default()), "Metal")),
        #[cfg(feature = "wgpu")]
        Ok("wgpu") => Ok((Device::wgpu(Default::default()), "wgpu")),
        Ok(other) => Err(format!(
            "EVAL_DEVICE={other}: unknown or not compiled in (cpu; metal, wgpu with their features)"
        )
        .into()),
    }
}

fn eval(reference: &Path, models: &[String]) -> Result<(), Error> {
    let (device, device_name) = eval_device()?;
    let runs: usize = std::env::var("EVAL_RUNS").map_or(Ok(1), |n| n.parse())?;
    let saved_base: Option<Vec<Words>> = match std::env::var_os("EVAL_BASE") {
        Some(file) => Some(serde_json::from_str(&std::fs::read_to_string(file)?)?),
        None => None,
    };
    let path = |dir: &str| dir.strip_prefix("f16:").unwrap_or(dir).to_owned();
    let language =
        voxalign::model::read_metadata(&Path::new(&path(&models[0])).join("voxalign.json"))?
            .language
            .or_else(|| std::env::var("EVAL_LANG").ok())
            .ok_or("the base model has no language: set EVAL_LANG")?;
    let samples = samples(reference, &language)?;
    println!(
        "language {language}, {} recordings: {}",
        samples.len(),
        samples
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Decoded once, outside the timings.
    let audios = samples
        .iter()
        .map(|s| voxalign::audio::decode_file(&s.wav))
        .collect::<Result<Vec<_>, _>>()?;
    let seconds: f64 = audios
        .iter()
        .map(|a| a.samples.len() as f64 / a.sample_rate as f64)
        .sum();
    println!("{seconds:.1} s of audio, device {device_name}");

    let mut results: Vec<Vec<Words>> = Vec::new();
    for dir in models {
        let size = std::fs::metadata(Path::new(&path(dir)).join("model.bpk"))?.len();
        let started = Instant::now();
        let aligner = match dir.strip_prefix("f16:") {
            Some(dir) => load_f16(dir, &device)?,
            None => Aligner::load(dir, &device)?,
        };
        let load = started.elapsed();
        let mut per_sample = Vec::new();
        let mut passes = Vec::new();
        for _ in 0..runs.max(1) {
            let started = Instant::now();
            per_sample = samples
                .iter()
                .zip(&audios)
                .map(|(sample, audio)| words(&aligner, sample, audio))
                .collect::<Result<_, _>>()?;
            passes.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        println!(
            "\n{dir}\n  file {:.1} MB, load {:.0} ms, align {} ms ({} ms per second of audio, {device_name})",
            size as f64 / 1e6,
            load.as_secs_f64() * 1000.0,
            passes
                .iter()
                .map(|ms| format!("{ms:.0}"))
                .collect::<Vec<_>>()
                .join(" / "),
            passes
                .iter()
                .map(|ms| format!("{:.1}", ms / seconds))
                .collect::<Vec<_>>()
                .join(" / ")
        );
        for source in ["fish", "apple"] {
            let (mut starts, mut ends) = (Vec::new(), Vec::new());
            for (sample, got) in samples.iter().zip(&per_sample) {
                if sample.source != source {
                    continue;
                }
                if got.len() != sample.reference.len() {
                    println!(
                        "  {}: {} words vs {} in the reference, skipped",
                        sample.name,
                        got.len(),
                        sample.reference.len()
                    );
                    continue;
                }
                for ((_, start, end, _), (_, rs, re)) in got.iter().zip(&sample.reference) {
                    starts.push(start - rs);
                    if let Some(re) = re {
                        ends.push(end - re);
                    }
                }
            }
            println!("  vs {source} TTS, start: {}", stats(starts));
            if source == "fish" {
                println!("  vs {source} TTS, end:   {}", stats(ends));
            }
        }
        results.push(per_sample);
    }

    if let Some(file) = std::env::var_os("EVAL_SAVE") {
        std::fs::write(file, serde_json::to_string(&results[0])?)?;
    }
    let (base, base_name, skip) = match &saved_base {
        Some(words) => (words, std::env::var("EVAL_BASE").unwrap_or_default(), 0),
        None => (&results[0], models[0].clone(), 1),
    };
    for (dir, variant) in models.iter().zip(&results).skip(skip) {
        let (mut starts, mut ends, mut scores) = (Vec::new(), Vec::new(), Vec::new());
        for (base, other) in base.iter().zip(variant) {
            if base.len() != other.len() {
                println!(
                    "  {dir}: a recording has {} words vs {} in the base",
                    other.len(),
                    base.len()
                );
            }
            for (b, o) in base.iter().zip(other) {
                starts.push(o.1 - b.1);
                ends.push(o.2 - b.2);
                scores.push(o.3 - b.3);
            }
        }
        let mean_score = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
        println!("\n{dir} vs {base_name}");
        println!("  start: {}", stats(starts));
        println!("  end:   {}", stats(ends));
        println!("  score (mean log-probability per word): mean change {mean_score:+.4}");
    }
    Ok(())
}

/// Loads the weights as they are in the file (f16), without expanding them to f32.
fn load_f16(dir: &str, device: &Device) -> Result<Aligner, Error> {
    let dir = Path::new(dir);
    let config = std::fs::read_to_string(dir.join("voxalign.json"))?;
    let weights = std::fs::read(dir.join("model.bpk"))?;
    Ok(Aligner::load_bytes_with(
        &config,
        weights,
        device,
        Precision::Stored,
    )?)
}

/// `quantize f16 MODEL REFERENCE SAMPLE.wav`: aligns one recording with f16 weights.
fn f16_check(dir: &str, reference: &Path, wav: &str) -> Result<(), Error> {
    let device = Device::flex();
    let started = Instant::now();
    let aligner = if std::env::var_os("F32").is_some() {
        Aligner::load(dir, &device)?
    } else {
        load_f16(dir, &device)?
    };
    println!("load {:.0} ms", started.elapsed().as_secs_f64() * 1000.0);
    let wav = reference.join(wav);
    let text = std::fs::read_to_string(wav.with_extension("txt"))?;
    let audio = voxalign::audio::decode_file(&wav)?;
    let started = Instant::now();
    let out = aligner.align(
        &audio.samples,
        audio.sample_rate,
        &text,
        &AlignOptions::default(),
    )?;
    println!(
        "align {:.0} ms for {:.1} s",
        started.elapsed().as_secs_f64() * 1000.0,
        audio.samples.len() as f64 / audio.sample_rate as f64
    );
    for e in out.elements.iter().take(12) {
        if let Element::Aligned { start, end, .. } = *e {
            println!("  {:.2}-{:.2} {}", start, end, out.text(e));
        }
    }
    Ok(())
}
