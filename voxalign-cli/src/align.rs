//! `voxalign`: aligns a transcript to a recording.

// Shared with `voxalign-convert`; each program uses its own part.
#[allow(dead_code)]
mod hub;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgGroup, Parser, ValueEnum};
use voxalign::model::EmissionOptions;
use voxalign::text::Romanizer;
use voxalign::{AlignOptions, Aligner, Device};

/// Align a transcript to speech: when was each word said?
#[derive(Parser)]
#[command(version)]
#[command(group(ArgGroup::new("source").required(true).args(["model", "model_dir"])))]
struct Args {
    /// Hugging Face id (owner/name) of a voxalign model. Downloaded on first use, then
    /// taken from the Hugging Face cache.
    #[arg(long, value_name = "OWNER/NAME")]
    model: Option<String>,
    /// Local model directory (made by `voxalign-convert`), instead of --model.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Audio file to align.
    #[arg(long)]
    audio: PathBuf,
    /// Text file with the transcript.
    #[arg(long)]
    text: PathBuf,
    /// Language of the text, e.g. pl or pol. Only needed for multilingual models, mainly for
    /// Japanese and Chinese; other models know their language.
    #[arg(long)]
    language: Option<String>,
    /// How to romanize letters that the model does not know.
    #[arg(long, value_enum, default_value_t = RomanizerArg::Deunicode)]
    romanizer: RomanizerArg,
    /// Glue words whose gap is shorter than this many seconds.
    #[arg(long, default_value_t = 0.0)]
    merge_threshold: f64,
    /// Window length in seconds for the model.
    #[arg(long, default_value_t = 10.0)]
    window_size: f64,
    /// Context added on both sides of each window, in seconds.
    #[arg(long, default_value_t = 2.0)]
    context_size: f64,
    /// Windows per forward pass.
    #[arg(long, default_value_t = 1)]
    batch_size: usize,
    /// Output format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
    format: OutputFormat,
    /// Output file (default: standard output).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Compute device (default: wgpu GPU if compiled in, else CPU).
    #[arg(long, value_enum, default_value_t = DeviceArg::default_device())]
    device: DeviceArg,
}

/// Output format.
#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    /// `{"text": ..., "segments": [{"start", "end", "text", "score"}, ...]}`.
    Json,
    /// One `start-end: text` line per word (times in seconds).
    Txt,
}

/// Romanization engine.
#[derive(Clone, Copy, ValueEnum)]
enum RomanizerArg {
    /// deunicode: small, good for Latin scripts with diacritics.
    Deunicode,
    /// uroman: as used to train MMS; best for non-Latin scripts.
    #[cfg(feature = "uroman")]
    Uroman,
}

/// Compute device.
#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    /// GPU through wgpu (Metal on macOS, Vulkan/DX12 elsewhere).
    #[cfg(feature = "wgpu")]
    Wgpu,
    /// Apple Metal with native shaders.
    #[cfg(feature = "metal")]
    Metal,
    /// NVIDIA CUDA.
    #[cfg(feature = "cuda")]
    Cuda,
    /// Pure-Rust CPU backend.
    Cpu,
}

impl DeviceArg {
    /// wgpu when compiled in, otherwise the CPU.
    fn default_device() -> Self {
        #[cfg(feature = "wgpu")]
        return DeviceArg::Wgpu;
        #[cfg(not(feature = "wgpu"))]
        return DeviceArg::Cpu;
    }

    fn device(self) -> Result<Device, String> {
        Ok(match self {
            #[cfg(feature = "wgpu")]
            // One operation per submission, so that the system can draw the screen in between.
            DeviceArg::Wgpu => Device::wgpu_options()
                .tasks_max(1)
                .init()
                .map_err(|e| e.to_string())?,
            #[cfg(feature = "metal")]
            DeviceArg::Metal => Device::metal(Default::default()),
            #[cfg(feature = "cuda")]
            DeviceArg::Cuda => Device::cuda(0),
            DeviceArg::Cpu => Device::flex(),
        })
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), String> {
    let started = std::time::Instant::now();
    if let Some(path) = &args.output
        && (path == &args.text || path == &args.audio)
    {
        return Err(format!(
            "refusing to overwrite the input {}",
            path.display()
        ));
    }
    let options = AlignOptions {
        language: args.language.clone(),
        romanizer: match args.romanizer {
            RomanizerArg::Deunicode => Romanizer::Deunicode,
            #[cfg(feature = "uroman")]
            RomanizerArg::Uroman => Romanizer::Uroman,
        },
        emissions: EmissionOptions {
            window_s: args.window_size,
            context_s: args.context_size,
            batch_size: args.batch_size,
        },
        merge_threshold: args.merge_threshold,
    };
    let transcript =
        std::fs::read_to_string(&args.text).map_err(|e| format!("{}: {e}", args.text.display()))?;
    let audio = voxalign::audio::decode_file(&args.audio).map_err(|e| e.to_string())?;
    let aligner = load_model(&args)?;

    eprintln!("Aligning {:.1} s of audio…", audio.duration());
    let result = aligner
        .align(&audio.samples, audio.sample_rate, &transcript, &options)
        .map_err(|e| e.to_string())?;
    let words = &result.segments;
    if result.romanized {
        eprintln!("Text romanized.");
    }
    if !result.dropped.is_empty() {
        eprintln!(
            "Warning: characters the model cannot spell were skipped: {}",
            result.dropped.iter().collect::<String>()
        );
    }
    if !result.unspelled.is_empty() {
        let list: Vec<&str> = result
            .unspelled
            .iter()
            .map(|&i| words[i].text.as_str())
            .collect();
        eprintln!(
            "Warning: {} unit(s) have nothing the model can spell (e.g. numbers) and get no own time span: {}",
            list.len(),
            list.join(" ")
        );
    }

    let rendered = match args.format {
        OutputFormat::Txt => words
            .iter()
            .map(|w| format!("{}-{}: {}\n", w.start, w.end, w.text))
            .collect::<String>(),
        OutputFormat::Json => {
            let json = serde_json::json!({
                "text": result.text,
                "segments": words.iter().map(|w| serde_json::json!({
                    "start": w.start, "end": w.end, "text": w.text, "score": w.score,
                })).collect::<Vec<_>>(),
            });
            serde_json::to_string_pretty(&json).unwrap_or_default() + "\n"
        }
    };
    match &args.output {
        Some(path) => {
            std::fs::write(path, rendered).map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!(
                "Aligned {} words in {:.1} s → {}",
                words.len(),
                started.elapsed().as_secs_f64(),
                path.display()
            );
        }
        None => {
            use std::io::Write;
            std::io::stdout()
                .write_all(rendered.as_bytes())
                .map_err(|e| e.to_string())?;
            eprintln!(
                "Aligned {} words in {:.1} s",
                words.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

fn load_model(args: &Args) -> Result<Aligner, String> {
    let device = args.device.device()?;
    if let Some(dir) = &args.model_dir {
        return Aligner::load(dir, &device).map_err(|e| e.to_string());
    }
    let repo = args.model.as_deref().expect("clap requires one of the two");
    // Whole percents only: progress is reported many times per second.
    let shown = std::sync::atomic::AtomicU64::new(u64::MAX);
    let name = repo.to_owned();
    let progress = move |done: u64, total: u64| {
        let percent = (done * 100).checked_div(total).unwrap_or(0);
        if shown.swap(percent, std::sync::atomic::Ordering::Relaxed) != percent {
            eprint!(
                "\rDownloading {name}: {percent}% of {} MB",
                total / 1_000_000
            );
            if percent == 100 {
                eprintln!();
            }
        }
    };
    let files = hub::download_model(repo, progress)?;
    Aligner::load_files(files.config, files.weights, &device).map_err(|e| e.to_string())
}
