//! `voxalign`: aligns a transcript to a recording.

// Shared with `voxalign-convert`; each program uses its own part.
#[allow(dead_code)]
mod hub;
#[cfg(feature = "subtitles")]
mod subtitles;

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
    /// Most words in a subtitle.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value_t = 7)]
    max_words: usize,
    /// Most characters in a subtitle (about 16-20 for Chinese and Japanese).
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value_t = 42)]
    max_chars: usize,
    /// A pause longer than this many seconds starts a new subtitle.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value_t = 2.0)]
    max_gap: f64,
    /// One subtitle per word instead of per phrase.
    #[cfg(feature = "subtitles")]
    #[arg(long)]
    words: bool,
    /// ASS: color of the spoken word, #RRGGBB.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value = "#FFD700", value_parser = parse_color)]
    highlight_color: [u8; 3],
    /// ASS: color of the other text, #RRGGBB.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value = "#FFFFFF", value_parser = parse_color)]
    text_color: [u8; 3],
    /// ASS: font name.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value = "Arial")]
    font: String,
    /// ASS: font size in pixels of the resolution (default: height / 15).
    #[cfg(feature = "subtitles")]
    #[arg(long)]
    font_size: Option<u32>,
    /// ASS: where the text stands.
    #[cfg(feature = "subtitles")]
    #[arg(long, value_enum, default_value_t = subtitles::Position::Bottom)]
    position: subtitles::Position,
    /// ASS: size of the video, WIDTHxHEIGHT.
    #[cfg(feature = "subtitles")]
    #[arg(long, default_value = "1920x1080", value_parser = parse_resolution)]
    resolution: (u32, u32),
}

/// Output format.
#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    /// `{"text": ..., "segments": [{"start", "end", "text", "score"}, ...]}`.
    Json,
    /// One `start-end: text` line per word (times in seconds).
    Txt,
    /// SubRip subtitles.
    #[cfg(feature = "subtitles")]
    Srt,
    /// WebVTT subtitles; the spoken word is marked with timestamp tags.
    #[cfg(feature = "subtitles")]
    Vtt,
    /// Advanced SubStation Alpha subtitles with the spoken word highlighted.
    #[cfg(feature = "subtitles")]
    Ass,
}

/// `#RRGGBB` to its three bytes.
#[cfg(feature = "subtitles")]
fn parse_color(value: &str) -> Result<[u8; 3], String> {
    let hex = value.strip_prefix('#').unwrap_or(value);
    if hex.len() != 6 || !hex.is_ascii() {
        return Err("expected #RRGGBB".into());
    }
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|e| e.to_string());
    Ok([byte(0)?, byte(2)?, byte(4)?])
}

/// `WIDTHxHEIGHT` to its two numbers.
#[cfg(feature = "subtitles")]
fn parse_resolution(value: &str) -> Result<(u32, u32), String> {
    let (w, h) = value
        .split_once(['x', 'X'])
        .ok_or("expected WIDTHxHEIGHT")?;
    match (w.parse::<u32>(), h.parse::<u32>()) {
        (Ok(w), Ok(h)) if w > 0 && h > 0 => Ok((w, h)),
        _ => Err("expected WIDTHxHEIGHT, e.g. 1920x1080".into()),
    }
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
    let words: Vec<(&voxalign::Element, &str)> = result
        .elements
        .iter()
        .filter(|e| matches!(e, voxalign::Element::Aligned { .. }))
        .map(|e| (e, result.text(e)))
        .collect();
    if result.romanized {
        eprintln!("Text romanized.");
    }
    if !result.dropped.is_empty() {
        eprintln!(
            "Warning: characters the model cannot spell were skipped: {}",
            result.dropped.iter().collect::<String>()
        );
    }
    let unspelled: Vec<&str> = result
        .elements
        .iter()
        .filter(|e| matches!(e, voxalign::Element::Unaligned { .. }))
        .flat_map(|e| result.text(e).split_whitespace())
        .collect();
    if !unspelled.is_empty() {
        eprintln!(
            "Warning: {} unit(s) have nothing the model can spell (e.g. numbers) and get no own time span: {}",
            unspelled.len(),
            unspelled.join(" ")
        );
    }

    // (start, end, score, text) of every word.
    let timed = words.iter().filter_map(|&(e, text)| match e {
        voxalign::Element::Aligned {
            start, end, score, ..
        } => Some((*start, *end, *score, text)),
        voxalign::Element::Unaligned { .. } => None,
    });
    let rendered = match args.format {
        OutputFormat::Txt => timed
            .map(|(start, end, _, text)| format!("{start}-{end}: {text}\n"))
            .collect::<String>(),
        OutputFormat::Json => {
            let text = result.source.lines().collect::<Vec<_>>().join(" ");
            let json = serde_json::json!({
                "text": text.trim(),
                "segments": timed.map(|(start, end, score, text)| serde_json::json!({
                    "start": start, "end": end, "text": text, "score": score,
                })).collect::<Vec<_>>(),
            });
            serde_json::to_string_pretty(&json).unwrap_or_default() + "\n"
        }
        #[cfg(feature = "subtitles")]
        OutputFormat::Srt | OutputFormat::Vtt | OutputFormat::Ass => {
            let phrase_options = voxalign::phrases::PhraseOptions {
                max_words: Some(args.max_words),
                max_chars: Some(args.max_chars),
                max_gap: Some(args.max_gap),
            };
            let cues = subtitles::cues(&result, &phrase_options, args.words);
            match args.format {
                OutputFormat::Srt => subtitles::srt(&cues),
                OutputFormat::Vtt => subtitles::vtt(&cues),
                _ => subtitles::ass(
                    &cues,
                    &subtitles::AssStyle {
                        highlight: args.highlight_color,
                        text: args.text_color,
                        font: args.font.clone(),
                        font_size: args.font_size.unwrap_or(args.resolution.1 / 15),
                        position: args.position,
                        resolution: args.resolution,
                    },
                    !args.words,
                ),
            }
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
