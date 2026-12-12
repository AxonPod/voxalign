//! `voxalign-convert`: converts Hugging Face wav2vec2 CTC checkpoints (safetensors or PyTorch
//! `.bin`) to voxalign models (Burnpack weights + `voxalign.json`).
//!
//! What it does beyond copying tensors:
//! - `nn.Linear` weights are transposed and LayerNorm `weight/bias` renamed (Burn's
//!   PyTorch adapter);
//! - the weight-normalized positional convolution (`parametrizations.weight.original0/1`
//!   or the older `weight_g/weight_v`) is folded into a plain weight `g · v / ‖v‖`;
//! - the vocabulary is lower-cased and the blank id resolved the same way as
//!   ctc-forced-aligner does (`<blank>`, else the tokenizer's pad token).

// Shared with `voxalign`; each program uses its own part.
#[allow(dead_code)]
mod hub;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use burn::module::{Module, Param};
use burn::store::{
    ApplyResult, KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, PytorchStore, SafetensorsStore,
};
use burn::tensor::{Device, Tensor};
use clap::Parser;
use serde::Deserialize;
use voxalign::Error;
use voxalign::model::{
    AlignmentModel, FORMAT_VERSION, ModelMetadata, ModelSource, Wav2Vec2Config, Wav2Vec2ForCtc,
};
use voxalign::text::language_code;

/// Convert a Hugging Face wav2vec2 CTC checkpoint to a voxalign model.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Hugging Face model id (e.g. MahmoudAshraf/mms-300m-1130-forced-aligner)
    /// or a local directory with config.json, vocab.json and the weights.
    source: String,
    /// Output directory.
    #[arg(short, long)]
    output: PathBuf,
    /// Revision (branch, tag or commit) when downloading from Hugging Face.
    #[arg(long)]
    revision: Option<String>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args.source, &args.output, args.revision) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(source: &str, output: &Path, revision: Option<String>) -> Result<(), String> {
    let local = Path::new(source);
    let (dir, revision) = if local.is_dir() {
        if revision.is_some() {
            return Err("--revision only applies to Hugging Face model ids".into());
        }
        (local.to_path_buf(), None)
    } else {
        let dir = hub::download_checkpoint(source, revision)?;
        // A Hugging Face cache snapshot directory is named after the commit.
        let commit = dir.file_name().map(|n| n.to_string_lossy().into_owned());
        (dir, commit)
    };

    eprintln!("Converting {}…", dir.display());
    let model = convert_dir(&dir, source.to_string(), revision, &Device::flex())
        .map_err(|e| e.to_string())?;
    model.save(output).map_err(|e| e.to_string())?;

    let meta = model.metadata();
    eprintln!(
        "Saved to {} ({} layers, {} tokens, blank id {})",
        output.display(),
        meta.config.num_hidden_layers,
        meta.vocab.len(),
        meta.blank_id
    );
    if let Some(license) = meta.source.as_ref().and_then(|s| s.license.as_deref()) {
        eprintln!("Model weights license: {license}");
    }
    Ok(())
}

const POS_CONV_WEIGHT: &str = "wav2vec2.encoder.pos_conv_embed.conv.weight";
const POS_CONV_PREFIX: &str = r"^wav2vec2\.encoder\.pos_conv_embed\.conv\.";

/// Checkpoint tensors that inference does not use.
const IGNORED_KEYS: &[&str] = &[
    r"^wav2vec2\.encoder\.pos_conv_embed\.conv\.(parametrizations\.weight\.original[01]|weight_[gv])$",
    r"^wav2vec2\.masked_spec_embed$",
    r"^(quantizer|project_q|project_hid)\.",
];

/// Converts a Hugging Face model directory (with `config.json`, `vocab.json` and
/// `model.safetensors` / `pytorch_model.bin`, possibly sharded) into an in-memory model.
/// Save it with [`AlignmentModel::save`].
///
/// `origin` and `revision` are recorded in the model.
fn convert_dir(
    dir: &Path,
    origin: String,
    revision: Option<String>,
    device: &Device,
) -> Result<AlignmentModel, Error> {
    let hf: HfConfig = read_json(&dir.join("config.json"))?;
    let config = hf.to_config()?;
    let (vocab, blank_id) = read_vocab(dir, &hf, config.vocab_size)?;
    let weights = find_weights(dir)?;

    let mut model = Wav2Vec2ForCtc::new(&config, device);
    load_weights(&mut model, &config, &weights, device)?;

    let card = std::fs::read_to_string(dir.join("README.md")).unwrap_or_default();
    // A card that lists several languages describes a multilingual model.
    let language = match card_values(&card, "language").as_slice() {
        [one] => language_code(one).map(str::to_owned),
        _ => None,
    };

    let metadata = ModelMetadata {
        format_version: FORMAT_VERSION,
        architecture: "wav2vec2-ctc".into(),
        config,
        vocab,
        blank_id,
        language,
        sample_rate: 16_000,
        source: Some(ModelSource {
            origin,
            revision,
            license: card_values(&card, "license").into_iter().next(),
        }),
    };
    Ok(AlignmentModel::from_parts(model, metadata, device.clone()))
}

/// The subset of a Hugging Face wav2vec2 `config.json` that matters.
#[derive(Debug, Deserialize)]
struct HfConfig {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    feat_extract_norm: String,
    #[serde(default)]
    do_stable_layer_norm: bool,
    #[serde(default = "gelu")]
    feat_extract_activation: String,
    #[serde(default = "gelu")]
    hidden_act: String,
    #[serde(default)]
    add_adapter: bool,
    #[serde(default)]
    adapter_attn_dim: Option<usize>,
    #[serde(default)]
    pad_token_id: Option<u32>,
    #[serde(flatten)]
    dims: Wav2Vec2Config,
}

fn gelu() -> String {
    "gelu".into()
}

impl HfConfig {
    fn to_config(&self) -> Result<Wav2Vec2Config, Error> {
        let unsupported =
            |what: String| Err(Error::Model(format!("unsupported checkpoint: {what}")));
        if !self.architectures.iter().any(|a| a == "Wav2Vec2ForCTC") {
            return unsupported(format!(
                "architectures {:?} (only Wav2Vec2ForCTC)",
                self.architectures
            ));
        }
        if self.model_type != "wav2vec2" {
            return unsupported(format!("model_type {:?}", self.model_type));
        }
        if self.feat_extract_norm != "layer" || !self.do_stable_layer_norm {
            return unsupported(format!(
                "feat_extract_norm={:?}, do_stable_layer_norm={} (only the \"layer\"/stable variant used by MMS)",
                self.feat_extract_norm, self.do_stable_layer_norm
            ));
        }
        if self.feat_extract_activation != "gelu" || self.hidden_act != "gelu" {
            return unsupported(format!(
                "activations {:?}/{:?} (only gelu)",
                self.feat_extract_activation, self.hidden_act
            ));
        }
        if self.add_adapter || self.adapter_attn_dim.is_some() {
            return unsupported("adapters".into());
        }
        self.dims.validate().map_err(Error::Model)?;
        Ok(self.dims.clone())
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, Error> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Model(format!("reading {}: {e}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|e| Error::Model(format!("parsing {}: {e}", path.display())))
}

/// Lower-cased vocabulary and the blank id, as in ctc-forced-aligner's `get_alignments`.
fn read_vocab(
    dir: &Path,
    hf: &HfConfig,
    vocab_size: usize,
) -> Result<(BTreeMap<String, u32>, u32), Error> {
    let raw: BTreeMap<String, u32> = read_json(&dir.join("vocab.json"))?;
    if raw.len() > vocab_size {
        return Err(Error::Model(format!(
            "vocab.json has {} tokens but the model outputs {vocab_size} classes",
            raw.len()
        )));
    }
    let mut vocab = BTreeMap::new();
    for (token, id) in raw {
        // A token beyond the model's outputs can never be recognized, so it is the same as
        // unknown ("Z" in jonatasgrosman/wav2vec2-large-xlsr-53-finnish).
        if (id as usize) < vocab_size {
            vocab.insert(token.to_lowercase(), id);
        }
    }
    let blank_id = match vocab.get("<blank>") {
        Some(&id) => id,
        None => pad_token(dir)
            .and_then(|t| vocab.get(&t.to_lowercase()).copied())
            .or(hf.pad_token_id)
            .ok_or_else(|| Error::Model("cannot determine the CTC blank token".into()))?,
    };
    Ok((vocab, blank_id))
}

/// The tokenizer's pad token string, from `tokenizer_config.json` or `special_tokens_map.json`.
fn pad_token(dir: &Path) -> Option<String> {
    ["tokenizer_config.json", "special_tokens_map.json"]
        .iter()
        .find_map(|name| {
            let value: serde_json::Value = read_json(&dir.join(name)).ok()?;
            match value.get("pad_token")? {
                serde_json::Value::String(s) => Some(s.clone()),
                other => other.get("content")?.as_str().map(str::to_owned),
            }
        })
}

/// Values of `key` in the model card's front matter, either `key: value` or a list.
fn card_values(card: &str, key: &str) -> Vec<String> {
    let Some(front) = card
        .strip_prefix("---")
        .and_then(|rest| rest.split("\n---").next())
    else {
        return Vec::new();
    };
    let clean = |v: &str| v.trim().trim_matches(['"', '\'']).to_owned();
    let mut lines = front.lines();
    let Some(inline) = lines.find_map(|l| l.strip_prefix(key)?.strip_prefix(':')) else {
        return Vec::new();
    };
    if !inline.trim().is_empty() {
        return vec![clean(inline)];
    }
    lines
        .map_while(|l| l.trim_start().strip_prefix("- "))
        .map(clean)
        .collect()
}

#[derive(Debug, Clone)]
enum WeightFile {
    Safetensors(PathBuf),
    Pytorch(PathBuf),
}

/// Weight files of a checkpoint directory: safetensors preferred, shards supported.
fn find_weights(dir: &Path) -> Result<Vec<WeightFile>, Error> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let shards =
        |index: &str, wrap: fn(PathBuf) -> WeightFile| -> Result<Option<Vec<WeightFile>>, Error> {
            let path = dir.join(index);
            if !path.exists() {
                return Ok(None);
            }
            let index: Index = read_json(&path)?;
            let files: BTreeSet<&String> = index.weight_map.values().collect();
            Ok(Some(files.into_iter().map(|f| wrap(dir.join(f))).collect()))
        };

    if dir.join("model.safetensors").exists() {
        return Ok(vec![WeightFile::Safetensors(dir.join("model.safetensors"))]);
    }
    if let Some(files) = shards("model.safetensors.index.json", WeightFile::Safetensors)? {
        return Ok(files);
    }
    if dir.join("pytorch_model.bin").exists() {
        return Ok(vec![WeightFile::Pytorch(dir.join("pytorch_model.bin"))]);
    }
    if let Some(files) = shards("pytorch_model.bin.index.json", WeightFile::Pytorch)? {
        return Ok(files);
    }
    Err(Error::Model(format!(
        "no model.safetensors or pytorch_model.bin in {}",
        dir.display()
    )))
}

/// Loads every weight file into `module` (partially), returning the merged result.
fn load_from_files<M: ModuleSnapshot>(
    module: &mut M,
    files: &[WeightFile],
    remap: Option<&KeyRemapper>,
) -> Result<Vec<ApplyResult>, Error> {
    files
        .iter()
        .map(|file| {
            let result = match file {
                WeightFile::Safetensors(path) => {
                    let mut store = SafetensorsStore::from_file(path)
                        .with_from_adapter(PyTorchToBurnAdapter)
                        .allow_partial(true);
                    if let Some(remap) = remap {
                        store = store.remap(remap.clone());
                    }
                    module
                        .load_from(&mut store)
                        .map_err(|e| (path, e.to_string()))
                }
                WeightFile::Pytorch(path) => {
                    let mut store = PytorchStore::from_file(path).allow_partial(true);
                    if let Some(remap) = remap {
                        store = store.remap(remap.clone());
                    }
                    module
                        .load_from(&mut store)
                        .map_err(|e| (path, e.to_string()))
                }
            };
            result.map_err(|(path, e)| Error::Model(format!("reading {}: {e}", path.display())))
        })
        .collect()
}

/// The two parts of the weight-normalized positional convolution.
#[derive(Module, Debug)]
struct WeightNormParts {
    g: Param<Tensor<3>>,
    v: Param<Tensor<3>>,
}

fn load_weights(
    model: &mut Wav2Vec2ForCtc,
    config: &Wav2Vec2Config,
    files: &[WeightFile],
    device: &Device,
) -> Result<(), Error> {
    // 1. Everything except the positional convolution weight.
    let results = load_from_files(model, files, None)?;
    let applied: BTreeSet<&str> = results
        .iter()
        .flat_map(|r| r.applied.iter().map(String::as_str))
        .collect();
    let errors: Vec<String> = results
        .iter()
        .flat_map(|r| r.errors.iter().map(|e| e.to_string()))
        .collect();
    if !errors.is_empty() {
        return Err(Error::Model(format!(
            "invalid tensors: {}",
            errors.join("; ")
        )));
    }
    let missing: BTreeSet<&str> = results
        .iter()
        .flat_map(|r| r.missing.iter().map(|(path, _)| path.as_str()))
        .filter(|p| !applied.contains(p) && *p != POS_CONV_WEIGHT)
        .collect();
    if !missing.is_empty() {
        return Err(Error::Model(format!(
            "checkpoint lacks tensors: {missing:?}"
        )));
    }
    let ignored: Vec<regex::Regex> = IGNORED_KEYS
        .iter()
        .map(|p| regex::Regex::new(p).expect("valid pattern"))
        .collect();
    let unknown: BTreeSet<&str> = results
        .iter()
        .flat_map(|r| r.unused.iter().map(String::as_str))
        .filter(|k| !applied.contains(k) && !ignored.iter().any(|re| re.is_match(k)))
        .collect();
    if !unknown.is_empty() {
        return Err(Error::Model(format!(
            "checkpoint has tensors this model does not use (unsupported variant?): {unknown:?}"
        )));
    }

    // 2. Positional convolution: fold weight normalization (dim = 2, the kernel axis).
    let hidden = config.hidden_size;
    let k = config.num_conv_pos_embeddings;
    let mut parts = WeightNormParts {
        g: Param::from_tensor(Tensor::zeros([1, 1, k], device)),
        v: Param::from_tensor(Tensor::zeros(
            [hidden, hidden / config.num_conv_pos_embedding_groups, k],
            device,
        )),
    };
    let remap = KeyRemapper::new()
        .add_pattern(
            format!(r"{POS_CONV_PREFIX}(parametrizations\.weight\.original0|weight_g)$"),
            "g",
        )
        .and_then(|r| {
            r.add_pattern(
                format!(r"{POS_CONV_PREFIX}(parametrizations\.weight\.original1|weight_v)$"),
                "v",
            )
        })
        .expect("valid pattern");
    let results = load_from_files(&mut parts, files, Some(&remap))?;
    let applied: BTreeSet<&str> = results
        .iter()
        .flat_map(|r| r.applied.iter().map(String::as_str))
        .collect();
    if !(applied.contains("g") && applied.contains("v")) {
        return Err(Error::Model(
            "checkpoint lacks the weight-normalized positional convolution (weight_g/weight_v)"
                .into(),
        ));
    }
    let (g, v) = (parts.g.val(), parts.v.val());
    let norm = v.clone().powi_scalar(2).sum_dim(0).sum_dim(1).sqrt();
    let weight = v * (g / norm);
    model.wav2vec2.encoder.pos_conv_embed.conv.weight = Param::from_tensor(weight);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_card_values() {
        let card = "---\nlanguage: pl\nlicense: \"apache-2.0\"\ntags:\n- a\n---\nlanguage: no\n";
        assert_eq!(card_values(card, "language"), ["pl"]);
        assert_eq!(card_values(card, "license"), ["apache-2.0"]);
        assert_eq!(card_values(card, "missing"), [""; 0]);
        let card = "---\nlanguage:\n- ab\n- af\nlicense: x\n---\n";
        assert_eq!(card_values(card, "language"), ["ab", "af"]);
        assert_eq!(card_values("no front matter", "language"), [""; 0]);
    }
}
