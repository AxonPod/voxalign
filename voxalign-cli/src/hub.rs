//! Downloads from the Hugging Face Hub: voxalign models, and checkpoints to convert.

use std::path::PathBuf;

use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::{HFClientSync, HFError};

use voxalign::model::{FORMAT_VERSION, METADATA_FILE, WEIGHTS_FILE};

/// Git tag that voxalign models on the Hub carry: `v1` for [`FORMAT_VERSION`] 1. A new
/// format gets a new tag, so published models keep working with older releases.
fn revision() -> String {
    format!("v{FORMAT_VERSION}")
}

/// Local paths of a downloaded model.
pub struct ModelFiles {
    pub config: PathBuf,
    pub weights: PathBuf,
}

/// Splits a model id into owner and name.
fn parse_id(repo_id: &str) -> Result<(&str, &str), String> {
    repo_id
        .split_once('/')
        .filter(|(owner, name)| !owner.is_empty() && !name.is_empty() && !name.contains('/'))
        .ok_or_else(|| format!("{repo_id:?} is not a Hugging Face model id (owner/name)"))
}

/// Returns the configuration and weights of the model `repo_id` (`owner/name`), downloading
/// them unless they are already in the Hugging Face cache. A cached model needs no network access.
///
/// `progress` receives the downloaded and the total bytes of the weights file; it is
/// called from another thread and must not block.
pub fn download_model(
    repo_id: &str,
    progress: impl Fn(u64, u64) + Send + Sync + 'static,
) -> Result<ModelFiles, String> {
    let error = |e: String| format!("{repo_id}: {e}");
    let (owner, name) = parse_id(repo_id)?;
    let client = HFClientSync::new().map_err(|e| error(e.to_string()))?;
    let repo = client.model(owner, name);
    let tag = revision();

    let cached = |file: &str| {
        repo.download_file()
            .filename(file)
            .revision(tag.as_str())
            .local_files_only(true)
            .send()
            .ok()
    };
    if let (Some(config), Some(weights)) = (cached(METADATA_FILE), cached(WEIGHTS_FILE)) {
        return Ok(ModelFiles { config, weights });
    }
    let config = repo
        .download_file()
        .filename(METADATA_FILE)
        .revision(tag.as_str())
        .send()
        .map_err(|e| {
            error(match e {
                HFError::RevisionNotFound { .. } | HFError::EntryNotFound { .. } => {
                    format!(
                        "not a voxalign model of format {tag}; convert other \
                         checkpoints with voxalign-convert"
                    )
                }
                e => e.to_string(),
            })
        })?;
    let weights = repo
        .download_file()
        .filename(WEIGHTS_FILE)
        .revision(tag.as_str())
        .progress(Handler(progress))
        .send()
        .map_err(|e| error(e.to_string()))?;
    Ok(ModelFiles { config, weights })
}

/// Downloads the files of a checkpoint that a conversion needs; returns their directory in
/// the Hugging Face cache.
pub fn download_checkpoint(repo_id: &str, revision: Option<String>) -> Result<PathBuf, String> {
    let (owner, name) = parse_id(repo_id)?;
    eprintln!("Downloading {repo_id} from Hugging Face…");
    let error = |e: HFError| format!("{repo_id}: {e}");
    let client = HFClientSync::new().map_err(error)?;
    let repo = client.model(owner, name);
    let download = |patterns: &[&str]| {
        repo.snapshot_download()
            .maybe_revision(revision.clone())
            .allow_patterns(patterns.iter().map(|p| p.to_string()).collect())
            .send()
            .map_err(error)
    };

    let dir = download(&["*.json", "README.md"])?;
    // Fetch one weight format only: safetensors if the repo has it, else PyTorch.
    let has_safetensors = dir.join("model.safetensors.index.json").exists()
        || repo
            .file_exists()
            .filename("model.safetensors")
            .maybe_revision(revision.as_deref())
            .send()
            .map_err(error)?;
    download(if has_safetensors {
        &["*.safetensors"]
    } else {
        &["pytorch_model*.bin"]
    })
}

struct Handler<F>(F);

impl<F: Fn(u64, u64) + Send + Sync> ProgressHandler for Handler<F> {
    fn on_progress(&self, event: &ProgressEvent) {
        match event {
            ProgressEvent::Download(DownloadEvent::Progress { files }) => {
                for file in files {
                    (self.0)(file.bytes_completed, file.total_bytes);
                }
            }
            ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            }) => (self.0)(*bytes_completed, *total_bytes),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_ids_are_rejected_without_network() {
        for id in ["", "model", "/model", "owner/", "./a/b", "/abs/path"] {
            assert!(download_model(id, |_, _| {}).is_err(), "{id:?}");
        }
    }
}
