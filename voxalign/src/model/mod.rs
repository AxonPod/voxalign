//! The acoustic model: wav2vec2 CTC on Burn, loading of converted weights and
//! computation of CTC emissions over long audio.

mod config;
mod emissions;
mod wav2vec2;

use std::path::Path;

use burn::store::{BurnpackStore, FloatCastAdapter, ModuleSnapshot};
use burn::tensor::{Bytes, DType, Device};

pub use config::{
    FORMAT_VERSION, METADATA_FILE, ModelMetadata, ModelSource, WEIGHTS_FILE, Wav2Vec2Config,
};
pub use emissions::{EmissionOptions, Emissions};
pub use wav2vec2::Wav2Vec2ForCtc;

use crate::Error;

/// A loaded alignment model: weights on a device plus vocabulary and settings.
#[derive(Debug)]
pub struct AlignmentModel {
    model: Wav2Vec2ForCtc,
    metadata: ModelMetadata,
    device: Device,
}

impl AlignmentModel {
    /// Loads a model directory made by the converter: `voxalign.json` and `model.bpk`.
    pub fn load(dir: impl AsRef<Path>, device: &Device) -> Result<Self, Error> {
        let dir = dir.as_ref();
        Self::load_files(dir.join(METADATA_FILE), dir.join(WEIGHTS_FILE), device)
    }

    /// Loads a model from its configuration (`voxalign.json`) and weights
    /// (`model.bpk`), wherever they are.
    pub fn load_files(
        config: impl AsRef<Path>,
        weights: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Self, Error> {
        let metadata = read_metadata(config.as_ref())?;
        let path = weights.as_ref();
        let name = path.display().to_string();
        // Read the file now: a file-backed store reads tensors on first use, and a file
        // that is gone by then (unplugged disk, deleted model) is a panic, not an error.
        let bytes =
            std::fs::read(path).map_err(|e| Error::Model(format!("loading {name}: {e}")))?;
        Self::from_weights(metadata, bytes, &name, device)
    }

    /// Loads a model from memory: the text of `voxalign.json` and the bytes of `model.bpk`.
    pub fn load_bytes(config: &str, weights: Vec<u8>, device: &Device) -> Result<Self, Error> {
        Self::from_weights(parse_metadata(config)?, weights, WEIGHTS_FILE, device)
    }

    /// `name` says in errors which weights were being loaded.
    fn from_weights(
        metadata: ModelMetadata,
        weights: Vec<u8>,
        name: &str,
        device: &Device,
    ) -> Result<Self, Error> {
        let error = |e: &dyn std::fmt::Display| Error::Model(format!("loading {name}: {e}"));
        let mut model = Wav2Vec2ForCtc::new(&metadata.config, device);
        let mut store = BurnpackStore::from_bytes(Some(Bytes::from_bytes_vec(weights)))
            .with_from_adapter(FloatCastAdapter::to(DType::F32));
        let result = model.load_from(&mut store).map_err(|e| error(&e))?;
        if !result.missing.is_empty() || !result.errors.is_empty() {
            return Err(error(&format!(
                "incomplete weights: missing {:?}, errors {:?}",
                result.missing, result.errors
            )));
        }
        Ok(Self::from_parts(model, metadata, device.clone()))
    }

    /// Wraps an already constructed model.
    pub fn from_parts(model: Wav2Vec2ForCtc, metadata: ModelMetadata, device: Device) -> Self {
        Self {
            model,
            metadata,
            device,
        }
    }

    /// Saves the model to a directory loadable with [`AlignmentModel::load`].
    ///
    /// Weights are stored as 16-bit floats, which halves the file and does not change the
    /// alignments; they are expanded to 32 bits when loaded.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<(), Error> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let path = dir.join(WEIGHTS_FILE);
        let mut store = BurnpackStore::from_file(&path)
            .overwrite(true)
            .with_to_adapter(FloatCastAdapter::to(DType::F16));
        self.model
            .save_into(&mut store)
            .map_err(|e| Error::Model(format!("saving {}: {e}", path.display())))?;
        let json = serde_json::to_string_pretty(&self.metadata)?;
        std::fs::write(dir.join(METADATA_FILE), json)?;
        Ok(())
    }

    /// Vocabulary, blank id and hyper-parameters.
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// The Burn module.
    pub fn module(&self) -> &Wav2Vec2ForCtc {
        &self.model
    }

    /// Device the weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Reads and validates a model configuration (`voxalign.json`).
pub fn read_metadata(path: &Path) -> Result<ModelMetadata, Error> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Model(format!("reading {}: {e}", path.display())))?;
    parse_metadata(&text)
}

fn parse_metadata(text: &str) -> Result<ModelMetadata, Error> {
    let metadata: ModelMetadata = serde_json::from_str(text)?;
    if metadata.format_version != FORMAT_VERSION {
        return Err(Error::Model(format!(
            "unsupported model format version {} (expected {FORMAT_VERSION}); convert the model again",
            metadata.format_version
        )));
    }
    if metadata.architecture != "wav2vec2-ctc" {
        return Err(Error::Model(format!(
            "unsupported architecture {:?}",
            metadata.architecture
        )));
    }
    metadata.config.validate().map_err(Error::Model)?;
    Ok(metadata)
}
