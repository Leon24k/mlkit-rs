//! Versioned model and pipeline artifact serialization (JSON & `MessagePack`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::error::{MlError, Result};

/// Current binary/JSON envelope format version.
pub const ARTIFACT_FORMAT_VERSION: u32 = 1;

/// Self-describing, versioned envelope for persisting fitted pipelines and models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact<T> {
    /// Envelope format version checked on load.
    pub format_version: u32,
    /// `mlkit-core` crate version that produced this artifact.
    pub mlkit_version: String,
    /// Optional user-defined metadata (training date, git sha, metrics, dataset tag).
    pub metadata: BTreeMap<String, String>,
    /// The fitted model or pipeline payload.
    pub payload: T,
}

impl<T> Artifact<T> {
    /// Wrap a fitted model or pipeline inside a versioned [`Artifact`].
    pub fn new(payload: T) -> Self {
        Self {
            format_version: ARTIFACT_FORMAT_VERSION,
            mlkit_version: env!("CARGO_PKG_VERSION").to_owned(),
            metadata: BTreeMap::new(),
            payload,
        }
    }

    /// Attach a key-value metadata entry (e.g., `"cv_roc_auc"`, `"0.942"`).
    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Consume the envelope and return the inner payload.
    pub fn into_payload(self) -> T {
        self.payload
    }
}

impl<T: Serialize> Artifact<T> {
    /// Serialize the artifact to pretty-printed JSON bytes.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec_pretty(self).map_err(|e| MlError::Serialization(e.to_string()))
    }

    /// Serialize the artifact to compact binary `MessagePack` bytes.
    pub fn to_msgpack_bytes(&self) -> Result<Vec<u8>> {
        rmp_serde::to_vec_named(self).map_err(|e| MlError::Serialization(e.to_string()))
    }

    /// Write the artifact as JSON to `path`.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_json_bytes()?;
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Write the artifact as compact `MessagePack` binary to `path`.
    pub fn save_msgpack(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_msgpack_bytes()?;
        fs::write(path, bytes)?;
        Ok(())
    }
}

impl<T: DeserializeOwned> Artifact<T> {
    /// Deserialize and version-check an artifact from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let artifact: Self =
            serde_json::from_slice(bytes).map_err(|e| MlError::Serialization(e.to_string()))?;
        artifact.validate_version()?;
        Ok(artifact)
    }

    /// Deserialize and version-check an artifact from `MessagePack` bytes.
    pub fn from_msgpack_bytes(bytes: &[u8]) -> Result<Self> {
        let artifact: Self =
            rmp_serde::from_slice(bytes).map_err(|e| MlError::Serialization(e.to_string()))?;
        artifact.validate_version()?;
        Ok(artifact)
    }

    /// Load a JSON artifact from disk.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_json_bytes(&bytes)
    }

    /// Load a `MessagePack` artifact from disk.
    pub fn load_msgpack(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_msgpack_bytes(&bytes)
    }

    fn validate_version(&self) -> Result<()> {
        if self.format_version != ARTIFACT_FORMAT_VERSION {
            return Err(MlError::UnsupportedArtifactVersion {
                found: self.format_version,
                expected: ARTIFACT_FORMAT_VERSION,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_json_and_msgpack() {
        let art = Artifact::new(vec![1.0_f64, 2.5, 3.75]).with_meta("model", "demo");

        let json = art.to_json_bytes().unwrap();
        let restored_json = Artifact::<Vec<f64>>::from_json_bytes(&json).unwrap();
        assert_eq!(restored_json.payload, vec![1.0, 2.5, 3.75]);
        assert_eq!(restored_json.metadata.get("model").unwrap(), "demo");

        let mp = art.to_msgpack_bytes().unwrap();
        let restored_mp = Artifact::<Vec<f64>>::from_msgpack_bytes(&mp).unwrap();
        assert_eq!(restored_mp.payload, vec![1.0, 2.5, 3.75]);
    }
}
