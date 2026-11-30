//! Models Ollama has pulled, read straight from its store on disk, so they
//! can be run without the Ollama server.
//!
//! The store is `manifests/<host>/<path>/<tag>` (JSON naming the layers by
//! digest) plus `blobs/sha256-<digest>`. A model's name is its manifest path
//! with the default host and `library/` namespace left off: `qwen3:1.7b`,
//! `hf.co/user/repo:Q4_K_M`.

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};

const DEFAULT_HOST: &str = "registry.ollama.ai";

pub fn root() -> PathBuf {
    std::env::var_os("OLLAMA_MODELS")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".ollama").join("models")))
        .unwrap_or_else(|| PathBuf::from(".ollama/models"))
}

/// One model's files.
pub struct Stored {
    pub gguf: PathBuf,
    /// What Ollama recorded about it; empty for a bare `.gguf` path.
    pub info: Info,
    /// The model's default sampling parameters (`temperature`, `stop`, ...).
    pub params: serde_json::Map<String, Value>,
    /// LoRA adapters the model was made with (`ADAPTER` in its Modelfile),
    /// as GGUF files, applied at full strength as Ollama does.
    pub adapters: Vec<PathBuf>,
    /// The vision projector, for a model Ollama stores as two files
    /// (llama-server's `--mmproj`). None for a model that can't see, or
    /// one whose single file Ollama's own engine reads.
    pub projector: Option<PathBuf>,
}

/// From the config blob a manifest points to.
#[derive(Deserialize, Default)]
pub struct Info {
    #[serde(default)]
    pub model_family: String,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub file_type: String,
}

#[derive(Deserialize)]
struct Manifest {
    config: Layer,
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Layer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
}

/// Every model in the store, sorted. Embedding models are left out.
pub fn list() -> Vec<String> {
    let manifests = root().join("manifests");
    let mut names: Vec<String> = walkdir::WalkDir::new(&manifests)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            let rel = e.path().strip_prefix(&manifests).ok()?;
            let parts: Vec<String> = rel.iter().map(|p| p.to_string_lossy().into_owned()).collect();
            let (tag, repo) = parts.split_last()?;
            if repo.len() < 2 {
                return None;
            }
            Some(name_of(&repo.join("/"), tag))
        })
        .filter(|n| !n.contains("embed"))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// `registry.ollama.ai/library/qwen3` + `1.7b` -> `qwen3:1.7b`.
fn name_of(repo: &str, tag: &str) -> String {
    let repo = repo.strip_prefix(&format!("{DEFAULT_HOST}/")).unwrap_or(repo);
    let repo = repo.strip_prefix("library/").unwrap_or(repo);
    format!("{repo}:{tag}")
}

/// The inverse of `name_of`: where a name's manifest lives.
fn manifest_path(name: &str) -> PathBuf {
    let (repo, tag) = name.rsplit_once(':').unwrap_or((name, "latest"));
    let mut path = root().join("manifests");
    // A host is a first segment with a dot, before a slash: `hf.co/...`.
    // `qwen3.5` alone is a model in the default library.
    let has_host = repo.split_once('/').is_some_and(|(first, _)| first.contains('.'));
    if !has_host {
        path.push(DEFAULT_HOST);
        if !repo.contains('/') {
            path.push("library");
        }
    }
    for part in repo.split('/') {
        path.push(part);
    }
    path.join(tag)
}

fn blob(digest: &str) -> PathBuf {
    root().join("blobs").join(digest.replace(':', "-"))
}

/// The files behind `name`: a model in the store, or a path to a `.gguf`.
pub fn resolve(name: &str) -> Result<Stored> {
    if name.to_ascii_lowercase().ends_with(".gguf") {
        let path = Path::new(name);
        if !path.is_file() {
            bail!("no such file: {name}");
        }
        return Ok(Stored {
            gguf: path.to_path_buf(),
            info: Info::default(),
            params: Default::default(),
            adapters: vec![],
            projector: None,
        });
    }
    let path = manifest_path(name);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("model `{name}` is not in Ollama's store (looked for {})", path.display()))?;
    let manifest: Manifest = serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    let layer = |kind: &str| {
        manifest.layers.iter().find(|l| l.media_type == format!("application/vnd.ollama.image.{kind}"))
    };
    let model = layer("model").ok_or_else(|| anyhow!("`{name}` has no model layer"))?;
    let read = |l: &Layer| std::fs::read_to_string(blob(&l.digest)).ok();
    Ok(Stored {
        gguf: blob(&model.digest),
        info: read(&manifest.config).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default(),
        params: layer("params").and_then(read).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default(),
        adapters: manifest
            .layers
            .iter()
            .filter(|l| l.media_type == "application/vnd.ollama.image.adapter")
            .map(|l| blob(&l.digest))
            .collect(),
        projector: layer("projector").map(|l| blob(&l.digest)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_manifest_paths_round_trip() {
        assert_eq!(name_of("registry.ollama.ai/library/qwen3", "1.7b"), "qwen3:1.7b");
        assert_eq!(name_of("registry.ollama.ai/someone/model", "latest"), "someone/model:latest");
        assert_eq!(name_of("hf.co/user/repo", "Q4_K_M"), "hf.co/user/repo:Q4_K_M");
        let tail = |n: &str| {
            let p = manifest_path(n);
            p.strip_prefix(root().join("manifests")).unwrap().iter().map(|s| s.to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
        };
        assert_eq!(tail("qwen3:1.7b"), "registry.ollama.ai/library/qwen3/1.7b");
        assert_eq!(tail("qwen3"), "registry.ollama.ai/library/qwen3/latest");
        assert_eq!(tail("qwen3.5:4b"), "registry.ollama.ai/library/qwen3.5/4b");
        assert_eq!(tail("someone/model:x"), "registry.ollama.ai/someone/model/x");
        assert_eq!(tail("hf.co/user/repo:Q4_K_M"), "hf.co/user/repo/Q4_K_M");
    }
}
