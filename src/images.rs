//! Images attached to prompts. They travel as base64 PNG or JPEG, which is
//! what Ollama takes and what llama-server takes inside a data URL. The
//! window decodes and shrinks them first (see `gui`); the terminal sends
//! files as they are.

use crate::backend::Backend;
use anyhow::{bail, Context, Result};
use base64::Engine;
use std::path::Path;

/// Bigger than any photo a model needs; larger files are refused rather
/// than sent whole in every request.
const MAX_FILE_BYTES: u64 = 20 * 1024 * 1024;

/// What kind of image `bytes` hold, by their signature: `png` or `jpeg`,
/// the two formats every vision model's runtime reads.
pub fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("jpeg")
    } else {
        None
    }
}

/// The MIME type of a base64 image, from how its signature encodes.
pub fn mime_of(b64: &str) -> &'static str {
    if b64.starts_with("/9j/") { "image/jpeg" } else { "image/png" }
}

pub fn encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn decode(b64: &str) -> Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD.decode(b64).context("decoding an attached image")
}

/// A PNG or JPEG file, base64-encoded for a prompt.
pub fn read_file(path: &Path) -> Result<String> {
    let size = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?.len();
    if size > MAX_FILE_BYTES {
        bail!("{} is {} MB; images over {} MB aren't sent", path.display(), size >> 20, MAX_FILE_BYTES >> 20);
    }
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if sniff(&bytes).is_none() {
        bail!("{} isn't a PNG or JPEG image", path.display());
    }
    Ok(encode(&bytes))
}

/// The installed models that can read images, for suggesting one to a user
/// whose model can't. Empty if the backend can't be asked.
pub async fn vision_models(client: &dyn Backend) -> Vec<String> {
    client
        .list_cards()
        .await
        .map(|cards| cards.into_iter().filter(|c| c.supports_vision()).map(|c| c.name).collect())
        .unwrap_or_default()
}

/// A model to `/pull` when none installed can read images: small, and good
/// with tools too.
pub const SUGGESTED_PULL: &str = "qwen3.5:4b";

/// What to tell someone whose model can't read their image: which models
/// here can, or which to pull.
pub fn no_vision_advice(model: &str, alternatives: &[String]) -> String {
    match alternatives {
        [] => format!(
            "{model} can't read images, and no installed model can. Pull one that can, e.g. /pull {SUGGESTED_PULL}"
        ),
        [one] => format!("{model} can't read images. {one} can: /model {one}"),
        many => format!("{model} can't read images. These can: {} (/model <name> to switch)", many.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_png_and_jpeg_by_their_bytes_and_base64() {
        let png = b"\x89PNG\r\n\x1a\n rest";
        let jpeg = [0xff, 0xd8, 0xff, 0xe0, 0, 0];
        assert_eq!(sniff(png), Some("png"));
        assert_eq!(sniff(&jpeg), Some("jpeg"));
        assert_eq!(sniff(b"GIF89a"), None);
        assert_eq!(mime_of(&encode(png)), "image/png");
        assert_eq!(mime_of(&encode(&jpeg)), "image/jpeg");
        assert_eq!(decode(&encode(png)).unwrap(), png);
    }

    #[test]
    fn advice_names_alternatives_or_a_model_to_pull() {
        assert!(no_vision_advice("m", &[]).contains(SUGGESTED_PULL));
        assert!(no_vision_advice("m", &["a".into()]).contains("/model a"));
        assert!(no_vision_advice("m", &["a".into(), "b".into()]).contains("a, b"));
    }
}
