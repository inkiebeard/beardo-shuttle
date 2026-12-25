//! What to download and how: `/pull` and `shuttle pull` take the same
//! options. Ollama itself only knows a name and `insecure`; the rest is
//! worked out here.

use crate::backend::Backend;
use crate::events::{Event, Events};
use anyhow::{bail, Context, Result};
use serde::Deserialize;

pub const USAGE: &str = "usage: /pull <model> [--quant <level>] [--format gguf] [--insecure], \
                         e.g. /pull qwen3:4b or /pull hf.co/<user>/<repo> --quant Q4_K_M";

#[derive(clap::Args, Debug, Clone, Default, PartialEq)]
pub struct Pull {
    /// An Ollama library name such as `qwen3:4b`, or `hf.co/<user>/<repo>:<quant>`
    pub model: String,
    /// Which quantization to take from a Hugging Face repository, e.g. Q4_K_M
    #[arg(long, value_name = "LEVEL")]
    pub quant: Option<String>,
    /// If a Hugging Face repository isn't GGUF, take its publisher's GGUF version
    #[arg(long, value_parser = ["gguf"])]
    pub format: Option<String>,
    /// Allow a registry without a valid certificate
    #[arg(long)]
    pub insecure: bool,
}

impl Pull {
    /// Read what follows `/pull`.
    pub fn parse(text: &str) -> Result<Self> {
        use clap::{Args, FromArgMatches};
        let command = Self::augment_args(clap::Command::new("/pull").no_binary_name(true).disable_help_flag(true));
        command
            .try_get_matches_from(text.split_whitespace())
            .and_then(|m| Self::from_arg_matches(&m))
            .map_err(|e| {
                let e = e.to_string();
                let first = e.lines().next().unwrap_or_default();
                anyhow::anyhow!("{}\n{USAGE}", first.trim_start_matches("error: "))
            })
    }

    /// The name to ask Ollama for.
    fn name(&self) -> Result<String> {
        let name = self.model.trim_start_matches("https://").trim_end_matches('/');
        let Some(quant) = &self.quant else { return Ok(name.to_string()) };
        match hugging_face(name) {
            None => bail!("--quant is for Hugging Face models; in the Ollama library it is part of the name, listed under the model's tags at ollama.com/library"),
            Some((_, Some(tag))) => bail!("{name} already names a version (`{tag}`); drop it or --quant"),
            Some((_, None)) => Ok(format!("{name}:{quant}")),
        }
    }

    /// Download it, progress going out as events. Returns the name it was
    /// installed under, which `--format gguf` can change.
    pub async fn run(&self, client: &dyn Backend, events: &Events) -> Result<String> {
        let name = self.name()?;
        let Err(error) = client.pull(&name, self.insecure, events).await else { return Ok(name) };
        let Some((repo, tag)) = hugging_face(&name).filter(|_| not_gguf(&error)) else { return Err(error) };
        let _ = events.send(Event::Progress { text: format!("{name}: looking for a GGUF version"), fraction: None });
        // Without the list, what Ollama said is still the thing to report.
        let Ok(versions) = gguf_versions(repo).await else { return Err(error) };
        let own = published_by_same(repo, &versions);
        match own {
            Some(own) if self.format.is_some() => {
                let name = full_name(own, tag);
                client.pull(&name, self.insecure, events).await?;
                Ok(name)
            }
            _ => bail!("{}", advice(&name, tag, &versions, own.is_some())),
        }
    }
}

/// The `user/repo` and version of a name on Hugging Face.
pub fn hugging_face(name: &str) -> Option<(&str, Option<&str>)> {
    let path = name.strip_prefix("hf.co/").or_else(|| name.strip_prefix("huggingface.co/"))?;
    Some(match path.split_once(':') {
        Some((repo, tag)) => (repo, Some(tag)),
        None => (path, None),
    })
}

fn full_name(repo: &str, tag: Option<&str>) -> String {
    match tag {
        Some(tag) => format!("hf.co/{repo}:{tag}"),
        None => format!("hf.co/{repo}"),
    }
}

/// Hugging Face's refusal, passed on by Ollama.
fn not_gguf(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains("Repository is not GGUF")
}

/// Repositories that say they are GGUF versions of `repo`, most downloaded
/// first.
async fn gguf_versions(repo: &str) -> Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Found { id: String }
    let made_from = format!("base_model:quantized:{repo}");
    let found: Vec<Found> = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?
        .get("https://huggingface.co/api/models")
        .query(&[("filter", made_from.as_str()), ("filter", "gguf"), ("sort", "downloads"), ("limit", "20")])
        .send()
        .await
        .context("asking Hugging Face")?
        .error_for_status()?
        .json()
        .await?;
    Ok(found.into_iter().map(|f| f.id).collect())
}

/// The version from whoever published `repo`. Only this one is taken without
/// asking: anyone can upload a file and call it a version of someone's model.
fn published_by_same<'a>(repo: &str, versions: &'a [String]) -> Option<&'a str> {
    let user = |r: &str| r.split('/').next().unwrap_or_default().to_lowercase();
    versions.iter().find(|v| user(v) == user(repo)).map(String::as_str)
}

fn advice(name: &str, tag: Option<&str>, versions: &[String], own: bool) -> String {
    let mut out = format!("{name} isn't in GGUF, the format Ollama needs from Hugging Face (or llama.cpp can't run it).");
    if versions.is_empty() {
        out += " Hugging Face lists no GGUF version of it.";
        return out;
    }
    out += " Hugging Face lists these GGUF versions; pull one by name";
    if own {
        out += ", or add --format gguf to get the publisher's own";
    }
    out.push(':');
    for v in versions.iter().take(5) {
        out += &format!("\n  {}", full_name(v, tag));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(text: &str) -> Result<String> {
        Pull::parse(text)?.name()
    }

    #[test]
    fn options_go_with_the_name_in_any_order() {
        let want = Pull { model: "hf.co/a/b".into(), quant: Some("Q4_K_M".into()), format: Some("gguf".into()), insecure: true };
        assert_eq!(Pull::parse("hf.co/a/b --format gguf --quant Q4_K_M --insecure").unwrap(), want);
        assert_eq!(Pull::parse("--insecure --quant=Q4_K_M --format=gguf hf.co/a/b").unwrap(), want);
        assert_eq!(Pull::parse("qwen3:4b").unwrap(), Pull { model: "qwen3:4b".into(), ..Default::default() });
    }

    #[test]
    fn a_bad_option_is_refused_with_the_usage() {
        for text in ["qwen3:4b --nope", "qwen3:4b --format safetensors", "qwen3:4b extra", "--insecure"] {
            let e = Pull::parse(text).unwrap_err().to_string();
            assert!(e.ends_with(USAGE) && !e.starts_with("error"), "{text}: {e}");
        }
    }

    #[test]
    fn a_quantization_becomes_part_of_the_name() {
        assert_eq!(name("hf.co/a/b --quant Q4_K_M").unwrap(), "hf.co/a/b:Q4_K_M");
        assert_eq!(name("https://huggingface.co/a/b/").unwrap(), "huggingface.co/a/b");
        assert!(name("hf.co/a/b:Q8_0 --quant Q4_K_M").is_err());
        assert!(name("qwen3:4b --quant Q4_K_M").is_err());
    }

    #[test]
    fn only_the_publishers_own_version_is_taken() {
        let versions = ["other/M-GGUF".to_string(), "Maker/M-GGUF".to_string()];
        assert_eq!(published_by_same("maker/M", &versions), Some("Maker/M-GGUF"));
        assert_eq!(published_by_same("make/M", &versions), None);
    }

    #[test]
    fn advice_names_versions_ready_to_pull() {
        let versions = ["maker/M-GGUF".to_string()];
        let text = advice("hf.co/maker/M:Q4_K_M", Some("Q4_K_M"), &versions, true);
        assert!(text.contains("--format gguf") && text.ends_with("\n  hf.co/maker/M-GGUF:Q4_K_M"), "{text}");
        assert!(!advice("hf.co/maker/M", None, &versions, false).contains("--format"));
        assert!(advice("hf.co/maker/M", None, &[], false).contains("no GGUF version"));
    }
}
