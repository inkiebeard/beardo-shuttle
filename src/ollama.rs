use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::backend::Backend;
use crate::events::{Event, Events};
use crate::repeat::LoopGuard;
use async_trait::async_trait;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Images attached to a prompt, base64-encoded PNG or JPEG, as Ollama
    /// takes them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), tool_calls: vec![], tool_name: None, thinking: None, images: vec![] }
    }
    pub fn tool_result(name: &str, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: vec![],
            tool_name: Some(name.to_string()),
            thinking: None,
            images: vec![],
        }
    }
}

/// Whether two model names refer to the same model. Ollama reports names
/// with an explicit tag (`llama3:latest`) even when configured without one.
pub fn same_model(a: &str, b: &str) -> bool {
    fn norm(n: &str) -> std::borrow::Cow<'_, str> {
        let base = n.rsplit('/').next().unwrap_or(n);
        if base.contains(':') { n.into() } else { format!("{n}:latest").into() }
    }
    norm(a) == norm(b)
}

/// What `/api/show` reports about one model. `/api/tags` also carries a
/// `capabilities` array but it is incomplete, so always ask `/api/show`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelCard {
    #[serde(skip)]
    pub name: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub details: ModelDetails,
    #[serde(default)]
    pub model_info: std::collections::BTreeMap<String, Value>,
    #[serde(default)]
    pub parameters: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelDetails {
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
    #[serde(default)]
    pub format: String,
}

impl ModelCard {
    /// The model's maximum context, read from the architecture-prefixed
    /// `*.context_length` key.
    pub fn max_context(&self) -> Option<u64> {
        self.model_info
            .iter()
            .find(|(k, _)| k.ends_with(".context_length"))
            .and_then(|(_, v)| v.as_u64())
    }

    pub fn supports_tools(&self) -> bool {
        self.capabilities.iter().any(|c| c == "tools")
    }

    /// Whether the model can read images in a prompt.
    pub fn supports_vision(&self) -> bool {
        self.capabilities.iter().any(|c| c == "vision")
    }

    /// Capabilities worth showing; every chat model has `completion`.
    pub fn notable_capabilities(&self) -> Vec<&str> {
        self.capabilities.iter().map(String::as_str).filter(|c| *c != "completion").collect()
    }

    /// The model's own default sampling parameters, one per line.
    pub fn default_params(&self) -> Vec<(String, String)> {
        self.parameters
            .lines()
            .filter_map(|l| {
                let mut parts = l.split_whitespace();
                Some((parts.next()?.to_string(), parts.collect::<Vec<_>>().join(" ")))
            })
            .collect()
    }
}

/// A model currently resident in Ollama, with the context window it was
/// actually loaded with.
#[derive(Debug, Clone, Deserialize)]
pub struct RunningModel {
    pub name: String,
    #[serde(default)]
    pub context_length: Option<u64>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    /// Raw Ollama runtime options (num_ctx, temperature, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<&'a Value>,
}

/// Per-request knobs.
#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    /// Some(false) disables the model's thinking phase; None uses the model default.
    pub think: Option<bool>,
    /// Passed straight through as Ollama's `options` object.
    pub options: Option<Value>,
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: Option<Message>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    error: Option<String>,
}

pub struct Client {
    http: reqwest::Client,
    host: String,
    idle_timeout: Duration,
}

impl Client {
    pub fn new(host: &str, idle_timeout: Duration) -> Self {
        // No overall timeout: a long generation is legitimate. The read
        // timeout bounds silence instead, so a wedged connection cannot hang
        // the session forever.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(idle_timeout)
            .build()
            .expect("reqwest client");
        Self { http, host: host.trim_end_matches('/').to_string(), idle_timeout }
    }

    /// Turn a timeout into advice rather than a bare "operation timed out".
    fn explain(&self, e: reqwest::Error) -> anyhow::Error {
        if e.is_connect() {
            return anyhow::anyhow!("cannot reach ollama at {}: {e}", self.host);
        }
        if e.is_timeout() {
            anyhow::anyhow!(
                "ollama sent nothing for {}s. A large model may still be loading: \
                 raise idle_timeout_secs in config, or lower num_ctx under [options].",
                self.idle_timeout.as_secs()
            )
        } else {
            anyhow::Error::new(e).context("talking to ollama")
        }
    }
}

impl Client {
    /// Download a model into Ollama's store, reporting progress through
    /// `events` as `Event::Progress`. A pull that is cut off resumes where it
    /// stopped next time, since Ollama keeps the parts it has.
    pub async fn pull_model(&self, model: &str, insecure: bool, events: &Events) -> Result<()> {
        let Err(error) = self.pull_once(model, insecure, events).await else { return Ok(()) };
        if !error.to_string().contains("no Location header") {
            return Err(error);
        }
        let Some((repo, tag)) = crate::pull::hugging_face(model) else { return Err(error) };
        let _ = events.send(Event::Progress { text: format!("{model}: fetching the files Ollama can't"), fraction: None });
        if let Err(e) = self.hand_over_small_files(repo, tag.unwrap_or("latest")).await {
            bail!("{error} (shuttle tried to fetch the file itself: {e:#})");
        }
        self.pull_once(model, insecure, events).await
    }

    /// Give Ollama a Hugging Face model's small parts, such as its licence.
    /// Hugging Face sends large files by way of a redirect and may send small
    /// ones directly, which Ollama fails on with "no Location header". Ollama
    /// checks each part against its digest, and then skips it when pulling.
    async fn hand_over_small_files(&self, repo: &str, tag: &str) -> Result<()> {
        #[derive(Deserialize)]
        struct Manifest { layers: Vec<Layer> }
        #[derive(Deserialize)]
        struct Layer { digest: String, size: u64 }
        let base = format!("https://huggingface.co/v2/{repo}");
        let manifest: Manifest =
            self.http.get(format!("{base}/manifests/{tag}")).send().await?.error_for_status()?.json().await?;
        for part in manifest.layers.iter().filter(|l| l.size <= SMALL_FILE) {
            let file = self.http.get(format!("{base}/blobs/{}", part.digest)).send().await?.error_for_status()?;
            self.http
                .post(format!("{}/api/blobs/{}", self.host, part.digest))
                .body(file.bytes().await?)
                .send()
                .await?
                .error_for_status()?;
        }
        Ok(())
    }

    async fn pull_once(&self, model: &str, insecure: bool, events: &Events) -> Result<()> {
        let resp = self
            .http
            .post(format!("{}/api/pull", self.host))
            .json(&serde_json::json!({ "model": model, "insecure": insecure, "stream": true }))
            .send()
            .await
            .map_err(|e| self.explain(e))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let message = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"].as_str().map(String::from));
            bail!("{}", pull_error(model, &message.unwrap_or_else(|| format!("ollama returned {status}: {body}"))));
        }
        let _ = events.send(Event::Progress { text: format!("{model}: starting download"), fraction: None });
        let mut progress = PullProgress::new(std::time::Instant::now());
        let mut buf = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk.map_err(|e| self.explain(e))?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
                if let Some(e) = v["error"].as_str() {
                    bail!("{}", pull_error(model, e));
                }
                if v["status"] == "success" {
                    return Ok(());
                }
                if let Some((text, fraction)) = progress.update(&v, std::time::Instant::now()) {
                    let _ = events.send(Event::Progress { text: format!("{model}: {text}"), fraction });
                }
            }
        }
        bail!("ollama stopped before the pull of {model} finished; pulling again resumes it")
    }

    /// Delete a model from Ollama's store.
    pub async fn remove_model(&self, model: &str) -> Result<()> {
        let resp = self
            .http
            .delete(format!("{}/api/delete", self.host))
            .json(&serde_json::json!({ "model": model }))
            .send()
            .await
            .map_err(|e| self.explain(e))?;
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            bail!("model `{model}` not found");
        }
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("ollama returned {status}: {body}");
        }
        Ok(())
    }
}

/// The largest file Hugging Face may send directly rather than by redirect.
const SMALL_FILE: u64 = 10_000_000;

/// A pull's overall progress. Ollama reports each part of a model (its
/// weights, template, licence...) on its own line with that part's bytes, so
/// a per-line percentage starts over for every part; this adds them up.
pub struct PullProgress {
    /// Each part seen so far: digest, bytes done, bytes in all.
    parts: Vec<(String, u64, u64)>,
    /// Bytes parts already had when first seen. A resumed pull starts
    /// part-way, and those bytes didn't arrive at this pull's speed.
    resumed: u64,
    started: std::time::Instant,
}

impl PullProgress {
    pub fn new(started: std::time::Instant) -> Self {
        Self { parts: vec![], resumed: 0, started }
    }

    /// Take one line of Ollama's progress: what to show, and the share done
    /// when the line is about bytes. Between parts Ollama says what it is
    /// doing ("pulling manifest", "verifying sha256 digest"), passed on as is.
    pub fn update(&mut self, v: &Value, now: std::time::Instant) -> Option<(String, Option<f32>)> {
        let status = v["status"].as_str()?;
        let (Some(digest), Some(size)) = (v["digest"].as_str(), v["total"].as_u64().filter(|t| *t > 0)) else {
            return Some((status.to_string(), None));
        };
        let completed = v["completed"].as_u64().unwrap_or(0).min(size);
        match self.parts.iter_mut().find(|p| p.0 == digest) {
            Some(part) => part.1 = completed,
            None => {
                self.resumed += completed;
                self.parts.push((digest.to_string(), completed, size));
            }
        }
        let done: u64 = self.parts.iter().map(|p| p.1).sum();
        let total: u64 = self.parts.iter().map(|p| p.2).sum();
        let fraction = done as f32 / total as f32;
        let mut text = format!("downloading · {}% · {} of {}", (fraction * 100.0) as u32, human_bytes(done), human_bytes(total));
        let secs = now.duration_since(self.started).as_secs_f64();
        let fresh = done.saturating_sub(self.resumed);
        if secs >= 1.0 && fresh > 0 {
            let rate = fresh as f64 / secs;
            text.push_str(&format!(" · {}/s", human_bytes(rate as u64)));
            if done < total {
                text.push_str(&format!(" · {} left", human_duration((total - done) as f64 / rate)));
            }
        }
        Some((text, Some(fraction)))
    }
}

fn human_duration(secs: f64) -> String {
    let s = secs.round() as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m {:02}s", s / 60, s % 60),
        _ => format!("{}h {:02}m", s / 3600, (s % 3600) / 60),
    }
}

pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut size = n as f64;
    let mut unit = 0;
    while size >= 1000.0 && unit < UNITS.len() - 1 {
        size /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{n} B") } else { format!("{size:.1} {}", UNITS[unit]) }
}

/// Ollama's error for a name it can't find is about manifests; say what
/// to do instead.
fn pull_error(model: &str, message: &str) -> String {
    if message.contains("file does not exist") || message.contains("manifest unknown") || message.contains("not found") {
        format!(
            "no model `{model}` to pull. Check the name at ollama.com/library (e.g. qwen3:4b), \
             or use hf.co/<user>/<repo>:<quant> for a GGUF on Hugging Face"
        )
    } else {
        format!("pulling {model}: {message}")
    }
}

#[async_trait]
impl Backend for Client {
    async fn pull(&self, model: &str, insecure: bool, events: &Events) -> Result<()> {
        self.pull_model(model, insecure, events).await
    }

    async fn remove(&self, model: &str) -> Result<()> {
        self.remove_model(model).await
    }

    async fn list_models(&self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Tags { models: Vec<Tag> }
        #[derive(Deserialize)]
        struct Tag { name: String }
        let tags: Tags = self
            .http
            .get(format!("{}/api/tags", self.host))
            .send()
            .await
            .context("connecting to ollama")?
            .json()
            .await?;
        Ok(tags.models.into_iter().map(|t| t.name).collect())
    }

    /// Full details for one model, from `/api/show`.
    async fn show(&self, model: &str) -> Result<ModelCard> {
        let resp = self
            .http
            .post(format!("{}/api/show", self.host))
            .json(&serde_json::json!({ "model": model }))
            .send()
            .await
            .map_err(|e| self.explain(e))?;
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            bail!("model `{model}` not found");
        }
        let mut card: ModelCard = resp.error_for_status().context("ollama /api/show")?.json().await?;
        card.name = model.to_string();
        Ok(card)
    }

    /// Models resident right now, with their loaded context windows.
    async fn running(&self) -> Result<Vec<RunningModel>> {
        #[derive(Deserialize)]
        struct Ps { #[serde(default)] models: Vec<RunningModel> }
        let ps: Ps = self
            .http
            .get(format!("{}/api/ps", self.host))
            .send()
            .await?
            .json()
            .await?;
        Ok(ps.models)
    }

    /// Stream a chat completion, reporting thinking and reply text through
    /// `events` as they arrive. Returns the fully assembled assistant message.
    async fn chat_stream(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[Value],
        opts: ChatOptions,
        events: &Events,
    ) -> Result<Message> {
        let req = ChatRequest {
            model,
            messages,
            stream: true,
            tools: if tools.is_empty() { None } else { Some(tools) },
            think: opts.think,
            options: opts.options.as_ref(),
        };
        let _ = events.send(Event::Request);
        let resp = self
            .http
            .post(format!("{}/api/chat", self.host))
            .json(&req)
            .send()
            .await
            .map_err(|e| self.explain(e))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("ollama returned {status}: {body}");
        }

        let mut assembled = Message::new(Role::Assistant, "");
        let mut buf = Vec::new();
        let mut stream = resp.bytes_stream();
        let (mut thinking_guard, mut reply_guard) = Default::default();
        let mut looped = false;

        'stream: while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk.map_err(|e| self.explain(e))?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                if line.iter().all(|b| b.is_ascii_whitespace()) {
                    continue;
                }
                let parsed: ChatChunk =
                    serde_json::from_slice(&line).context("parsing ollama stream chunk")?;
                if let Some(err) = parsed.error {
                    bail!("ollama error: {err}");
                }
                if let Some(msg) = parsed.message {
                    if let Some(t) = msg.thinking.filter(|t| !t.is_empty()) {
                        let thinking = assembled.thinking.get_or_insert_with(String::new);
                        thinking.push_str(&t);
                        let _ = events.send(Event::Thinking(t));
                        looped |= LoopGuard::trip(&mut thinking_guard, thinking);
                    }
                    if !msg.content.is_empty() {
                        assembled.content.push_str(&msg.content);
                        let _ = events.send(Event::Token(msg.content));
                        looped |= LoopGuard::trip(&mut reply_guard, &mut assembled.content);
                    }
                    assembled.tool_calls.extend(msg.tool_calls);
                }
                // Returning drops the response, which closes the connection
                // and stops Ollama generating.
                if parsed.done || looped {
                    break 'stream;
                }
            }
        }
        let _ = events.send(Event::ResponseEnd);
        if looped {
            let _ = events.send(Event::Notice(crate::repeat::NOTICE.into()));
        }
        Ok(assembled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn part(digest: &str, completed: u64, total: u64) -> Value {
        json!({ "status": format!("pulling {digest}"), "digest": digest, "total": total, "completed": completed })
    }

    #[test]
    fn pull_progress_adds_up_the_parts_with_speed_and_time_left() {
        let t0 = std::time::Instant::now();
        let at = |s: u64| t0 + std::time::Duration::from_secs(s);
        let mut p = PullProgress::new(t0);
        assert_eq!(p.update(&json!({ "status": "pulling manifest" }), at(0)).unwrap(), ("pulling manifest".into(), None));
        // Too early for a speed.
        let (text, f) = p.update(&part("a", 0, 900_000_000), at(0)).unwrap();
        assert_eq!((text.as_str(), f), ("downloading · 0% · 0 B of 900.0 MB", Some(0.0)));
        let (text, f) = p.update(&part("a", 450_000_000, 900_000_000), at(10)).unwrap();
        assert_eq!(text, "downloading · 50% · 450.0 MB of 900.0 MB · 45.0 MB/s · 10s left");
        assert_eq!(f, Some(0.5));
        // A second part counts towards the whole, not a fresh 0%.
        let (text, _) = p.update(&part("b", 100_000_000, 100_000_000), at(10)).unwrap();
        assert!(text.starts_with("downloading · 55% · 550.0 MB of 1.0 GB"), "{text}");
        assert_eq!(p.update(&json!({ "status": "verifying sha256 digest" }), at(20)).unwrap().1, None);
    }

    #[test]
    fn a_resumed_pull_does_not_count_old_bytes_towards_its_speed() {
        let t0 = std::time::Instant::now();
        let mut p = PullProgress::new(t0);
        p.update(&part("a", 800_000_000, 1_000_000_000), t0).unwrap();
        let (text, _) = p.update(&part("a", 900_000_000, 1_000_000_000), t0 + std::time::Duration::from_secs(10)).unwrap();
        assert!(text.ends_with("· 10.0 MB/s · 10s left"), "{text}");
    }

    #[test]
    fn durations_are_human() {
        assert_eq!(human_duration(9.4), "9s");
        assert_eq!(human_duration(125.0), "2m 05s");
        assert_eq!(human_duration(7300.0), "2h 01m");
    }

    #[test]
    fn sizes_are_human() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(46_000_000), "46.0 MB");
        assert_eq!(human_bytes(4_700_000_000), "4.7 GB");
    }

    #[test]
    fn a_missing_model_gets_advice() {
        assert!(pull_error("nope:1b", "pull model manifest: file does not exist").contains("ollama.com/library"));
        assert_eq!(pull_error("x", "disk full"), "pulling x: disk full");
    }
}
