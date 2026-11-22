use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::backend::Backend;
use crate::events::{Event, Events};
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
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), tool_calls: vec![], tool_name: None, thinking: None }
    }
    pub fn tool_result(name: &str, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: vec![],
            tool_name: Some(name.to_string()),
            thinking: None,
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
    /// `events` as `Event::Status`. A pull that is cut off resumes where it
    /// stopped next time, since Ollama keeps the parts it has.
    pub async fn pull_model(&self, model: &str, events: &Events) -> Result<()> {
        let resp = self
            .http
            .post(format!("{}/api/pull", self.host))
            .json(&serde_json::json!({ "model": model, "stream": true }))
            .send()
            .await
            .map_err(|e| self.explain(e))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let message = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"].as_str().map(String::from));
            bail!("{}", pull_error(model, &message.unwrap_or_else(|| format!("ollama returned {status}: {body}"))));
        }
        let _ = events.send(Event::Status(format!("{model}: starting download")));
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
                if let Some(status) = pull_status(&v) {
                    let _ = events.send(Event::Status(format!("{model}: {status}")));
                }
            }
        }
        bail!("ollama stopped before the pull of {model} finished; pulling again resumes it")
    }
}

/// One line of Ollama's pull progress as a status: `pulling 6a0746a1ec1a ·
/// 42% of 1.1 GB` while a part downloads, otherwise Ollama's own words.
pub fn pull_status(v: &Value) -> Option<String> {
    let status = v["status"].as_str()?;
    match (v["completed"].as_u64(), v["total"].as_u64()) {
        (Some(done), Some(total)) if total > 0 => {
            Some(format!("{status} · {}% of {}", (done.min(total) * 100) / total, human_bytes(total)))
        }
        _ => Some(status.to_string()),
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
    async fn pull(&self, model: &str, events: &Events) -> Result<()> {
        self.pull_model(model, events).await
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
                        assembled.thinking.get_or_insert_with(String::new).push_str(&t);
                        let _ = events.send(Event::Thinking(t));
                    }
                    if !msg.content.is_empty() {
                        assembled.content.push_str(&msg.content);
                        let _ = events.send(Event::Token(msg.content));
                    }
                    assembled.tool_calls.extend(msg.tool_calls);
                }
                if parsed.done {
                    break 'stream;
                }
            }
        }
        let _ = events.send(Event::ResponseEnd);
        Ok(assembled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pull_progress_reads_as_a_status_line() {
        let part = json!({ "status": "pulling 6a0746a1ec1a", "digest": "sha256:6a07", "total": 1_100_000_000u64, "completed": 462_000_000u64 });
        assert_eq!(pull_status(&part).unwrap(), "pulling 6a0746a1ec1a · 42% of 1.1 GB");
        assert_eq!(pull_status(&json!({ "status": "verifying sha256 digest" })).unwrap(), "verifying sha256 digest");
        // A part not yet started reports no total.
        assert_eq!(pull_status(&json!({ "status": "pulling abc", "total": 0, "completed": 0 })).unwrap(), "pulling abc");
        assert!(pull_status(&json!({})).is_none());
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
