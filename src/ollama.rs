use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::time::Duration;
use crate::ui;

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
    /// Echo thinking tokens (dimmed) as they stream.
    pub show_thinking: bool,
    /// Passed straight through as Ollama's `options` object.
    pub options: Option<Value>,
    /// Render the reply's Markdown, wrapping prose at this width (0 for the
    /// terminal's). None prints it as it comes.
    pub markdown: Option<usize>,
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

/// Close out the thinking phase with a durable one-line record of it, so the
/// fact that the model reasoned (and for how long) survives on screen.
fn write_thinking_footer(
    out: &mut impl Write,
    in_thinking: &mut bool,
    started: Option<std::time::Instant>,
) -> Result<()> {
    let Some(started) = started else { return Ok(()) };
    if *in_thinking {
        writeln!(out, "{}", ui::RESET)?;
        *in_thinking = false;
    }
    writeln!(out, "{}", ui::dim(&format!("\u{1f4ad} thought for {}s", started.elapsed().as_secs())))?;
    Ok(())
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

    pub async fn list_models(&self) -> Result<Vec<String>> {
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

    /// Full details for one model, from `/api/show`.
    pub async fn show(&self, model: &str) -> Result<ModelCard> {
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

    /// Every installed model with its true capabilities, fetched concurrently.
    pub async fn list_cards(&self) -> Result<Vec<ModelCard>> {
        let names = self.list_models().await?;
        let cards = futures_util::future::join_all(names.iter().map(|n| self.show(n))).await;
        Ok(names
            .into_iter()
            .zip(cards)
            .map(|(name, card)| card.unwrap_or_else(|_| ModelCard {
                name,
                capabilities: vec![],
                details: ModelDetails::default(),
                model_info: Default::default(),
                parameters: String::new(),
            }))
            .collect())
    }

    /// Models resident right now, with their loaded context windows.
    pub async fn running(&self) -> Result<Vec<RunningModel>> {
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

    /// Stream a chat completion, echoing content tokens to stdout as they
    /// arrive. Returns the fully assembled assistant message.
    pub async fn chat_stream(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[Value],
        opts: ChatOptions,
    ) -> Result<Message> {
        let req = ChatRequest {
            model,
            messages,
            stream: true,
            tools: if tools.is_empty() { None } else { Some(tools) },
            think: opts.think,
            options: opts.options.as_ref(),
        };
        let spinner = crate::ui::Spinner::start("waiting for model");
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
        let mut out = std::io::stdout().lock();
        let mut in_thinking = false;
        let mut spinner = Some(spinner);
        let mut thinking_started: Option<std::time::Instant> = None;
        let mut content_started = false;
        let mut markdown = opts
            .markdown
            .filter(|_| std::io::IsTerminal::is_terminal(&std::io::stdout()))
            .map(|wrap| {
                // One column spare: writing into the last one makes some
                // terminals wrap early.
                let cols = ui::terminal_width().unwrap_or(100).saturating_sub(1);
                let wrap = if wrap == 0 { cols } else { wrap.min(cols) };
                crate::markdown::Markdown::new(wrap, cols)
            });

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
                    let visible = (!msg.content.is_empty())
                        || !msg.tool_calls.is_empty()
                        || (opts.show_thinking && msg.thinking.as_deref().is_some_and(|t| !t.is_empty()));
                    if visible {
                        if let Some(sp) = spinner.take() { sp.stop(); }
                    } else if let Some(sp) = &spinner {
                        if msg.thinking.is_some() { sp.set_label("thinking"); }
                    }
                    if let Some(t) = msg.thinking.filter(|t| !t.is_empty()) {
                        thinking_started.get_or_insert_with(std::time::Instant::now);
                        if opts.show_thinking {
                            if !in_thinking {
                                write!(out, "\n{}\u{1f4ad} ", ui::GRAY)?;
                                in_thinking = true;
                            }
                            write!(out, "{t}")?;
                            out.flush()?;
                        }
                        assembled.thinking.get_or_insert_with(String::new).push_str(&t);
                    }
                    if !msg.content.is_empty() {
                        if !content_started {
                            content_started = true;
                            write_thinking_footer(&mut out, &mut in_thinking, thinking_started)?;
                            writeln!(out)?;
                        }
                        match markdown.as_mut() {
                            Some(md) => write!(out, "{}", md.push(&msg.content))?,
                            None => write!(out, "{}", msg.content)?,
                        }
                        out.flush()?;
                        assembled.content.push_str(&msg.content);
                    }
                    assembled.tool_calls.extend(msg.tool_calls);
                }
                if parsed.done {
                    break 'stream;
                }
            }
        }
        if let Some(md) = markdown.as_mut() {
            write!(out, "{}", md.finish())?;
        }
        if !content_started {
            write_thinking_footer(&mut out, &mut in_thinking, thinking_started)?;
        }
        out.flush()?;
        Ok(assembled)
    }
}
