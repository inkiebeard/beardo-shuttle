//! Models run by llama.cpp's `llama-server`: `backend = "llamacpp"`.
//!
//! shuttle starts `llama-server` on a free local port for the model in use,
//! pointed at the GGUF in Ollama's store (or a `.gguf` path), and talks to
//! its OpenAI-style chat endpoint. llama.cpp applies the model's own chat
//! template and parses its tool calls and reasoning, and offloads to the GPU
//! when its build supports one. One server runs at a time; asking for
//! another model replaces it, and it stops when shuttle does.

use crate::backend::Backend;
use crate::config::{Config, LoraConfig};
use crate::events::{Event, Events};
use crate::repeat::LoopGuard;
use crate::ollama::{same_model, ChatOptions, FunctionCall, Message, ModelCard, ModelDetails, Role, RunningModel, ToolCall};
use crate::{gguf, store};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex as SyncMutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::Mutex;

pub struct LlamaCpp {
    http: reqwest::Client,
    program: String,
    extra_args: Vec<String>,
    /// Every configured adapter; `start` picks the ones for its model.
    config: Config,
    /// `-c`: the context window asked for, from `num_ctx` under [options].
    ctx: Option<u64>,
    /// How long a server may take to load its model.
    startup_timeout: Duration,
    server: Mutex<Option<Server>>,
    /// Downloads go through Ollama, which keeps the store this reads.
    ollama: crate::ollama::Client,
}

struct Server {
    model: String,
    base: String,
    /// Sent as a bearer token: without one, anything on this machine (a web
    /// page in a browser included) could drive the server.
    key: String,
    /// The window it actually loaded with; `--fit` may shrink what was asked.
    n_ctx: Option<u64>,
    /// The model's own sampling defaults, as llama-server fields.
    defaults: Map<String, Value>,
    child: tokio::process::Child,
}

/// What llama-server has printed: the last lines, for the spinner and for
/// errors, and the whole thing in a log file.
#[derive(Default)]
struct Log {
    tail: VecDeque<String>,
    /// e.g. `offloaded 29/29 layers to GPU`.
    offload: Option<String>,
}

const TAIL: usize = 30;

pub fn log_path() -> PathBuf {
    crate::config::data_dir().join("llama-server.log")
}

impl LlamaCpp {
    pub fn new(config: &Config) -> Self {
        Self {
            // A read timeout rather than an overall one: generation may run
            // long, but llama-server is never silent for long while working,
            // since it streams prompt progress before the first token.
            http: reqwest::Client::builder()
                .read_timeout(Duration::from_secs(config.idle_timeout_secs))
                .build()
                .expect("http client"),
            program: config.llama_server.clone(),
            extra_args: config.llama_args.clone(),
            config: config.clone(),
            ctx: config.requested_num_ctx(),
            startup_timeout: Duration::from_secs(config.idle_timeout_secs),
            server: Mutex::new(None),
            ollama: crate::ollama::Client::new(&config.host, Duration::from_secs(config.idle_timeout_secs)),
        }
    }

    /// The server for `model`, starting it (and stopping any other) first.
    async fn ensure(&self, model: &str, events: &Events) -> Result<(String, String, Map<String, Value>)> {
        let mut slot = self.server.lock().await;
        if let Some(s) = slot.as_ref().filter(|s| s.model == model) {
            return Ok((s.base.clone(), s.key.clone(), s.defaults.clone()));
        }
        // Free the old model's memory before loading the next.
        if let Some(mut old) = slot.take() {
            let _ = old.child.kill().await;
        }
        let server = self.start(model, events).await?;
        let out = (server.base.clone(), server.key.clone(), server.defaults.clone());
        *slot = Some(server);
        Ok(out)
    }

    async fn start(&self, model: &str, events: &Events) -> Result<Server> {
        let stored = store::resolve(model)?;
        let port = free_port()?;
        let base = format!("http://127.0.0.1:{port}");
        let mut cmd = tokio::process::Command::new(&self.program);
        cmd.arg("-m").arg(&stored.gguf);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        // One conversation, so one slot with the whole window, which also
        // keeps the previous turn's prompt cached for the next.
        cmd.args(["--parallel", "1", "--jinja", "--no-webui", "--log-colors", "off", "--alias", model]);
        if let Some(n) = self.ctx {
            cmd.args(["--ctx-size", &n.to_string()]);
        }
        let key = match configured_key(&self.extra_args)? {
            Some(key) => key,
            None => {
                let key = random_key();
                cmd.args(["--api-key", &key]);
                key
            }
        };
        let loras = lora_args(&stored.adapters, &self.config.loras_for(model))?;
        cmd.args(&loras.args);
        if let Some(projector) = &stored.projector {
            cmd.arg("--mmproj").arg(projector);
        }
        cmd.args(&self.extra_args);
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        detach_from_ctrl_c(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => anyhow!(
                "`{}` not found. Install llama.cpp (`winget install ggml.llamacpp`, `brew install llama.cpp`) \
                 or set `llama_server` in config to its path",
                self.program
            ),
            _ => anyhow!("starting {}: {e}", self.program),
        })?;
        reap_with_shuttle(&child);

        let log = Arc::new(SyncMutex::new(Log::default()));
        let file = std::fs::create_dir_all(crate::config::data_dir())
            .and_then(|_| std::fs::File::create(log_path()))
            .ok()
            .map(|f| Arc::new(SyncMutex::new(f)));
        if let Some(out) = child.stdout.take() {
            tokio::spawn(collect(out, log.clone(), file.clone()));
        }
        if let Some(err) = child.stderr.take() {
            tokio::spawn(collect(err, log.clone(), file));
        }

        let started = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                // Ollama sometimes ships a model in a GGUF layout of its own,
                // ahead of or apart from llama.cpp.
                let said = |what: &str| log.lock().unwrap().tail.iter().any(|l| l.to_ascii_lowercase().contains(what));
                let hint = if said("lora") || said("adapter") {
                    "\nA LoRA adapter failed to load. It must be a GGUF (llama.cpp's convert_lora_to_gguf.py makes one) \
                     made for this exact base model; give it a `model` in the `lora` config to keep it to that model."
                } else if said("error loading model") {
                    "\nThis llama.cpp cannot read this model's file. Ollama sometimes packages models in a form only \
                     it understands; a GGUF of the same model from Hugging Face usually works, as may a newer llama.cpp."
                } else {
                    ""
                };
                bail!(
                    "llama-server exited ({status}) before it was ready. Its last lines:\n{}\nfull log: {}{hint}",
                    tail(&log, 12),
                    log_path().display()
                );
            }
            let health = self.http.get(format!("{base}/health")).timeout(Duration::from_secs(2)).send().await;
            if health.is_ok_and(|r| r.status().is_success()) {
                break;
            }
            if started.elapsed() > self.startup_timeout {
                bail!(
                    "llama-server was not ready after {}s (raise idle_timeout_secs to wait longer). \
                     Its last lines:\n{}\nfull log: {}",
                    started.elapsed().as_secs(),
                    tail(&log, 12),
                    log_path().display()
                );
            }
            let last = log.lock().unwrap().tail.back().cloned().unwrap_or_default();
            let _ = events.send(Event::Status(format!("starting {model} · {last}")));
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        if let Some(body) = scales_body(&loras.scales) {
            let set = self.http.post(format!("{base}/lora-adapters")).bearer_auth(&key).json(&body).send().await;
            match set {
                Ok(r) if r.status().is_success() => {}
                Ok(r) => bail!("llama-server would not set the LoRA strengths: {}", error_message(&r.text().await.unwrap_or_default())),
                Err(e) => bail!("setting the LoRA strengths: {e}"),
            }
        }
        let n_ctx = self.props(&base, &key).await;
        let where_ = log.lock().unwrap().offload.clone().unwrap_or_else(|| "on the CPU".into());
        let with = if loras.names.is_empty() { String::new() } else { format!(", LoRA {}", loras.names.join(" + ")) };
        let _ = events.send(Event::Notice(format!(
            "[llama-server ready in {}s: {model}{with}, {where_}, {} context]",
            started.elapsed().as_secs(),
            n_ctx.map_or("default".into(), |n| format!("{n}-token")),
        )));
        // The notice ended the spinner; the request is still waiting.
        let _ = events.send(Event::Request);

        let mut defaults = Map::new();
        sampling(&stored.params, &mut defaults);
        Ok(Server { model: model.to_string(), base, key, n_ctx, defaults, child })
    }

    /// The context window the server loaded with.
    async fn props(&self, base: &str, key: &str) -> Option<u64> {
        let props: Value = self.http.get(format!("{base}/props")).bearer_auth(key).send().await.ok()?.json().await.ok()?;
        props.pointer("/default_generation_settings/n_ctx")?.as_u64()
    }
}

/// Lines from one of the server's pipes into the log.
async fn collect(
    pipe: impl AsyncRead + Unpin,
    log: Arc<SyncMutex<Log>>,
    file: Option<Arc<SyncMutex<std::fs::File>>>,
) {
    let mut lines = BufReader::new(pipe).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if let Some(f) = &file {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap(), "{line}");
        }
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let mut log = log.lock().unwrap();
        if let Some(at) = line.find("offloaded ") {
            log.offload = Some(line[at..].trim_end_matches('.').to_string());
        }
        if log.tail.len() == TAIL {
            log.tail.pop_front();
        }
        log.tail.push_back(line);
    }
}

fn tail(log: &SyncMutex<Log>, n: usize) -> String {
    let log = log.lock().unwrap();
    let skip = log.tail.len().saturating_sub(n);
    log.tail.iter().skip(skip).map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n")
}

struct Loras {
    args: Vec<String>,
    /// Each adapter's strength, in the order they were given.
    scales: Vec<f32>,
    /// For the ready notice: `style.gguf ×0.8`.
    names: Vec<String>,
}

/// llama-server arguments for the model's own adapters, then the configured
/// ones. A configured file that is missing fails here, by name, rather than
/// as a load error in llama-server's log.
///
/// They all go in one `--lora`, comma-separated: llama-server keeps only the
/// last of repeated ones. Strengths are set once it is up (`set_scales`),
/// since `--lora-scaled` splits `FILE:SCALE` at a colon and so cannot take a
/// Windows path such as `C:\loras\style.gguf`.
fn lora_args(own: &[PathBuf], configured: &[LoraConfig]) -> Result<Loras> {
    let mut out = Loras { args: vec![], scales: vec![], names: vec![] };
    let mut paths = vec![];
    for path in own {
        paths.push(path.display().to_string());
        out.scales.push(1.0);
        out.names.push("from the model".into());
    }
    for lora in configured {
        let path = std::path::Path::new(&lora.path);
        if !path.is_file() {
            bail!("LoRA adapter not found: {} (from `lora` in the config)", lora.path);
        }
        paths.push(lora.path.clone());
        out.scales.push(lora.scale);
        let name = path.file_name().map_or(lora.path.clone(), |n| n.to_string_lossy().into_owned());
        out.names.push(if lora.scale == 1.0 { name } else { format!("{name} ×{}", lora.scale) });
    }
    if let Some(bad) = paths.iter().find(|p| p.contains(',')) {
        bail!("llama-server cannot load a LoRA adapter whose path has a comma in it: {bad}");
    }
    if !paths.is_empty() {
        out.args = vec!["--lora".into(), paths.join(",")];
    }
    Ok(out)
}

/// The body for llama-server's `POST /lora-adapters`, or None when every
/// adapter is at full strength, as it loads them.
fn scales_body(scales: &[f32]) -> Option<Value> {
    if scales.iter().all(|s| *s == 1.0) {
        return None;
    }
    Some(Value::Array(scales.iter().enumerate().map(|(id, scale)| json!({ "id": id, "scale": scale })).collect()))
}

/// A key set in `llama_args` (`--api-key K`, or the first line of
/// `--api-key-file F`), which shuttle then sends instead of making its own.
fn configured_key(args: &[String]) -> Result<Option<String>> {
    let value = |flag: &str| {
        let joined = format!("{flag}=");
        args.iter().enumerate().rev().find_map(|(i, a)| match a.strip_prefix(&joined) {
            Some(v) => Some(v.to_string()),
            None if a == flag => args.get(i + 1).cloned(),
            None => None,
        })
    };
    if let Some(keys) = value("--api-key") {
        // llama-server takes several, comma-separated; any one will do.
        return Ok(keys.split(',').next().map(str::to_string));
    }
    if let Some(file) = value("--api-key-file") {
        let text = std::fs::read_to_string(&file).with_context(|| format!("reading --api-key-file {file}"))?;
        return Ok(text.lines().map(str::trim).find(|l| !l.is_empty()).map(str::to_string));
    }
    Ok(None)
}

/// 128 random bits as hex, from the OS-seeded keys std gives every
/// `RandomState`; no crate needed for a key that lives as long as shuttle.
pub fn random_key() -> String {
    use std::hash::{BuildHasher, Hasher};
    let half = |salt: u64| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(salt);
        h.finish()
    };
    format!("{:016x}{:016x}", half(1), half(2))
}

fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").context("finding a free port")?;
    Ok(listener.local_addr()?.port())
}

/// Keep Ctrl-C, which only cancels a turn, from reaching the server too.
fn detach_from_ctrl_c(cmd: &mut tokio::process::Command) {
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
}

/// Make sure the server dies with shuttle, however shuttle ends: shuttle
/// leaves with `process::exit`, which runs no destructors, so `kill_on_drop`
/// alone is not enough.
pub fn reap_with_shuttle(child: &tokio::process::Child) {
    #[cfg(windows)]
    windows_job::assign(child);
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        CHILDREN.lock().unwrap().push(pid);
    }
}

#[cfg(unix)]
static CHILDREN: SyncMutex<Vec<u32>> = SyncMutex::new(Vec::new());

/// Stop any server still running. Call before exiting. On Windows the
/// servers are in a job that closes with shuttle, so there is nothing to do.
pub fn stop_all() {
    #[cfg(unix)]
    for pid in CHILDREN.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        unsafe {
            libc::kill(pid as i32, libc::SIGTERM);
        }
    }
}

#[cfg(windows)]
mod windows_job {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// One job for every server, never closed by hand: Windows closes it
    /// when shuttle ends, which kills whatever is in it.
    fn job() -> Option<usize> {
        static JOB: OnceLock<Option<usize>> = OnceLock::new();
        *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            (ok != 0).then_some(job as usize)
        })
    }

    pub fn assign(child: &tokio::process::Child) {
        if let (Some(job), Some(handle)) = (job(), child.raw_handle()) {
            unsafe {
                AssignProcessToJobObject(job as _, handle as _);
            }
        }
    }
}

/// Ollama's option names that llama-server takes too, mostly unchanged.
fn sampling(from: &Map<String, Value>, into: &mut Map<String, Value>) {
    for (key, value) in from {
        let key = match key.as_str() {
            "temperature" | "top_p" | "top_k" | "min_p" | "typical_p" | "repeat_penalty" | "repeat_last_n"
            | "presence_penalty" | "frequency_penalty" | "seed" | "stop" => key.as_str(),
            "num_predict" => "n_predict",
            // num_ctx is the server's --ctx-size; the rest have no equivalent.
            _ => continue,
        };
        into.insert(key.to_string(), value.clone());
    }
}

/// The chat request: our messages in OpenAI form, plus the model's sampling
/// defaults overridden by the config's [options].
fn request_body(messages: &[Message], tools: &[Value], opts: &ChatOptions, defaults: &Map<String, Value>) -> Value {
    let mut body = defaults.clone();
    if let Some(o) = opts.options.as_ref().and_then(Value::as_object) {
        sampling(o, &mut body);
    }
    body.insert("messages".into(), Value::Array(openai_messages(messages)));
    body.insert("stream".into(), true.into());
    // Streams `prompt_progress` while the prompt is read, before any token.
    body.insert("return_progress".into(), true.into());
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools.to_vec()));
    }
    if let Some(think) = opts.think {
        body.insert("chat_template_kwargs".into(), json!({ "enable_thinking": think }));
    }
    Value::Object(body)
}

/// OpenAI's format pairs each tool result with its call by id; we keep no
/// ids, so number the calls and give each result the next unanswered one.
fn openai_messages(messages: &[Message]) -> Vec<Value> {
    let mut unanswered: VecDeque<String> = VecDeque::new();
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        out.push(match m.role {
            Role::System => json!({ "role": "system", "content": m.content }),
            Role::User if m.images.is_empty() => json!({ "role": "user", "content": m.content }),
            Role::User => {
                let mut parts = vec![json!({ "type": "text", "text": m.content })];
                parts.extend(m.images.iter().map(|b64| {
                    let url = format!("data:{};base64,{b64}", crate::images::mime_of(b64));
                    json!({ "type": "image_url", "image_url": { "url": url } })
                }));
                json!({ "role": "user", "content": parts })
            }
            Role::Assistant if m.tool_calls.is_empty() => json!({ "role": "assistant", "content": m.content }),
            Role::Assistant => {
                unanswered.clear();
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(j, c)| {
                        let id = format!("call_{i}_{j}");
                        unanswered.push_back(id.clone());
                        let arguments = match &c.function.arguments {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        json!({ "id": id, "type": "function", "function": { "name": c.function.name, "arguments": arguments } })
                    })
                    .collect();
                json!({ "role": "assistant", "content": m.content, "tool_calls": calls })
            }
            Role::Tool => {
                let id = unanswered.pop_front().unwrap_or_else(|| format!("call_{i}"));
                json!({ "role": "tool", "tool_call_id": id, "name": m.tool_name, "content": m.content })
            }
        });
    }
    out
}

/// Some chat templates leave the opening `<think>` to the model, and
/// llama-server then passes it through as reasoning text. Drop it.
#[derive(Default)]
struct ThinkTags {
    start: String,
    started: bool,
    /// The tag came on its own; its newline may open the next piece.
    trim_next: bool,
}

impl ThinkTags {
    fn push(&mut self, piece: &str) -> Option<String> {
        if self.started {
            let mut piece = piece.replace("</think>", "");
            if self.trim_next {
                piece = piece.trim_start_matches('\n').to_string();
                self.trim_next = piece.is_empty();
            }
            return Some(piece).filter(|s| !s.is_empty());
        }
        self.start.push_str(piece);
        let trimmed = self.start.trim_start();
        if "<think>".starts_with(trimmed) && trimmed.len() < "<think>".len() {
            return None;
        }
        self.started = true;
        let rest = trimmed.strip_prefix("<think>").unwrap_or(trimmed).trim_start_matches('\n').to_string();
        self.start.clear();
        self.trim_next = rest.is_empty();
        Some(rest).filter(|s| !s.is_empty())
    }
}

/// llama-server's error bodies are `{"error": {"message": ...}}`.
fn error_message(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| body.trim().to_string())
}

#[async_trait]
impl Backend for LlamaCpp {
    /// Pulled by Ollama's server into the store llama-server reads; Ollama
    /// has to be running for this, though not for using what it pulled.
    async fn pull(&self, model: &str, insecure: bool, events: &Events) -> Result<()> {
        self.ollama.pull_model(model, insecure, events).await.map_err(|e| {
            if e.to_string().contains("cannot reach ollama") {
                e.context("pulling uses Ollama's server: start Ollama (llama-server then runs what it downloads)")
            } else {
                e
            }
        })
    }

    /// Removed by Ollama's server too, which knows the files models share.
    async fn remove(&self, model: &str) -> Result<()> {
        // A llama-server still running it would hold its file open.
        let mut slot = self.server.lock().await;
        if slot.as_ref().is_some_and(|s| same_model(&s.model, model)) {
            if let Some(mut old) = slot.take() {
                let _ = old.child.kill().await;
            }
        }
        self.ollama.remove_model(model).await.map_err(|e| {
            if e.to_string().contains("cannot reach ollama") {
                e.context("removing a model uses Ollama's server: start Ollama")
            } else {
                e
            }
        })
    }

    async fn list_models(&self) -> Result<Vec<String>> {
        Ok(store::list())
    }

    async fn show(&self, model: &str) -> Result<ModelCard> {
        let stored = store::resolve(model)?;
        let meta = gguf::read(&stored.gguf).unwrap_or_default();
        // llama.cpp renders the GGUF's own template, so that is what decides
        // whether tool definitions and thinking reach the model.
        let template = meta.chat_template.as_deref().unwrap_or("");
        let mut capabilities = vec!["completion".to_string()];
        if template.contains("tools") {
            capabilities.push("tools".into());
        }
        if template.contains("<think>") || template.contains("enable_thinking") || template.contains("reasoning") {
            capabilities.push("thinking".into());
        }
        // llama-server reads images only through a separate projector file.
        if stored.projector.is_some() {
            capabilities.push("vision".into());
        }
        let or = |a: &str, b: Option<&str>| if a.is_empty() { b.unwrap_or("").to_string() } else { a.to_string() };
        let details = ModelDetails {
            family: or(&stored.info.model_family, Some(&meta.architecture)),
            parameter_size: or(&stored.info.model_type, meta.size_label.as_deref()),
            quantization_level: or(&stored.info.file_type, meta.quantization()),
            format: "gguf".into(),
        };
        let mut model_info = std::collections::BTreeMap::new();
        if let Some(n) = meta.context_length {
            model_info.insert(format!("{}.context_length", meta.architecture), Value::from(n));
        }
        // Ollama's `parameters` text: one `key value` per line.
        let mut parameters = String::new();
        for (key, value) in &stored.params {
            let values = match value {
                Value::Array(items) => items.clone(),
                v => vec![v.clone()],
            };
            for v in values {
                let shown = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
                parameters.push_str(&format!("{key} {shown}\n"));
            }
        }
        Ok(ModelCard { name: model.to_string(), capabilities, details, model_info, parameters })
    }

    async fn running(&self) -> Result<Vec<RunningModel>> {
        let slot = self.server.lock().await;
        Ok(slot.iter().map(|s| RunningModel { name: s.model.clone(), context_length: s.n_ctx }).collect())
    }

    async fn chat_stream(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[Value],
        opts: ChatOptions,
        events: &Events,
    ) -> Result<Message> {
        let _ = events.send(Event::Request);
        let (base, key, defaults) = self.ensure(model, events).await?;
        let body = request_body(messages, tools, &opts, &defaults);
        let resp = self
            .http
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&key)
            .json(&body)
            .send()
            .await
            .context("sending the request to llama-server")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("llama-server {status}: {}", error_message(&text));
        }

        let mut assembled = Message::new(Role::Assistant, "");
        // Tool calls arrive in pieces, keyed by index: (name, arguments).
        let mut calls: Vec<(String, String)> = vec![];
        let mut think = ThinkTags::default();
        let mut stream = resp.bytes_stream();
        // Bytes, not text: a chunk can end partway through a character, so
        // only whole lines are decoded.
        let mut buf: Vec<u8> = Vec::new();
        let (mut thinking_guard, mut reply_guard) = Default::default();
        let mut looped = false;
        'read: while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk.context("reading from llama-server")?);
            while let Some(end) = buf.iter().position(|b| *b == b'\n') {
                let bytes: Vec<u8> = buf.drain(..=end).collect();
                let line = String::from_utf8_lossy(&bytes);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'read;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(e) = v.get("error") {
                    bail!("llama-server: {}", e.get("message").and_then(Value::as_str).unwrap_or(&e.to_string()));
                }
                if let Some(p) = v.get("prompt_progress") {
                    let n = |k: &str| p.get(k).and_then(Value::as_u64).unwrap_or(0);
                    let (total, cached, done) = (n("total"), n("cache"), n("processed"));
                    if done < total {
                        let reused = if cached > 0 { format!(", {cached} reused") } else { String::new() };
                        let _ = events.send(Event::Status(format!("reading prompt · {done}/{total} tokens{reused}")));
                    }
                }
                let Some(delta) = v.pointer("/choices/0/delta") else { continue };
                if let Some(t) = delta.get("reasoning_content").and_then(Value::as_str) {
                    if let Some(t) = think.push(t) {
                        let thinking = assembled.thinking.get_or_insert_with(String::new);
                        thinking.push_str(&t);
                        let _ = events.send(Event::Thinking(t));
                        looped |= LoopGuard::trip(&mut thinking_guard, thinking);
                    }
                }
                if let Some(t) = delta.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    assembled.content.push_str(t);
                    let _ = events.send(Event::Token(t.to_string()));
                    looped |= LoopGuard::trip(&mut reply_guard, &mut assembled.content);
                }
                // Returning drops the response, which closes the connection
                // and stops llama-server generating.
                if looped {
                    break 'read;
                }
                for call in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    let index = call.get("index").and_then(Value::as_u64).map_or(calls.len(), |i| i as usize);
                    if calls.len() <= index {
                        calls.resize(index + 1, Default::default());
                    }
                    let f = call.get("function");
                    if let Some(name) = f.and_then(|f| f.get("name")).and_then(Value::as_str) {
                        calls[index].0.push_str(name);
                    }
                    if let Some(args) = f.and_then(|f| f.get("arguments")).and_then(Value::as_str) {
                        calls[index].1.push_str(args);
                    }
                }
            }
        }
        for (name, args) in calls.into_iter().filter(|(name, _)| !name.is_empty()) {
            let arguments = serde_json::from_str(&args).unwrap_or(Value::String(args));
            assembled.tool_calls.push(ToolCall { function: FunctionCall { name, arguments } });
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

    #[test]
    fn makes_a_fresh_key_unless_llama_args_sets_one() {
        let (a, b) = (random_key(), random_key());
        assert_eq!(a.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(configured_key(&args(&["--n-gpu-layers", "20"])).unwrap(), None);
        assert_eq!(configured_key(&args(&["--api-key", "k1,k2"])).unwrap().as_deref(), Some("k1"));
        assert_eq!(configured_key(&args(&["--api-key=mine"])).unwrap().as_deref(), Some("mine"));
        let file = std::env::temp_dir().join(format!("shuttle-key-{}", std::process::id()));
        std::fs::write(&file, "\n  filed \nother\n").unwrap();
        let from_file = configured_key(&args(&["--api-key-file", &file.display().to_string()]));
        std::fs::remove_file(&file).unwrap();
        assert_eq!(from_file.unwrap().as_deref(), Some("filed"));
        assert!(configured_key(&args(&["--api-key-file", "no/such/file"])).is_err());
    }

    #[test]
    fn images_go_as_data_urls_beside_the_text() {
        let png = crate::images::encode(b"\x89PNG\r\n\x1a\n");
        let msg = Message { images: vec![png.clone()], ..Message::new(Role::User, "what's this?") };
        let out = openai_messages(&[Message::new(Role::User, "plain"), msg]);
        assert_eq!(out[0]["content"], "plain");
        assert_eq!(out[1]["content"][0], json!({ "type": "text", "text": "what's this?" }));
        assert_eq!(out[1]["content"][1]["image_url"]["url"], format!("data:image/png;base64,{png}"));
    }

    #[test]
    fn tool_results_answer_calls_in_order() {
        let mut call = Message::new(Role::Assistant, "");
        for name in ["a", "b"] {
            call.tool_calls.push(ToolCall { function: FunctionCall { name: name.into(), arguments: json!({"x": 1}) } });
        }
        let msgs = [Message::new(Role::User, "hi"), call, Message::tool_result("a", "1"), Message::tool_result("b", "2")];
        let out = openai_messages(&msgs);
        assert_eq!(out[1]["tool_calls"][0]["id"], "call_1_0");
        assert_eq!(out[1]["tool_calls"][0]["function"]["arguments"], "{\"x\":1}");
        assert_eq!(out[2]["tool_call_id"], "call_1_0");
        assert_eq!(out[3]["tool_call_id"], "call_1_1");
    }

    #[test]
    fn opening_think_tag_is_dropped_even_when_split() {
        let mut t = ThinkTags::default();
        assert_eq!(t.push("<thi"), None);
        assert_eq!(t.push("nk>\nOkay"), Some("Okay".into()));
        assert_eq!(t.push(" so</think>"), Some(" so".into()));
        let mut t = ThinkTags::default();
        assert_eq!(t.push("<think>"), None);
        assert_eq!(t.push("\nHmm"), Some("Hmm".into()));
        let mut t = ThinkTags::default();
        assert_eq!(t.push("Plain start"), Some("Plain start".into()));
    }

    #[test]
    fn loras_load_in_one_flag_with_their_strengths_set_after() {
        let dir = std::env::temp_dir().join(format!("shuttle-lora-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let style = dir.join("style.gguf");
        std::fs::write(&style, b"").unwrap();
        let style_path = style.display().to_string();
        let own = vec![PathBuf::from("blobs/sha256-abc")];
        let configured = vec![LoraConfig { path: style_path.clone(), scale: 0.5, model: None }];
        let loras = lora_args(&own, &configured).unwrap();
        assert_eq!(loras.args, ["--lora".to_string(), format!("blobs/sha256-abc,{style_path}")]);
        assert_eq!(loras.names, ["from the model", "style.gguf ×0.5"]);
        assert_eq!(
            scales_body(&loras.scales),
            Some(json!([{ "id": 0, "scale": 1.0 }, { "id": 1, "scale": 0.5 }]))
        );
        assert_eq!(scales_body(&[1.0]), None);
        assert!(lora_args(&[], &[]).unwrap().args.is_empty());

        let missing = vec![LoraConfig { path: dir.join("nope.gguf").display().to_string(), scale: 1.0, model: None }];
        assert!(lora_args(&[], &missing).err().unwrap().to_string().contains("nope.gguf"));
        assert!(lora_args(&[PathBuf::from("a,b.gguf")], &[]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_options_override_model_defaults() {
        let mut defaults = Map::new();
        sampling(&json!({"temperature": 0.6, "num_ctx": 4096, "stop": ["<x>"]}).as_object().unwrap().clone(), &mut defaults);
        assert!(defaults.get("num_ctx").is_none());
        let opts = ChatOptions { think: Some(false), options: Some(json!({"temperature": 0.2, "num_predict": 50})) };
        let body = request_body(&[], &[], &opts, &defaults);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["n_predict"], 50);
        assert_eq!(body["stop"][0], "<x>");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    }
}
