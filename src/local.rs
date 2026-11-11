//! In-process inference through mistral.rs: `backend = "local"`.
//!
//! `model` is either a path to a `.gguf` file or the name of a model Ollama
//! has already pulled (`qwen3:1.7b`), whose GGUF blob is loaded straight from
//! Ollama's store without going through its server. mistral.rs reads the chat
//! template and tokenizer from the GGUF and parses the model's tool calls, so
//! none of that is done here.

use crate::backend::Backend;
use crate::events::{Event, Events};
use crate::ollama::{ChatOptions, FunctionCall, Message, ModelCard, ModelDetails, Role, RunningModel, ToolCall};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use mistralrs::{
    ChatCompletionChunkResponse, ChunkChoice, Delta, DeviceMapSetting, GgufModelBuilder, Model, RequestBuilder, Response,
    TextMessageRole, Tool, ToolChoice,
};
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

pub struct Local {
    /// The one model held in memory; asking for another replaces it.
    loaded: Mutex<Option<(String, Arc<Model>)>>,
}

impl Local {
    pub fn new(_config: &crate::config::Config) -> Self {
        Self { loaded: Mutex::new(None) }
    }

    async fn model(&self, name: &str, events: &Events) -> Result<Arc<Model>> {
        let mut slot = self.loaded.lock().await;
        if let Some((loaded, model)) = slot.as_ref() {
            if loaded == name {
                return Ok(model.clone());
            }
        }
        // Free the old weights before reading the new ones.
        *slot = None;
        let (dir, file) = resolve(name)?;
        // Dropping the build future does not stop mistral.rs's loader
        // threads, so Ctrl-C quits the process while this runs.
        let _uncancellable = crate::interrupt::uncancellable();
        // Report progress from a task of its own: the build may block the
        // thread it is polled on.
        progress::capture_logs();
        let reporter = {
            let (name, events) = (name.to_string(), events.clone());
            progress::AbortOnDrop(tokio::spawn(async move {
                let mut probe = progress::Probe::new();
                let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
                loop {
                    tick.tick().await;
                    if events.send(Event::Status(probe.status(&name))).is_err() {
                        return;
                    }
                }
            }))
        };
        let started = std::time::Instant::now();
        // This build runs on the CPU only. mistral.rs's automatic device map
        // refuses any model larger than the RAM free at this instant, which on
        // a busy machine rejects even a 1 GB model; the OS can page instead.
        let built = GgufModelBuilder::new(dir.to_string_lossy(), vec![file])
            .with_force_cpu()
            .with_device_mapping(DeviceMapSetting::dummy())
            .build()
            .await;
        drop(reporter);
        let model = Arc::new(built.map_err(|e| anyhow!("loading {name}: {e:#}"))?);
        let _ = events.send(Event::Notice(format!(
            "[loaded {name} in {}s, {} in memory]",
            started.elapsed().as_secs(),
            progress::resident().map_or("?".into(), progress::gb),
        )));
        // The notice ended the spinner; the request is still waiting.
        let _ = events.send(Event::Request);
        *slot = Some((name.to_string(), model.clone()));
        Ok(model)
    }
}

fn ollama_root() -> PathBuf {
    std::env::var_os("OLLAMA_MODELS")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".ollama").join("models")))
        .unwrap_or_else(|| PathBuf::from(".ollama/models"))
}

/// `qwen3:1.7b` -> manifests/registry.ollama.ai/library/qwen3/1.7b
fn manifest_path(name: &str) -> PathBuf {
    let (repo, tag) = name.split_once(':').unwrap_or((name, "latest"));
    let repo = if repo.contains('/') { repo.to_string() } else { format!("library/{repo}") };
    ollama_root().join("manifests").join("registry.ollama.ai").join(repo).join(tag)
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

/// What Ollama records about a model in the config blob its manifest points to.
#[derive(Deserialize, Default)]
struct OllamaConfig {
    #[serde(default)]
    model_family: String,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    file_type: String,
}

fn blob(digest: &str) -> PathBuf {
    ollama_root().join("blobs").join(digest.replace(':', "-"))
}

fn read_manifest(name: &str) -> Result<Manifest> {
    let path = manifest_path(name);
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("model `{name}` not found (looked for {})", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
}

/// The directory and file name of the GGUF behind a model name.
fn resolve(name: &str) -> Result<(PathBuf, String)> {
    let direct = Path::new(name);
    if name.ends_with(".gguf") {
        let file = direct.file_name().and_then(|f| f.to_str()).ok_or_else(|| anyhow!("bad path `{name}`"))?;
        if !direct.is_file() {
            bail!("no such file: {name}");
        }
        let dir = direct.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        return Ok((dir.to_path_buf(), file.to_string()));
    }
    let manifest = read_manifest(name)?;
    let layer = manifest
        .layers
        .iter()
        .find(|l| l.media_type == "application/vnd.ollama.image.model")
        .ok_or_else(|| anyhow!("`{name}` has no model layer"))?;
    let path = blob(&layer.digest);
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or_default().to_string();
    Ok((path.parent().unwrap().to_path_buf(), file))
}

fn collect_names(dir: &Path, prefix: &str, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if e.path().is_dir() {
            collect_names(&e.path(), &format!("{prefix}{name}/"), out);
        } else {
            // prefix is `<namespace>/<model>/`; `library/` is implied.
            let repo = prefix.trim_end_matches('/');
            let repo = repo.strip_prefix("library/").unwrap_or(repo);
            out.push(format!("{repo}:{name}"));
        }
    }
}

#[async_trait]
impl Backend for Local {
    async fn list_models(&self) -> Result<Vec<String>> {
        let mut names = vec![];
        collect_names(&ollama_root().join("manifests").join("registry.ollama.ai"), "", &mut names);
        // Embedding models are not chat models.
        names.retain(|n| !n.contains("embed"));
        names.sort();
        Ok(names)
    }

    async fn show(&self, model: &str) -> Result<ModelCard> {
        let (_, file) = resolve(model)?;
        let mut details = ModelDetails { format: "gguf".into(), ..Default::default() };
        if !model.ends_with(".gguf") {
            let manifest = read_manifest(model)?;
            let cfg: OllamaConfig = std::fs::read_to_string(blob(&manifest.config.digest))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default();
            details.family = cfg.model_family;
            details.parameter_size = cfg.model_type;
            details.quantization_level = cfg.file_type;
        } else {
            details.family = file;
        }
        Ok(ModelCard {
            name: model.to_string(),
            // mistral.rs templates tool definitions for any model whose chat
            // template supports them; the card cannot know which that is.
            capabilities: vec!["completion".into(), "tools".into()],
            details,
            model_info: Default::default(),
            parameters: String::new(),
        })
    }

    async fn running(&self) -> Result<Vec<RunningModel>> {
        let slot = self.loaded.lock().await;
        Ok(slot.iter().map(|(name, _)| RunningModel { name: name.clone(), context_length: None }).collect())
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
        let loaded = self.model(model, events).await?;
        let request = build_request(messages, tools, &opts)?;
        let mut stream = loaded.stream_chat_request(request).await.map_err(|e| anyhow!("{e:#}"))?;

        let mut assembled = Message::new(Role::Assistant, "");
        let mut hold = CallFilter::default();
        while let Some(resp) = stream.next().await {
            match resp {
                Response::Chunk(ChatCompletionChunkResponse { choices, .. }) => {
                    let Some(ChunkChoice { delta: Delta { content, reasoning_content, tool_calls, .. }, .. }) =
                        choices.into_iter().next()
                    else {
                        continue;
                    };
                    if let Some(t) = reasoning_content.filter(|t| !t.is_empty()) {
                        assembled.thinking.get_or_insert_with(String::new).push_str(&t);
                        let _ = events.send(Event::Thinking(t));
                    }
                    if let Some(t) = content.filter(|t| !t.is_empty()) {
                        if let Some(shown) = hold.push(&t) {
                            assembled.content.push_str(&shown);
                            let _ = events.send(Event::Token(shown));
                        }
                    }
                    for call in tool_calls.into_iter().flatten() {
                        let arguments = serde_json::from_str(&call.function.arguments)
                            .unwrap_or(Value::String(call.function.arguments));
                        assembled.tool_calls.push(ToolCall {
                            function: FunctionCall { name: call.function.name, arguments },
                        });
                    }
                }
                Response::Done(_) => break,
                Response::ModelError(msg, _) => bail!("model error: {msg}"),
                Response::InternalError(e) | Response::ValidationError(e) => bail!("{e:#}"),
                _ => {}
            }
        }
        // Text held back as a possible tool call: if the model made no parsed
        // call after all, it was ordinary reply text.
        if assembled.tool_calls.is_empty() {
            let rest = hold.finish();
            if !rest.is_empty() {
                assembled.content.push_str(&rest);
                let _ = events.send(Event::Token(rest));
            }
        }
        let _ = events.send(Event::ResponseEnd);
        Ok(assembled)
    }
}

fn build_request(messages: &[Message], tools: &[Value], opts: &ChatOptions) -> Result<RequestBuilder> {
    let mut req = RequestBuilder::new();
    for m in messages {
        req = match m.role {
            Role::System => req.add_message(TextMessageRole::System, &m.content),
            Role::User => req.add_message(TextMessageRole::User, &m.content),
            Role::Assistant if m.tool_calls.is_empty() => req.add_message(TextMessageRole::Assistant, &m.content),
            Role::Assistant => {
                let calls = m
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(index, c)| call_response(index, c))
                    .collect();
                req.add_message_with_tool_call(TextMessageRole::Assistant, &m.content, calls)
            }
            Role::Tool => req.add_tool_message(&m.content, m.tool_name.as_deref().unwrap_or("tool")),
        };
    }
    if !tools.is_empty() {
        let defs = tools
            .iter()
            .map(|t| serde_json::from_value::<Tool>(t.clone()).context("tool definition"))
            .collect::<Result<Vec<_>>>()?;
        req = req.set_tools(defs).set_tool_choice(ToolChoice::Auto);
    }
    if let Some(think) = opts.think {
        req = req.enable_thinking(think);
    }
    if let Some(o) = opts.options.as_ref().and_then(Value::as_object) {
        let f = |k: &str| o.get(k).and_then(Value::as_f64);
        if let Some(v) = f("temperature") { req = req.set_sampler_temperature(v); }
        if let Some(v) = f("top_p") { req = req.set_sampler_topp(v); }
        if let Some(v) = f("min_p") { req = req.set_sampler_minp(v); }
        if let Some(v) = f("top_k") { req = req.set_sampler_topk(v as usize); }
        if let Some(v) = f("frequency_penalty") { req = req.set_sampler_frequency_penalty(v as f32); }
        if let Some(v) = f("presence_penalty") { req = req.set_sampler_presence_penalty(v as f32); }
        // num_predict of -1 (Ollama's "no limit") is simply not applied.
        if let Some(v) = o.get("num_predict").and_then(Value::as_u64) { req = req.set_sampler_max_len(v as usize); }
    }
    Ok(req)
}

fn call_response(index: usize, c: &ToolCall) -> mistralrs::ToolCallResponse {
    mistralrs::ToolCallResponse {
        index,
        id: c.function.name.clone(),
        tp: mistralrs::ToolCallType::Function,
        function: mistralrs::CalledFunction {
            name: c.function.name.clone(),
            arguments: c.function.arguments.to_string(),
        },
    }
}

/// mistral.rs reports a tool call in `tool_calls`, but the model's raw
/// `<tool_call>` text also arrives as content. Keep that out of what is shown
/// and saved: text is released up to the tag, and the rest is held.
#[derive(Default)]
struct CallFilter {
    pending: String,
    in_call: bool,
}

const CALL_TAG: &str = "<tool_call>";

impl CallFilter {
    fn push(&mut self, text: &str) -> Option<String> {
        self.pending.push_str(text);
        if self.in_call {
            return None;
        }
        if let Some(at) = self.pending.find(CALL_TAG) {
            self.in_call = true;
            let out: String = self.pending.drain(..at).collect();
            return Some(out).filter(|o| !o.is_empty());
        }
        // Keep a trailing fragment that could still grow into the tag.
        let keep = (1..CALL_TAG.len())
            .rev()
            .find(|n| self.pending.ends_with(&CALL_TAG[..*n]))
            .unwrap_or(0);
        let out: String = self.pending.drain(..self.pending.len() - keep).collect();
        Some(out).filter(|o| !o.is_empty())
    }

    /// Whatever is still held.
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// What a model load is doing, for the spinner: the process's memory and
/// CPU, and the last thing mistral.rs logged.
mod progress {
    use std::sync::{Mutex, Once};
    use std::time::{Duration, Instant};
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    use tracing::subscriber::Interest;
    use tracing::{Level, Metadata};
    use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

    /// Memory flat and CPU idle this long reads as stuck.
    const STALL: Duration = Duration::from_secs(20);

    /// The latest INFO-or-worse line mistral.rs logged.
    static LAST: Mutex<Option<String>> = Mutex::new(None);

    /// Collect mistral.rs's log lines instead of letting it print them,
    /// which would scroll through the conversation for the whole session.
    pub fn capture_logs() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Capture));
        });
    }

    struct Capture;

    fn wanted(meta: &Metadata<'_>) -> bool {
        meta.is_event() && *meta.level() <= Level::INFO && meta.target().starts_with("mistralrs")
    }

    impl<S: tracing::Subscriber> Layer<S> for Capture {
        fn register_callsite(&self, meta: &'static Metadata<'static>) -> Interest {
            if wanted(meta) { Interest::always() } else { Interest::never() }
        }

        fn enabled(&self, meta: &Metadata<'_>, _: Context<'_, S>) -> bool {
            wanted(meta)
        }

        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            let mut message = Message(String::new());
            event.record(&mut message);
            let line = message.0.lines().next().unwrap_or("").trim().to_string();
            if !line.is_empty() {
                *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
            }
        }
    }

    struct Message(String);

    impl tracing::field::Visit for Message {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.0 = value.to_string();
            }
        }

        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }

    pub struct Probe {
        sys: System,
        pid: Option<Pid>,
        memory: u64,
        /// When memory last moved by more than a megabyte.
        moved: Instant,
    }

    impl Probe {
        pub fn new() -> Self {
            *LAST.lock().unwrap_or_else(|e| e.into_inner()) = None;
            Self { sys: System::new(), pid: sysinfo::get_current_pid().ok(), memory: 0, moved: Instant::now() }
        }

        /// One line: `loading qwen3:1.7b · 2.1 GB · 13.8 cores · <log line>`.
        pub fn status(&mut self, name: &str) -> String {
            let mut line = format!("loading {name}");
            if let Some(pid) = self.pid {
                let kind = ProcessRefreshKind::nothing().with_memory().with_cpu();
                self.sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, kind);
                if let Some(p) = self.sys.process(pid) {
                    if p.memory().abs_diff(self.memory) > 1 << 20 {
                        self.memory = p.memory();
                        self.moved = Instant::now();
                    }
                    // 100 is one core's worth.
                    let cores = p.cpu_usage() / 100.0;
                    line += &format!(" · {} · {cores:.1} cores", gb(p.memory()));
                    let flat = self.moved.elapsed();
                    if flat >= STALL && cores < 0.2 {
                        line += &format!(" · no progress for {}s, Ctrl-C quits", flat.as_secs());
                    }
                }
            }
            if let Some(log) = LAST.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
                line += " · ";
                line += log;
            }
            line
        }
    }

    /// This process's resident memory in bytes.
    pub fn resident() -> Option<u64> {
        let pid = sysinfo::get_current_pid().ok()?;
        let mut sys = System::new();
        sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_memory());
        sys.process(pid).map(|p| p.memory())
    }

    pub fn gb(bytes: u64) -> String {
        format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64)
    }

    /// Stops the reporter however the load ends, including by being dropped.
    pub struct AbortOnDrop(pub tokio::task::JoinHandle<()>);

    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
}
