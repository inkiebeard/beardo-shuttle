use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Where models run: `ollama` (a server at `host`) or `llamacpp`
    /// (a `llama-server` that shuttle starts itself).
    pub backend: String,
    pub host: String,
    /// The `llama-server` program for the llamacpp backend: a name on PATH
    /// or a full path.
    pub llama_server: String,
    /// Extra arguments for `llama-server`, after shuttle's own, e.g.
    /// `["--n-gpu-layers", "20"]`.
    pub llama_args: Vec<String>,
    /// LoRA adapters for the llamacpp backend, on top of any the model was
    /// made with, e.g. `[{ path = "C:/loras/style.gguf", scale = 0.8,
    /// model = "qwen3:4b" }]`. One with a `model` only goes with that model.
    pub lora: Vec<LoraConfig>,
    pub model: String,
    pub system_prompt: String,
    /// Approximate context budget in tokens; older turns are dropped past this.
    pub context_tokens: usize,
    /// Max tool-call rounds per user turn before the loop gives up.
    pub max_tool_rounds: usize,
    /// Skip confirmation prompts for shell / write tools.
    pub auto_approve: bool,
    /// Some(false) turns off the model's thinking phase; omit for model default.
    pub think: Option<bool>,
    /// Print thinking tokens (dimmed) as they stream.
    pub show_thinking: bool,
    /// Render replies' Markdown (tables, emphasis, lists) for the terminal.
    /// Only applies when stdout is a terminal.
    pub markdown: bool,
    /// Wrap prose at this many columns, or the terminal's width if that is
    /// narrower. 0 means always the terminal's width.
    pub wrap_width: usize,
    pub tools: Vec<ExternalTool>,
    /// MCP servers to start; each one's tools are registered as
    /// `<server>__<tool>`.
    pub mcp_servers: Vec<McpServerConfig>,
    /// Local servers `/servers` can start on this machine, besides a ComfyUI
    /// install, which is found without being listed.
    pub servers: Vec<ServerConfig>,
    /// Limits on what `fetch_url` may reach and when it asks first.
    pub web: WebConfig,
    /// Reading replies aloud with Piper, in the window.
    pub tts: TtsConfig,
    /// Give up if the model server sends nothing at all for this long, or
    /// llama-server takes longer than this to load a model. Deliberately
    /// generous: a cold load of a large model is silent for minutes, while a
    /// wedged connection would otherwise hang the session forever.
    pub idle_timeout_secs: u64,
    /// Passed verbatim to Ollama as its `options` object, e.g. num_ctx,
    /// temperature, top_p, num_predict, repeat_penalty.
    pub options: toml::value::Table,
    /// Settings for the web_search tool.
    pub search: SearchConfig,
}

/// A LoRA adapter: a GGUF file made for the model it is used with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub path: String,
    /// How strongly it applies: 1 in full, 0 not at all.
    #[serde(default = "full_strength")]
    pub scale: f32,
    /// Only with this model; any model when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

fn full_strength() -> f32 {
    1.0
}

impl Config {
    /// The configured adapters that go with `model`.
    pub fn loras_for(&self, model: &str) -> Vec<LoraConfig> {
        self.lora
            .iter()
            .filter(|l| l.model.as_deref().is_none_or(|m| crate::ollama::same_model(m, model)))
            .cloned()
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchProvider { DuckDuckGo, Brave, SearXNG }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SafeSearch { Off, Moderate, Strict }

/// Print the enums by their config spelling.
macro_rules! config_name {
    ($t:ty) => {
        impl std::fmt::Display for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                let v = serde_json::to_value(self).map_err(|_| std::fmt::Error)?;
                f.write_str(v.as_str().unwrap_or_default())
            }
        }
    };
}
config_name!(SearchProvider);
config_name!(SafeSearch);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    pub provider: SearchProvider,
    /// Passed in the provider's own format: DuckDuckGo `kl` ("au-en"),
    /// Brave `country` ("AU"), SearXNG `language` ("en-AU").
    pub region: Option<String>,
    pub safe_search: SafeSearch,
    pub max_results: usize,
    /// Falls back to the BRAVE_API_KEY environment variable.
    pub brave_api_key: Option<String>,
    /// Base URL of a SearXNG instance with the JSON format enabled.
    pub searxng_url: Option<String>,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            provider: SearchProvider::DuckDuckGo,
            region: None,
            safe_search: SafeSearch::Moderate,
            max_results: 8,
            brave_api_key: None,
            searxng_url: None,
        }
    }
}

/// When `fetch_url` asks before running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FetchConfirm {
    /// Every fetch.
    Always,
    /// Only a URL that can carry data out: a query string or credentials.
    Queries,
    /// Never (private addresses stay blocked unless allowed below).
    Never,
}
config_name!(FetchConfirm);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    pub fetch_confirm: FetchConfirm,
    /// Let `fetch_url` reach loopback, private-network and link-local
    /// addresses (your other local services, cloud metadata endpoints).
    /// Such a fetch always asks first, whatever `fetch_confirm` says.
    pub allow_private_hosts: bool,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self { fetch_confirm: FetchConfirm::Queries, allow_private_hosts: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsConfig {
    /// The Piper program, or the folder holding it. Empty: a `piper` folder
    /// beside shuttle, then in shuttle's data directory, then PATH.
    pub piper: String,
    /// A voice's name (`en_GB-cori-high`) or the path to its `.onnx`.
    /// Empty: the first voice found beside Piper.
    pub voice: String,
    /// Speaking rate: 1.0 is the voice's own, 1.25 a quarter faster.
    pub speed: f32,
    /// Read each reply aloud when it finishes.
    pub auto_read: bool,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self { piper: String::new(), voice: String::new(), speed: 1.0, auto_read: false }
    }
}

/// An MCP server run as a child process speaking JSON-RPC over stdio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// Prefix for the server's tool names; letters, digits, `-` and `_`.
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment variables, on top of shuttle's own.
    #[serde(default)]
    pub env: std::collections::BTreeMap<String, String>,
    /// Ask before running this server's tools. On by default: a server's
    /// tools do whatever the server's author decided.
    #[serde(default = "yes")]
    pub confirm: bool,
    /// Tools (by the server's own names) that never ask.
    #[serde(default)]
    pub allow: Vec<String>,
    /// How long the server has to start and list its tools.
    #[serde(default = "default_mcp_startup")]
    pub startup_timeout_secs: u64,
    /// How long one tool call may take.
    #[serde(default = "default_mcp_call")]
    pub timeout_secs: u64,
}

/// A program that serves a page on this machine, such as ComfyUI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// What `/servers` calls it; letters, digits, `-` and `_`.
    pub name: String,
    /// Where it answers once it is up.
    pub url: String,
    /// A name on PATH or a full path.
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// The folder to run it in; empty for shuttle's own.
    #[serde(default)]
    pub dir: String,
    /// Extra environment variables, on top of shuttle's own.
    #[serde(default)]
    pub env: std::collections::BTreeMap<String, String>,
}

fn yes() -> bool {
    true
}
fn default_mcp_startup() -> u64 {
    30
}
fn default_mcp_call() -> u64 {
    120
}

/// Per-session settings: dotted config keys ("search.region",
/// "options.temperature") mapped to the value that replaces the configured
/// one. Any config key can be overridden this way without new code.
pub type Overrides = serde_json::Map<String, serde_json::Value>;

impl Config {
    /// Apply each override in turn. One that no longer fits (the key was
    /// removed, or the value has the wrong type) is skipped and reported
    /// rather than failing the rest.
    pub fn with_overrides(&self, overrides: &Overrides) -> (Self, Vec<String>) {
        let mut config = self.clone();
        let mut problems = vec![];
        for (key, value) in overrides {
            match config.with_setting(key, value) {
                Ok(c) => config = c,
                Err(e) => problems.push(format!("{key}: {e:#}")),
            }
        }
        (config, problems)
    }

    /// A copy with one dotted key replaced, checked by round-tripping the
    /// whole config through serde so a bad type is caught here.
    pub fn with_setting(&self, key: &str, value: &serde_json::Value) -> Result<Self> {
        let mut tree = serde_json::to_value(self)?;
        set_path(&mut tree, key, value.clone())?;
        serde_json::from_value(tree).map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// Only existing keys may be set, so a typo fails loudly instead of being
/// ignored by serde. `options` is free-form: it goes to Ollama verbatim.
fn set_path(tree: &mut serde_json::Value, key: &str, value: serde_json::Value) -> Result<()> {
    let free_form = key.starts_with("options.");
    let mut node = tree;
    let mut parts = key.split('.').peekable();
    while let Some(part) = parts.next() {
        let obj = node
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("unknown setting `{key}`"))?;
        if part.is_empty() || !(free_form || obj.contains_key(part)) {
            anyhow::bail!("unknown setting `{key}`");
        }
        if parts.peek().is_none() {
            obj.insert(part.to_string(), value);
            return Ok(());
        }
        node = obj.entry(part).or_insert_with(|| serde_json::json!({}));
    }
    anyhow::bail!("empty setting name")
}

/// Read a /set value as TOML (so `5`, `0.2`, `true`, `["a"]` and quoted
/// strings keep their type), falling back to a bare string. `null` clears an
/// optional setting.
pub fn parse_setting_value(raw: &str) -> serde_json::Value {
    if raw == "null" {
        return serde_json::Value::Null;
    }
    toml::from_str::<toml::Table>(&format!("v = {raw}"))
        .ok()
        .and_then(|mut t| t.remove("v"))
        .and_then(|v| serde_json::to_value(v).ok())
        .unwrap_or_else(|| serde_json::Value::String(raw.to_string()))
}

/// A tool implemented by an external executable. Arguments arrive as JSON on
/// stdin; whatever the process prints to stdout is returned to the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalTool {
    pub name: String,
    pub description: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "empty_schema")]
    pub parameters: serde_json::Value,
    #[serde(default)]
    pub confirm: bool,
    /// Kill the process if it runs longer than this.
    #[serde(default = "default_tool_timeout")]
    pub timeout_secs: u64,
}

fn default_tool_timeout() -> u64 {
    60
}

fn empty_schema() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {} })
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: "ollama".into(),
            host: "http://localhost:11434".into(),
            llama_server: "llama-server".into(),
            llama_args: vec![],
            lora: vec![],
            model: "qwen3.5:4b".into(),
            system_prompt: DEFAULT_SYSTEM.trim().into(),
            context_tokens: 24_000,
            max_tool_rounds: 12,
            auto_approve: false,
            think: None,
            show_thinking: false,
            markdown: true,
            wrap_width: 100,
            tools: vec![],
            mcp_servers: vec![],
            servers: vec![],
            web: WebConfig::default(),
            tts: TtsConfig::default(),
            idle_timeout_secs: 600,
            // Must cover context_tokens: Ollama's own default window is far
            // smaller and it silently truncates anything past it.
            options: toml::value::Table::from_iter([("num_ctx".to_string(), toml::Value::Integer(32768))]),
            search: SearchConfig::default(),
        }
    }
}

const DEFAULT_SYSTEM: &str = r#"
You are a concise assistant running inside the user's terminal.
You have tools for reading and editing files, listing and searching directories, running
shell commands, searching the web, and fetching web pages. Use them when they help; do not
guess at file contents or command output when you can look. To change part of an existing
file, read it and then use edit_file with text copied exactly from what you read; use
write_file only for new files or complete rewrites. Keep answers short and concrete.
"#;

/// Facts about the machine, refreshed on every session load so the model
/// never has to guess at paths or the platform.
pub fn environment() -> String {
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let home = dirs::home_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "unknown".into());
    let os = match std::env::consts::OS {
        "macos" => "macOS",
        "linux" => "Linux",
        "windows" => "Windows",
        other => other,
    };
    let mut out = String::from("<environment>\n");
    out.push_str(&format!("Working directory: {cwd}\n"));
    out.push_str(&format!("Home directory: {home}\n"));
    out.push_str(&format!("Platform: {os} {}\n", std::env::consts::ARCH));
    out.push_str(&format!("Today's date: {}\n", chrono::Local::now().format("%A %Y-%m-%d")));
    out.push_str("</environment>\n\n");
    out.push_str(PATH_GUIDANCE);
    out
}

const PATH_GUIDANCE: &str = "Relative paths in tool calls resolve against the working directory. Paths starting with ~ expand to the home directory. Never guess at conventions from another platform, such as /home/<user>; use the paths given above.";

pub fn config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("beardo-shuttle")
}

#[cfg(not(test))]
pub fn data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("beardo-shuttle")
}

/// Tests that save a session (any `Agent::turn`) write here, never into
/// the user's own sessions.
#[cfg(test)]
pub fn data_dir() -> PathBuf {
    std::env::temp_dir().join(format!("beardo-shuttle-test-{}", std::process::id()))
}

impl Config {
    /// The `[options]` table as JSON, or None when empty.
    pub fn options_json(&self) -> Option<serde_json::Value> {
        if self.options.is_empty() {
            return None;
        }
        serde_json::to_value(&self.options).ok()
    }

    /// The context window we asked Ollama for, if set explicitly.
    pub fn requested_num_ctx(&self) -> Option<u64> {
        self.options.get("num_ctx")?.as_integer()?.try_into().ok()
    }

    pub fn path() -> PathBuf {
        config_dir().join("config.toml")
    }

    pub fn load() -> Result<Self> {
        let path = Self::path();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn write_default() -> Result<PathBuf> {
        let path = Self::path();
        std::fs::create_dir_all(path.parent().unwrap())?;
        let mut cfg = Self::default();
        cfg.tools.push(ExternalTool {
            name: "example_echo".into(),
            description: "Example external tool: echoes its JSON arguments back.".into(),
            command: if cfg!(windows) { "more" } else { "cat" }.into(),
            args: vec![],
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }),
            confirm: false,
            timeout_secs: default_tool_timeout(),
        });
        std::fs::write(&path, toml::to_string_pretty(&cfg)?)?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn overrides_nested_and_free_form_keys() {
        let mut o = Overrides::new();
        o.insert("search.region".into(), json!("au-en"));
        o.insert("search.max_results".into(), parse_setting_value("5"));
        o.insert("options.temperature".into(), parse_setting_value("0.2"));
        o.insert("think".into(), parse_setting_value("false"));
        let (c, problems) = Config::default().with_overrides(&o);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(c.search.region.as_deref(), Some("au-en"));
        assert_eq!(c.search.max_results, 5);
        assert_eq!(c.options["temperature"].as_float(), Some(0.2));
        assert_eq!(c.options["num_ctx"].as_integer(), Some(32768));
        assert_eq!(c.think, Some(false));
    }

    #[test]
    fn rejects_unknown_keys_and_bad_types_but_keeps_the_rest() {
        let mut o = Overrides::new();
        o.insert("serch.region".into(), json!("au-en"));
        o.insert("context_tokens".into(), json!("lots"));
        o.insert("search.provider".into(), json!("brave"));
        let (c, problems) = Config::default().with_overrides(&o);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert_eq!(c.search.provider, SearchProvider::Brave);
        assert_eq!(c.context_tokens, 24_000);
    }

    #[test]
    fn loras_come_from_the_config_or_a_set_and_keep_to_their_model() {
        let c: Config = toml::from_str(
            "[[lora]]\npath = \"a.gguf\"\n[[lora]]\npath = \"b.gguf\"\nscale = 0.5\nmodel = \"qwen3:4b\"",
        )
        .unwrap();
        assert_eq!(c.lora[0].scale, 1.0);
        let paths = |m: &str| c.loras_for(m).into_iter().map(|l| l.path).collect::<Vec<_>>();
        assert_eq!(paths("qwen3:4b"), ["a.gguf", "b.gguf"]);
        assert_eq!(paths("gemma4:e4b"), ["a.gguf"]);

        let set = Config::default()
            .with_setting("lora", &parse_setting_value("[{ path = \"c.gguf\", scale = 0.3 }]"))
            .unwrap();
        assert_eq!(set.lora, [LoraConfig { path: "c.gguf".into(), scale: 0.3, model: None }]);
    }

    #[test]
    fn web_and_mcp_settings_round_trip_through_toml() {
        let mut c = Config::default();
        c.mcp_servers.push(McpServerConfig {
            name: "files".into(),
            command: "npx".into(),
            args: vec!["-y".into(), "server".into()],
            env: [("TOKEN".to_string(), "x".to_string())].into(),
            confirm: true,
            allow: vec!["read".into()],
            startup_timeout_secs: 30,
            timeout_secs: 120,
        });
        let text = toml::to_string_pretty(&c).expect("a default config must serialize");
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back.web.fetch_confirm, FetchConfirm::Queries);
        assert!(!back.web.allow_private_hosts);
        assert_eq!(back.mcp_servers[0].env["TOKEN"], "x");
        // A server entry only needs a name and a command.
        let minimal: Config =
            toml::from_str("[[mcp_servers]]\nname = \"a\"\ncommand = \"b\"\n[web]\nfetch_confirm = \"always\"").unwrap();
        assert!(minimal.mcp_servers[0].confirm);
        assert_eq!(minimal.web.fetch_confirm, FetchConfirm::Always);
        // And /set reaches the web policy.
        let (c, problems) = Config::default().with_overrides(&Overrides::from_iter([(
            "web.fetch_confirm".to_string(),
            json!("never"),
        )]));
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(c.web.fetch_confirm, FetchConfirm::Never);
    }

    #[test]
    fn setting_values_parse_as_toml_or_fall_back_to_strings() {
        assert_eq!(parse_setting_value("au-en"), json!("au-en"));
        assert_eq!(parse_setting_value("\"a b\""), json!("a b"));
        assert_eq!(parse_setting_value("12"), json!(12));
        assert_eq!(parse_setting_value("null"), json!(null));
    }
}
