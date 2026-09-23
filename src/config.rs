use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub host: String,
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
    pub tools: Vec<ExternalTool>,
    /// Give up if Ollama sends nothing at all for this long. Deliberately
    /// generous: a cold load of a large model is silent for minutes, while a
    /// wedged connection would otherwise hang the session forever.
    pub idle_timeout_secs: u64,
    /// Passed verbatim to Ollama as its `options` object, e.g. num_ctx,
    /// temperature, top_p, num_predict, repeat_penalty.
    pub options: toml::value::Table,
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
            host: "http://localhost:11434".into(),
            model: "qwen3.5:4b".into(),
            system_prompt: DEFAULT_SYSTEM.trim().into(),
            context_tokens: 24_000,
            max_tool_rounds: 12,
            auto_approve: false,
            think: None,
            show_thinking: false,
            tools: vec![],
            idle_timeout_secs: 600,
            // Must cover context_tokens: Ollama's own default window is far
            // smaller and it silently truncates anything past it.
            options: toml::value::Table::from_iter([("num_ctx".to_string(), toml::Value::Integer(32768))]),
        }
    }
}

const DEFAULT_SYSTEM: &str = r#"
You are a concise assistant running inside the user's terminal.
You have tools for reading files, listing and searching directories, running shell
commands, and fetching web pages. Use them when they help; do not guess at file
contents or command output when you can look. Keep answers short and concrete.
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
    out.push_str(&format!("Today's date: {}\n", chrono::Local::now().format("%Y-%m-%d")));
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

pub fn data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("beardo-shuttle")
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
