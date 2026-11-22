pub mod diff;
pub mod external;
pub mod fs;
pub mod mcp;
pub mod shell;
pub mod web;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncRead, AsyncReadExt};

/// Anything the model can call. Implement this to add an integration.
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// JSON Schema for the arguments object.
    fn parameters(&self) -> Value;
    /// Whether the user should confirm before this runs (side effects).
    fn needs_confirmation(&self, _args: &Value) -> bool {
        false
    }
    /// What this call is about to do, shown with the call and so before any
    /// approval: a diff for an edit, a warning for something unusual. Must
    /// not change anything.
    fn preview(&self, _args: &Value) -> Option<String> {
        None
    }
    async fn call(&self, args: Value) -> Result<String>;

    /// Ollama tool definition.
    fn definition(&self) -> Value {
        serde_json::json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": self.description(),
                "parameters": self.parameters(),
            }
        })
    }
}

pub struct Registry {
    pub tools: Vec<Box<dyn Tool>>,
}

impl Registry {
    pub fn builtin(
        cwd: std::path::PathBuf,
        search: crate::config::SearchConfig,
        web: crate::config::WebConfig,
    ) -> Self {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(fs::ReadFile { root: cwd.clone() }),
            Box::new(fs::ListDir { root: cwd.clone() }),
            Box::new(fs::SearchFiles { root: cwd.clone() }),
            Box::new(fs::WriteFile { root: cwd.clone() }),
            Box::new(fs::EditFile { root: cwd.clone() }),
            Box::new(shell::RunCommand { cwd }),
            Box::new(web::FetchUrl::new(web)),
            Box::new(web::WebSearch::new(search)),
        ];
        Self { tools }
    }

    pub fn register(&mut self, tool: Box<dyn Tool>) {
        self.tools.retain(|t| t.name() != tool.name());
        self.tools.push(tool);
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools.iter().find(|t| t.name() == name).map(|t| t.as_ref())
    }

    pub fn definitions(&self) -> Vec<Value> {
        self.tools.iter().map(|t| t.definition()).collect()
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name()).collect()
    }
}

/// Ceiling on what any tool hands back to the model.
pub const MAX_OUTPUT: usize = 24_000;

/// Cap tool output so one call can't blow the context budget.
pub fn truncate(s: String, max_chars: usize) -> String {
    if s.len() <= max_chars {
        return s;
    }
    let mut end = max_chars;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n...[truncated {} chars]", &s[..end], s.len() - end)
}

/// What a pipe has produced so far: the first `cap` bytes plus a total count.
#[derive(Default)]
pub struct Captured {
    pub kept: Vec<u8>,
    pub total: usize,
}

impl Captured {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.kept).into_owned()
    }

    /// A note for the model when some of the stream was dropped.
    pub fn clip_note(&self, section: &str) -> String {
        if self.total > self.kept.len() {
            format!("
[{section} truncated: kept {} of {} bytes]", self.kept.len(), self.total)
        } else {
            String::new()
        }
    }
}

/// Keep the first `cap` bytes but keep draining to the end, so a chatty child
/// never blocks on a full pipe and never costs us more than `cap` of memory.
/// Writes into a shared sink so the caller can still read what arrived if it
/// has to give up on the stream (timeout, or a background process holding
/// the pipe open).
pub async fn capture(mut reader: impl AsyncRead + Unpin, cap: usize, sink: Arc<Mutex<Captured>>) {
    let mut buf = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let mut s = sink.lock().unwrap();
                s.total += n;
                let take = cap.saturating_sub(s.kept.len()).min(n);
                s.kept.extend_from_slice(&buf[..take]);
            }
        }
    }
}
