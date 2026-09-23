pub mod external;
pub mod fs;
pub mod shell;
pub mod web;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;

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
    pub fn builtin(cwd: std::path::PathBuf) -> Self {
        let tools: Vec<Box<dyn Tool>> = vec![
            Box::new(fs::ReadFile { root: cwd.clone() }),
            Box::new(fs::ListDir { root: cwd.clone() }),
            Box::new(fs::SearchFiles { root: cwd.clone() }),
            Box::new(fs::WriteFile { root: cwd.clone() }),
            Box::new(shell::RunCommand { cwd }),
            Box::new(web::FetchUrl::new()),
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
