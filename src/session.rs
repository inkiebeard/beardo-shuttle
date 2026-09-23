use crate::config::data_dir;
use crate::ollama::{Message, Role};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Serialize, Deserialize)]
pub struct Session {
    pub name: String,
    pub model: String,
    pub created: DateTime<Utc>,
    pub updated: DateTime<Utc>,
    pub messages: Vec<Message>,
}

fn sessions_dir() -> PathBuf {
    data_dir().join("sessions")
}

fn path_for(name: &str) -> PathBuf {
    sessions_dir().join(format!("{name}.json"))
}

impl Session {
    pub fn new(name: &str, model: &str, system_prompt: &str) -> Self {
        let now = Utc::now();
        Self {
            name: name.to_string(),
            model: model.to_string(),
            created: now,
            updated: now,
            messages: vec![Message::new(Role::System, system_prompt)],
        }
    }

    /// Load a session, keeping whichever model it was last used with. Pass
    /// `default_model` for the case where the session is new.
    pub fn load_or_new(name: &str, default_model: &str, system_prompt: &str) -> Result<Self> {
        let path = path_for(name);
        if !path.exists() {
            return Ok(Self::new(name, default_model, system_prompt));
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut session: Session = serde_json::from_str(&raw)?;
        if session.model.is_empty() {
            session.model = default_model.to_string();
        }
        Ok(session)
    }

    pub fn save(&mut self) -> Result<()> {
        self.updated = Utc::now();
        std::fs::create_dir_all(sessions_dir())?;
        let path = path_for(&self.name);
        std::fs::write(&path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", path.display()))
    }

    /// Rewrite the system turn from the configured prompt plus current
    /// environment facts. Called on load so a resumed session never carries a
    /// stale working directory or date into a request.
    pub fn refresh_system(&mut self, base_prompt: &str) {
        let content = format!("{base_prompt}\n\n{}", crate::config::environment());
        match self.messages.first_mut() {
            Some(m) if m.role == Role::System => m.content = content,
            _ => self.messages.insert(0, Message::new(Role::System, content)),
        }
    }

    pub fn push(&mut self, msg: Message) {
        self.messages.push(msg);
    }

    /// Rough token estimate: ~4 chars per token.
    fn estimate_tokens(m: &Message) -> usize {
        let calls: usize = m
            .tool_calls
            .iter()
            .map(|c| c.function.name.len() + c.function.arguments.to_string().len())
            .sum();
        (m.content.len() + calls) / 4 + 4
    }

    /// Drop the oldest non-system turns until the estimated size fits the
    /// budget. Always keeps the system prompt and the latest user turn.
    pub fn trim_to_budget(&mut self, budget: usize) {
        let total = |msgs: &[Message]| msgs.iter().map(Self::estimate_tokens).sum::<usize>();
        while total(&self.messages) > budget && self.messages.len() > 2 {
            let idx = self.messages.iter().position(|m| m.role != Role::System).unwrap_or(1);
            if idx >= self.messages.len() - 1 {
                break;
            }
            self.messages.remove(idx);
            // Never leave an orphaned tool result at the front of history.
            while self.messages.get(idx).map(|m| m.role == Role::Tool).unwrap_or(false) {
                self.messages.remove(idx);
            }
        }
    }

    pub fn clear(&mut self) {
        self.messages.truncate(1);
    }

    /// Replace everything after the system prompt with a single summary turn.
    pub fn replace_history_with_summary(&mut self, summary: &str) {
        self.messages.truncate(1);
        self.messages.push(Message::new(
            Role::User,
            format!("Summary of our conversation so far:\n{summary}"),
        ));
        self.messages.push(Message::new(Role::Assistant, "Understood, continuing from that summary."));
    }

    pub fn list() -> Result<Vec<(String, DateTime<Utc>)>> {
        let dir = sessions_dir();
        if !dir.exists() {
            return Ok(vec![]);
        }
        let mut out = vec![];
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(s) = serde_json::from_str::<Session>(&std::fs::read_to_string(&path)?) {
                out.push((s.name, s.updated));
            }
        }
        out.sort_by(|a, b| b.1.cmp(&a.1));
        Ok(out)
    }

    pub fn delete(name: &str) -> Result<()> {
        let path = path_for(name);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}
