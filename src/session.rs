use crate::config::{data_dir, Overrides};
use crate::ollama::{Message, Role};
use anyhow::{bail, Context, Result};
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
    /// Config values this session overrides, set with /set.
    #[serde(default, skip_serializing_if = "Overrides::is_empty")]
    pub settings: Overrides,
}

fn sessions_dir() -> PathBuf {
    data_dir().join("sessions")
}

/// Session names become file names, so keep them to a plain, safe charset:
/// no separators or leading dot that could escape the sessions directory.
fn path_for(name: &str) -> Result<PathBuf> {
    let ok = !name.is_empty()
        && !name.starts_with('.')
        && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !ok {
        bail!("invalid session name `{name}`: use letters, digits, '-', '_' or '.'");
    }
    Ok(sessions_dir().join(format!("{name}.json")))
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
            settings: Overrides::new(),
        }
    }

    /// Load a session, keeping whichever model it was last used with. Pass
    /// `default_model` for the case where the session is new.
    pub fn load_or_new(name: &str, default_model: &str, system_prompt: &str) -> Result<Self> {
        let path = path_for(name)?;
        if !path.exists() {
            return Ok(Self::new(name, default_model, system_prompt));
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut session: Session = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", path.display()))?;
        if session.model.is_empty() {
            session.model = default_model.to_string();
        }
        Ok(session)
    }

    /// Write via a temp file and rename, so a crash mid-write can never leave
    /// a truncated, unloadable session behind.
    pub fn save(&mut self) -> Result<()> {
        self.updated = Utc::now();
        std::fs::create_dir_all(sessions_dir())?;
        let path = path_for(&self.name)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(self)?)
            .with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))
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

    /// Start a new user turn. Reasoning from earlier turns is dropped: models
    /// only use thinking within the turn that produced it, and keeping it
    /// would bloat both the session file and every request.
    pub fn push_user(&mut self, input: &str) {
        for m in &mut self.messages {
            m.thinking = None;
        }
        self.push(Message::new(Role::User, input));
    }

    /// Rough token estimate: ~4 chars per token.
    pub fn estimate_tokens(m: &Message) -> usize {
        let calls: usize = m
            .tool_calls
            .iter()
            .map(|c| c.function.name.len() + c.function.arguments.to_string().len())
            .sum();
        let thinking = m.thinking.as_ref().map_or(0, String::len);
        (m.content.len() + thinking + calls) / 4 + 4
    }

    /// The messages to send: the system prompt plus as many of the most
    /// recent turns as fit the budget. Never drops the latest user turn or
    /// anything after it, since that is the task in progress. The history
    /// itself is left intact on disk.
    pub fn window(&self, budget: usize) -> Vec<Message> {
        let msgs = &self.messages;
        let mut total: usize = msgs.iter().map(Self::estimate_tokens).sum();
        let start = msgs.iter().position(|m| m.role != Role::System).unwrap_or(msgs.len());
        let keep_from = msgs
            .iter()
            .rposition(|m| m.role == Role::User)
            .unwrap_or(msgs.len().saturating_sub(1));
        let mut end = start;
        while end < keep_from && total > budget {
            total -= Self::estimate_tokens(&msgs[end]);
            end += 1;
        }
        // Never leave an orphaned tool result at the front of history.
        while end < keep_from && msgs[end].role == Role::Tool {
            end += 1;
        }
        msgs[..start].iter().chain(&msgs[end..]).cloned().collect()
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
        // Only the header is needed; serde skips the message bodies rather
        // than allocating them.
        #[derive(Deserialize)]
        struct Header {
            name: String,
            updated: DateTime<Utc>,
        }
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
            let Ok(raw) = std::fs::read_to_string(&path) else { continue };
            if let Ok(h) = serde_json::from_str::<Header>(&raw) {
                out.push((h.name, h.updated));
            }
        }
        out.sort_by_key(|s| std::cmp::Reverse(s.1));
        Ok(out)
    }

    pub fn delete(name: &str) -> Result<()> {
        let path = path_for(name)?;
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::{FunctionCall, ToolCall};

    fn msg(role: Role, len: usize) -> Message {
        Message::new(role, "x".repeat(len))
    }

    #[test]
    fn window_keeps_current_user_turn_through_long_tool_loops() {
        let mut s = Session::new("t", "m", "sys");
        s.push(msg(Role::User, 400));
        s.push(msg(Role::Assistant, 400));
        s.push(msg(Role::User, 40)); // the task in progress
        for _ in 0..5 {
            let mut call = msg(Role::Assistant, 0);
            call.tool_calls.push(ToolCall {
                function: FunctionCall { name: "read_file".into(), arguments: serde_json::json!({}) },
            });
            s.push(call);
            s.push(Message::tool_result("read_file", "y".repeat(4000)));
        }
        let w = s.window(100);
        assert_eq!(w[0].role, Role::System);
        assert_eq!(w[1].role, Role::User);
        assert_eq!(w[1].content.len(), 40);
        // History on disk is untouched.
        assert_eq!(s.messages.len(), 14);
    }

    #[test]
    fn window_drops_oldest_and_orphaned_tool_results() {
        let mut s = Session::new("t", "m", "sys");
        let mut call = msg(Role::Assistant, 400);
        call.tool_calls.push(ToolCall {
            function: FunctionCall { name: "x".into(), arguments: serde_json::json!({}) },
        });
        s.push(msg(Role::User, 400));
        s.push(call);
        s.push(Message::tool_result("x", "y".repeat(40)));
        s.push(msg(Role::Assistant, 40));
        s.push(msg(Role::User, 40));
        let w = s.window(50);
        assert!(w.iter().skip(1).all(|m| m.role != Role::Tool));
        assert_eq!(w.last().unwrap().role, Role::User);
    }

    #[test]
    fn rejects_path_like_session_names() {
        assert!(path_for("../x").is_err());
        assert!(path_for("a/b").is_err());
        assert!(path_for(".hidden").is_err());
        assert!(path_for("my-proj_1.2").is_ok());
    }
}
