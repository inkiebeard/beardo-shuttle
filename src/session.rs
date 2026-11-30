use crate::config::{data_dir, Overrides};
use crate::ollama::{Message, Role};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// What an image is taken to cost in the context window. Vision models vary
/// (a few hundred tokens to over a thousand); this errs on the high side.
pub const IMAGE_TOKENS: usize = 1024;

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
pub fn check_name(name: &str) -> Result<()> {
    if name.chars().any(char::is_whitespace) {
        bail!("session names can't contain spaces; use '-' or '_' instead");
    }
    let ok = !name.is_empty()
        && !name.starts_with('.')
        && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !ok {
        bail!("invalid session name `{name}`: use letters, digits, '-', '_' or '.'");
    }
    Ok(())
}

/// Where the window notes the session it has open, to reopen next time.
fn window_session_file() -> PathBuf {
    data_dir().join("window-session")
}

/// The session the window last had open, if it is still there.
pub fn last_in_window() -> Option<String> {
    let name = std::fs::read_to_string(window_session_file()).ok()?.trim().to_string();
    path_for(&name).ok()?.exists().then_some(name)
}

/// Note the session the window has open. Best effort: failing to only
/// means the next launch opens "default".
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn remember_in_window(name: &str) {
    let _ = std::fs::create_dir_all(data_dir());
    let _ = std::fs::write(window_session_file(), name);
}

fn path_for(name: &str) -> Result<PathBuf> {
    check_name(name)?;
    Ok(sessions_dir().join(format!("{name}.json")))
}

fn list_in(dir: &Path) -> Result<Vec<(String, DateTime<Utc>)>> {
    // Only the header is needed; serde skips the message bodies rather
    // than allocating them.
    #[derive(Deserialize)]
    struct Header {
        updated: DateTime<Utc>,
    }
    if !dir.exists() {
        return Ok(vec![]);
    }
    let mut out = vec![];
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(name) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        if check_name(name).is_err() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else { continue };
        if let Ok(h) = serde_json::from_str::<Header>(&raw) {
            out.push((name.to_string(), h.updated));
        }
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.1));
    Ok(out)
}

fn rename_in(dir: &Path, old: &str, new: &str) -> Result<()> {
    check_name(old)?;
    check_name(new)?;
    if old == new {
        return Ok(());
    }
    // Case-blind, as Windows and macOS file names are; changing only the
    // case of a session's own name is fine.
    if list_in(dir)?.iter().any(|(n, _)| n.eq_ignore_ascii_case(new) && n != old) {
        bail!("a session named `{new}` already exists");
    }
    let from = dir.join(format!("{old}.json"));
    let to = dir.join(format!("{new}.json"));
    if !from.exists() {
        return Ok(());
    }
    std::fs::rename(&from, &to).with_context(|| format!("renaming {} to {}", from.display(), to.display()))?;
    // Rewrite the name inside too, for anything reading the file alone.
    // Nothing else changes: renaming isn't using it, so it keeps its place
    // in the most-recent order.
    let mut session: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&to)?)
        .with_context(|| format!("parsing {}", to.display()))?;
    session["name"] = new.into();
    let tmp = to.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(&session)?)?;
    std::fs::rename(&tmp, &to).with_context(|| format!("writing {}", to.display()))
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
        // The file name is the session's name, so a file renamed by hand
        // saves back under its new name rather than its old one.
        session.name = name.to_string();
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
    pub fn push_user(&mut self, input: &str, images: Vec<String>) {
        for m in &mut self.messages {
            m.thinking = None;
        }
        self.push(Message { images, ..Message::new(Role::User, input) });
    }

    /// Rough token estimate: ~4 chars per token, and `IMAGE_TOKENS` for
    /// each image (its base64 says nothing about what the model makes of it).
    pub fn estimate_tokens(m: &Message) -> usize {
        let calls: usize = m
            .tool_calls
            .iter()
            .map(|c| c.function.name.len() + c.function.arguments.to_string().len())
            .sum();
        let thinking = m.thinking.as_ref().map_or(0, String::len);
        (m.content.len() + thinking + calls) / 4 + 4 + m.images.len() * IMAGE_TOKENS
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

    /// The text of every prompt, oldest first. Prompt `n` in the methods
    /// below is 1-based in this list.
    pub fn prompts(&self) -> Vec<&str> {
        self.messages.iter().filter(|m| m.role == Role::User).map(|m| m.content.as_str()).collect()
    }

    /// Where prompt `n` sits in the history. With `expect`, also check it
    /// still says that, so a front end showing a stale transcript can't
    /// rewind to the wrong place.
    fn prompt_index(&self, n: usize, expect: Option<&str>) -> Result<usize> {
        let users: Vec<usize> = self
            .messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == Role::User)
            .map(|(i, _)| i)
            .collect();
        if users.is_empty() {
            bail!("there are no prompts in this session yet");
        }
        let Some(&index) = n.checked_sub(1).and_then(|k| users.get(k)) else {
            bail!("there is no prompt {n}; this session has {}", users.len());
        };
        if expect.is_some_and(|e| self.messages[index].content != e) {
            bail!("the transcript no longer matches the session; reopen the session and try again");
        }
        Ok(index)
    }

    /// Check prompt `n` exists (and says `expect`), changing nothing.
    pub fn check_prompt(&self, n: usize, expect: Option<&str>) -> Result<()> {
        self.prompt_index(n, expect).map(|_| ())
    }

    /// Drop prompt `n` and everything after it, returning it (its text and
    /// any images).
    pub fn rewind_to(&mut self, n: usize, expect: Option<&str>) -> Result<Message> {
        let index = self.prompt_index(n, expect)?;
        let prompt = self.messages[index].clone();
        self.messages.truncate(index);
        Ok(prompt)
    }

    /// A new session named `name` holding this one's history up to (not
    /// including) prompt `n`, with the same model and settings, and prompt
    /// `n` itself. This session is left as it is.
    pub fn branch_before(&self, n: usize, expect: Option<&str>, name: &str) -> Result<(Session, Message)> {
        path_for(name)?;
        let index = self.prompt_index(n, expect)?;
        let now = Utc::now();
        let branch = Session {
            name: name.to_string(),
            model: self.model.clone(),
            created: now,
            updated: now,
            messages: self.messages[..index].to_vec(),
            settings: self.settings.clone(),
        };
        Ok((branch, self.messages[index].clone()))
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
        list_in(&sessions_dir())
    }

    /// Rename a saved session's file and the name inside it. A session never
    /// saved has nothing on disk to move, which is fine. Fails if `new` is
    /// invalid or already taken (a change of case alone is allowed).
    pub fn rename(old: &str, new: &str) -> Result<()> {
        rename_in(&sessions_dir(), old, new)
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

    /// sys, then three exchanges; the second uses a tool.
    fn three_turns() -> Session {
        let mut s = Session::new("t", "m", "sys");
        s.push_user("first", vec![]);
        s.push(Message::new(Role::Assistant, "one"));
        s.push_user("second", vec![]);
        let mut call = msg(Role::Assistant, 0);
        call.tool_calls.push(ToolCall {
            function: FunctionCall { name: "read_file".into(), arguments: serde_json::json!({}) },
        });
        s.push(call);
        s.push(Message::tool_result("read_file", "contents"));
        s.push(Message::new(Role::Assistant, "two"));
        s.push_user("third", vec![]);
        s.push(Message::new(Role::Assistant, "three"));
        s
    }

    #[test]
    fn rewinding_drops_the_prompt_and_everything_after_it() {
        let mut s = three_turns();
        assert_eq!(s.prompts(), ["first", "second", "third"]);
        assert_eq!(s.rewind_to(2, None).unwrap().content, "second");
        // System turn, first prompt and its answer remain.
        assert_eq!(s.messages.len(), 3);
        assert_eq!(s.prompts(), ["first"]);
        assert_eq!(s.messages.last().unwrap().content, "one");
    }

    #[test]
    fn rewinding_refuses_bad_numbers_and_stale_transcripts() {
        let mut s = three_turns();
        assert!(s.rewind_to(0, None).is_err());
        assert!(s.rewind_to(4, None).unwrap_err().to_string().contains("has 3"));
        assert!(s.rewind_to(2, Some("not what it says")).is_err());
        assert_eq!(s.messages.len(), 9, "a refused rewind changes nothing");
        assert_eq!(s.rewind_to(3, Some("third")).unwrap().content, "third");
        assert!(Session::new("t", "m", "sys").rewind_to(1, None).is_err());
    }

    #[test]
    fn a_rewound_prompt_comes_back_with_its_images_which_count_as_context() {
        let mut s = Session::new("t", "m", "sys");
        s.push_user("look", vec!["aW1n".into()]);
        let with = Session::estimate_tokens(&s.messages[1]);
        assert!(with >= IMAGE_TOKENS);
        assert_eq!(s.rewind_to(1, Some("look")).unwrap().images, ["aW1n"]);
    }

    #[test]
    fn branching_copies_history_before_the_prompt_and_leaves_the_original() {
        let mut s = three_turns();
        s.settings.insert("think".into(), serde_json::json!(false));
        let (b, text) = s.branch_before(3, Some("third"), "t-3").unwrap();
        assert_eq!(text.content, "third");
        assert_eq!((b.name.as_str(), b.model.as_str()), ("t-3", "m"));
        assert_eq!(b.prompts(), ["first", "second"]);
        assert_eq!(b.settings, s.settings);
        assert_eq!(s.messages.len(), 9);
        assert!(s.branch_before(1, None, "../escape").is_err());
    }

    #[test]
    fn rejects_path_like_session_names() {
        assert!(path_for("../x").is_err());
        assert!(path_for("a/b").is_err());
        assert!(path_for(".hidden").is_err());
        assert!(path_for("my-proj_1.2").is_ok());
    }

    #[test]
    fn renaming_moves_the_file_and_the_name_inside_it() {
        let dir = std::env::temp_dir().join(format!("shuttle-rename-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str| dir.join(format!("{name}.json"));
        let mut s = Session::new("old", "m", "sys");
        s.push_user("hello", vec![]);
        std::fs::write(file("old"), serde_json::to_vec(&s).unwrap()).unwrap();
        std::fs::write(file("other"), serde_json::to_vec(&Session::new("other", "m", "sys")).unwrap()).unwrap();

        // Taken (in any case) or invalid names are refused, leaving it be.
        assert!(rename_in(&dir, "old", "other").is_err());
        assert!(rename_in(&dir, "old", "OTHER").is_err());
        assert!(rename_in(&dir, "old", "../x").is_err());
        let spaced = rename_in(&dir, "old", "my notes").unwrap_err().to_string();
        assert!(spaced.contains("can't contain spaces"), "{spaced}");
        assert!(file("old").exists());

        rename_in(&dir, "old", "new").unwrap();
        assert!(!file("old").exists());
        let moved: Session = serde_json::from_str(&std::fs::read_to_string(file("new")).unwrap()).unwrap();
        assert_eq!(moved.name, "new");
        assert_eq!(moved.prompts(), ["hello"]);
        assert_eq!(moved.updated, s.updated, "renaming isn't use");

        // A case change of its own name is allowed; one never saved is a no-op.
        rename_in(&dir, "new", "New").unwrap();
        rename_in(&dir, "unsaved", "fresh").unwrap();
        let mut names: Vec<_> = list_in(&dir).unwrap().into_iter().map(|(n, _)| n).collect();
        names.sort();
        assert_eq!(names, ["New", "other"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
