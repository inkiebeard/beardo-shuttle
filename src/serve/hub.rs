//! What there is to show and to do, shared by the worker and every open page.

use super::passkey::Passkeys;
use crate::aliases::Aliases;
use crate::events::Event;
use crate::ollama::Role;
use crate::session::Session;
use crate::shell::{Lines, Shell, Tone};
use crate::ui::visible;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use tokio::sync::{broadcast, oneshot, Notify};

/// More than anyone means to queue.
const QUEUE: usize = 20;

/// Something for the worker to do.
pub struct Job {
    pub what: What,
    /// The token of the unlocked page that asked, if it was one.
    pub by: Option<String>,
    /// Which page asked, to hand a prompt back to it alone.
    pub page: String,
}

pub enum What {
    /// A prompt, with images (base64), or a command with its `/`.
    Say { text: String, images: Vec<String> },
    /// A command from a drawer: only its errors are shown.
    Quiet(String),
    /// Act on prompt `n`, which should still read `expect`.
    Rewind { n: usize, expect: String, how: How },
    /// Refresh the list of installed models.
    Models,
    /// See how the local servers are doing.
    Servers,
    /// The settings in effect.
    Settings(oneshot::Sender<Value>),
    /// Change a setting, or with None go back to the config's.
    Set { key: String, value: Option<Value>, reply: oneshot::Sender<Result<Value, String>> },
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "lowercase")]
pub enum How {
    Edit,
    /// On this model, if one is named.
    Retry(Option<String>),
    Branch,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Entry {
    User {
        text: String,
        /// Where to get each image, as `/image/<id>`.
        images: Vec<u64>,
        /// Which prompt of the session it is, if it is one.
        n: Option<usize>,
    },
    Reply {
        text: String,
        thinking: String,
        /// Still being written.
        live: bool,
    },
    Tool {
        name: String,
        args: String,
        preview: Option<String>,
        /// Set while it waits to be approved; what the answer must quote.
        ask: Option<u64>,
        allowed: Option<bool>,
        /// Allowed by the "stop asking" switch, not by a tap.
        auto: bool,
        failed: Option<String>,
    },
    Output {
        lines: Vec<(&'static str, String)>,
    },
}

#[derive(Default)]
struct Inner {
    entries: Vec<Entry>,
    images: HashMap<u64, String>,
    queue: VecDeque<(u64, Job)>,
    busy: bool,
    /// Who asked for what is running (see `Job::by`).
    by: Option<String>,
    status: String,
    model: String,
    session: String,
    sessions: Vec<(String, String)>,
    models: Value,
    /// Local servers this machine has.
    servers: Value,
    aliases: Value,
    last_id: u64,
    waiting: Option<(u64, oneshot::Sender<bool>)>,
}

impl Inner {
    fn id(&mut self) -> u64 {
        self.last_id += 1;
        self.last_id
    }

    fn meta(&self) -> Value {
        let queued = |(id, job): &(u64, Job)| match &job.what {
            What::Say { text, images } => Some(json!({ "id": id, "text": echo(text), "images": images.len() })),
            _ => None,
        };
        json!({
            "busy": self.busy, "status": self.status, "model": self.model, "session": self.session,
            "sessions": self.sessions, "models": self.models, "servers": self.servers, "aliases": self.aliases,
            "queue": self.queue.iter().filter_map(queued).collect::<Vec<_>>(),
        })
    }

    fn whole(&self) -> Value {
        json!({ "type": "all", "entries": self.entries, "meta": self.meta() })
    }

    fn mirror(&mut self, shell: &Shell) {
        self.model = shell.agent.config.model.clone();
        self.session = shell.session.name.clone();
        let when = |t: chrono::DateTime<chrono::Utc>| t.with_timezone(&chrono::Local).format("%b %d %H:%M").to_string();
        self.sessions = Session::list().unwrap_or_default().into_iter().map(|(name, t)| (name, when(t))).collect();
        let aliases = Aliases::load().unwrap_or_default();
        self.aliases = aliases.iter().map(|(alias, model)| (model.clone(), json!(alias))).collect::<serde_json::Map<_, _>>().into();
    }

    fn user(&mut self, text: &str, images: &[String], n: Option<usize>) -> Entry {
        let ids = images
            .iter()
            .map(|b64| {
                let id = self.id();
                self.images.insert(id, b64.clone());
                id
            })
            .collect();
        Entry::User { text: echo(text), images: ids, n }
    }

    /// Show a session's history in place of what is there.
    fn load(&mut self, session: &Session) {
        self.images.clear();
        self.entries.clear();
        let mut n = 0;
        for m in &session.messages {
            match m.role {
                Role::User => {
                    n += 1;
                    let entry = self.user(&m.content, &m.images, Some(n));
                    self.entries.push(entry);
                }
                Role::Assistant => {
                    if !m.content.trim().is_empty() {
                        let thinking = m.thinking.clone().unwrap_or_default();
                        self.entries.push(Entry::Reply { text: m.content.clone(), thinking, live: false });
                    }
                    self.entries.extend(m.tool_calls.iter().map(|c| tool(&c.function.name, &c.function.arguments, None)));
                }
                Role::System | Role::Tool => {}
            }
        }
    }
}

pub struct Hub {
    inner: Mutex<Inner>,
    changes: broadcast::Sender<String>,
    added: Notify,
    keys: Arc<Passkeys>,
}

impl Hub {
    pub fn new(shell: &Shell, keys: Arc<Passkeys>) -> Self {
        let mut inner = Inner { models: json!([]), servers: json!([]), ..Default::default() };
        inner.load(&shell.session);
        inner.mirror(shell);
        Self { inner: Mutex::new(inner), changes: broadcast::channel(1024).0, added: Notify::new(), keys }
    }

    /// Everything as it is now, and every change from here on.
    pub fn watch(&self) -> (String, broadcast::Receiver<String>) {
        // Both under the lock, so no change falls between them.
        let inner = self.inner.lock().unwrap();
        (inner.whole().to_string(), self.changes.subscribe())
    }

    // ---- The queue

    /// Add a job to run after any others.
    pub fn add(&self, job: Job) -> Result<(), &'static str> {
        let mut inner = self.inner.lock().unwrap();
        if inner.queue.len() >= QUEUE {
            return Err("too many messages are waiting already");
        }
        self.enqueue(&mut inner, job);
        Ok(())
    }

    /// Add a job only if it would run at once: it is about what is on the
    /// screen now.
    pub fn add_if_idle(&self, job: Job) -> Result<(), &'static str> {
        let mut inner = self.inner.lock().unwrap();
        if inner.busy || !inner.queue.is_empty() {
            return Err("wait until shuttle has finished, or stop it");
        }
        self.enqueue(&mut inner, job);
        Ok(())
    }

    fn enqueue(&self, inner: &mut Inner, job: Job) {
        let id = inner.id();
        inner.queue.push_back((id, job));
        self.tell_meta(inner);
        self.added.notify_one();
    }

    /// Take back a waiting message. Returns its text and images.
    pub fn unqueue(&self, id: u64) -> Option<(String, Vec<String>)> {
        let mut inner = self.inner.lock().unwrap();
        let at = inner.queue.iter().position(|(i, job)| *i == id && matches!(job.what, What::Say { .. }))?;
        let (_, job) = inner.queue.remove(at)?;
        self.tell_meta(&inner);
        match job.what {
            What::Say { text, images } => Some((text, images)),
            _ => None,
        }
    }

    /// The next job, once there is one.
    pub async fn next(&self) -> Job {
        loop {
            {
                let mut inner = self.inner.lock().unwrap();
                if let Some((_, job)) = inner.queue.pop_front() {
                    inner.busy = true;
                    inner.by = job.by.clone();
                    self.tell_meta(&inner);
                    return job;
                }
            }
            self.added.notified().await;
        }
    }

    /// The job is over: no reply is live and no approval waits.
    pub fn finish(&self, shell: &Shell) {
        let mut inner = self.inner.lock().unwrap();
        inner.waiting = None;
        inner.by = None;
        for i in 0..inner.entries.len() {
            match &mut inner.entries[i] {
                Entry::Reply { live, .. } if *live => *live = false,
                Entry::Tool { ask, allowed, .. } if ask.is_some() => {
                    *ask = None;
                    *allowed = Some(false);
                }
                _ => continue,
            }
            self.tell_entry(&inner, i);
        }
        inner.busy = false;
        inner.status.clear();
        inner.mirror(shell);
        self.tell_meta(&inner);
    }

    // ---- Showing things

    /// A prompt or command as sent; `n` is which prompt it is.
    pub fn user(&self, text: &str, images: &[String], n: Option<usize>) {
        let mut inner = self.inner.lock().unwrap();
        let entry = inner.user(text, images, n);
        self.push(&mut inner, entry);
    }

    pub fn output(&self, lines: Lines) {
        if !lines.is_empty() {
            self.push(&mut self.inner.lock().unwrap(), output(lines));
        }
    }

    pub fn models(&self, models: Value) {
        self.inner.lock().unwrap().models = models;
    }

    pub fn servers(&self, servers: Value) {
        self.inner.lock().unwrap().servers = servers;
    }

    /// Put a prompt in a page's input, to edit and send again.
    pub fn draft(&self, page: &str, text: &str, images: &[String]) {
        self.tell(json!({ "type": "draft", "page": page, "text": text, "images": images }));
    }

    /// Show the session from scratch, after its history changed or another
    /// was opened.
    pub fn reload(&self, shell: &Shell, notes: Lines) {
        let mut inner = self.inner.lock().unwrap();
        inner.load(&shell.session);
        if !notes.is_empty() {
            inner.entries.push(output(notes));
        }
        inner.mirror(shell);
        self.tell(inner.whole());
    }

    /// An image in the transcript, base64.
    pub fn image(&self, id: u64) -> Option<String> {
        self.inner.lock().unwrap().images.get(&id).cloned()
    }

    // ---- Approvals

    /// Answer approval `id`. False if that isn't the one waiting.
    pub fn answer(&self, id: u64, allow: bool) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some((_, reply)) = inner.waiting.take_if(|(waiting, _)| *waiting == id) else { return false };
        // Fails if the turn has just been stopped.
        let sent = reply.send(allow).is_ok();
        let asked = |e: &Entry| matches!(e, Entry::Tool { ask: Some(ask), .. } if *ask == id);
        if let Some(i) = inner.entries.iter().rposition(asked) {
            if let Entry::Tool { ask, allowed, .. } = &mut inner.entries[i] {
                *ask = None;
                *allowed = Some(allow && sent);
            }
            self.tell_entry(&inner, i);
        }
        sent
    }

    /// The page holding `token` turned "stop asking" on or off. It covers
    /// what that page sends from now on, and what is running now, whoever
    /// sent it, since that is on the screen. A call already waiting still
    /// needs its tap. False if the page isn't unlocked.
    pub fn set_auto(&self, token: &str, on: bool) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if !self.keys.set_auto(token, on) {
            return false;
        }
        if on && inner.busy {
            inner.by = Some(token.to_string());
        }
        true
    }

    /// Take in something the agent reported.
    pub fn event(&self, event: Event) {
        let inner = &mut *self.inner.lock().unwrap();
        match event {
            Event::Request => self.status(inner, "waiting for the model".into()),
            Event::Status(text) => self.status(inner, text),
            Event::Progress { text, fraction } => {
                let percent = fraction.map(|f| format!(" ({:.0}%)", f * 100.0)).unwrap_or_default();
                self.status(inner, format!("{text}{percent}"));
            }
            Event::Thinking(piece) => self.append(inner, "thinking", piece),
            Event::Token(piece) => self.append(inner, "text", piece),
            Event::ResponseEnd => {
                if let Some(Entry::Reply { live, .. }) = inner.entries.last_mut() {
                    *live = false;
                    self.tell_last(inner);
                }
                self.status(inner, String::new());
            }
            Event::ToolCall { name, args, preview, .. } => self.push(inner, tool(&name, &args, preview)),
            // Always about the call just reported. Were there none to show
            // it on, dropping `reply` would decline it.
            Event::Confirm { reply, .. } => {
                let id = inner.id();
                // Looked up for each call, so it stops the moment the page locks.
                let free = inner.by.as_deref().is_some_and(|token| self.keys.auto(token));
                if let Some(Entry::Tool { ask, allowed, auto, .. }) = inner.entries.last_mut() {
                    if free {
                        (*allowed, *auto) = (Some(true), true);
                        let _ = reply.send(true);
                    } else {
                        *ask = Some(id);
                        inner.waiting = Some((id, reply));
                    }
                    self.tell_last(inner);
                }
            }
            Event::ToolFailed(why) => {
                if let Some(Entry::Tool { failed, .. }) = inner.entries.last_mut() {
                    *failed = Some(why);
                    self.tell_last(inner);
                }
            }
            Event::Notice(text) => self.push(inner, output(vec![(Tone::Dim, text)])),
        }
    }

    fn status(&self, inner: &mut Inner, text: String) {
        if inner.status != text {
            inner.status = text;
            self.tell(json!({ "type": "status", "text": inner.status }));
        }
    }

    /// Add to the reply being written, starting one if need be.
    fn append(&self, inner: &mut Inner, field: &str, piece: String) {
        if !matches!(inner.entries.last(), Some(Entry::Reply { live: true, .. })) {
            self.push(inner, Entry::Reply { text: String::new(), thinking: String::new(), live: true });
        }
        if let Some(Entry::Reply { text, thinking, .. }) = inner.entries.last_mut() {
            if field == "text" { text.push_str(&piece) } else { thinking.push_str(&piece) }
        }
        self.tell(json!({ "type": "append", "i": inner.entries.len() - 1, "field": field, "text": piece }));
    }

    fn push(&self, inner: &mut Inner, entry: Entry) {
        inner.entries.push(entry);
        self.tell_last(inner);
    }

    fn tell(&self, change: Value) {
        // Fails only when no page is open.
        let _ = self.changes.send(change.to_string());
    }

    fn tell_entry(&self, inner: &Inner, i: usize) {
        self.tell(json!({ "type": "entry", "i": i, "entry": inner.entries[i] }));
    }

    fn tell_last(&self, inner: &Inner) {
        self.tell_entry(inner, inner.entries.len() - 1);
    }

    fn tell_meta(&self, inner: &Inner) {
        self.tell(json!({ "type": "meta", "meta": inner.meta() }));
    }
}

/// A prompt or command as every page shows it: a key being set is left out.
fn echo(text: &str) -> String {
    let set = text.strip_prefix("/set ").map(str::trim_start);
    match set.and_then(|rest| rest.split_whitespace().next()) {
        Some(key) if super::holds_key(text) => format!("/set {key} •••"),
        _ => text.to_string(),
    }
}

fn output(lines: Lines) -> Entry {
    let tone = |t| match t {
        Tone::Normal => "normal",
        Tone::Dim => "dim",
        Tone::Accent => "accent",
        Tone::Error => "error",
    };
    Entry::Output { lines: lines.into_iter().map(|(t, text)| (tone(t), text)).collect() }
}

/// A call with its arguments in full, and characters that could disguise
/// them spelled out: this is what gets approved. A value of several lines is
/// indented, so none of them can pass for another argument.
fn tool(name: &str, args: &Value, preview: Option<String>) -> Entry {
    let args = match args.as_object() {
        Some(map) => {
            let line = |(k, v): (&String, &Value)| {
                let value = v.as_str().map_or_else(|| v.to_string(), str::to_string);
                match value.contains('\n') {
                    true => format!("{k}:\n    {}", value.replace('\n', "\n    ")),
                    false => format!("{k}: {value}"),
                }
            };
            map.iter().map(line).collect::<Vec<_>>().join("\n")
        }
        None => args.to_string(),
    };
    Entry::Tool {
        name: name.into(),
        args: visible(&args).into_owned(),
        preview: preview.map(|p| visible(&p).into_owned()),
        ask: None,
        allowed: None,
        auto: false,
        failed: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_cannot_pass_for_another_argument() {
        let args = json!({ "content": "hi\npath: notes.txt", "path": "startup.bat" });
        let Entry::Tool { args, .. } = tool("write_file", &args, None) else { panic!() };
        assert_eq!(args, "content:\n    hi\n    path: notes.txt\npath: startup.bat");
    }

    #[test]
    fn a_key_being_set_is_not_shown() {
        assert_eq!(echo("/set search.brave_api_key abc"), "/set search.brave_api_key •••");
        assert_eq!(echo(r#"/set llama_args ["--api-key", "abc"]"#), "/set llama_args •••");
        assert_eq!(echo(r#"/set llama_args ["--hf-token", "abc"]"#), "/set llama_args •••");
        assert_eq!(echo(r#"/set llama_args ["-hft", "abc"]"#), "/set llama_args •••");
        assert_eq!(echo("/set context_tokens 8000"), "/set context_tokens 8000");
        assert_eq!(echo("what is an api_key?"), "what is an api_key?");
    }
}
