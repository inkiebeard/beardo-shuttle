//! Windowed front end (`shuttle --gui`): the same agent, session and tools
//! as the terminal, drawn with egui in a terminal-like style.
//!
//! The agent runs on the tokio runtime in a worker task that owns the
//! shell (agent, session and settings). The window reads the agent's events
//! each frame, sends prompts and slash commands to the worker, and answers
//! tool approvals through the event's channel.

mod attach;

use crate::events::Event;
use crate::markdown::parse::{LineKind, Parser, Piece, Style, Table, Word};
use crate::ollama::Role;
use crate::session::Session;
use crate::shell::{Lines, Outcome, Setting, Shell, Tone};
use anyhow::Result;
use eframe::egui::{
    self, text::LayoutJob, Color32, FontId, Frame, Key, Label, Modifiers, RichText, ScrollArea, Stroke,
    TextFormat, TextStyle, TextWrapMode,
};
use attach::Attachment;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

const CODE_COLOR: Color32 = Color32::from_rgb(130, 200, 130);
const TOOL_COLOR: Color32 = Color32::from_rgb(220, 180, 90);
const USER_COLOR: Color32 = Color32::from_rgb(110, 190, 210);
const HEADING_COLOR: Color32 = Color32::from_rgb(200, 140, 220);
/// Magenta, as the terminal shows queued lines.
const QUEUED_COLOR: Color32 = Color32::from_rgb(215, 120, 190);

/// Open the window and run until it is closed. Must be called from within
/// the multi-threaded tokio runtime; blocks the calling thread.
pub fn run(shell: Shell, events: mpsc::UnboundedReceiver<Event>) -> Result<()> {
    let title = format!("shuttle · {}", shell.session.name);
    // So a window opened with -s comes back to that session too.
    crate::session::remember_in_window(&shell.session.name);
    let app_state = State {
        entries: transcript_from(&shell.session),
        show_thinking: shell.agent.config.show_thinking,
        snapshot: Snapshot::of(&shell),
        focus_input: true,
        show_sessions: true,
        ..Default::default()
    };
    let runtime = tokio::runtime::Handle::current();
    let (requests, request_rx) = mpsc::unbounded_channel();
    let (cancel, cancel_rx) = mpsc::unbounded_channel();
    let (updates_tx, updates) = std_mpsc::channel();
    let mut viewport = egui::ViewportBuilder::default().with_title(&title).with_inner_size([960.0, 720.0]);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")) {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    tokio::task::block_in_place(|| {
        eframe::run_native(
            &title,
            options,
            Box::new(move |cc| {
                set_style(&cc.egui_ctx);
                let grab = SelectionGrab::default();
                cc.egui_ctx.add_plugin(grab.clone());
                runtime.spawn(worker(shell, request_rx, cancel_rx, updates_tx, cc.egui_ctx.clone()));
                let _ = requests.send(Request::ListModels);
                let speaker = crate::tts::Speaker::new();
                Ok(Box::new(App { state: app_state, events, updates, requests, cancel, grab, speaker }))
            }),
        )
    })
    .map_err(|e| anyhow::anyhow!("GUI failed: {e}"))
}

// ---------------------------------------------------------------------------
// Worker: owns the shell, runs one request at a time.

enum Request {
    /// A prompt and the images attached to it (base64).
    Prompt { text: String, images: Vec<String> },
    /// A slash command, without its `/`. Quiet ones come from the panels:
    /// their output is shown only if it is an error.
    Command { cmd: String, quiet: bool },
    /// Refresh the installed-model list for the picker.
    ListModels,
    /// Act on prompt `n` of the session, which should still read `expect`.
    Rewind { n: usize, expect: String, how: How },
}

/// What to do from a prompt in the transcript.
#[derive(Clone)]
enum How {
    /// Drop it and everything after; put it back in the input.
    Edit,
    /// Drop it and everything after and send it again, on this model if one
    /// is named.
    Retry(Option<String>),
    /// Copy the session up to it into a new session and open that.
    Branch,
}

/// What the worker sends back.
enum Update {
    /// A prompt or command finished.
    Done(Done),
    /// The shell's state, after every request. Boxed: it is far bigger than
    /// the other updates.
    Snapshot(Box<Snapshot>),
    Models(Result<Vec<ModelRow>, String>),
    /// Images a command attached (/image): add them to the input's.
    Attach(Vec<String>),
}

enum Done {
    /// A turn or /compact finished: its error, if any, and a warning about
    /// the context window if there is one to give.
    Turn { error: Option<String>, warning: Option<String> },
    Cancelled,
    Output { lines: Lines, quiet: bool },
    Cleared,
    /// Another session is open: its transcript so far, and notes.
    Opened { entries: Vec<Entry>, notes: Lines },
    /// The history now ends before a prompt (see `Outcome::Rewound`), whose
    /// images are back in `images`.
    Rewound { entries: Vec<Entry>, prompt: String, images: Vec<String>, retry: bool, notes: Lines },
    Quit,
}

/// What the window mirrors of the shell.
#[derive(Default)]
struct Snapshot {
    model: String,
    session: String,
    show_thinking: bool,
    settings: Vec<Setting>,
    /// Saved sessions, most recent first, with when each was last used.
    sessions: Vec<(String, String)>,
    /// How replies are read aloud.
    tts: crate::config::TtsConfig,
    /// Short names for models, shown in place of their own.
    aliases: crate::aliases::Aliases,
}

impl Snapshot {
    fn of(shell: &Shell) -> Self {
        let mut sessions: Vec<_> = Session::list()
            .unwrap_or_default()
            .into_iter()
            .map(|(name, updated)| (updated, name))
            .collect();
        sessions.sort_by_key(|s| std::cmp::Reverse(s.0));
        Self {
            model: shell.agent.config.model.clone(),
            session: shell.session.name.clone(),
            show_thinking: shell.agent.config.show_thinking,
            settings: shell.settings(),
            sessions: sessions.into_iter().map(|(t, n)| (n, t.with_timezone(&chrono::Local).format("%b %d %H:%M").to_string())).collect(),
            tts: shell.agent.config.tts.clone(),
            aliases: crate::aliases::Aliases::load().unwrap_or_default(),
        }
    }
}

struct ModelRow {
    name: String,
    size: String,
    capabilities: String,
    vision: bool,
}

impl ModelRow {
    /// Its full name and what it can do, for a tooltip.
    fn about(&self) -> String {
        let capabilities = if self.capabilities.is_empty() { "no notable capabilities" } else { &self.capabilities };
        format!("{}\n{capabilities}", self.name)
    }
}

async fn worker(
    mut shell: Shell,
    mut requests: mpsc::UnboundedReceiver<Request>,
    mut cancel: mpsc::UnboundedReceiver<()>,
    updates: std_mpsc::Sender<Update>,
    ctx: egui::Context,
) {
    while let Some(request) = requests.recv().await {
        // A Stop pressed after the last request ended is stale.
        while cancel.try_recv().is_ok() {}
        let done = match request {
            Request::ListModels => {
                let _ = updates.send(Update::Models(model_rows(&shell).await));
                ctx.request_repaint();
                continue;
            }
            Request::Prompt { text, mut images } => {
                // Anything /image attached that the window hasn't taken yet.
                images.splice(0..0, std::mem::take(&mut shell.attachments));
                let result = tokio::select! {
                    res = shell.agent.turn(&mut shell.session, &text, images) => Some(res),
                    _ = cancel.recv() => None,
                };
                finished(&mut shell, result).await
            }
            Request::Command { cmd, quiet } => match shell.command(&cmd).await {
                Outcome::Show(lines) => Done::Output { lines, quiet },
                Outcome::ModelsChanged(lines) => {
                    let _ = updates.send(Update::Models(model_rows(&shell).await));
                    Done::Output { lines, quiet }
                }
                Outcome::Cleared => Done::Cleared,
                Outcome::Opened(notes) => Done::Opened { entries: transcript_from(&shell.session), notes },
                Outcome::Quit => Done::Quit,
                Outcome::Rewound { prompt, retry, notes } => Done::Rewound {
                    entries: transcript_from(&shell.session),
                    prompt,
                    images: std::mem::take(&mut shell.attachments),
                    retry,
                    notes,
                },
                Outcome::Pull(name) => {
                    let result = tokio::select! {
                        res = crate::shell::pull(&shell.agent, &name) => Some(res),
                        _ = cancel.recv() => None,
                    };
                    let done = match result {
                        None => Done::Output { lines: vec![(Tone::Dim, format!("pull of {name} stopped; /pull it again to resume"))], quiet: false },
                        Some(Ok(lines)) => Done::Output { lines, quiet: false },
                        Some(Err(e)) => Done::Output { lines: vec![(Tone::Error, format!("error: {e:#}"))], quiet: false },
                    };
                    // So the picker lists what arrived.
                    let _ = updates.send(Update::Models(model_rows(&shell).await));
                    done
                }
                Outcome::Compact => {
                    let result = tokio::select! {
                        res = shell.agent.compact(&mut shell.session) => Some(res),
                        _ = cancel.recv() => None,
                    };
                    match finished(&mut shell, result).await {
                        // Show the history as it now is, so prompts in the
                        // transcript line up with the session's again.
                        Done::Turn { error: None, warning } => Done::Opened {
                            entries: transcript_from(&shell.session),
                            notes: warning.map(|w| vec![(Tone::Dim, w)]).unwrap_or_default(),
                        },
                        other => other,
                    }
                }
            },
            Request::Rewind { n, expect, how } => {
                let result = match &how {
                    How::Edit => shell.rewind(Some(n), Some(&expect), None).await,
                    How::Retry(model) => shell.rewind(Some(n), Some(&expect), model.as_deref()).await,
                    How::Branch => shell.branch(n, Some(&expect)).await,
                };
                match result {
                    Ok((prompt, notes)) => Done::Rewound {
                        entries: transcript_from(&shell.session),
                        prompt,
                        images: std::mem::take(&mut shell.attachments),
                        retry: matches!(how, How::Retry(_)),
                        notes,
                    },
                    Err(e) => Done::Output { lines: vec![(Tone::Error, format!("error: {e:#}"))], quiet: false },
                }
            }
        };
        // What /image attached shows in the window's input, and goes from there.
        if !shell.attachments.is_empty() {
            let _ = updates.send(Update::Attach(std::mem::take(&mut shell.attachments)));
        }
        let sent = updates.send(Update::Done(done)).and_then(|_| updates.send(Update::Snapshot(Box::new(Snapshot::of(&shell)))));
        if sent.is_err() {
            break;
        }
        ctx.request_repaint();
    }
}

/// The installed models for the picker.
async fn model_rows(shell: &Shell) -> Result<Vec<ModelRow>, String> {
    shell.agent.client.list_cards().await.map_err(|e| format!("{e:#}")).map(|cards| {
        cards
            .into_iter()
            .map(|c| ModelRow {
                capabilities: c.notable_capabilities().join(", "),
                vision: c.supports_vision(),
                size: c.details.parameter_size.clone(),
                name: c.name,
            })
            .collect()
    })
}

async fn finished(shell: &mut Shell, result: Option<Result<()>>) -> Done {
    match result {
        None => Done::Cancelled,
        Some(Err(e)) => Done::Turn { error: Some(format!("{e:#}")), warning: None },
        Some(Ok(())) => Done::Turn { error: None, warning: shell.context_warning().await },
    }
}

// ---------------------------------------------------------------------------
// Transcript model.

enum Entry {
    /// A prompt or command as sent, with any images.
    User { text: String, images: Vec<Thumb> },
    /// Output of a slash command.
    Output(Lines),
    Reply(Reply),
    Tool(ToolEntry),
    Notice(String),
    Error(String),
    /// A long job under way, such as a model download; gone once it ends.
    Progress { text: String, fraction: Option<f32> },
}

/// An image in a prompt in the transcript. Its thumbnail is made the first
/// time it is drawn, so opening a long session decodes only what is seen.
struct Thumb {
    b64: String,
    /// None until drawn; then the thumbnail, or None if it can't be read.
    texture: Option<Option<egui::TextureHandle>>,
}

impl Thumb {
    fn new(b64: String) -> Self {
        Self { b64, texture: None }
    }

    fn shown(a: &Attachment) -> Self {
        Self { b64: a.b64.clone(), texture: Some(Some(a.thumb.clone())) }
    }
}

#[derive(Default)]
struct Reply {
    thinking: String,
    thinking_since: Option<Instant>,
    thought_for: Option<u64>,
    doc: Doc,
    /// The reply's Markdown as it arrived, for reading aloud.
    source: String,
    /// Still receiving this response.
    live: bool,
}

impl Reply {
    fn end_thinking(&mut self) {
        if let Some(since) = self.thinking_since.take() {
            self.thought_for = Some(since.elapsed().as_secs());
        }
    }
}

struct ToolEntry {
    name: String,
    args: serde_json::Value,
    confirm: bool,
    /// What the call will do (a diff, a warning), when the tool said.
    preview: Option<String>,
    /// Waiting for the user to approve or deny.
    approval: Option<oneshot::Sender<bool>>,
    decision: Option<bool>,
    failed: Option<String>,
}

/// A reply's Markdown as blocks, built from the reader's pieces as they
/// stream in.
struct Doc {
    parser: Parser,
    blocks: Vec<Block>,
    in_code: bool,
    last_was_newline: bool,
}

enum Block {
    Prose { kind: LineKind, words: Vec<Word> },
    Blank,
    Rule,
    Code { lang: String, text: String },
    Table(Table),
}

impl Default for Doc {
    fn default() -> Self {
        Self { parser: Parser::new(), blocks: vec![], in_code: false, last_was_newline: false }
    }
}

impl Doc {
    fn push(&mut self, text: &str) {
        let pieces = self.parser.push(text);
        self.apply(pieces);
    }

    fn finish(&mut self) {
        let pieces = self.parser.finish();
        self.apply(pieces);
    }

    fn apply(&mut self, pieces: Vec<Piece>) {
        for piece in pieces {
            let newline = matches!(piece, Piece::Newline);
            match piece {
                Piece::Line(kind) => self.blocks.push(Block::Prose { kind, words: vec![] }),
                Piece::Words(ws) => {
                    if let Some(Block::Prose { words, .. }) = self.blocks.last_mut() {
                        words.extend(ws);
                    }
                }
                Piece::LineEnd => {}
                Piece::Newline if self.in_code => {
                    if let Some(Block::Code { text, .. }) = self.blocks.last_mut() {
                        text.push('\n');
                    }
                }
                Piece::Newline => {
                    if self.last_was_newline {
                        self.blocks.push(Block::Blank);
                    }
                }
                Piece::Rule => self.blocks.push(Block::Rule),
                Piece::Fence(line) => {
                    if self.in_code {
                        self.in_code = false;
                    } else {
                        self.in_code = true;
                        let lang = line.trim().trim_start_matches(['`', '~']).trim().to_string();
                        self.blocks.push(Block::Code { lang, text: String::new() });
                    }
                }
                Piece::Code(t) => {
                    if let Some(Block::Code { text, .. }) = self.blocks.last_mut() {
                        text.push_str(&t);
                    }
                }
                Piece::Table(t) => self.blocks.push(Block::Table(t)),
            }
            self.last_was_newline = newline;
        }
    }
}

/// Rebuild what a resumed session already contains.
fn transcript_from(session: &Session) -> Vec<Entry> {
    let mut entries = vec![];
    for m in &session.messages {
        match m.role {
            Role::User => entries.push(Entry::User {
                text: m.content.clone(),
                images: m.images.iter().cloned().map(Thumb::new).collect(),
            }),
            Role::Assistant => {
                if !m.content.trim().is_empty() {
                    let mut doc = Doc::default();
                    doc.push(&m.content);
                    doc.finish();
                    let thinking = m.thinking.clone().unwrap_or_default();
                    entries.push(Entry::Reply(Reply { thinking, doc, source: m.content.clone(), ..Default::default() }));
                }
                for call in &m.tool_calls {
                    entries.push(Entry::Tool(ToolEntry {
                        name: call.function.name.clone(),
                        args: call.function.arguments.clone(),
                        confirm: false,
                        preview: None,
                        approval: None,
                        decision: None,
                        failed: None,
                    }));
                }
            }
            Role::System | Role::Tool => {}
        }
    }
    entries
}

// ---------------------------------------------------------------------------
// The window.

/// A prompt or command entered while a turn ran, with the images that were
/// attached when it was entered.
struct Queued {
    text: String,
    images: Vec<Attachment>,
}

#[derive(Default)]
struct State {
    entries: Vec<Entry>,
    input: String,
    /// A request is running, since when.
    busy: Option<Instant>,
    status: String,
    /// Display only: whether thinking sections start open.
    show_thinking: bool,
    snapshot: Snapshot,
    models: Option<Result<Vec<ModelRow>, String>>,
    focus_input: bool,
    /// /quit was run; close the window.
    quit: bool,
    show_sessions: bool,
    show_settings: bool,
    new_session: String,
    /// A session the user asked to delete, awaiting confirmation.
    confirm_forget: Option<String>,
    /// A session being renamed in the sidebar: its name, and the new name
    /// as typed so far.
    renaming: Option<(String, String)>,
    /// Text being typed into settings fields, by key.
    edits: HashMap<String, String>,
    /// The settings field that has focus, kept across snapshots.
    editing: Option<String>,
    custom_key: String,
    custom_value: String,
    /// The system prompt being edited; None shows the one in effect.
    system_edit: Option<String>,
    /// The menu for selected transcript text: where it opened, and the text.
    selection_menu: Option<(egui::Pos2, String)>,
    /// Where the pointer was when the menu was asked for, until the text
    /// arrives next frame.
    menu_requested_at: Option<egui::Pos2>,
    /// A right-click over selected transcript text, kept from egui so the
    /// selection survives it; it opens the selection menu.
    right_click: Option<egui::Pos2>,
    /// Put the caret at the end of the input on the next frame.
    caret_to_end: bool,
    /// The transcript's area last frame, for telling where a right-click was.
    transcript_rect: Option<egui::Rect>,
    /// How tall the user has dragged the input panel, if they have.
    input_height: Option<f32>,
    /// A prompt's menu was used: which prompt, its text, and what to do.
    rewind_request: Option<(usize, String, How)>,
    /// A prompt to send as soon as the window is idle (a retry).
    resend: Option<String>,
    /// Prompts and commands entered while a turn ran, sent in order once
    /// it is over.
    queue: std::collections::VecDeque<Queued>,
    /// Images to send with the next prompt.
    attachments: Vec<Attachment>,
    /// Images (base64) from the worker, to turn into attachments when there
    /// is a context to make thumbnails with: (images, whether they replace
    /// the ones there, as a rewound prompt's do).
    incoming: Vec<(Vec<String>, bool)>,
    /// What a paste brought, found before egui saw the paste.
    pasted: Vec<attach::Pasted>,
    /// A Cmd/Ctrl+V that egui turned into a text paste, so its key-up isn't
    /// taken for an image-only paste too.
    text_pasted: bool,
    /// The file dialog is open; its choice arrives here.
    picking: Option<std_mpsc::Receiver<Result<Vec<std::path::PathBuf>>>>,
    /// Where the prompts were drawn last frame; a right-click there opens
    /// the prompt's menu rather than the selected-text one.
    prompt_rects: Vec<egui::Rect>,
    /// How tall each entry was when last drawn, so entries out of view are
    /// passed over as blank space instead of laid out every frame. None
    /// until drawn once.
    heights: Vec<Option<f32>>,
    /// The width and thinking setting `heights` were measured at.
    heights_key: (f32, bool),
    /// The reply being read aloud, by its place in `entries`.
    speaking_entry: Option<usize>,
    /// A reply's read-aloud button was pressed.
    speech_request: Option<usize>,
    /// A turn just finished; read its reply if auto-read is on.
    auto_read_pending: bool,
    /// The voices found beside Piper, or why Piper wasn't found. None until
    /// the settings panel first needs them.
    voice_list: Option<Result<Vec<crate::tts::Voice>, String>>,
    /// The title last given to the window, so it is set only on a change.
    window_title: String,
}

struct App {
    state: State,
    events: mpsc::UnboundedReceiver<Event>,
    updates: std_mpsc::Receiver<Update>,
    requests: mpsc::UnboundedSender<Request>,
    cancel: mpsc::UnboundedSender<()>,
    grab: SelectionGrab,
    /// Reads replies aloud.
    speaker: crate::tts::Speaker,
}

/// Captures the transcript's selected text. egui only assembles a label
/// selection's text when it copies it, at the end of a pass; registered
/// after egui's own selection plugin, this runs next and, when asked, takes
/// that text instead of letting it reach the clipboard.
#[derive(Default, Clone)]
struct SelectionGrab {
    wanted: Arc<AtomicBool>,
    text: Arc<Mutex<Option<String>>>,
}

impl egui::plugin::Plugin for SelectionGrab {
    fn debug_name(&self) -> &'static str {
        "SelectionGrab"
    }

    fn on_end_pass(&mut self, ui: &mut egui::Ui) {
        if !self.wanted.swap(false, Ordering::Relaxed) {
            return;
        }
        let copied = ui.ctx().output_mut(|o| {
            let mut copied = None;
            o.commands.retain(|c| match c {
                egui::OutputCommand::CopyText(t) => {
                    copied = Some(t.clone());
                    false
                }
                _ => true,
            });
            copied
        });
        *self.text.lock().unwrap() = copied;
    }
}

impl SelectionGrab {
    /// Ask for the selection: egui copies it this pass and we take it.
    fn request(&self, ctx: &egui::Context) {
        self.wanted.store(true, Ordering::Relaxed);
        ctx.input_mut(|i| i.events.push(egui::Event::Copy));
    }

    fn take(&self) -> Option<String> {
        self.text.lock().unwrap().take()
    }
}

impl App {
    /// Take in everything the agent and worker reported since last frame.
    /// Events first: anything a turn sent precedes its completion.
    fn pump(&mut self) {
        while let Ok(event) = self.events.try_recv() {
            self.state.on_event(event);
        }
        while let Ok(update) = self.updates.try_recv() {
            match update {
                Update::Done(done) => self.state.on_done(done),
                Update::Snapshot(snapshot) => {
                    // Fields not being typed in pick up the new values.
                    let editing = self.state.editing.clone();
                    self.state.edits.retain(|k, _| Some(k) == editing.as_ref());
                    // An unedited system prompt follows the new value.
                    let old = system_prompt(&self.state.snapshot).0;
                    if self.state.system_edit.as_deref().is_none_or(|e| e == old) {
                        self.state.system_edit = None;
                    }
                    // /thinking changed the setting: follow it.
                    if snapshot.show_thinking != self.state.snapshot.show_thinking {
                        self.state.show_thinking = snapshot.show_thinking;
                    }
                    if snapshot.session != self.state.snapshot.session {
                        crate::session::remember_in_window(&snapshot.session);
                    }
                    self.state.snapshot = *snapshot;
                }
                Update::Models(models) => self.state.models = Some(models),
                Update::Attach(images) => self.state.incoming.push((images, false)),
            }
        }
    }

    /// Run a command for the panels: shown in the transcript only if it
    /// fails.
    fn quiet(&mut self, cmd: String) {
        if self.state.busy.is_none() {
            self.state.busy = Some(Instant::now());
            self.state.status = "working".into();
            let _ = self.requests.send(Request::Command { cmd, quiet: true });
        }
    }

    /// Send what is in the input, or queue it while a turn runs, as the
    /// terminal does.
    fn send(&mut self) {
        let text = self.state.input.trim().to_string();
        // Images alone make a prompt; a command leaves them for the next one.
        let command = text.starts_with('/');
        if text.is_empty() && (self.state.attachments.is_empty() || command) {
            return;
        }
        self.state.input.clear();
        let images = if command { vec![] } else { std::mem::take(&mut self.state.attachments) };
        if self.state.busy.is_some() {
            self.state.queue.push_back(Queued { text, images });
        } else {
            self.send_text(text, images);
        }
    }

    /// Send a prompt or command that isn't (or is no longer) in the input.
    fn send_text(&mut self, text: String, images: Vec<Attachment>) {
        if self.state.busy.is_some() {
            return;
        }
        self.state.focus_input = true;
        self.state.busy = Some(Instant::now());
        match text.strip_prefix('/') {
            Some(cmd) => {
                self.state.entries.push(Entry::User { text: text.clone(), images: vec![] });
                // Not a prompt: its images wait for the next one.
                self.state.attachments.splice(0..0, images);
                self.state.status = "working".into();
                let _ = self.requests.send(Request::Command { cmd: cmd.to_string(), quiet: false });
            }
            None => {
                let thumbs = images.iter().map(Thumb::shown).collect();
                self.state.entries.push(Entry::User { text: text.clone(), images: thumbs });
                self.state.status = "waiting for model".into();
                let images = images.into_iter().map(|a| a.b64).collect();
                let _ = self.requests.send(Request::Prompt { text, images });
            }
        }
    }
}

impl State {
    /// The reply being streamed, starting one if the last entry isn't it.
    fn live_reply(&mut self) -> &mut Reply {
        if !matches!(self.entries.last(), Some(Entry::Reply(r)) if r.live) {
            self.entries.push(Entry::Reply(Reply { live: true, ..Default::default() }));
        }
        let Some(Entry::Reply(r)) = self.entries.last_mut() else { unreachable!() };
        r
    }

    fn end_reply(&mut self) {
        if let Some(Entry::Reply(r)) = self.entries.last_mut() {
            if r.live {
                r.end_thinking();
                r.doc.finish();
                r.live = false;
            }
        }
    }

    fn on_event(&mut self, event: Event) {
        match event {
            Event::Request => self.status = "waiting for model".into(),
            Event::Thinking(t) => {
                self.status = "thinking".into();
                let r = self.live_reply();
                r.thinking_since.get_or_insert_with(Instant::now);
                r.thinking.push_str(&t);
            }
            Event::Token(t) => {
                self.status = "replying".into();
                let r = self.live_reply();
                r.end_thinking();
                r.doc.push(&t);
                r.source.push_str(&t);
            }
            Event::ResponseEnd => self.end_reply(),
            Event::ToolCall { name, args, confirm, preview } => {
                self.status = "running tool".into();
                self.entries.push(Entry::Tool(ToolEntry { name, args, confirm, preview, approval: None, decision: None, failed: None }));
            }
            Event::Confirm { reply, .. } => match self.entries.last_mut() {
                Some(Entry::Tool(t)) => {
                    self.status = "waiting for approval".into();
                    t.approval = Some(reply);
                }
                _ => {
                    let _ = reply.send(false);
                }
            },
            Event::ToolFailed(e) => match self.entries.last_mut() {
                Some(Entry::Tool(t)) => t.failed = Some(e),
                _ => self.entries.push(Entry::Error(e)),
            },
            Event::Status(text) => self.status = text,
            Event::Progress { text, fraction } => {
                self.status = "working".into();
                match self.entries.last_mut() {
                    Some(Entry::Progress { text: t, fraction: f }) => (*t, *f) = (text, fraction),
                    _ => self.entries.push(Entry::Progress { text, fraction }),
                }
            }
            Event::Notice(text) => self.entries.push(Entry::Notice(text)),
        }
    }

    fn on_done(&mut self, done: Done) {
        self.end_reply();
        self.busy = None;
        self.status.clear();
        // Entries may move or be replaced below; measure them all again.
        self.heights.clear();
        // What a finished job reports replaces its progress bar.
        self.entries.retain(|e| !matches!(e, Entry::Progress { .. }));
        // The transcript may be rebuilt below, which moves its entries.
        if matches!(done, Done::Cleared | Done::Opened { .. } | Done::Rewound { .. }) {
            self.speaking_entry = None;
        }
        // An approval still open belongs to a turn that is over.
        for entry in &mut self.entries {
            if let Entry::Tool(t) = entry {
                t.approval = None;
            }
        }
        match done {
            Done::Turn { error, warning } => {
                self.auto_read_pending = error.is_none();
                self.entries.extend(error.map(Entry::Error));
                self.entries.extend(warning.map(Entry::Notice));
            }
            Done::Cancelled => self.entries.push(Entry::Notice("[cancelled]".into())),
            Done::Output { lines, quiet } => {
                if !quiet || lines.iter().any(|(tone, _)| *tone == Tone::Error) {
                    self.entries.push(Entry::Output(lines));
                }
            }
            Done::Cleared => {
                self.entries.clear();
                self.entries.push(Entry::Notice("cleared".into()));
            }
            Done::Opened { entries, notes } => {
                self.entries = entries;
                if !notes.is_empty() {
                    self.entries.push(Entry::Output(notes));
                }
                self.focus_input = true;
            }
            Done::Rewound { entries, prompt, images, retry, notes } => {
                self.entries = entries;
                // The prompt's images come back with it, in place of any
                // attached since, as its text replaces the input's.
                self.incoming.push((images, true));
                if !notes.is_empty() {
                    self.entries.push(Entry::Output(notes));
                }
                if retry {
                    self.resend = Some(prompt);
                } else {
                    // Back in the input to change and send.
                    self.input = prompt;
                    self.caret_to_end = true;
                    self.focus_input = true;
                }
            }
            Done::Quit => self.quit = true,
        }
    }
}

impl eframe::App for App {
    /// A right-click over selected transcript text is taken out of the input
    /// before egui sees it: egui treats any press on a label as the start of
    /// a new selection, which would collapse the one the menu is for.
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        self.catch_image_paste(raw_input);
        let has_selection = ctx.plugin::<egui::text_selection::LabelSelectionState>().lock().has_selection();
        if !has_selection {
            return;
        }
        let over_transcript = |at: egui::Pos2| {
            self.state.transcript_rect.is_some_and(|r| r.contains(at)) && !self.state.prompt_rects.iter().any(|r| r.contains(at))
        };
        let mut released_at = None;
        raw_input.events.retain(|event| match event {
            egui::Event::PointerButton { pos, button: egui::PointerButton::Secondary, pressed, .. } if over_transcript(*pos) => {
                if !pressed {
                    released_at = Some(*pos);
                }
                false
            }
            _ => true,
        });
        if released_at.is_some() {
            self.state.right_click = released_at;
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.pump();
        self.take_in_images(ui.ctx());
        if let Some(prompt) = self.state.resend.take() {
            let images = std::mem::take(&mut self.state.attachments);
            self.send_text(prompt, images);
        }
        if let Some((n, expect, how)) = self.state.rewind_request.take() {
            if self.state.busy.is_none() {
                self.state.busy = Some(Instant::now());
                self.state.status = "working".into();
                let _ = self.requests.send(Request::Rewind { n, expect, how });
            }
        }
        // What was typed during the last turn runs next, one at a time, and
        // carries on after a cancel or an error as the terminal does.
        if self.state.busy.is_none() {
            if let Some(next) = self.state.queue.pop_front() {
                self.send_text(next.text, next.images);
            }
        }
        self.read_aloud(ui.ctx());
        if self.state.quit {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.state.busy.is_some() {
            // Agent events do not wake the window, so poll while a turn runs.
            ui.ctx().request_repaint_after(Duration::from_millis(50));
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                let _ = self.cancel.send(());
            }
        }
        // Each Title command is a call into the windowing system; the frame
        // loop runs at 20 fps during a turn.
        let title = format!("shuttle · {}", self.state.snapshot.session);
        if title != self.state.window_title {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.state.window_title = title;
        }
        egui::Panel::top("status").show(ui, |ui| self.status_bar(ui));
        // The input starts three lines tall and can be dragged between two
        // and sixteen; the text box fills it and scrolls when text is longer.
        // The panel's own edge is not used for this (the transcript's scroll
        // area sits right against it): a strip inside the panel does it.
        let line = ui.text_style_height(&TextStyle::Monospace);
        let range = (INPUT_PADDING + 2.0 * line)..=(INPUT_PADDING + 16.0 * line);
        let height = self.state.input_height.unwrap_or(INPUT_PADDING + 3.0 * line).clamp(*range.start(), *range.end());
        egui::Panel::bottom("input")
            .resizable(false)
            .exact_size(height)
            .show(ui, |ui| self.input_bar(ui, height, range));
        if !self.state.queue.is_empty() {
            egui::Panel::bottom("queue").resizable(false).show(ui, |ui| self.queue_bar(ui));
        }
        if !self.state.attachments.is_empty() {
            egui::Panel::bottom("attachments").resizable(false).show(ui, |ui| self.attachments_bar(ui));
        }
        if self.state.show_sessions {
            egui::Panel::left("sessions").default_size(200.0).size_range(140.0..=360.0).show(ui, |ui| self.sessions_panel(ui));
        }
        if self.state.show_settings {
            egui::Panel::right("settings").default_size(340.0).size_range(240.0..=560.0).show(ui, |ui| self.settings_panel(ui));
        }
        self.watch_selection(ui);
        egui::CentralPanel::default().show(ui, |ui| {
            self.state.transcript_rect = Some(ui.max_rect());
            ScrollArea::vertical().stick_to_bottom(true).auto_shrink(false).show_viewport(ui, |ui, viewport| {
                draw_transcript(ui, &mut self.state, viewport);
            });
        });
        self.selection_menu(ui);
        self.drop_hint(ui);
    }
}

impl App {
    /// Start or stop reading as asked, and keep the buttons in step with
    /// what the speaker is doing.
    fn read_aloud(&mut self, ctx: &egui::Context) {
        let state = &mut self.state;
        let reply_text = |entries: &[Entry], i: usize| match entries.get(i) {
            Some(Entry::Reply(r)) if !r.source.trim().is_empty() => Some(r.source.clone()),
            _ => None,
        };
        if let Some(i) = state.speech_request.take() {
            if state.speaking_entry == Some(i) && self.speaker.is_speaking() {
                self.speaker.stop();
                state.speaking_entry = None;
            } else if let Some(text) = reply_text(&state.entries, i) {
                self.speaker.speak(&text, &state.snapshot.tts);
                state.speaking_entry = Some(i);
            }
        }
        if std::mem::take(&mut state.auto_read_pending) && state.snapshot.tts.auto_read {
            let last = state.entries.iter().rposition(|e| matches!(e, Entry::Reply(r) if !r.source.trim().is_empty()));
            if let Some(text) = last.and_then(|i| reply_text(&state.entries, i)) {
                self.speaker.speak(&text, &state.snapshot.tts);
                state.speaking_entry = last;
            }
        }
        if let Some(e) = self.speaker.take_error() {
            state.entries.push(Entry::Error(format!("read aloud: {e}")));
        }
        if self.speaker.is_speaking() {
            // Nothing else wakes the window when playback ends.
            ctx.request_repaint_after(Duration::from_millis(250));
        } else {
            state.speaking_entry = None;
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.toggle_value(&mut self.state.show_sessions, "☰").on_hover_text("Sessions");
            ui.label(RichText::new("shuttle").strong());
            ui.label(RichText::new(format!("· {} ·", self.state.snapshot.session)).weak());
            self.model_picker(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let idle = self.state.busy.is_none();
                ui.toggle_value(&mut self.state.show_settings, "⚙").on_hover_text("Settings for this session");
                if ui.add_enabled(idle, egui::Button::new("Clear")).on_hover_text("Wipe this session's history (/clear)").clicked() {
                    self.state.input = "/clear".into();
                    self.send();
                }
                ui.checkbox(&mut self.state.show_thinking, "show thinking");
                if self.speaker.is_speaking() && ui.button("⏹ stop reading").clicked() {
                    self.speaker.stop();
                    self.state.speaking_entry = None;
                }
                if let Some(since) = self.state.busy {
                    ui.label(RichText::new(format!("{} {}s", self.state.status, since.elapsed().as_secs())).weak());
                    ui.add(egui::Spinner::new());
                }
            });
        });
    }

    /// A right-click over selected transcript text asks for the text; it
    /// arrives at the end of this pass and opens the menu next frame.
    fn watch_selection(&mut self, ui: &mut egui::Ui) {
        if let Some(at) = self.state.menu_requested_at.take() {
            if let Some(text) = self.grab.take().filter(|t| !t.trim().is_empty()) {
                self.state.selection_menu = Some((at, text));
            }
        }
        // Only right-clicks over selected transcript text land here; see
        // `raw_input_hook`, which keeps them from egui.
        let Some(at) = self.state.right_click.take() else { return };
        let ctx = ui.ctx().clone();
        self.grab.request(&ctx);
        self.state.menu_requested_at = Some(at);
        ctx.request_repaint();
    }

    fn selection_menu(&mut self, ui: &mut egui::Ui) {
        let Some((at, text)) = self.state.selection_menu.clone() else { return };
        let idle = self.state.busy.is_none();
        let mut close = ui.input(|i| i.key_pressed(Key::Escape));
        let area = egui::Area::new(egui::Id::new("selection_menu"))
            .order(egui::Order::Foreground)
            .fixed_pos(at)
            .show(ui.ctx(), |ui| {
                Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_min_width(200.0);
                    if ui.add_enabled(idle, egui::Button::new("↩ Reply quoting this")).clicked() {
                        self.quote_into_input(&text);
                        close = true;
                    }
                    if ui.add_enabled(idle, egui::Button::new("+ New session from this")).clicked() {
                        let name = session_name_for(&text, &self.state.snapshot.sessions);
                        self.state.input.clear();
                        self.quote_into_input(&text);
                        self.quiet(format!("session {name}"));
                        close = true;
                    }
                    if ui.button("🔊 Read aloud").on_hover_text("Read just the selected text").clicked() {
                        // Not a whole reply, so no reply's button shows
                        // "stop"; the top bar's stop button still does.
                        self.speaker.speak(&text, &self.state.snapshot.tts);
                        self.state.speaking_entry = None;
                        close = true;
                    }
                    if ui.button("📋 Copy").clicked() {
                        ui.ctx().copy_text(text.clone());
                        close = true;
                    }
                });
            });
        let clicked_elsewhere = ui.input(|i| i.pointer.any_pressed())
            && !ui.input(|i| i.pointer.interact_pos()).is_some_and(|p| area.response.rect.contains(p));
        if close || clicked_elsewhere {
            self.state.selection_menu = None;
        }
    }

    /// Add `text` to the input as a quotation, with the caret on a new line
    /// after it, ready for the reply.
    fn quote_into_input(&mut self, text: &str) {
        let input = &mut self.state.input;
        if !input.trim().is_empty() && !input.ends_with('\n') {
            input.push('\n');
        }
        input.push_str(&format!("\"{}\"\n", text.trim()));
        self.state.caret_to_end = true;
        self.state.focus_input = true;
    }

    fn model_picker(&mut self, ui: &mut egui::Ui) {
        let current = self.state.snapshot.model.clone();
        let mut chosen = None;
        let mut refresh = false;
        let mut pull = false;
        ui.add_enabled_ui(self.state.busy.is_none(), |ui| {
            egui::ComboBox::from_id_salt("model")
                .selected_text(RichText::new(self.state.snapshot.aliases.label(&current)).color(USER_COLOR))
                .height(420.0)
                .show_ui(ui, |ui| match &self.state.models {
                    None => {
                        ui.label(RichText::new("loading…").weak());
                    }
                    Some(Err(e)) => {
                        ui.label(RichText::new(e.as_str()).color(ui.visuals().error_fg_color));
                        refresh = ui.button("retry").clicked();
                    }
                    Some(Ok(models)) => {
                        for m in models {
                            let selected = crate::ollama::same_model(&m.name, &current);
                            let text = format!("{}  {}", self.state.snapshot.aliases.label(&m.name), m.size);
                            if ui.selectable_label(selected, text).on_hover_text(m.about()).clicked() && !selected {
                                chosen = Some(m.name.clone());
                            }
                        }
                        ui.separator();
                        refresh = ui.button("↻ refresh list").clicked();
                        pull = ui
                            .button("⬇ pull a model…")
                            .on_hover_text("Download one: an Ollama library name (qwen3:4b) or hf.co/<user>/<repo>:<quant>")
                            .clicked();
                    }
                });
        });
        if refresh {
            self.state.models = None;
            let _ = self.requests.send(Request::ListModels);
        }
        if pull {
            // Started in the input, to name the model and press Enter.
            self.state.input = "/pull ".into();
            self.state.caret_to_end = true;
            self.state.focus_input = true;
        }
        if let Some(name) = chosen {
            self.state.input = format!("/model {name}");
            self.send();
        }
    }

    fn sessions_panel(&mut self, ui: &mut egui::Ui) {
        let idle = self.state.busy.is_none();
        ui.add_space(4.0);
        ui.label(RichText::new("Sessions").strong());
        ui.add_enabled_ui(idle, |ui| {
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.state.new_session)
                    .hint_text("new session name, Enter")
                    .desired_width(f32::INFINITY),
            );
            let name = self.state.new_session.trim().to_string();
            if response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) && !name.is_empty() {
                self.state.new_session.clear();
                self.quiet(format!("session {name}"));
            }
        });
        ui.add_space(4.0);
        if let Some(name) = self.state.confirm_forget.clone() {
            Frame::new().fill(ui.visuals().faint_bg_color).inner_margin(6.0).corner_radius(4.0).show(ui, |ui| {
                ui.label(format!("Delete `{name}`? This can't be undone."));
                ui.horizontal(|ui| {
                    if ui.button("Delete").clicked() {
                        self.state.confirm_forget = None;
                        self.state.input = format!("/forget {name}");
                        self.send();
                    }
                    if ui.button("Cancel").clicked() {
                        self.state.confirm_forget = None;
                    }
                });
            });
        }
        ui.separator();
        let mut open = None;
        let mut forget = None;
        let mut renaming = self.state.renaming.take();
        let mut rename = None;
        let sessions = &self.state.snapshot.sessions;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            for (name, updated) in sessions {
                let current = *name == self.state.snapshot.session;
                if let Some((old, typed)) = renaming.as_mut().filter(|(old, _)| old == name) {
                    // Edited in place: Enter renames, Esc or clicking away
                    // leaves it as it was.
                    let edit = ui.add(egui::TextEdit::singleline(typed).desired_width(f32::INFINITY));
                    // Checked as it is typed, so a bad name is caught here
                    // rather than failing once sent.
                    let new = typed.trim().to_string();
                    let problem = if new == *old {
                        None
                    } else if let Err(e) = crate::session::check_name(&new) {
                        Some(e.to_string())
                    } else if sessions.iter().any(|(n, _)| n.eq_ignore_ascii_case(&new) && n != old) {
                        Some(format!("`{new}` is taken"))
                    } else {
                        None
                    };
                    if let Some(problem) = &problem {
                        ui.label(RichText::new(problem).small().color(ui.visuals().error_fg_color));
                    }
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if enter && problem.is_some() {
                        // Stay open to fix it; focus returns next frame.
                    } else if edit.lost_focus() {
                        if enter && new != *old {
                            rename = Some((old.clone(), new));
                        }
                        renaming = None;
                    } else if !edit.has_focus() {
                        edit.request_focus();
                    }
                    continue;
                }
                let response = ui
                    .add_enabled(idle || current, egui::Button::selectable(current, name.as_str()))
                    .on_hover_text(format!("last used {updated}"));
                if response.clicked() && !current {
                    open = Some(name.clone());
                }
                response.context_menu(|ui| {
                    if ui.add_enabled(idle, egui::Button::new("Rename…")).clicked() {
                        renaming = Some((name.clone(), name.clone()));
                        ui.close();
                    }
                    if ui.add_enabled(!current && idle, egui::Button::new("Delete…")).clicked() {
                        forget = Some(name.clone());
                        ui.close();
                    }
                });
            }
        });
        self.state.renaming = renaming;
        if let Some(name) = open {
            self.quiet(format!("session {name}"));
        }
        if let Some((old, new)) = rename {
            self.quiet(format!("rename {old} {new}"));
        }
        if forget.is_some() {
            self.state.confirm_forget = forget;
        }
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        let idle = self.state.busy.is_none();
        ui.add_space(4.0);
        ui.label(RichText::new("Settings").strong());
        ui.label(RichText::new("Changes apply to this session only. Bold ones differ from the config file.").small().weak());
        ui.separator();
        let mut commands = vec![];
        let mut focused = None;
        let (prompt, custom) = system_prompt(&self.state.snapshot);
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("System prompt").strong());
                if custom {
                    ui.label(RichText::new("(this session)").small().color(USER_COLOR));
                }
            });
            let text = self.state.system_edit.get_or_insert_with(|| prompt.clone());
            // Capped to a share of the panel and scrolling inside, so a long
            // prompt never pushes the buttons and settings off a short screen.
            let cap = (ui.available_height() * 0.35).clamp(60.0, 220.0);
            ScrollArea::vertical().id_salt("system_prompt").max_height(cap).show(ui, |ui| {
                ui.add(egui::TextEdit::multiline(text).desired_rows(3).desired_width(f32::INFINITY));
            });
            let changed = *text != prompt;
            let apply = format!("system {}", text.trim());
            let can_apply = changed && !text.trim().is_empty();
            ui.horizontal(|ui| {
                if ui.add_enabled(can_apply, egui::Button::new("Apply")).clicked() {
                    commands.push(apply);
                }
                if ui.add_enabled(changed, egui::Button::new("Undo edits")).clicked() {
                    self.state.system_edit = None;
                }
                if custom && ui.button("Reset to config").clicked() {
                    commands.push("system reset".to_string());
                }
            });
        });
        ui.separator();
        self.voice_picker(ui, idle, &mut commands);
        ui.separator();
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.add_enabled_ui(idle, |ui| {
                // One setting per block: the name (and reset) on a line of its
                // own, then the value across the full width, so long names
                // never squeeze the value out of sight. Switches stay on one line.
                // These two have sections of their own above.
                let own_section = |key: &str| key == "system_prompt" || key == "tts.voice";
                for setting in self.state.snapshot.settings.iter().filter(|s| !own_section(&s.key)) {
                    let key = setting.key.as_str();
                    let label = RichText::new(key).monospace();
                    let label = if setting.overridden { label.strong().color(USER_COLOR) } else { label.weak() };
                    ui.horizontal(|ui| {
                        if let serde_json::Value::Bool(on) = &setting.value {
                            let mut on = *on;
                            if ui.checkbox(&mut on, label).changed() {
                                commands.push(format!("set {key} {on}"));
                            }
                        } else {
                            ui.label(label);
                        }
                        if setting.overridden {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("reset").on_hover_text("Back to the config value").clicked() {
                                    commands.push(format!("unset {key}"));
                                }
                            });
                        }
                    });
                    if !setting.value.is_boolean() {
                        let text = self.state.edits.entry(key.to_string()).or_insert_with(|| show_value(&setting.value));
                        let response = ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY).hint_text("default"));
                        if response.has_focus() {
                            focused = Some(key.to_string());
                        }
                        if response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            let raw = text.trim();
                            commands.push(format!("set {key} {}", if raw.is_empty() { "null" } else { raw }));
                        }
                    }
                    ui.add_space(6.0);
                }
                ui.add_space(4.0);
                ui.label(RichText::new("Add a setting, e.g. options.temperature").small().weak());
                ui.add(egui::TextEdit::singleline(&mut self.state.custom_key).hint_text("key").desired_width(f32::INFINITY));
                ui.horizontal(|ui| {
                    let width = (ui.available_width() - 48.0).max(60.0);
                    ui.add(egui::TextEdit::singleline(&mut self.state.custom_value).hint_text("value").desired_width(width));
                    let key = self.state.custom_key.trim().to_string();
                    let value = self.state.custom_value.trim().to_string();
                    if ui.add_enabled(!key.is_empty() && !value.is_empty(), egui::Button::new("Set")).clicked() {
                        commands.push(format!("set {key} {value}"));
                        self.state.custom_key.clear();
                        self.state.custom_value.clear();
                    }
                });
            });
        });
        ui.label(RichText::new("Text fields apply on Enter.").small().weak());
        self.state.editing = focused;
        if let Some(cmd) = commands.into_iter().next() {
            self.quiet(cmd);
        }
    }

    /// The read-aloud voice: a list of the voices found beside Piper, and a
    /// preview. Picking one sets `tts.voice` for this session and plays it.
    fn voice_picker(&mut self, ui: &mut egui::Ui, idle: bool, commands: &mut Vec<String>) {
        let tts = self.state.snapshot.tts.clone();
        // Looked up once, not every frame; ↻ looks again.
        let found = self
            .state
            .voice_list
            .get_or_insert_with(|| {
                crate::tts::find_piper(&tts.piper).map(|p| crate::tts::voices(Some(&p))).map_err(|e| format!("{e:#}"))
            })
            .clone();
        let overridden = self.state.snapshot.settings.iter().any(|s| s.key == "tts.voice" && s.overridden);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Read-aloud voice").strong());
            if overridden {
                ui.label(RichText::new("(this session)").small().color(USER_COLOR));
            }
            if ui.small_button("↻").on_hover_text("Look for Piper and its voices again").clicked() {
                self.state.voice_list = None;
            }
        });
        let voices = match found {
            Ok(voices) => voices,
            Err(e) => {
                ui.add(Label::new(RichText::new(e).small().weak()).wrap_mode(TextWrapMode::Wrap));
                return;
            }
        };
        if voices.is_empty() {
            ui.label(RichText::new("No voices found: put a voice's .onnx and .onnx.json in the voices folder beside Piper.").small().weak());
            return;
        }
        let first_found = tts.voice.trim().is_empty();
        let in_use = crate::tts::find_voice(&tts.voice, &voices).ok();
        let shown = match (&in_use, first_found) {
            (Some(v), true) => format!("first found ({})", v.name),
            (Some(v), false) => v.name.clone(),
            (None, _) => format!("{} (not found)", tts.voice),
        };
        let mut choice: Option<String> = None;
        let mut preview = false;
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("voice").selected_text(shown).width(230.0).show_ui(ui, |ui| {
                    if ui.selectable_label(first_found, "first found").on_hover_text("Whichever voice is found first").clicked() {
                        choice = Some(String::new());
                    }
                    for v in &voices {
                        let selected = !first_found && in_use.as_ref().is_some_and(|u| u.name == v.name);
                        let response = if v.single_char_phonemes {
                            ui.selectable_label(selected, v.name.as_str())
                        } else {
                            ui.selectable_label(selected, RichText::new(format!("{} ⚠", v.name)).weak())
                                .on_hover_text("Made for a newer Piper than the 2023 release, which can't read it")
                        };
                        if response.clicked() {
                            choice = Some(v.name.clone());
                        }
                    }
                });
                preview = ui.button("▶ Preview").on_hover_text("Hear this voice").clicked();
            });
        });
        let mut hear = tts.clone();
        if let Some(name) = choice {
            commands.push(if name.is_empty() { "set tts.voice \"\"".to_string() } else { format!("set tts.voice {name}") });
            hear.voice = name;
            preview = true;
        }
        if preview {
            let name = crate::tts::find_voice(&hear.voice, &voices).map(|v| v.name).unwrap_or_default();
            self.speaker.speak(&format!("Hello, I'm {}. This is how replies will sound.", spoken_name(&name)), &hear);
        }
    }

    /// `panel_height` is the panel's height this frame and `range` how far
    /// the user may drag it.
    fn input_bar(&mut self, ui: &mut egui::Ui, panel_height: f32, range: std::ops::RangeInclusive<f32>) {
        let id = egui::Id::new("prompt");
        // Enter sends; Shift+Enter still inserts a newline.
        let focused = ui.ctx().memory(|m| m.has_focus(id));
        let enter = focused && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        // The resize strip across the top: drag it up to make the box taller,
        // double-click to put it back.
        let (strip, drag) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 10.0), egui::Sense::click_and_drag());
        let active = drag.hovered() || drag.dragged();
        if active {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
        let shade = if active { ui.visuals().strong_text_color() } else { ui.visuals().weak_text_color() };
        for dy in [-1.5, 1.5] {
            let (mid, y) = (strip.center().x, strip.center().y + dy);
            ui.painter().line_segment([egui::pos2(mid - 16.0, y), egui::pos2(mid + 16.0, y)], Stroke::new(1.5, shade));
        }
        if drag.double_clicked() {
            self.state.input_height = None;
        } else if drag.dragged() {
            // Dragging up (negative y) grows the panel.
            self.state.input_height = Some((panel_height - drag.drag_delta().y).clamp(*range.start(), *range.end()));
        }
        ui.add_space(4.0);
        // The box is as tall as the panel was dragged to, less a little slack
        // so the panel never grows to fit its own contents. The box itself is
        // whole rows plus its 4px of margin.
        let height = (ui.available_height() - 10.0).max(0.0);
        let line = ui.text_style_height(&TextStyle::Monospace);
        let rows = ((((height - 4.0) / line) + 0.25).floor() as usize).max(2);
        ui.horizontal_top(|ui| {
            let busy = self.state.busy.is_some();
            // While a turn runs, text in the box is queued and an empty box
            // means the button stops the turn.
            let queue = busy && !(self.state.input.trim().is_empty() && self.state.attachments.is_empty());
            let button = match (busy, queue) {
                (false, _) => "Send",
                (true, true) => "Queue",
                (true, false) => "Stop",
            };
            let width = ui.available_width() - 70.0;
            let edit = egui::TextEdit::multiline(&mut self.state.input)
                .id(id)
                .desired_rows(rows)
                .desired_width(width - 12.0)
                .hint_text(if busy {
                    "working… · Enter queues a message for after it · Esc to stop"
                } else {
                    "Message or /command · Enter to send · Shift+Enter for a newline · paste or drop images"
                });
            let response = egui::ScrollArea::vertical()
                .id_salt("prompt_scroll")
                .max_height(height)
                .max_width(width)
                .auto_shrink([false, true])
                .show(ui, |ui| ui.add(edit))
                .inner;
            if self.state.caret_to_end {
                self.state.caret_to_end = false;
                if let Some(mut state) = egui::text_edit::TextEditState::load(ui.ctx(), id) {
                    let end = egui::text::CCursor::new(self.state.input.chars().count());
                    state.cursor.set_char_range(Some(egui::text::CCursorRange::one(end)));
                    state.store(ui.ctx(), id);
                }
            }
            if self.state.focus_input {
                response.request_focus();
                self.state.focus_input = false;
            }
            ui.vertical(|ui| {
                if ui.add_sized([60.0, 40.0], egui::Button::new(button)).clicked() {
                    if busy && !queue {
                        let _ = self.cancel.send(());
                    } else {
                        self.send();
                    }
                }
                let picking = self.state.picking.is_some();
                let attach = ui
                    .add_enabled(!picking, egui::Button::new("📎").min_size(egui::vec2(60.0, 0.0)))
                    .on_hover_text("Attach PNG or JPEG images (or paste them, or drop them on the window)");
                if attach.clicked() {
                    self.pick_images(ui.ctx());
                }
            });
        });
        ui.add_space(4.0);
        if enter {
            self.send();
        }
    }

    /// What is waiting to be sent, above the input: each can be taken back
    /// into the input to change it, or dropped.
    fn queue_bar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        let mut edit = None;
        let mut drop = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("queued · {} to send after this turn", self.state.queue.len())).small().weak());
            if self.state.queue.len() > 1 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("clear all").clicked() {
                        drop = Some(None);
                    }
                });
            }
        });
        let input_free = self.state.input.trim().is_empty();
        for (i, Queued { text, images }) in self.state.queue.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui.small_button("✕").on_hover_text("Don't send this").clicked() {
                    drop = Some(Some(i));
                }
                let back = ui
                    .add_enabled(input_free, egui::Button::new("✎").small())
                    .on_hover_text("Take it back into the input to change it")
                    .on_disabled_hover_text("Empty the input first");
                if back.clicked() {
                    edit = Some(i);
                }
                ui.label(RichText::new("⏳").color(QUEUED_COLOR));
                if !images.is_empty() {
                    ui.label(RichText::new(format!("🖼{}", images.len())).color(QUEUED_COLOR))
                        .on_hover_text(format!("{} image(s) go with it", images.len()));
                }
                // One line each; the whole text shows on hover.
                let first = text.lines().next().unwrap_or_default();
                let more = if text.lines().nth(1).is_some() { " …" } else { "" };
                ui.add(Label::new(RichText::new(format!("{first}{more}")).color(QUEUED_COLOR)).truncate())
                    .on_hover_text(text.as_str());
            });
        }
        ui.add_space(2.0);
        if let Some(i) = edit {
            if let Some(Queued { text, images }) = self.state.queue.remove(i) {
                self.state.input = text;
                self.state.attachments.extend(images);
                self.state.caret_to_end = true;
                self.state.focus_input = true;
            }
        }
        match drop {
            Some(Some(i)) => {
                self.state.queue.remove(i);
            }
            Some(None) => self.state.queue.clear(),
            None => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Attaching images.

impl App {
    /// Look at a paste before egui does. Image files copied in a file
    /// manager are attached in place of the names egui would paste as text;
    /// an image with no text beside it (a screenshot) is attached too, which
    /// egui would otherwise drop, as it pastes only text.
    fn catch_image_paste(&mut self, raw_input: &mut egui::RawInput) {
        let state = &mut self.state;
        let mut files_pasted = false;
        for event in &raw_input.events {
            match event {
                egui::Event::Paste(_) => {
                    state.text_pasted = true;
                    if let Some(found @ attach::Pasted::Files(_)) = attach::from_clipboard(true) {
                        state.pasted.push(found);
                        files_pasted = true;
                    }
                }
                // egui-winit sends nothing when Cmd/Ctrl+V finds no text,
                // but the V still comes up.
                egui::Event::Key { key: Key::V, pressed: false, modifiers, .. } if modifiers.command => {
                    if !std::mem::take(&mut state.text_pasted) {
                        state.pasted.extend(attach::from_clipboard(false));
                    }
                }
                _ => {}
            }
        }
        if files_pasted {
            raw_input.events.retain(|e| !matches!(e, egui::Event::Paste(_)));
        }
    }

    /// Open the file dialog on its own thread, since it blocks until closed.
    fn pick_images(&mut self, ctx: &egui::Context) {
        let (tx, rx) = std_mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(attach::pick_files());
            ctx.request_repaint();
        });
        self.state.picking = Some(rx);
    }

    /// Turn everything that arrived since last frame (dialog choices,
    /// drops, pastes, images from the worker) into attachments.
    fn take_in_images(&mut self, ctx: &egui::Context) {
        let state = &mut self.state;
        let mut errors = vec![];
        let mut add = |state: &mut State, made: Result<Attachment>| match made {
            Ok(a) => state.attachments.push(a),
            Err(e) => errors.push(format!("{e:#}")),
        };
        if let Some(rx) = &state.picking {
            match rx.try_recv() {
                Ok(Ok(paths)) => {
                    state.picking = None;
                    for p in paths {
                        add(state, Attachment::from_file(ctx, &p));
                    }
                }
                Ok(Err(e)) => {
                    state.picking = None;
                    add(state, Err(e));
                }
                Err(std_mpsc::TryRecvError::Disconnected) => state.picking = None,
                Err(std_mpsc::TryRecvError::Empty) => {}
            }
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            add(state, Attachment::from_file(ctx, file.path()));
        }
        for pasted in std::mem::take(&mut state.pasted) {
            match pasted {
                attach::Pasted::Files(paths) => {
                    for p in paths {
                        add(state, Attachment::from_file(ctx, &p));
                    }
                }
                attach::Pasted::Image(make) => add(state, make(ctx)),
            }
        }
        for (images, replace) in std::mem::take(&mut state.incoming) {
            if replace {
                state.attachments.clear();
            }
            for b64 in images {
                add(state, Attachment::from_b64(ctx, b64));
            }
        }
        for e in errors {
            state.entries.push(Entry::Error(format!("attaching: {e}")));
        }
    }

    /// Whether the model in use reads images: None until the model list
    /// says.
    fn model_sees(&self) -> Option<bool> {
        let current = &self.state.snapshot.model;
        match &self.state.models {
            Some(Ok(rows)) => rows.iter().find(|r| crate::ollama::same_model(&r.name, current)).map(|r| r.vision),
            _ => None,
        }
    }

    /// The images waiting to go with the next prompt, above the input, and
    /// a warning with a way out when the model in use can't read them.
    fn attachments_bar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        let mut remove = None;
        ui.horizontal_wrapped(|ui| {
            for (i, a) in self.state.attachments.iter().enumerate() {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        let size = fit(a.thumb.size_vec2(), 40.0);
                        ui.add(egui::Image::new((a.thumb.id(), size)))
                            .on_hover_ui(|ui| {
                                ui.add(egui::Image::new((a.thumb.id(), fit(a.thumb.size_vec2(), 256.0))));
                            });
                        ui.vertical(|ui| {
                            ui.add(Label::new(RichText::new(&a.label).small()).truncate());
                            ui.label(RichText::new(format!("{}×{}", a.width, a.height)).small().weak());
                        });
                        if ui.small_button("✕").on_hover_text("Don't send this image").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            if self.state.attachments.len() > 1 && ui.small_button("clear all").clicked() {
                remove = Some(usize::MAX);
            }
        });
        match remove {
            Some(usize::MAX) => self.state.attachments.clear(),
            Some(i) => {
                self.state.attachments.remove(i);
            }
            None => {}
        }
        if self.model_sees() == Some(false) {
            self.vision_warning(ui);
        }
        ui.add_space(2.0);
    }

    /// The model in use can't read images: say so, and offer the installed
    /// models that can, or one to pull.
    fn vision_warning(&mut self, ui: &mut egui::Ui) {
        // Commands take aliases, so a label serves as the name too.
        let aliases = &self.state.snapshot.aliases;
        let model = aliases.label(&self.state.snapshot.model).to_string();
        let able: Vec<String> = match &self.state.models {
            Some(Ok(rows)) => rows.iter().filter(|r| r.vision).map(|r| aliases.label(&r.name).to_string()).collect(),
            _ => vec![],
        };
        let idle = self.state.busy.is_none();
        let mut command = None;
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("⚠ {model} can't read images; it would get only your text."))
                    .color(ui.visuals().warn_fg_color),
            );
            if able.is_empty() {
                let pull = format!("pull {}", crate::images::SUGGESTED_PULL);
                if ui
                    .add_enabled(idle, egui::Button::new(format!("⬇ {pull}")))
                    .on_hover_text("No installed model reads images; download a small one that does, with tools too")
                    .clicked()
                {
                    command = Some((pull, false));
                }
            } else {
                ui.label(RichText::new("Switch to:").weak());
                for name in &able {
                    if ui
                        .add_enabled(idle, egui::Button::new(RichText::new(name).color(USER_COLOR)))
                        .on_hover_text("Use this model for the session; the images stay attached")
                        .clicked()
                    {
                        command = Some((format!("model {name}"), true));
                    }
                }
            }
        });
        match command {
            Some((cmd, true)) => self.quiet(cmd),
            // A pull shows its progress in the transcript.
            Some((cmd, false)) => self.send_text(format!("/{cmd}"), vec![]),
            None => {}
        }
    }

    /// While files are dragged over the window, say what dropping does.
    fn drop_hint(&mut self, ui: &mut egui::Ui) {
        if ui.input(|i| i.raw.hovered_files.is_empty()) {
            return;
        }
        let rect = ui.ctx().content_rect();
        let painter = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop_hint")));
        painter.rect_filled(rect, 0.0, Color32::from_black_alpha(170));
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "Drop images to attach them", FontId::proportional(22.0), Color32::WHITE);
    }
}

/// `size` scaled to fit a square of `side`, never enlarged.
fn fit(size: egui::Vec2, side: f32) -> egui::Vec2 {
    size * (side / size.x.max(size.y)).min(1.0)
}

/// A prompt's images, under its text: small, larger on hover.
fn draw_prompt_images(ui: &mut egui::Ui, left: Option<f32>, images: &mut [Thumb]) {
    ui.horizontal(|ui| {
        if let Some(left) = left {
            ui.add_space((left - ui.cursor().left()).max(0.0) + 12.0);
        }
        for thumb in images.iter_mut() {
            let texture = thumb.texture.get_or_insert_with(|| attach::thumbnail_of(ui.ctx(), &thumb.b64));
            match texture {
                Some(t) => {
                    ui.add(egui::Image::new((t.id(), fit(t.size_vec2(), 96.0))))
                        .on_hover_ui(|ui| {
                            ui.add(egui::Image::new((t.id(), fit(t.size_vec2(), 256.0))));
                        });
                }
                None => {
                    ui.label(RichText::new("🖼 (unreadable image)").weak());
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Drawing.

/// What the input panel needs besides its text rows: the panel's own margins,
/// the resize strip, the spacing around the box, and the box's margins.
const INPUT_PADDING: f32 = 58.0;

fn set_style(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        // Monospace throughout, for the terminal feel.
        style.text_styles = [
            (TextStyle::Small, FontId::monospace(11.0)),
            (TextStyle::Body, FontId::monospace(14.0)),
            (TextStyle::Monospace, FontId::monospace(14.0)),
            (TextStyle::Button, FontId::monospace(14.0)),
            (TextStyle::Heading, FontId::monospace(18.0)),
        ]
        .into();
        style.spacing.item_spacing.y = 6.0;
    });
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        // A shade darker than egui's grey 27, for more contrast with the
        // text. The input (extreme_bg, grey 10) still reads as its own area.
        let bg = Color32::from_gray(20);
        style.visuals.panel_fill = bg;
        style.visuals.window_fill = bg;
    });
}

/// Only entries in or near `viewport` (the visible part of the scroll area,
/// from the top of the transcript) are laid out. The rest take the height
/// they had when last drawn, so a long session costs no more memory or time
/// per frame than a short one.
fn draw_transcript(ui: &mut egui::Ui, state: &mut State, viewport: egui::Rect) {
    let show_thinking = state.show_thinking;
    let key = (ui.available_width(), show_thinking);
    if (key.0 - state.heights_key.0).abs() > 0.5 || key.1 != state.heights_key.1 {
        state.heights.clear();
        state.heights_key = key;
    }
    state.heights.resize(state.entries.len(), None);
    // A screen above and below is drawn too, so scrolling, and selecting
    // text past the edge, find it already there.
    let near = viewport.expand2(egui::vec2(0.0, viewport.height()));
    let top = ui.cursor().top();
    // The newest entries may be changing (a reply streaming in), so they
    // are always measured.
    let always = state.entries.len().saturating_sub(2);
    let mut heights = std::mem::take(&mut state.heights);
    let idle = state.busy.is_none();
    // Retrying takes aliases, so a label serves as the name too.
    let aliases = &state.snapshot.aliases;
    let models: Vec<String> = match &state.models {
        Some(Ok(rows)) => rows.iter().map(|r| aliases.label(&r.name).to_string()).collect(),
        _ => vec![],
    };
    let current = aliases.label(&state.snapshot.model).to_string();
    // Prompts are numbered as the session numbers them. Commands typed here
    // show in the transcript too, but are not part of its history.
    let mut prompt_no = 0;
    let mut picked = None;
    let mut prompt_rects = vec![];
    let speaking = state.speaking_entry;
    let mut speech = None;
    for (i, entry) in state.entries.iter_mut().enumerate() {
        let start = ui.cursor().top();
        if let Some(h) = heights[i].filter(|_| i < always) {
            let at = start - top;
            if at + h < near.top() || at > near.bottom() {
                if matches!(entry, Entry::User { text, .. } if !text.starts_with('/')) {
                    prompt_no += 1;
                }
                ui.add_space(h);
                continue;
            }
        }
        match entry {
            Entry::User { text, images } => {
                ui.add_space(8.0);
                let number = (!text.starts_with('/')).then(|| {
                    prompt_no += 1;
                    prompt_no
                });
                // Where the prompt's text starts, right of its `⋯` button.
                let mut text_left = None;
                let row = ui.horizontal_top(|ui| {
                    if let Some(n) = number {
                        let menu = ui.menu_button("⋯", |ui| prompt_actions(ui, idle, &models, &current, text));
                        text_left = Some(menu.response.rect.right() + 1.0);
                        menu.response.on_hover_text(format!("prompt {n}: edit, retry or branch from here (or right-click it)"));
                        if let Some(Some(how)) = menu.inner {
                            picked = Some((n, text.clone(), how));
                        }
                    }
                    ui.label(RichText::new("›").color(USER_COLOR).strong());
                    ui.add(Label::new(RichText::new(text.as_str()).color(USER_COLOR)).wrap_mode(TextWrapMode::Wrap));
                });
                // Right-clicking a prompt opens the same actions. The area
                // starts after the `⋯`, which would otherwise lose its clicks
                // to it.
                if let Some(n) = number {
                    let mut rect = row.response.rect;
                    rect.min.x = text_left.unwrap_or(rect.min.x);
                    prompt_rects.push(rect);
                    let hit = ui.interact(rect, egui::Id::new(("prompt_row", i)), egui::Sense::click());
                    let mut chosen = None;
                    hit.context_menu(|ui| chosen = prompt_actions(ui, idle, &models, &current, text));
                    if let Some(how) = chosen {
                        picked = Some((n, text.clone(), how));
                    }
                }
                if !images.is_empty() {
                    draw_prompt_images(ui, text_left, images);
                }
            }
            Entry::Output(lines) => draw_output(ui, lines),
            Entry::Reply(reply) => {
                draw_reply(ui, i, reply, show_thinking);
                if !reply.live && !reply.source.trim().is_empty() {
                    let label = if speaking == Some(i) { "⏹ stop" } else { "🔊 read aloud" };
                    if ui.add(egui::Button::new(RichText::new(label).small().weak()).frame(false)).clicked() {
                        speech = Some(i);
                    }
                }
            }
            Entry::Tool(tool) => draw_tool(ui, i, tool),
            Entry::Notice(text) => {
                ui.label(RichText::new(text.as_str()).weak());
            }
            Entry::Progress { text, fraction } => {
                ui.add_space(4.0);
                // Without a fraction (between parts, verifying) the bar
                // sweeps instead of filling.
                ui.add(
                    egui::ProgressBar::new(fraction.unwrap_or(0.0))
                        .text(RichText::new(text.as_str()).small())
                        .animate(fraction.is_none()),
                );
                ui.label(RichText::new("Stop or Esc to pause; pulling again resumes").small().weak());
            }
            Entry::Error(text) => {
                ui.label(RichText::new(format!("error: {text}")).color(ui.visuals().error_fg_color));
            }
        }
        heights[i] = Some(ui.cursor().top() - start);
    }
    state.heights = heights;
    state.prompt_rects = prompt_rects;
    if picked.is_some() {
        state.rewind_request = picked;
    }
    if speech.is_some() {
        state.speech_request = speech;
    }
}

/// What can be done from a prompt, as menu items: shown by the `⋯` beside
/// it and by right-clicking it. Returns the choice made this frame. The
/// history-changing ones are disabled while a turn runs.
fn prompt_actions(ui: &mut egui::Ui, idle: bool, models: &[String], current: &str, text: &str) -> Option<How> {
    let mut choice = None;
    let mut item = |ui: &mut egui::Ui, label: &str, hint: &str, how: How| {
        if ui.add_enabled(idle, egui::Button::new(label)).on_hover_text(hint).clicked() {
            choice = Some(how);
            ui.close();
        }
    };
    item(ui, "✏ Edit from here", "Drop this prompt and everything after it, and put it back in the input", How::Edit);
    item(ui, "⟳ Retry", "Drop this prompt and everything after it, and send it again", How::Retry(None));
    ui.add_enabled_ui(idle, |ui| {
        ui.menu_button("⟳ Retry with model", |ui| {
            if models.is_empty() {
                ui.label(RichText::new("no models listed").weak());
            }
            for m in models {
                let label = if crate::ollama::same_model(m, current) { format!("{m} (current)") } else { m.clone() };
                item(ui, &label, "Switch this session to it, drop this prompt and everything after it, and send it again", How::Retry(Some(m.clone())));
            }
        });
    });
    item(ui, "⎇ Branch to a new session", "Copy the session up to this prompt into a new session, leaving this one as it is", How::Branch);
    ui.separator();
    if ui.button("📋 Copy prompt").clicked() {
        ui.ctx().copy_text(text.to_string());
        ui.close();
    }
    choice
}

/// The speaker's name in a voice's: `en_GB-cori-high` is "Cori",
/// `en_GB-northern_english_male-medium` "Northern english male".
fn spoken_name(voice: &str) -> String {
    let name = voice.split('-').nth(1).unwrap_or(voice).replace('_', " ");
    let mut chars = name.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => "this voice".into(),
    }
}

/// A session name from the first few words of `text`, unused so far.
fn session_name_for(text: &str, existing: &[(String, String)]) -> String {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(4)
        .map(str::to_lowercase)
        .collect();
    let mut base = words.join("-");
    base.truncate(base.floor_char_boundary(40));
    let base = if base.is_empty() { "quote".to_string() } else { base };
    let taken = |name: &str| existing.iter().any(|(n, _)| n == name);
    let mut name = base.clone();
    let mut n = 2;
    while taken(&name) {
        name = format!("{base}-{n}");
        n += 1;
    }
    name
}

/// The system prompt in effect, and whether this session sets its own.
fn system_prompt(snapshot: &Snapshot) -> (String, bool) {
    snapshot
        .settings
        .iter()
        .find(|s| s.key == "system_prompt")
        .map(|s| (s.value.as_str().unwrap_or_default().to_string(), s.overridden))
        .unwrap_or_default()
}

/// A setting's value as it reads in a text field: strings bare, nothing for
/// unset.
fn show_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn draw_output(ui: &mut egui::Ui, lines: &Lines) {
    for (tone, text) in lines {
        let text = RichText::new(text.as_str()).monospace();
        let text = match tone {
            Tone::Normal => text,
            Tone::Dim => text.weak(),
            Tone::Accent => text.color(USER_COLOR).strong(),
            Tone::Error => text.color(ui.visuals().error_fg_color),
        };
        ui.add(Label::new(text).wrap_mode(TextWrapMode::Wrap));
    }
}

fn draw_reply(ui: &mut egui::Ui, i: usize, reply: &Reply, show_thinking: bool) {
    if !reply.thinking.is_empty() {
        let header = match reply.thought_for {
            Some(s) => format!("💭 thought for {s}s"),
            None if reply.live => "💭 thinking…".to_string(),
            None => "💭 thinking".to_string(),
        };
        egui::CollapsingHeader::new(RichText::new(header).weak())
            .id_salt(("thinking", i))
            .default_open(show_thinking)
            .show(ui, |ui| {
                ui.add(Label::new(RichText::new(reply.thinking.trim()).weak().italics()).wrap_mode(TextWrapMode::Wrap));
            });
    }
    for (b, block) in reply.doc.blocks.iter().enumerate() {
        match block {
            Block::Prose { kind, words } => draw_prose(ui, kind, words),
            Block::Blank => ui.add_space(4.0),
            Block::Rule => {
                ui.separator();
            }
            Block::Code { lang, text } => {
                Frame::new()
                    .fill(ui.visuals().code_bg_color)
                    .inner_margin(8.0)
                    .corner_radius(4.0)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if !lang.is_empty() {
                            ui.label(RichText::new(lang.as_str()).small().weak());
                        }
                        ScrollArea::horizontal().id_salt(("code", i, b)).show(ui, |ui| {
                            let code = RichText::new(text.trim_matches('\n')).monospace().color(CODE_COLOR);
                            ui.add(Label::new(code).wrap_mode(TextWrapMode::Extend));
                        });
                    });
            }
            Block::Table(table) => draw_table(ui, (i, b), table),
        }
    }
}

fn draw_prose(ui: &mut egui::Ui, kind: &LineKind, words: &[Word]) {
    let (indent, marker, base, heading) = match kind {
        LineKind::Paragraph { indent } => (*indent, None, Style::default(), false),
        LineKind::Heading { .. } => (0, None, Style(Style::BOLD), true),
        LineKind::Bullet { indent } => (*indent, Some(["•", "◦", "▪"][(indent / 2).min(2)].to_string()), Style::default(), false),
        LineKind::Ordered { indent, marker } => (*indent, Some(marker.clone()), Style::default(), false),
        LineKind::Quote { indent } => (*indent, Some("│".to_string()), Style(Style::ITALIC), false),
    };
    let job = words_job(ui, words, base, heading);
    if indent == 0 && marker.is_none() {
        ui.add(Label::new(job).wrap_mode(TextWrapMode::Wrap));
        return;
    }
    ui.horizontal_top(|ui| {
        let char_width = 8.0;
        ui.add_space(indent as f32 * char_width);
        if let Some(m) = marker {
            ui.label(RichText::new(m).weak());
        }
        ui.add(Label::new(job).wrap_mode(TextWrapMode::Wrap));
    });
}

fn draw_table(ui: &mut egui::Ui, id: (usize, usize), table: &Table) {
    let ncols = table.rows.first().map_or(0, Vec::len).max(1);
    let col_max = ((ui.available_width() - 16.0 * ncols as f32) / ncols as f32).max(80.0);
    Frame::new()
        .stroke(Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color))
        .inner_margin(6.0)
        .corner_radius(4.0)
        .show(ui, |ui| {
            egui::Grid::new(("table", id))
                .striped(true)
                .num_columns(ncols)
                .spacing([16.0, 6.0])
                .max_col_width(col_max)
                .show(ui, |ui| {
                    for (r, row) in table.rows.iter().enumerate() {
                        let base = if table.header && r == 0 { Style(Style::BOLD) } else { Style::default() };
                        for cell in row {
                            let job = words_job(ui, cell, base, false);
                            ui.add(Label::new(job).wrap_mode(TextWrapMode::Wrap));
                        }
                        ui.end_row();
                    }
                });
        });
}

/// Lay styled words out as one wrapping paragraph.
fn words_job(ui: &egui::Ui, words: &[Word], base: Style, heading: bool) -> LayoutJob {
    let visuals = ui.visuals();
    let size = if heading { 17.0 } else { 14.0 };
    let format = |s: Style| {
        let mut f = TextFormat { font_id: FontId::monospace(size), color: visuals.text_color(), ..Default::default() };
        if s.has(Style::BOLD) {
            f.color = if heading { HEADING_COLOR } else { visuals.strong_text_color() };
        }
        if s.has(Style::ITALIC) {
            f.italics = true;
        }
        if s.has(Style::STRIKE) {
            f.strikethrough = Stroke::new(1.0, f.color);
        }
        if s.has(Style::CODE) {
            f.color = CODE_COLOR;
            f.background = visuals.code_bg_color;
        }
        if s.has(Style::LINK) {
            f.color = visuals.hyperlink_color;
        }
        f
    };
    let mut job = LayoutJob::default();
    for (i, word) in words.iter().enumerate() {
        if i > 0 {
            // A space inside a code span or other styled run keeps its style,
            // so `two words` reads as one highlighted span.
            let before = words[i - 1].last().map(|&(_, s)| s);
            let after = word.first().map(|&(_, s)| s);
            let space = if before == after { before.unwrap_or_default() } else { Style::default() };
            job.append(" ", 0.0, format(Style(space.0 | base.0)));
        }
        let mut run = String::new();
        let mut cur: Option<Style> = None;
        for &(c, s) in word {
            let s = Style(s.0 | base.0);
            if cur != Some(s) {
                if let Some(prev) = cur {
                    job.append(&std::mem::take(&mut run), 0.0, format(prev));
                }
                cur = Some(s);
            }
            run.push(c);
        }
        if let Some(prev) = cur {
            job.append(&run, 0.0, format(prev));
        }
    }
    job
}

fn draw_tool(ui: &mut egui::Ui, i: usize, tool: &mut ToolEntry) {
    ui.add_space(4.0);
    let summary = crate::ui::compact_args(&tool.args);
    ui.add(Label::new(RichText::new(format!("⚙ {} {summary}", tool.name)).color(TOOL_COLOR)).wrap_mode(TextWrapMode::Wrap));
    if tool.confirm {
        egui::CollapsingHeader::new(RichText::new("arguments").small().weak())
            .id_salt(("args", i))
            .default_open(tool.approval.is_some())
            .show(ui, |ui| {
                let full = crate::ui::describe_args(&tool.args);
                ui.add(Label::new(RichText::new(full.trim_start_matches('\n')).monospace()).wrap_mode(TextWrapMode::Wrap));
            });
    }
    if let Some(preview) = &tool.preview {
        egui::CollapsingHeader::new(RichText::new("changes").small().weak())
            .id_salt(("preview", i))
            .default_open(true)
            .show(ui, |ui| {
                for line in preview.lines() {
                    let color = match line.chars().next() {
                        Some('+') => Color32::from_rgb(90, 190, 110),
                        Some('-') | Some('✗') => ui.visuals().error_fg_color,
                        Some('⚠') => TOOL_COLOR,
                        _ => ui.visuals().weak_text_color(),
                    };
                    ui.add(Label::new(RichText::new(line).monospace().color(color)).wrap_mode(TextWrapMode::Wrap));
                }
            });
    }
    if tool.approval.is_some() {
        ui.horizontal(|ui| {
            ui.label(format!("run {}?", tool.name));
            let mut answer = None;
            if ui.button("Approve").clicked() {
                answer = Some(true);
            }
            if ui.button("Deny").clicked() {
                answer = Some(false);
            }
            if let Some(a) = answer {
                if let Some(tx) = tool.approval.take() {
                    let _ = tx.send(a);
                }
                tool.decision = Some(a);
            }
        });
    } else if let Some(false) = tool.decision {
        ui.label(RichText::new("  declined").weak());
    }
    if let Some(e) = &tool.failed {
        ui.label(RichText::new(format!("  ✗ {e}")).color(ui.visuals().error_fg_color));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices_are_introduced_by_their_speaker() {
        assert_eq!(spoken_name("en_GB-cori-high"), "Cori");
        assert_eq!(spoken_name("en_GB-northern_english_male-medium"), "Northern english male");
        assert_eq!(spoken_name("custom"), "Custom");
        assert_eq!(spoken_name(""), "this voice");
    }

    #[test]
    fn session_names_come_from_the_first_words_and_never_clash() {
        let existing = vec![("niagara-park-new-south".to_string(), String::new())];
        assert_eq!(session_name_for("Niagara Park, New South Wales - Wikipedia", &[]), "niagara-park-new-south");
        assert_eq!(session_name_for("Niagara Park, New South Wales", &existing), "niagara-park-new-south-2");
        assert_eq!(session_name_for("— ✓ —", &[]), "quote");
    }
}
