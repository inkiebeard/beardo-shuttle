//! Windowed front end (`shuttle --gui`): the same agent, session and tools
//! as the terminal, drawn with egui in a terminal-like style.
//!
//! The agent runs on the tokio runtime in a worker task that owns the
//! session. The window reads the agent's events each frame, sends prompts
//! to the worker, and answers tool approvals through the event's channel.

use crate::agent::Agent;
use crate::events::Event;
use crate::markdown::parse::{LineKind, Parser, Piece, Style, Table, Word};
use crate::ollama::Role;
use crate::session::Session;
use anyhow::Result;
use eframe::egui::{
    self, text::LayoutJob, Color32, FontId, Frame, Key, Label, Modifiers, RichText, ScrollArea, Stroke,
    TextFormat, TextStyle, TextWrapMode,
};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

const CODE_COLOR: Color32 = Color32::from_rgb(130, 200, 130);
const TOOL_COLOR: Color32 = Color32::from_rgb(220, 180, 90);
const USER_COLOR: Color32 = Color32::from_rgb(110, 190, 210);
const HEADING_COLOR: Color32 = Color32::from_rgb(200, 140, 220);

/// Open the window and run until it is closed. Must be called from within
/// the multi-threaded tokio runtime; blocks the calling thread.
pub fn run(agent: Agent, session: Session, events: mpsc::UnboundedReceiver<Event>) -> Result<()> {
    let title = format!("shuttle · {}", session.name);
    let app_state = State {
        entries: transcript_from(&session),
        input: String::new(),
        busy: None,
        status: "",
        model: agent.config.model.clone(),
        session: session.name.clone(),
        show_thinking: agent.config.show_thinking,
        focus_input: true,
    };
    let runtime = tokio::runtime::Handle::current();
    let (requests, request_rx) = mpsc::unbounded_channel();
    let (cancel, cancel_rx) = mpsc::unbounded_channel();
    let (done_tx, done) = std_mpsc::channel();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title(&title).with_inner_size([960.0, 720.0]),
        ..Default::default()
    };
    tokio::task::block_in_place(|| {
        eframe::run_native(
            &title,
            options,
            Box::new(move |cc| {
                set_style(&cc.egui_ctx);
                runtime.spawn(worker(agent, session, request_rx, cancel_rx, done_tx, cc.egui_ctx.clone()));
                Ok(Box::new(App { state: app_state, events, done, requests, cancel }))
            }),
        )
    })
    .map_err(|e| anyhow::anyhow!("GUI failed: {e}"))
}

// ---------------------------------------------------------------------------
// Worker: owns the agent and session, runs one request at a time.

enum Request {
    Prompt(String),
    Clear,
}

enum Done {
    Turn(Option<String>),
    Cancelled,
    Cleared,
}

async fn worker(
    agent: Agent,
    mut session: Session,
    mut requests: mpsc::UnboundedReceiver<Request>,
    mut cancel: mpsc::UnboundedReceiver<()>,
    done: std_mpsc::Sender<Done>,
    ctx: egui::Context,
) {
    while let Some(request) = requests.recv().await {
        let outcome = match request {
            Request::Prompt(text) => {
                // A Stop pressed after the last turn ended is stale.
                while cancel.try_recv().is_ok() {}
                tokio::select! {
                    res = agent.turn(&mut session, &text) => Done::Turn(res.err().map(|e| format!("{e:#}"))),
                    _ = cancel.recv() => Done::Cancelled,
                }
            }
            Request::Clear => {
                session.clear();
                match session.save() {
                    Ok(()) => Done::Cleared,
                    Err(e) => Done::Turn(Some(format!("{e:#}"))),
                }
            }
        };
        if done.send(outcome).is_err() {
            break;
        }
        ctx.request_repaint();
    }
}

// ---------------------------------------------------------------------------
// Transcript model.

enum Entry {
    User(String),
    Reply(Reply),
    Tool(ToolEntry),
    Notice(String),
    Error(String),
}

#[derive(Default)]
struct Reply {
    thinking: String,
    thinking_since: Option<Instant>,
    thought_for: Option<u64>,
    doc: Doc,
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
            Role::User => entries.push(Entry::User(m.content.clone())),
            Role::Assistant => {
                if !m.content.trim().is_empty() {
                    let mut doc = Doc::default();
                    doc.push(&m.content);
                    doc.finish();
                    let thinking = m.thinking.clone().unwrap_or_default();
                    entries.push(Entry::Reply(Reply { thinking, doc, ..Default::default() }));
                }
                for call in &m.tool_calls {
                    entries.push(Entry::Tool(ToolEntry {
                        name: call.function.name.clone(),
                        args: call.function.arguments.clone(),
                        confirm: false,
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

struct State {
    entries: Vec<Entry>,
    input: String,
    /// A turn is running, since when.
    busy: Option<Instant>,
    status: &'static str,
    model: String,
    session: String,
    show_thinking: bool,
    focus_input: bool,
}

struct App {
    state: State,
    events: mpsc::UnboundedReceiver<Event>,
    done: std_mpsc::Receiver<Done>,
    requests: mpsc::UnboundedSender<Request>,
    cancel: mpsc::UnboundedSender<()>,
}

impl App {
    /// Take in everything the agent and worker reported since last frame.
    /// Events first: anything a turn sent precedes its completion.
    fn pump(&mut self) {
        while let Ok(event) = self.events.try_recv() {
            self.state.on_event(event);
        }
        while let Ok(done) = self.done.try_recv() {
            self.state.on_done(done);
        }
    }

    fn send(&mut self) {
        let text = self.state.input.trim().to_string();
        if text.is_empty() || self.state.busy.is_some() {
            return;
        }
        self.state.input.clear();
        self.state.focus_input = true;
        if text == "/clear" {
            let _ = self.requests.send(Request::Clear);
            return;
        }
        self.state.entries.push(Entry::User(text.clone()));
        self.state.busy = Some(Instant::now());
        self.state.status = "waiting for model";
        let _ = self.requests.send(Request::Prompt(text));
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
            Event::Request => self.status = "waiting for model",
            Event::Thinking(t) => {
                self.status = "thinking";
                let r = self.live_reply();
                r.thinking_since.get_or_insert_with(Instant::now);
                r.thinking.push_str(&t);
            }
            Event::Token(t) => {
                self.status = "replying";
                let r = self.live_reply();
                r.end_thinking();
                r.doc.push(&t);
            }
            Event::ResponseEnd => self.end_reply(),
            Event::ToolCall { name, args, confirm } => {
                self.status = "running tool";
                self.entries.push(Entry::Tool(ToolEntry { name, args, confirm, approval: None, decision: None, failed: None }));
            }
            Event::Confirm { reply, .. } => match self.entries.last_mut() {
                Some(Entry::Tool(t)) => {
                    self.status = "waiting for approval";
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
            Event::Notice(text) => self.entries.push(Entry::Notice(text)),
        }
    }

    fn on_done(&mut self, done: Done) {
        self.end_reply();
        self.busy = None;
        self.status = "";
        // An approval still open belongs to a turn that is over.
        for entry in &mut self.entries {
            if let Entry::Tool(t) = entry {
                t.approval = None;
            }
        }
        match done {
            Done::Turn(None) => {}
            Done::Turn(Some(e)) => self.entries.push(Entry::Error(e)),
            Done::Cancelled => self.entries.push(Entry::Notice("[cancelled]".into())),
            Done::Cleared => self.entries.clear(),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.pump();
        if self.state.busy.is_some() {
            // Agent events do not wake the window, so poll while a turn runs.
            ui.ctx().request_repaint_after(Duration::from_millis(50));
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                let _ = self.cancel.send(());
            }
        }
        egui::Panel::top("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::bottom("input").show(ui, |ui| self.input_bar(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            ScrollArea::vertical().stick_to_bottom(true).auto_shrink(false).show(ui, |ui| {
                draw_transcript(ui, &mut self.state);
            });
        });
    }
}

impl App {
    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("shuttle").strong());
            ui.label(RichText::new(format!("· {} · session `{}`", self.state.model, self.state.session)).weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let idle = self.state.busy.is_none();
                if ui.add_enabled(idle, egui::Button::new("Clear")).on_hover_text("Wipe this session's history").clicked() {
                    let _ = self.requests.send(Request::Clear);
                }
                ui.checkbox(&mut self.state.show_thinking, "show thinking");
                if let Some(since) = self.state.busy {
                    ui.label(RichText::new(format!("{} {}s", self.state.status, since.elapsed().as_secs())).weak());
                    ui.add(egui::Spinner::new());
                }
            });
        });
    }

    fn input_bar(&mut self, ui: &mut egui::Ui) {
        let id = egui::Id::new("prompt");
        // Enter sends; Shift+Enter still inserts a newline.
        let focused = ui.ctx().memory(|m| m.has_focus(id));
        let enter = focused && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let busy = self.state.busy.is_some();
            let button = if busy { "Stop" } else { "Send" };
            let width = ui.available_width() - 70.0;
            let edit = egui::TextEdit::multiline(&mut self.state.input)
                .id(id)
                .desired_rows(2)
                .desired_width(width)
                .hint_text(if busy { "working… (Esc to stop)" } else { "Message · Enter to send · Shift+Enter for a newline" });
            let response = ui.add(edit);
            if self.state.focus_input {
                response.request_focus();
                self.state.focus_input = false;
            }
            if ui.add_sized([60.0, 40.0], egui::Button::new(button)).clicked() {
                if busy {
                    let _ = self.cancel.send(());
                } else {
                    self.send();
                }
            }
        });
        ui.add_space(4.0);
        if enter {
            self.send();
        }
    }
}

// ---------------------------------------------------------------------------
// Drawing.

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
}

fn draw_transcript(ui: &mut egui::Ui, state: &mut State) {
    let show_thinking = state.show_thinking;
    for (i, entry) in state.entries.iter_mut().enumerate() {
        match entry {
            Entry::User(text) => {
                ui.add_space(8.0);
                ui.horizontal_top(|ui| {
                    ui.label(RichText::new("›").color(USER_COLOR).strong());
                    ui.add(Label::new(RichText::new(text.as_str()).color(USER_COLOR)).wrap_mode(TextWrapMode::Wrap));
                });
            }
            Entry::Reply(reply) => draw_reply(ui, i, reply, show_thinking),
            Entry::Tool(tool) => draw_tool(ui, i, tool),
            Entry::Notice(text) => {
                ui.label(RichText::new(text.as_str()).weak());
            }
            Entry::Error(text) => {
                ui.label(RichText::new(format!("error: {text}")).color(ui.visuals().error_fg_color));
            }
        }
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
