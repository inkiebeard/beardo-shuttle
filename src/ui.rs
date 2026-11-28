use crate::config::Config;
use crate::events::Event;
use crate::markdown::Markdown;
use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio::task::JoinHandle;

const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Braille spinner on stderr with an elapsed-seconds counter. No-op when
/// stderr isn't a terminal.
pub struct Spinner {
    handle: Option<JoinHandle<()>>,
    /// Current label, and whether the spinner has been cleared. Frames are
    /// drawn while holding this lock, so none can land after the clear.
    state: Arc<Mutex<(String, bool)>>,
}

impl Spinner {
    pub fn start(label: &str) -> Self {
        let state = Arc::new(Mutex::new((visible(label).into_owned(), false)));
        if !std::io::stderr().is_terminal() {
            return Self { handle: None, state };
        }
        let shared = state.clone();
        let started = Instant::now();
        let handle = tokio::spawn(async move {
            let mut i = 0;
            loop {
                {
                    let st = shared.lock().unwrap();
                    if st.1 {
                        return;
                    }
                    // A line that wraps cannot be redrawn in place, so the
                    // label gives way to the frame and the seconds.
                    let secs = started.elapsed().as_secs();
                    let room = terminal_width().unwrap_or(80).saturating_sub(4 + secs.to_string().len());
                    let label: String = if st.0.chars().count() > room {
                        st.0.chars().take(room.saturating_sub(1)).chain(['…']).collect()
                    } else {
                        st.0.clone()
                    };
                    eprint!("\r\x1b[2K{GRAY}{} {label} {secs}s{RESET}", FRAMES[i % FRAMES.len()]);
                    let _ = std::io::stderr().flush();
                }
                i += 1;
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
        });
        Self { handle: Some(handle), state }
    }

    pub fn set_label(&self, label: &str) {
        self.state.lock().unwrap().0 = visible(label).into_owned();
    }

    pub fn stop(mut self) {
        self.clear();
    }

    fn clear(&mut self) {
        if let Some(h) = self.handle.take() {
            h.abort();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.1 = true;
            eprint!("\r\x1b[2K");
            let _ = std::io::stderr().flush();
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.clear();
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum InputMode {
    /// Kernel line editing and echo: what the idle prompt wants.
    Cooked,
    /// No echo and no kernel line editing, so keys typed during a response
    /// neither garble the stream nor look like a password prompt.
    Streaming,
}

#[cfg(unix)]
static ORIGINAL_TERMIOS: OnceLock<libc::termios> = OnceLock::new();

/// Switch stdin between cooked and streaming modes.
///
/// Clearing ICANON alongside ECHO is deliberate. Ghostty and iTerm2 treat
/// "canonical mode and not echoing" as the signature of a password prompt and
/// turn on macOS secure keyboard entry, so suppressing echo on its own makes
/// every model response look like a password field.
#[cfg(unix)]
pub fn set_input_mode(mode: InputMode) {
    if !std::io::stdin().is_terminal() {
        return;
    }
    unsafe {
        let original = ORIGINAL_TERMIOS.get_or_init(|| {
            let mut t: libc::termios = std::mem::zeroed();
            libc::tcgetattr(libc::STDIN_FILENO, &mut t);
            t
        });
        let mut t = *original;
        if mode == InputMode::Streaming {
            t.c_lflag &= !(libc::ECHO | libc::ICANON);
            t.c_cc[libc::VMIN] = 1;
            t.c_cc[libc::VTIME] = 0;
        }
        libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &t);
    }
}

#[cfg(not(unix))]
pub fn set_input_mode(_: InputMode) {}

/// Start of the character that ends at `index`.
fn prev_utf8_boundary(line: &[u8], index: usize) -> usize {
    let mut i = index.saturating_sub(1);
    while i > 0 && line[i] & 0xc0 == 0x80 {
        i -= 1;
    }
    i
}

fn next_utf8_boundary(line: &[u8], mut index: usize) -> usize {
    if index < line.len() {
        index += 1;
    }
    while index < line.len() && line[index] & 0xc0 == 0x80 {
        index += 1;
    }
    index
}

fn word_left(line: &[u8], mut cursor: usize) -> usize {
    while cursor > 0 && line[cursor - 1].is_ascii_whitespace() {
        cursor -= 1;
    }
    while cursor > 0 && !line[cursor - 1].is_ascii_whitespace() {
        cursor -= 1;
    }
    cursor
}

fn word_right(line: &[u8], mut cursor: usize) -> usize {
    while cursor < line.len() && line[cursor].is_ascii_whitespace() {
        cursor += 1;
    }
    while cursor < line.len() && !line[cursor].is_ascii_whitespace() {
        cursor += 1;
    }
    cursor
}

fn is_escape_final(byte: u8) -> bool {
    matches!(byte, b'A'..=b'Z' | b'a'..=b'z' | b'~')
}

fn apply_escape_sequence(line: &mut Vec<u8>, cursor: &mut usize, seq: &[u8]) {
    match seq {
        b"\x1bb" | b"\x1b[1;3D" | b"\x1b[1;5D" => *cursor = word_left(line, *cursor),
        b"\x1bf" | b"\x1b[1;3C" | b"\x1b[1;5C" => *cursor = word_right(line, *cursor),
        b"\x1b[H" | b"\x1bOH" | b"\x1b[1~" => *cursor = 0,
        b"\x1b[F" | b"\x1bOF" | b"\x1b[4~" | b"\x1b[8~" => *cursor = line.len(),
        b"\x1b[D" | b"\x1bOD" => *cursor = prev_utf8_boundary(line, *cursor),
        b"\x1b[C" | b"\x1bOC" => *cursor = next_utf8_boundary(line, *cursor),
        b"\x1b[3~" => {
            let end = next_utf8_boundary(line, *cursor);
            line.drain(*cursor..end);
        }
        _ => {}
    }
}

fn handle_byte(line: &mut Vec<u8>, cursor: &mut usize, byte: u8, escape: &mut Option<Vec<u8>>) -> Option<()> {
    if let Some(seq) = escape.as_mut() {
        // Enter always ends the line, even straight after a lone Esc.
        if matches!(byte, b'\n' | b'\r') {
            *escape = None;
            return Some(());
        }
        seq.push(byte);
        // `ESC [` and `ESC O` introduce longer sequences; anything else
        // after ESC is a two-byte Alt chord.
        let done = match seq.len() {
            2 => !matches!(byte, b'[' | b'O'),
            n => is_escape_final(byte) || n >= 16,
        };
        if done {
            let seq = std::mem::take(escape).unwrap();
            apply_escape_sequence(line, cursor, &seq);
        }
        return None;
    }

    match byte {
        b'\n' | b'\r' => return Some(()),
        0x01 => *cursor = 0,
        0x05 => *cursor = line.len(),
        0x1b => {
            *escape = Some(vec![0x1b]);
        }
        0x7f | 0x08 => {
            if *cursor == 0 {
                return None;
            }
            let start = prev_utf8_boundary(line, *cursor);
            line.drain(start..*cursor);
            *cursor = start;
        }
        b if b < 0x20 => {}
        b => {
            line.insert(*cursor, b);
            *cursor += 1;
        }
    }
    None
}

/// Read stdin on a dedicated thread, assembling lines ourselves so it works
/// in both input modes. The channel closes on EOF, which is Ctrl-D in cooked
/// mode; in streaming mode Ctrl-D is just an ignored control byte.
pub fn spawn_stdin_reader() -> tokio::sync::mpsc::UnboundedReceiver<String> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut chunk = [0u8; 1024];
        let mut line: Vec<u8> = Vec::new();
        let mut cursor = 0usize;
        let mut escape = None;
        let mut after_cr = false;
        loop {
            let read = match stdin.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            for &byte in &chunk[..read] {
                // Treat CRLF (Windows consoles, pasted text) as one Enter.
                let skip = after_cr && byte == b'\n';
                after_cr = byte == b'\r';
                if skip {
                    continue;
                }
                if handle_byte(&mut line, &mut cursor, byte, &mut escape).is_some() {
                    let text = String::from_utf8_lossy(&line).into_owned();
                    line.clear();
                    cursor = 0;
                    if tx.send(text).is_err() {
                        return;
                    }
                }
            }
        }
    });
    rx
}

/// Draws the core's events on the terminal: a spinner while waiting, dimmed
/// thinking, the reply rendered from Markdown, tool calls and notices.
#[derive(Default)]
pub struct TerminalView {
    spinner: Option<Spinner>,
    markdown: Option<Markdown>,
    thinking_since: Option<Instant>,
    /// Thinking text is being printed and its line is still open.
    in_thinking: bool,
    replying: bool,
}

impl TerminalView {
    /// Present one event. `Confirm` needs an answer from the user, which is
    /// the caller's job; one that reaches here is declined.
    pub fn show(&mut self, event: Event, config: &Config) {
        match event {
            Event::Request => {
                self.end_response();
                self.spinner = Some(Spinner::start("waiting for model"));
            }
            Event::Thinking(t) => {
                self.thinking_since.get_or_insert_with(Instant::now);
                if config.show_thinking {
                    self.stop_spinner();
                    if !self.in_thinking {
                        print!("\n{GRAY}\u{1f4ad} ");
                        self.in_thinking = true;
                    }
                    print!("{}", visible(&t));
                } else if let Some(sp) = &self.spinner {
                    sp.set_label("thinking");
                }
            }
            Event::Token(t) => {
                self.stop_spinner();
                if !self.replying {
                    self.replying = true;
                    self.thinking_footer();
                    println!();
                    self.markdown = config.markdown.then(|| markdown_renderer(config.wrap_width)).flatten();
                }
                let t = visible(&t);
                match self.markdown.as_mut() {
                    Some(md) => print!("{}", md.push(&t)),
                    None => print!("{t}"),
                }
            }
            Event::ResponseEnd => self.end_response(),
            Event::ToolCall { name, args, confirm, preview } => {
                self.end_response();
                // When asking for approval, show every argument in full on
                // its own line: a one-line summary can hide what matters.
                let shown = if confirm { describe_args(&args) } else { compact_args(&args) };
                eprintln!("\n{}", paint(TOOL, &format!("⚙ {name} {shown}")));
                if let Some(preview) = preview {
                    for line in preview.lines() {
                        eprintln!("  {}", paint(preview_color(line), line));
                    }
                }
            }
            Event::Confirm { reply, .. } => {
                let _ = reply.send(false);
            }
            Event::ToolFailed(e) => eprintln!("{}", paint(ERR, &format!("  ✗ {e}"))),
            // Progress already reads as a line of text, percentage included.
            Event::Status(text) | Event::Progress { text, .. } => match &self.spinner {
                Some(sp) => sp.set_label(&text),
                None => self.spinner = Some(Spinner::start(&text)),
            },
            Event::Notice(text) => {
                self.end_response();
                eprintln!("{}", dim(&text));
            }
        }
        let _ = std::io::stdout().flush();
    }

    /// Close whatever the current response left open: the spinner, reply
    /// text still held back for layout, the thinking line.
    pub fn end_response(&mut self) {
        self.stop_spinner();
        if let Some(mut md) = self.markdown.take() {
            print!("{}", md.finish());
        }
        if !self.replying {
            self.thinking_footer();
        }
        self.replying = false;
        let _ = std::io::stdout().flush();
    }

    fn stop_spinner(&mut self) {
        if let Some(sp) = self.spinner.take() {
            sp.stop();
        }
    }

    /// End the thinking phase with a one-line record of it, so the fact
    /// that the model reasoned (and for how long) stays on screen.
    fn thinking_footer(&mut self) {
        let Some(since) = self.thinking_since.take() else { return };
        if self.in_thinking {
            println!("{RESET}");
            self.in_thinking = false;
        }
        println!("{}", dim(&format!("\u{1f4ad} thought for {}s", since.elapsed().as_secs())));
    }
}

/// A renderer sized to the terminal, or None when stdout is not one.
fn markdown_renderer(wrap_width: usize) -> Option<Markdown> {
    if !std::io::stdout().is_terminal() {
        return None;
    }
    // One column spare: writing into the last one makes some terminals
    // wrap early.
    let cols = terminal_width().unwrap_or(100).saturating_sub(1);
    let wrap = if wrap_width == 0 { cols } else { wrap_width.min(cols) };
    Some(Markdown::new(wrap, cols))
}

/// Green for added lines, red for removed ones and for failures, yellow for
/// warnings, gray for hunk headers and context.
fn preview_color(line: &str) -> &'static str {
    match line.chars().next() {
        Some('+') => "\x1b[32m",
        Some('-') | Some('✗') => ERR,
        Some('⚠') => TOOL,
        _ => GRAY,
    }
}

pub fn compact_args(args: &serde_json::Value) -> String {
    let s = args.to_string();
    if s.len() > 160 { format!("{}…", &s[..s.floor_char_boundary(160)]) } else { s }
}

/// One `key: value` line per argument, strings unquoted. Very long values
/// are clipped but say how much was left out.
pub fn describe_args(args: &serde_json::Value) -> String {
    const MAX: usize = 2000;
    let Some(obj) = args.as_object() else { return args.to_string() };
    let mut out = String::new();
    for (k, v) in obj {
        let text = match v {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let shown = if text.len() > MAX {
            let cut = text.floor_char_boundary(MAX);
            format!("{}… [{} more bytes]", &text[..cut], text.len() - cut)
        } else {
            text
        };
        out.push_str(&format!("\n  {k}: {}", shown.replace('\n', "\n    ")));
    }
    out
}

/// Columns in the terminal stdout is attached to, if it can be found.
pub fn terminal_width() -> Option<usize> {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .or_else(platform_width)
}

#[cfg(unix)]
fn platform_width() -> Option<usize> {
    // SAFETY: TIOCGWINSZ only writes a winsize into the struct we pass.
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0;
    (ok && ws.ws_col > 0).then_some(ws.ws_col as usize)
}

#[cfg(windows)]
fn platform_width() -> Option<usize> {
    use windows_sys::Win32::System::Console::{
        GetConsoleScreenBufferInfo, GetStdHandle, CONSOLE_SCREEN_BUFFER_INFO, STD_OUTPUT_HANDLE,
    };
    // SAFETY: the call only writes into the struct we pass, and fails
    // cleanly when stdout is not a console.
    let info = unsafe {
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = std::mem::zeroed();
        if GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &mut info) == 0 {
            return None;
        }
        info
    };
    let cols = i32::from(info.srWindow.Right) - i32::from(info.srWindow.Left) + 1;
    usize::try_from(cols).ok().filter(|&n| n > 0)
}

#[cfg(not(any(unix, windows)))]
fn platform_width() -> Option<usize> {
    None
}

// A few fixed ANSI colours; no themes, no crate.
pub const RESET: &str = "\x1b[0m";
pub const PROMPT: &str = "\x1b[1;36m";      // bold cyan marker
pub const USER: &str = "\x1b[0;36m";        // cyan user text
pub const GRAY: &str = "\x1b[90m";          // thinking, notices
pub const TOOL: &str = "\x1b[33m";          // yellow tool calls
pub const QUEUED: &str = "\x1b[35m";        // magenta queued lines
pub const ERR: &str = "\x1b[31m";           // red

/// `s` made safe to print: control characters other than newline and tab,
/// and the Unicode marks that reorder text, are written out as `\x1b`,
/// `\r`, `\u{202e}` and so on. Text from the model, a file or a web page
/// could otherwise move the cursor, rewrite lines already on screen (and
/// so disguise a command awaiting approval) or send the terminal commands.
pub fn visible(s: &str) -> std::borrow::Cow<'_, str> {
    let hidden = |c: char| {
        (c.is_control() && c != '\n' && c != '\t')
            || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    };
    if !s.chars().any(hidden) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '\r' => out.push_str("\\r"),
            c if hidden(c) && (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if hidden(c) => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    std::borrow::Cow::Owned(out)
}

pub fn paint(color: &str, s: &str) -> String {
    format!("{color}{}{RESET}", visible(s))
}

pub fn dim(s: &str) -> String {
    paint(GRAY, s)
}

/// The prompt marker plus a colour that the terminal's own echo of the
/// typed line will inherit. Caller prints RESET once the line is read.
pub fn prompt_prefix() -> String {
    format!("{PROMPT}› {USER}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_writes_out_what_would_steer_the_terminal() {
        assert!(matches!(visible("plain\ttext\nok ünïcode"), std::borrow::Cow::Borrowed(_)));
        // A command that would redraw itself as something harmless.
        assert_eq!(visible("rm -rf ~\r\x1b[2Kecho hi"), r"rm -rf ~\r\x1b[2Kecho hi");
        assert_eq!(visible("\u{9b}31m \u{7f}"), r"\x9b31m \x7f");
        assert_eq!(visible("a\u{202e}b\u{2066}c"), r"a\u{202e}b\u{2066}c");
        assert_eq!(paint(TOOL, "\x1b]52;c;eA==\x07"), format!(r"{TOOL}\x1b]52;c;eA==\x07{RESET}"));
    }

    #[test]
    fn arrow_keys_move_cursor_and_insert_at_cursor() {
        let mut line = Vec::new();
        let mut cursor = 0usize;
        let mut escape = None;

        for b in b"ab" {
            let emitted = handle_byte(&mut line, &mut cursor, *b, &mut escape);
            assert!(emitted.is_none());
        }

        assert_eq!(cursor, 2);
        assert_eq!(String::from_utf8(line.clone()).unwrap(), "ab");

        let emitted = handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        assert!(emitted.is_none());
        let emitted = handle_byte(&mut line, &mut cursor, b'[', &mut escape);
        assert!(emitted.is_none());
        let emitted = handle_byte(&mut line, &mut cursor, b'D', &mut escape);
        assert!(emitted.is_none());
        assert_eq!(cursor, 1);

        let emitted = handle_byte(&mut line, &mut cursor, b'X', &mut escape);
        assert!(emitted.is_none());
        assert_eq!(String::from_utf8(line.clone()).unwrap(), "aXb");
        assert_eq!(cursor, 2);
    }

    #[test]
    fn home_end_delete_and_word_motion_work() {
        let mut line = b"hello world".to_vec();
        let mut cursor = 5usize;
        let mut escape = None;

        handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        handle_byte(&mut line, &mut cursor, b'[', &mut escape);
        handle_byte(&mut line, &mut cursor, b'H', &mut escape);
        assert_eq!(cursor, 0);

        handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        handle_byte(&mut line, &mut cursor, b'[', &mut escape);
        handle_byte(&mut line, &mut cursor, b'F', &mut escape);
        assert_eq!(cursor, line.len());

        let mut line = b"one two".to_vec();
        let mut cursor = 4usize;
        let mut escape = None;
        handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        handle_byte(&mut line, &mut cursor, b'b', &mut escape);
        assert_eq!(cursor, 0);

        let mut line = b"one two".to_vec();
        let mut cursor = 4usize;
        let mut escape = None;
        handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        handle_byte(&mut line, &mut cursor, b'[', &mut escape);
        handle_byte(&mut line, &mut cursor, b'1', &mut escape);
        handle_byte(&mut line, &mut cursor, b';', &mut escape);
        handle_byte(&mut line, &mut cursor, b'3', &mut escape);
        handle_byte(&mut line, &mut cursor, b'D', &mut escape);
        assert_eq!(cursor, 0);

        let mut line = b"abcd".to_vec();
        let mut cursor = 1usize;
        let mut escape = None;
        handle_byte(&mut line, &mut cursor, 0x1b, &mut escape);
        handle_byte(&mut line, &mut cursor, b'[', &mut escape);
        handle_byte(&mut line, &mut cursor, b'3', &mut escape);
        handle_byte(&mut line, &mut cursor, b'~', &mut escape);
        assert_eq!(String::from_utf8(line.clone()).unwrap(), "acd");
        assert_eq!(cursor, 1);
    }

    fn feed(line: &mut Vec<u8>, cursor: &mut usize, bytes: &[u8]) -> bool {
        let mut escape = None;
        let mut emitted = false;
        for &b in bytes {
            emitted |= handle_byte(line, cursor, b, &mut escape).is_some();
        }
        emitted
    }

    #[test]
    fn right_arrow_moves_and_arrows_step_whole_characters() {
        let mut line = "aé".as_bytes().to_vec();
        let mut cursor = line.len();
        feed(&mut line, &mut cursor, b"\x1b[D");
        assert_eq!(cursor, 1);
        feed(&mut line, &mut cursor, b"\x1b[D\x1b[C");
        assert_eq!(cursor, 1);
        feed(&mut line, &mut cursor, b"\x1bOC");
        assert_eq!(cursor, 3);
        feed(&mut line, &mut cursor, b"\x1b[D\x1b[3~");
        assert_eq!(String::from_utf8(line).unwrap(), "a");
    }

    #[test]
    fn backspace_removes_a_whole_multibyte_character() {
        let mut line = "aé".as_bytes().to_vec();
        let mut cursor = line.len();
        feed(&mut line, &mut cursor, b"\x7f");
        assert_eq!(line, b"a");
        assert_eq!(cursor, 1);
    }

    #[test]
    fn enter_after_lone_escape_still_submits() {
        let mut line = b"hi".to_vec();
        let mut cursor = 2;
        assert!(feed(&mut line, &mut cursor, b"\x1b\r"));
        assert_eq!(line, b"hi");
    }
}
