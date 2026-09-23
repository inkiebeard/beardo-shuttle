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
    label: Arc<Mutex<&'static str>>,
}

impl Spinner {
    pub fn start(label: &'static str) -> Self {
        let label = Arc::new(Mutex::new(label));
        if !std::io::stderr().is_terminal() {
            return Self { handle: None, label };
        }
        let shared = label.clone();
        let started = Instant::now();
        let handle = tokio::spawn(async move {
            let mut i = 0;
            loop {
                let text = *shared.lock().unwrap();
                eprint!("\r\x1b[2K{GRAY}{} {text} {}s{RESET}", FRAMES[i % FRAMES.len()], started.elapsed().as_secs());
                let _ = std::io::stderr().flush();
                i += 1;
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
        });
        Self { handle: Some(handle), label }
    }

    pub fn set_label(&self, label: &'static str) {
        *self.label.lock().unwrap() = label;
    }

    pub fn stop(mut self) {
        self.clear();
    }

    fn clear(&mut self) {
        if let Some(h) = self.handle.take() {
            h.abort();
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

fn prev_utf8_boundary(line: &[u8], mut index: usize) -> usize {
    while index > 0 && line[index - 1] & 0xc0 == 0x80 {
        index -= 1;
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
        b"\x1b[H" | b"\x1b[1~" => *cursor = 0,
        b"\x1b[F" | b"\x1b[4~" | b"\x1b[8~" => *cursor = line.len(),
        b"\x1b[D" => *cursor = (*cursor).saturating_sub(1),
        b"\x1b[C" => *cursor = (*cursor).min(line.len()),
        b"\x1b[3~" => {
            if *cursor < line.len() {
                line.remove(*cursor);
            }
        }
        _ => {}
    }
}

fn handle_byte(line: &mut Vec<u8>, cursor: &mut usize, byte: u8, escape: &mut Option<Vec<u8>>) -> Option<()> {
    if let Some(seq) = escape.as_mut() {
        seq.push(byte);
        if is_escape_final(byte) {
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
        0x04 if line.is_empty() => return Some(()),
        b if b < 0x20 => {}
        b => {
            line.insert(*cursor, b);
            *cursor += 1;
        }
    }
    None
}

/// Read stdin on a dedicated thread, assembling lines ourselves so it works
/// in both input modes. The channel closes on EOF or Ctrl-D.
pub fn spawn_stdin_reader() -> tokio::sync::mpsc::UnboundedReceiver<String> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut stdin = std::io::stdin().lock();
        let mut chunk = [0u8; 1024];
        let mut line: Vec<u8> = Vec::new();
        let mut cursor = 0usize;
        let mut escape = None;
        loop {
            let read = match stdin.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            for &byte in &chunk[..read] {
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

// A few fixed ANSI colours; no themes, no crate.
pub const RESET: &str = "\x1b[0m";
pub const PROMPT: &str = "\x1b[1;36m";      // bold cyan marker
pub const USER: &str = "\x1b[0;36m";        // cyan user text
pub const GRAY: &str = "\x1b[90m";          // thinking, notices
pub const TOOL: &str = "\x1b[33m";          // yellow tool calls
pub const QUEUED: &str = "\x1b[35m";        // magenta queued lines
pub const ERR: &str = "\x1b[31m";           // red

pub fn paint(color: &str, s: &str) -> String {
    format!("{color}{s}{RESET}")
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
}
