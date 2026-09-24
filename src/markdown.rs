//! Markdown to ANSI for streamed model output.
//!
//! Text arrives in arbitrary chunks. Prose is written a word at a time and
//! wrapped to the terminal; anything that can only be laid out once it is
//! complete (a line's leading marker, a whole table) is held back until it is.

use regex::Regex;
use std::sync::LazyLock;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

const BOLD: u8 = 1;
const ITALIC: u8 = 2;
const CODE: u8 = 4;
const STRIKE: u8 = 8;
const DIM: u8 = 16;
const HEADING: u8 = 32;

/// A link's target is wrapped in these private-use markers so the inline
/// pass can dim it and leave its punctuation alone.
const URL_START: char = '\u{E000}';
const URL_END: char = '\u{E001}';

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Style(u8);

impl Style {
    fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }

    fn sgr(self) -> String {
        let mut s = String::from("\x1b[0");
        for (flag, code) in [(BOLD, ";1"), (ITALIC, ";3"), (STRIKE, ";9"), (CODE, ";32"), (HEADING, ";35"), (DIM, ";90")] {
            if self.has(flag) {
                s.push_str(code);
            }
        }
        s.push('m');
        s
    }
}

type Word = Vec<(char, Style)>;

fn word_width(w: &[(char, Style)]) -> usize {
    w.iter().map(|(c, _)| c.width().unwrap_or(0)).sum()
}

/// Write styled text, switching SGR only when the style changes and always
/// ending back in the default style.
fn paint(out: &mut String, chars: &[(char, Style)]) {
    let mut cur = Style::default();
    for &(c, s) in chars {
        if s != cur {
            out.push_str(&s.sgr());
            cur = s;
        }
        out.push(c);
    }
    if cur != Style::default() {
        out.push_str("\x1b[0m");
    }
}

fn paint_str(out: &mut String, s: &str, style: Style) {
    if style == Style::default() || s.is_empty() {
        out.push_str(s);
    } else {
        out.push_str(&style.sgr());
        out.push_str(s);
        out.push_str("\x1b[0m");
    }
}

/// Inline markup state, carried across the chunks of one line so emphasis
/// that opens in one chunk closes in a later one.
#[derive(Default)]
struct Inline {
    style: Style,
}

impl Inline {
    /// Split `text` into styled words. `text` must start and end at word
    /// boundaries (or the edges of the line).
    fn words(&mut self, text: &str, base: Style) -> Vec<Word> {
        let chars: Vec<char> = rewrite_links(text).chars().collect();
        let mut words = Vec::new();
        let mut cur = Word::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                i += 1;
                continue;
            }
            let style = Style(self.style.0 | base.0);
            // Code spans and link targets are literal.
            if self.style.has(CODE) || self.style.has(DIM) {
                match c {
                    '`' if self.style.has(CODE) => self.style.0 &= !CODE,
                    URL_END => self.style.0 &= !DIM,
                    _ => cur.push((c, style)),
                }
                i += 1;
                continue;
            }
            match c {
                '\\' if chars.get(i + 1).is_some_and(|n| n.is_ascii_punctuation()) => {
                    cur.push((chars[i + 1], style));
                    i += 2;
                    continue;
                }
                '`' => self.style.0 |= CODE,
                URL_START => self.style.0 |= DIM,
                '*' | '_' | '~' => {
                    let run = chars[i..].iter().take_while(|&&x| x == c).count();
                    let prev = if i == 0 { ' ' } else { chars[i - 1] };
                    let next = chars.get(i + run).copied().unwrap_or(' ');
                    if !self.emphasis(c, run, prev, next) {
                        cur.extend(std::iter::repeat_n((c, style), run));
                    }
                    i += run;
                    continue;
                }
                _ => cur.push((c, style)),
            }
            i += 1;
        }
        if !cur.is_empty() {
            words.push(cur);
        }
        words
    }

    /// Treat a run of `*`, `_` or `~` as emphasis if it sits where one can
    /// open or close. False means it is literal text, as in `2*3` or
    /// `snake_case`.
    fn emphasis(&mut self, c: char, run: usize, prev: char, next: char) -> bool {
        if c == '_' && prev.is_alphanumeric() && next.is_alphanumeric() {
            return false;
        }
        let flags = match (c, run) {
            ('~', 2) => STRIKE,
            ('~', _) => return false,
            (_, 1) => ITALIC,
            (_, 2) => BOLD,
            (_, 3) => BOLD | ITALIC,
            _ => return false,
        };
        let on = self.style.0 & flags == flags;
        if on && !prev.is_whitespace() {
            self.style.0 &= !flags;
            true
        } else if !on && !next.is_whitespace() && (run > 1 || !prev.is_alphanumeric()) {
            self.style.0 |= flags;
            true
        } else {
            false
        }
    }
}

/// `[label](url)` becomes `label (url)` with the url dimmed.
fn rewrite_links(text: &str) -> std::borrow::Cow<'_, str> {
    static LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"!?\[([^\]\n]*)\]\(([^)\s]+)\)").unwrap());
    LINK.replace_all(text, |c: &regex::Captures| {
        let (label, url) = (&c[1], &c[2]);
        if label.is_empty() || label == url {
            format!("{URL_START}{url}{URL_END}")
        } else {
            format!("{label} {URL_START}({url}){URL_END}")
        }
    })
}

/// How much of a partial line can be written now: up to the last space,
/// but never through a link whose target has not arrived yet.
fn safe_cut(s: &str) -> usize {
    let Some(ws) = s.rfind(char::is_whitespace) else { return 0 };
    if let Some(open) = s[..ws].rfind('[') {
        if !s[open..].contains(')') && s.len() - open < 500 {
            return s[..open].rfind(char::is_whitespace).unwrap_or(0);
        }
    }
    ws
}

/// One line of prose being streamed: a paragraph, list item, heading or
/// quote. Wrapped lines are indented to hang under the marker.
struct Prose {
    first: String,
    cont: String,
    marker_style: Style,
    base: Style,
    inline: Inline,
    col: usize,
    started: bool,
    words_on_line: bool,
}

impl Prose {
    fn new(first: String, cont: String, marker_style: Style, base: Style) -> Self {
        Self { first, cont, marker_style, base, inline: Inline::default(), col: 0, started: false, words_on_line: false }
    }

    fn start(&mut self, out: &mut String) {
        if !self.started {
            paint_str(out, &self.first, self.marker_style);
            self.col = self.first.width();
            self.started = true;
        }
    }

    fn emit(&mut self, out: &mut String, words: Vec<Word>, width: usize) {
        for w in words {
            let ww = word_width(&w);
            self.start(out);
            if self.words_on_line {
                if self.col + 1 + ww > width {
                    out.push('\n');
                    paint_str(out, &self.cont, self.marker_style);
                    self.col = self.cont.width();
                } else {
                    out.push(' ');
                    self.col += 1;
                }
            }
            paint(out, &w);
            self.col += ww;
            self.words_on_line = true;
        }
    }
}

enum Block {
    /// At the start of a line whose kind is not known yet.
    LineStart,
    /// Inside a fenced code block, mid-line: passed through as is.
    Code,
    Prose(Prose),
}

/// Streaming renderer. Feed it chunks with `push` and write what it
/// returns; call `finish` once at the end for whatever was held back.
pub struct Markdown {
    wrap: usize,
    table_width: usize,
    pending: String,
    out: String,
    block: Block,
    fence: Option<&'static str>,
    table: Vec<String>,
}

impl Markdown {
    /// `wrap` is the prose width; tables may use up to `table_width`.
    pub fn new(wrap: usize, table_width: usize) -> Self {
        Self {
            wrap: wrap.max(20),
            table_width: table_width.max(20),
            pending: String::new(),
            out: String::new(),
            block: Block::LineStart,
            fence: None,
            table: Vec::new(),
        }
    }

    pub fn push(&mut self, text: &str) -> String {
        self.pending.push_str(text);
        self.run(false);
        std::mem::take(&mut self.out)
    }

    pub fn finish(&mut self) -> String {
        self.run(true);
        self.flush_table();
        // The caller ends the reply with its own newline.
        if self.out.ends_with('\n') {
            self.out.pop();
        }
        std::mem::take(&mut self.out)
    }

    fn run(&mut self, eof: bool) {
        loop {
            let progressed = match self.block {
                Block::LineStart => self.line_start(eof),
                Block::Code => self.code(),
                Block::Prose(_) => self.prose(eof),
            };
            if !progressed {
                break;
            }
        }
    }

    fn consume_line(&mut self, nl: Option<usize>) {
        match nl {
            Some(i) => drop(self.pending.drain(..=i)),
            None => self.pending.clear(),
        }
    }

    fn end_line(&mut self, nl: Option<usize>) {
        if nl.is_some() {
            self.out.push('\n');
        }
        self.consume_line(nl);
    }

    /// Decide what the line now arriving is. False means more text is
    /// needed first.
    fn line_start(&mut self, eof: bool) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let nl = self.pending.find('\n');
        let complete = nl.is_some() || eof;
        let line = self.pending[..nl.unwrap_or(self.pending.len())].to_string();
        let line = line.as_str();
        let body = line.trim_start_matches([' ', '\t']);
        let indent_bytes = line.len() - body.len();
        let indent: usize = line[..indent_bytes].chars().map(|c| if c == '\t' { 4 } else { 1 }).sum();

        if let Some(fence) = self.fence {
            if !complete && (fence.starts_with(body) || body.starts_with(fence)) {
                return false;
            }
            if body.starts_with(fence) && body[fence.len()..].trim().is_empty() {
                let line = line.trim_end().to_string();
                paint_str(&mut self.out, &line, Style(DIM));
                self.fence = None;
                self.end_line(nl);
            } else {
                self.block = Block::Code;
            }
            return true;
        }

        if !self.table.is_empty() && !body.starts_with('|') {
            if body.is_empty() && !complete {
                return false;
            }
            self.flush_table();
        }
        if body.trim().is_empty() {
            if !complete {
                return false;
            }
            self.end_line(nl);
            return true;
        }
        if body.starts_with('|') {
            if !complete {
                return false;
            }
            self.table.push(body.trim_end().to_string());
            self.consume_line(nl);
            return true;
        }
        for fence in ["```", "~~~"] {
            if body.starts_with(fence) {
                if !complete {
                    return false;
                }
                let line = line.trim_end().to_string();
                paint_str(&mut self.out, &line, Style(DIM));
                self.fence = Some(fence);
                self.end_line(nl);
                return true;
            }
            if !complete && fence.starts_with(body) {
                return false;
            }
        }

        let tok_end = body.find(char::is_whitespace);
        let token = &body[..tok_end.unwrap_or(body.len())];
        if tok_end.is_none() && !complete && token.len() < 16 {
            return false;
        }
        let first = token.chars().next().unwrap_or(' ');
        // A rule needs the whole line to tell `---` from `--- text`.
        if token.len() >= 3 && matches!(first, '-' | '*' | '_') && token.chars().all(|c| c == first) {
            if !complete {
                return false;
            }
            if body.trim_end() == token {
                let rule = "─".repeat(self.wrap);
                paint_str(&mut self.out, &rule, Style(DIM));
                self.end_line(nl);
                return true;
            }
        }

        let pad = " ".repeat(indent);
        let after_token = tok_end.map_or(body.len(), |e| e + 1);
        let (skip, prose) = if tok_end.is_some() && token.len() <= 6 && token.chars().all(|c| c == '#') {
            (after_token, Prose::new(String::new(), String::new(), Style::default(), Style(BOLD | HEADING)))
        } else if matches!(token, "-" | "*" | "+") {
            let bullet = ["•", "◦", "▪"][(indent / 2).min(2)];
            (after_token, Prose::new(format!("{pad}{bullet} "), " ".repeat(indent + 2), Style::default(), Style::default()))
        } else if is_ordered_marker(token) && tok_end.is_some() {
            let cont = " ".repeat(indent + token.width() + 1);
            (after_token, Prose::new(format!("{pad}{token} "), cont, Style::default(), Style::default()))
        } else if first == '>' {
            let quoted = body.trim_start_matches('>');
            let skip = body.len() - quoted.len() + usize::from(quoted.starts_with(' '));
            let bar = format!("{pad}│ ");
            (skip, Prose::new(bar.clone(), bar, Style(DIM), Style(ITALIC)))
        } else {
            (0, Prose::new(pad.clone(), pad, Style::default(), Style::default()))
        };
        self.pending.drain(..indent_bytes + skip);
        self.block = Block::Prose(prose);
        true
    }

    fn prose(&mut self, eof: bool) -> bool {
        let nl = self.pending.find('\n');
        let (end, ends_line) = match nl {
            Some(i) => (i, true),
            None if eof => (self.pending.len(), true),
            None => match safe_cut(&self.pending) {
                0 => return false,
                cut => (cut, false),
            },
        };
        let segment: String = self.pending.drain(..end).collect();
        let Block::Prose(p) = &mut self.block else { unreachable!() };
        let words = p.inline.words(&segment, p.base);
        p.emit(&mut self.out, words, self.wrap);
        if ends_line {
            p.start(&mut self.out);
            self.end_line(nl.map(|_| 0));
            self.block = Block::LineStart;
        }
        true
    }

    fn code(&mut self) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let nl = self.pending.find('\n');
        let text: String = self.pending.drain(..nl.unwrap_or(self.pending.len())).collect();
        paint_str(&mut self.out, &text, Style(CODE));
        if nl.is_some() {
            self.end_line(Some(0));
            self.block = Block::LineStart;
        }
        true
    }

    fn flush_table(&mut self) {
        if !self.table.is_empty() {
            let rendered = render_table(&self.table, self.table_width);
            self.out.push_str(&rendered);
            self.table.clear();
        }
    }
}

fn is_ordered_marker(token: &str) -> bool {
    let digits = token.trim_end_matches(['.', ')']);
    token.len() == digits.len() + 1 && (1..=3).contains(&digits.len()) && digits.chars().all(|c| c.is_ascii_digit())
}

fn split_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = if t.ends_with('|') && !t.ends_with("\\|") { &t[..t.len() - 1] } else { t };
    let mut cells = vec![];
    let mut cur = String::new();
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cur.push('|');
                chars.next();
            }
            '|' => cells.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    cells.push(cur);
    // Models often put <br> in cells for line breaks; wrapping handles that.
    cells.into_iter().map(|c| c.replace("<br>", " ").replace("<br/>", " ").trim().to_string()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Align { Left, Center, Right }

fn is_separator(row: &[String]) -> bool {
    static SEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^:?-+:?$").unwrap());
    !row.is_empty() && row.iter().all(|c| SEP.is_match(c))
}

fn alignment(cell: &str) -> Align {
    match (cell.starts_with(':'), cell.ends_with(':')) {
        (true, true) => Align::Center,
        (false, true) => Align::Right,
        _ => Align::Left,
    }
}

/// Fit words into lines of at most `width` columns, breaking a word that is
/// wider than the column on its own.
fn wrap_words(words: &[Word], width: usize) -> Vec<Word> {
    let mut lines = vec![];
    let mut line = Word::new();
    let mut col = 0;
    for w in words {
        let mut w = w.as_slice();
        if col > 0 {
            if col + 1 + word_width(w) <= width {
                line.push((' ', Style::default()));
                col += 1;
            } else {
                lines.push(std::mem::take(&mut line));
                col = 0;
            }
        }
        loop {
            if col + word_width(w) <= width {
                line.extend_from_slice(w);
                col += word_width(w);
                break;
            }
            let mut fit = 0;
            let mut used = 0;
            for (c, _) in w {
                let cw = c.width().unwrap_or(0);
                if col + used + cw > width {
                    break;
                }
                used += cw;
                fit += 1;
            }
            if fit == 0 && col > 0 {
                lines.push(std::mem::take(&mut line));
                col = 0;
                continue;
            }
            let fit = fit.max(1);
            line.extend_from_slice(&w[..fit]);
            lines.push(std::mem::take(&mut line));
            col = 0;
            w = &w[fit..];
            if w.is_empty() {
                break;
            }
        }
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    lines
}

/// Lay a table out in box-drawing characters, narrowing the widest columns
/// until it fits in `max_width` and wrapping their cells.
fn render_table(lines: &[String], max_width: usize) -> String {
    let mut rows: Vec<Vec<String>> = lines.iter().map(|l| split_row(l)).collect();
    let header = rows.len() > 1 && is_separator(&rows[1]);
    let align: Vec<Align> = if header { rows.remove(1).iter().map(|c| alignment(c)).collect() } else { vec![] };
    let ncols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let avail = max_width.saturating_sub(3 * ncols + 1);
    if ncols == 0 || avail < ncols * 3 {
        return lines.iter().map(|l| format!("{l}\n")).collect();
    }

    let cells: Vec<Vec<Vec<Word>>> = rows
        .iter()
        .enumerate()
        .map(|(r, row)| {
            let base = if header && r == 0 { Style(BOLD) } else { Style::default() };
            (0..ncols).map(|c| row.get(c).map_or(vec![], |t| Inline::default().words(t, base))).collect()
        })
        .collect();
    let natural: Vec<usize> = (0..ncols)
        .map(|c| {
            cells
                .iter()
                .map(|row| row[c].iter().map(|w| word_width(w)).sum::<usize>() + row[c].len().saturating_sub(1))
                .max()
                .unwrap_or(0)
                .max(1)
        })
        .collect();
    let mut widths = natural.clone();
    while widths.iter().sum::<usize>() > avail {
        let (c, w) = widths.iter().copied().enumerate().max_by_key(|&(_, w)| w).unwrap();
        if w <= natural[c].min(6) {
            break;
        }
        widths[c] -= 1;
    }

    let wrapped: Vec<Vec<Vec<Word>>> =
        cells.iter().map(|row| (0..ncols).map(|c| wrap_words(&row[c], widths[c])).collect()).collect();
    let multiline = wrapped.iter().flatten().any(|lines| lines.len() > 1);
    let border = |out: &mut String, l: &str, m: &str, r: &str| {
        let bars: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        paint_str(out, &format!("{l}{}{r}", bars.join(m)), Style(DIM));
        out.push('\n');
    };

    let mut out = String::new();
    border(&mut out, "┌", "┬", "┐");
    for (r, row) in wrapped.iter().enumerate() {
        if r > 0 && (multiline || (header && r == 1)) {
            border(&mut out, "├", "┼", "┤");
        }
        let height = row.iter().map(Vec::len).max().unwrap_or(1);
        for i in 0..height {
            paint_str(&mut out, "│", Style(DIM));
            for (c, lines) in row.iter().enumerate() {
                let line = lines.get(i).map_or(&[][..], |l| l.as_slice());
                let pad = widths[c].saturating_sub(word_width(line));
                let (left, right) = match align.get(c).copied().unwrap_or(Align::Left) {
                    Align::Left => (0, pad),
                    Align::Right => (pad, 0),
                    Align::Center => (pad / 2, pad - pad / 2),
                };
                out.push(' ');
                out.push_str(&" ".repeat(left));
                paint(&mut out, line);
                out.push_str(&" ".repeat(right + 1));
                paint_str(&mut out, "│", Style(DIM));
            }
            out.push('\n');
        }
    }
    border(&mut out, "└", "┴", "┘");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi(s: &str) -> String {
        static SGR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*m").unwrap());
        SGR.replace_all(s, "").into_owned()
    }

    fn render(text: &str, wrap: usize, table: usize) -> String {
        let mut md = Markdown::new(wrap, table);
        let mut out = md.push(text);
        out.push_str(&md.finish());
        out
    }

    const SAMPLE: &str = "## Plan\n\nIf you want **action**, here's *where* it goes: `cargo build` and [docs](https://example.com/a_b).\n\n\
        | Question | What You Might Do Differently |\n|----------|-------------------------------|\n\
        | How to make critique actionable? | Instead of \"the system is broken,\" focus on **\"here's what works\"**—like your union prototype. Test, iterate, document. |\n\
        | How to avoid being wrong? | **Prototype first**—like `handshakeunion.nexus`. Start small. |\n\n\
        - one\n  - nested item that is long enough to wrap around the configured width\n1. first\n> quoted *text*\n\n---\n\
        ```rust\nfn main() { let a_b = 2*3; }\n```\nsnake_case and 2*3 stay literal";

    #[test]
    fn streaming_in_any_chunks_matches_rendering_at_once() {
        let whole = render(SAMPLE, 40, 60);
        let mut md = Markdown::new(40, 60);
        let mut chunked = String::new();
        for c in SAMPLE.chars() {
            chunked.push_str(&md.push(&c.to_string()));
        }
        chunked.push_str(&md.finish());
        // Code is passed through as it arrives, so its colour is reapplied
        // per chunk; that looks the same on screen.
        let code = Style(CODE).sgr();
        assert_eq!(chunked.replace(&format!("[0m{code}"), ""), whole);
    }

    #[test]
    fn renders_blocks_and_inline_markup() {
        let out = strip_ansi(&render(SAMPLE, 40, 60));
        assert!(out.contains("Plan\n"), "{out}");
        assert!(out.contains("If you want action, here's where it
goes: cargo build and docs
(https://example.com/a_b)."), "{out}");
        assert!(out.contains("• one\n  ◦ nested item"), "{out}");
        assert!(out.contains("1. first\n│ quoted text"), "{out}");
        assert!(out.contains("```rust\nfn main() { let a_b = 2*3; }\n```"), "{out}");
        assert!(out.ends_with("snake_case and 2*3 stay literal"), "{out}");
        for line in out.lines().filter(|l| !l.starts_with("fn main")) {
            assert!(line.width() <= 60, "too wide: {line}");
        }
    }

    #[test]
    fn tables_fit_the_width_and_keep_every_word() {
        let out = strip_ansi(&render(SAMPLE, 40, 60));
        let table: Vec<&str> = out.lines().skip_while(|l| !l.starts_with('┌')).take_while(|l| !l.is_empty()).collect();
        assert!(table.len() > 6, "{out}");
        let width = table[0].width();
        assert!(width <= 60);
        assert!(table.iter().all(|l| l.width() == width), "ragged table:\n{}", table.join("\n"));
        let text: String = table.join(" ");
        for word in ["Question", "critique", "\"here's", "handshakeunion.nexus.", "prototype."] {
            assert!(text.contains(word), "missing {word}:\n{}", table.join("\n"));
        }
    }

    #[test]
    fn bold_and_code_are_styled() {
        let out = render("**b** `c`", 80, 80);
        assert_eq!(out, format!("{}b\x1b[0m {}c\x1b[0m", Style(BOLD).sgr(), Style(CODE).sgr()));
    }
}
