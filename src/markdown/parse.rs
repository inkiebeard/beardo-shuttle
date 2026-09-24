//! Reading: turns Markdown arriving in arbitrary chunks into pieces a front
//! end can lay out. Knows nothing about terminals, colours or widths.
//!
//! Prose is released a few words at a time as soon as they are complete;
//! anything whose meaning depends on more text (a line's leading marker, a
//! whole table) is held back until it is known.

use regex::Regex;
use std::sync::LazyLock;

/// Inline emphasis on one character.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Style(pub u8);

impl Style {
    pub const BOLD: u8 = 1;
    pub const ITALIC: u8 = 2;
    pub const CODE: u8 = 4;
    pub const STRIKE: u8 = 8;
    /// A link's target (its label is plain text).
    pub const LINK: u8 = 16;

    pub fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }
}

/// A word with its styling; words are separated by spaces when laid out.
pub type Word = Vec<(char, Style)>;

/// What kind of prose line is starting, and its leading indentation.
#[derive(Debug, Clone, PartialEq)]
pub enum LineKind {
    Paragraph { indent: usize },
    Heading { level: usize },
    Bullet { indent: usize },
    Ordered { indent: usize, marker: String },
    Quote { indent: usize },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Align { Left, Center, Right }

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// The first row is a header (a `|---|` separator followed it).
    pub header: bool,
    /// Per column, from the separator row; empty without a header.
    pub align: Vec<Align>,
    /// Every row has the same number of cells.
    pub rows: Vec<Vec<Vec<Word>>>,
    /// The source lines, for a front end that cannot fit the table.
    pub raw: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    /// A prose line starts. `Words` for it follow, then `LineEnd`.
    Line(LineKind),
    Words(Vec<Word>),
    LineEnd,
    /// A line break in the source.
    Newline,
    /// A horizontal rule.
    Rule,
    /// A code fence line, opening or closing, as written.
    Fence(String),
    /// Text of a fenced code line, possibly partial.
    Code(String),
    /// A complete table.
    Table(Table),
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
    fn words(&mut self, text: &str) -> Vec<Word> {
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
            let style = self.style;
            // Code spans and link targets are literal.
            if style.has(Style::CODE) || style.has(Style::LINK) {
                match c {
                    '`' if style.has(Style::CODE) => self.style.0 &= !Style::CODE,
                    URL_END => self.style.0 &= !Style::LINK,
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
                '`' => self.style.0 |= Style::CODE,
                URL_START => self.style.0 |= Style::LINK,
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
            ('~', 2) => Style::STRIKE,
            ('~', _) => return false,
            (_, 1) => Style::ITALIC,
            (_, 2) => Style::BOLD,
            (_, 3) => Style::BOLD | Style::ITALIC,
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

/// A link's target is wrapped in these private-use markers so the inline
/// pass can mark it and leave its punctuation alone.
const URL_START: char = '\u{E000}';
const URL_END: char = '\u{E001}';

/// `[label](url)` becomes `label (url)`, with the url marked as a link.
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

/// How much of a partial line can be released now: up to the last space,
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

enum State {
    /// At the start of a line whose kind is not known yet.
    LineStart,
    /// Inside a fenced code block, mid-line.
    Code,
    Prose(Inline),
}

/// Streaming reader. Feed it chunks with `push`; call `finish` once at the
/// end for whatever was held back.
pub struct Parser {
    pending: String,
    state: State,
    fence: Option<&'static str>,
    table: Vec<String>,
    out: Vec<Piece>,
}

impl Parser {
    pub fn new() -> Self {
        Self { pending: String::new(), state: State::LineStart, fence: None, table: Vec::new(), out: Vec::new() }
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.pending.push_str(text);
        self.run(false);
        std::mem::take(&mut self.out)
    }

    pub fn finish(&mut self) -> Vec<Piece> {
        self.run(true);
        self.flush_table();
        std::mem::take(&mut self.out)
    }

    fn run(&mut self, eof: bool) {
        loop {
            let progressed = match self.state {
                State::LineStart => self.line_start(eof),
                State::Code => self.code(),
                State::Prose(_) => self.prose(eof),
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
            self.out.push(Piece::Newline);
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
        let body = line.trim_start_matches([' ', '\t']);
        let indent_bytes = line.len() - body.len();
        let indent: usize = line[..indent_bytes].chars().map(|c| if c == '\t' { 4 } else { 1 }).sum();

        if let Some(fence) = self.fence {
            if !complete && (fence.starts_with(body) || body.starts_with(fence)) {
                return false;
            }
            if body.starts_with(fence) && body[fence.len()..].trim().is_empty() {
                self.out.push(Piece::Fence(line.trim_end().to_string()));
                self.fence = None;
                self.end_line(nl);
            } else {
                self.state = State::Code;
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
                self.out.push(Piece::Fence(line.trim_end().to_string()));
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
                self.out.push(Piece::Rule);
                self.end_line(nl);
                return true;
            }
        }

        let after_token = tok_end.map_or(body.len(), |e| e + 1);
        let (skip, kind) = if tok_end.is_some() && token.len() <= 6 && token.chars().all(|c| c == '#') {
            (after_token, LineKind::Heading { level: token.len() })
        } else if matches!(token, "-" | "*" | "+") {
            (after_token, LineKind::Bullet { indent })
        } else if is_ordered_marker(token) && tok_end.is_some() {
            (after_token, LineKind::Ordered { indent, marker: token.to_string() })
        } else if first == '>' {
            let quoted = body.trim_start_matches('>');
            (body.len() - quoted.len() + usize::from(quoted.starts_with(' ')), LineKind::Quote { indent })
        } else {
            (0, LineKind::Paragraph { indent })
        };
        self.pending.drain(..indent_bytes + skip);
        self.out.push(Piece::Line(kind));
        self.state = State::Prose(Inline::default());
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
        let State::Prose(inline) = &mut self.state else { unreachable!() };
        let words = inline.words(&segment);
        if !words.is_empty() {
            self.out.push(Piece::Words(words));
        }
        if ends_line {
            self.out.push(Piece::LineEnd);
            self.end_line(nl.map(|_| 0));
            self.state = State::LineStart;
        }
        true
    }

    fn code(&mut self) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let nl = self.pending.find('\n');
        let text: String = self.pending.drain(..nl.unwrap_or(self.pending.len())).collect();
        if !text.is_empty() {
            self.out.push(Piece::Code(text));
        }
        if nl.is_some() {
            self.end_line(Some(0));
            self.state = State::LineStart;
        }
        true
    }

    fn flush_table(&mut self) {
        if !self.table.is_empty() {
            let raw = std::mem::take(&mut self.table);
            self.out.push(Piece::Table(parse_table(raw)));
        }
    }
}

fn is_ordered_marker(token: &str) -> bool {
    let digits = token.trim_end_matches(['.', ')']);
    token.len() == digits.len() + 1 && (1..=3).contains(&digits.len()) && digits.chars().all(|c| c.is_ascii_digit())
}

fn parse_table(raw: Vec<String>) -> Table {
    let mut rows: Vec<Vec<String>> = raw.iter().map(|l| split_row(l)).collect();
    let header = rows.len() > 1 && is_separator(&rows[1]);
    let align = if header { rows.remove(1).iter().map(|c| alignment(c)).collect() } else { vec![] };
    let ncols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let rows = rows
        .iter()
        .map(|row| (0..ncols).map(|c| row.get(c).map_or(vec![], |t| Inline::default().words(t))).collect())
        .collect();
    Table { header, align, rows, raw }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn text(w: &Word) -> String {
        w.iter().map(|(c, _)| c).collect()
    }

    #[test]
    fn reads_structure_without_any_layout() {
        let mut p = Parser::new();
        let mut pieces = p.push("# Title\n- **bold** item\n| a | b |\n|:-|-:|\n| 1 | 2 |\n");
        pieces.extend(p.finish());
        assert_eq!(pieces[0], Piece::Line(LineKind::Heading { level: 1 }));
        assert!(pieces.contains(&Piece::Line(LineKind::Bullet { indent: 0 })));
        let words = pieces.iter().find_map(|p| match p {
            Piece::Words(w) if text(&w[0]) == "bold" => Some(w.clone()),
            _ => None,
        });
        assert!(words.unwrap()[0][0].1.has(Style::BOLD));
        let Some(Piece::Table(table)) = pieces.last() else { panic!("{pieces:?}") };
        assert!(table.header);
        assert_eq!(table.align, [Align::Left, Align::Right]);
        assert_eq!(table.rows.len(), 2);
        assert_eq!(text(&table.rows[1][1][0]), "2");
    }
}
