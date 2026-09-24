//! Drawing for the terminal: lays parsed Markdown out as ANSI-styled text,
//! wrapping prose to a width and fitting tables inside another.

use super::parse::{Align, LineKind, Parser, Piece, Style, Table, Word};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

// Drawing-only flags, alongside the inline ones in `Style`.
const HEADING: u8 = 32;
const DIM: u8 = 64;

fn sgr(style: Style) -> String {
    let mut s = String::from("\x1b[0");
    for (flag, code) in [
        (Style::BOLD, ";1"),
        (Style::ITALIC, ";3"),
        (Style::STRIKE, ";9"),
        (Style::CODE, ";32"),
        (HEADING, ";35"),
        (Style::LINK | DIM, ";90"),
    ] {
        if style.0 & flag != 0 {
            s.push_str(code);
        }
    }
    s.push('m');
    s
}

fn word_width(w: &[(char, Style)]) -> usize {
    w.iter().map(|(c, _)| c.width().unwrap_or(0)).sum()
}

/// Write styled text on top of `base`, switching SGR only when the style
/// changes and always ending back in the default style.
fn paint(out: &mut String, chars: &[(char, Style)], base: Style) {
    let mut cur = Style::default();
    for &(c, s) in chars {
        let s = Style(s.0 | base.0);
        if s != cur {
            out.push_str(&sgr(s));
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
        out.push_str(&sgr(style));
        out.push_str(s);
        out.push_str("\x1b[0m");
    }
}

/// Layout of the prose line being drawn: its marker, the indent that wrapped
/// lines hang from, and where the cursor is.
struct Prose {
    first: String,
    cont: String,
    marker_style: Style,
    base: Style,
    col: usize,
    started: bool,
    words_on_line: bool,
}

impl Prose {
    fn for_line(kind: &LineKind) -> Self {
        let (first, cont, marker_style, base) = match kind {
            LineKind::Paragraph { indent } => {
                let pad = " ".repeat(*indent);
                (pad.clone(), pad, Style::default(), Style::default())
            }
            LineKind::Heading { .. } => (String::new(), String::new(), Style::default(), Style(Style::BOLD | HEADING)),
            LineKind::Bullet { indent } => {
                let bullet = ["•", "◦", "▪"][(indent / 2).min(2)];
                (format!("{}{bullet} ", " ".repeat(*indent)), " ".repeat(indent + 2), Style::default(), Style::default())
            }
            LineKind::Ordered { indent, marker } => (
                format!("{}{marker} ", " ".repeat(*indent)),
                " ".repeat(indent + marker.width() + 1),
                Style::default(),
                Style::default(),
            ),
            LineKind::Quote { indent } => {
                let bar = format!("{}│ ", " ".repeat(*indent));
                (bar.clone(), bar, Style(DIM), Style(Style::ITALIC))
            }
        };
        Self { first, cont, marker_style, base, col: 0, started: false, words_on_line: false }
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
            paint(out, &w, self.base);
            self.col += ww;
            self.words_on_line = true;
        }
    }
}

/// Streaming Markdown to ANSI. Feed it chunks with `push` and write what it
/// returns; call `finish` once at the end for whatever was held back.
pub struct Markdown {
    parser: Parser,
    wrap: usize,
    table_width: usize,
    prose: Option<Prose>,
}

impl Markdown {
    /// `wrap` is the prose width; tables may use up to `table_width`.
    pub fn new(wrap: usize, table_width: usize) -> Self {
        Self { parser: Parser::new(), wrap: wrap.max(20), table_width: table_width.max(20), prose: None }
    }

    pub fn push(&mut self, text: &str) -> String {
        let pieces = self.parser.push(text);
        self.draw(pieces)
    }

    pub fn finish(&mut self) -> String {
        let pieces = self.parser.finish();
        let mut out = self.draw(pieces);
        // The caller ends the reply with its own newline.
        if out.ends_with('\n') {
            out.pop();
        }
        out
    }

    fn draw(&mut self, pieces: Vec<Piece>) -> String {
        let mut out = String::new();
        for piece in pieces {
            match piece {
                Piece::Line(kind) => self.prose = Some(Prose::for_line(&kind)),
                Piece::Words(words) => {
                    if let Some(p) = self.prose.as_mut() {
                        p.emit(&mut out, words, self.wrap);
                    }
                }
                Piece::LineEnd => {
                    if let Some(mut p) = self.prose.take() {
                        p.start(&mut out);
                    }
                }
                Piece::Newline => out.push('\n'),
                Piece::Rule => paint_str(&mut out, &"─".repeat(self.wrap), Style(DIM)),
                Piece::Fence(line) => paint_str(&mut out, &line, Style(DIM)),
                Piece::Code(text) => paint_str(&mut out, &text, Style(Style::CODE)),
                Piece::Table(table) => out.push_str(&render_table(&table, self.table_width)),
            }
        }
        out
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
fn render_table(table: &Table, max_width: usize) -> String {
    let ncols = table.rows.first().map_or(0, Vec::len);
    let avail = max_width.saturating_sub(3 * ncols + 1);
    if ncols == 0 || avail < ncols * 3 {
        return table.raw.iter().map(|l| format!("{l}\n")).collect();
    }
    let natural: Vec<usize> = (0..ncols)
        .map(|c| {
            table
                .rows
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
        table.rows.iter().map(|row| (0..ncols).map(|c| wrap_words(&row[c], widths[c])).collect()).collect();
    let multiline = wrapped.iter().flatten().any(|lines| lines.len() > 1);
    let border = |out: &mut String, l: &str, m: &str, r: &str| {
        let bars: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        paint_str(out, &format!("{l}{}{r}", bars.join(m)), Style(DIM));
        out.push('\n');
    };

    let mut out = String::new();
    border(&mut out, "┌", "┬", "┐");
    for (r, row) in wrapped.iter().enumerate() {
        if r > 0 && (multiline || (table.header && r == 1)) {
            border(&mut out, "├", "┼", "┤");
        }
        let base = if table.header && r == 0 { Style(Style::BOLD) } else { Style::default() };
        let height = row.iter().map(Vec::len).max().unwrap_or(1);
        for i in 0..height {
            paint_str(&mut out, "│", Style(DIM));
            for (c, lines) in row.iter().enumerate() {
                let line = lines.get(i).map_or(&[][..], |l| l.as_slice());
                let pad = widths[c].saturating_sub(word_width(line));
                let (left, right) = match table.align.get(c).copied().unwrap_or(Align::Left) {
                    Align::Left => (0, pad),
                    Align::Right => (pad, 0),
                    Align::Center => (pad / 2, pad - pad / 2),
                };
                out.push(' ');
                out.push_str(&" ".repeat(left));
                paint(&mut out, line, base);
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
    use regex::Regex;
    use std::sync::LazyLock;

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
        let code = sgr(Style(Style::CODE));
        assert_eq!(chunked.replace(&format!("\x1b[0m{code}"), ""), whole);
    }

    #[test]
    fn renders_blocks_and_inline_markup() {
        let out = strip_ansi(&render(SAMPLE, 40, 60));
        assert!(out.contains("Plan\n"), "{out}");
        assert!(out.contains("If you want action, here's where it\ngoes: cargo build and docs\n(https://example.com/a_b)."), "{out}");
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
        assert_eq!(out, format!("{}b\x1b[0m {}c\x1b[0m", sgr(Style(Style::BOLD)), sgr(Style(Style::CODE))));
    }
}
