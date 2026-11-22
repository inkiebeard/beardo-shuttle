//! Unified diffs for the preview shown before a file change is approved.

use similar::{ChangeTag, TextDiff};

/// Longest preview, in lines. A rewrite of a big file would otherwise bury
/// the question being asked.
const MAX_LINES: usize = 80;

/// What changing `old` into `new` looks like: `@@` hunks with three lines of
/// context, `+`/`-` for added and removed lines. Empty when nothing changes.
pub fn unified(old: &str, new: &str) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut lines: Vec<String> = vec![];
    for group in diff.grouped_ops(3) {
        let (first, last) = (group.first().unwrap(), group.last().unwrap());
        let (a, b) = (first.old_range().start..last.old_range().end, first.new_range().start..last.new_range().end);
        lines.push(format!("@@ -{},{} +{},{} @@", a.start + 1, a.len(), b.start + 1, b.len()));
        for op in &group {
            for change in diff.iter_changes(op) {
                let sign = match change.tag() {
                    ChangeTag::Delete => '-',
                    ChangeTag::Insert => '+',
                    ChangeTag::Equal => ' ',
                };
                lines.push(format!("{sign}{}", change.value().trim_end_matches(['\n', '\r'])));
            }
        }
    }
    if lines.len() > MAX_LINES {
        let more = lines.len() - MAX_LINES;
        lines.truncate(MAX_LINES);
        lines.push(format!("… {more} more lines"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_changed_lines_with_context() {
        let d = unified("a\nb\nc\nd\ne\nf\ng\nh\n", "a\nb\nc\nD\ne\nf\ng\nh\n");
        assert_eq!(d, "@@ -1,7 +1,7 @@\n a\n b\n c\n-d\n+D\n e\n f\n g");
    }

    #[test]
    fn identical_text_has_no_diff() {
        assert_eq!(unified("same\n", "same\n"), "");
    }

    #[test]
    fn a_new_file_is_all_additions_and_long_ones_are_clipped() {
        let body: String = (0..200).map(|i| format!("line {i}\n")).collect();
        let d = unified("", &body);
        assert!(d.starts_with("@@ -1,0 +1,200 @@\n+line 0\n"));
        assert!(d.ends_with("… 121 more lines"), "{}", d.lines().last().unwrap());
    }
}
