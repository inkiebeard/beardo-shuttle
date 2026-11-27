//! Spots a model stuck saying the same thing over and over, so the stream
//! can be cut off instead of running on until the token limit.
//!
//! The test: the last `PROBE` bytes of the text appear `REPEATS` times,
//! without overlapping, within the last `WINDOW` bytes. Ordinary prose and
//! code almost never repeat a 200-byte run four times; a looping model does
//! it within a minute or so.

/// What the user is told when a stream is cut.
pub const NOTICE: &str = "[the model was repeating itself; stopped it and kept one copy]";

const PROBE: usize = 200;
const REPEATS: usize = 4;
const WINDOW: usize = 32 * 1024;
/// Text added between checks, so a long stream is not searched on every token.
const CHECK_EVERY: usize = 64;

/// Watches one growing piece of text: the thinking or the reply.
#[derive(Default)]
pub struct LoopGuard {
    checked_at: usize,
}

impl LoopGuard {
    /// Check `text`, everything streamed so far. If its tail is looping,
    /// cut the repeats off, keeping one copy, and return true.
    pub fn trip(&mut self, text: &mut String) -> bool {
        if text.len() < self.checked_at + CHECK_EVERY {
            return false;
        }
        self.checked_at = text.len();
        match find_loop(text) {
            Some(keep) => {
                text.truncate(keep);
                true
            }
            None => false,
        }
    }
}

/// Where to cut `text` if its tail is looping: the start of the second copy.
fn find_loop(text: &str) -> Option<usize> {
    if text.len() < PROBE * REPEATS {
        return None;
    }
    let mut start = text.len() - PROBE;
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let probe = &text[start..];
    let floor = text.len().saturating_sub(WINDOW);
    // Newest first; each search stops where the last copy began, so copies
    // never overlap and a short repeated run cannot count many times.
    let mut copies = vec![start];
    while copies.len() < REPEATS {
        let end = *copies.last().unwrap();
        match text[..end].rfind(probe) {
            Some(at) if at >= floor => copies.push(at),
            _ => return None,
        }
    }
    Some(copies[REPEATS - 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: &str = "Actually, the bifurcation would require:\n\
        - A large class of wealthy people who own the AI and receive profits.\n\
        - A large class of \"have nots\" who receive government assistance.\n\n\
        The key issue: if the wealthy have no income, they can't consume.\n\n\
        Let me think about this more carefully.\n\n";

    fn feed(text: &str) -> (String, bool) {
        let mut guard = LoopGuard::default();
        let mut out = String::new();
        for c in text.chars() {
            out.push(c);
            if guard.trip(&mut out) {
                return (out, true);
            }
        }
        (out, false)
    }

    #[test]
    fn a_looping_block_is_cut_back_to_one_copy() {
        let intro = "Let me work through what happens to consumer demand. ";
        let (out, tripped) = feed(&format!("{intro}{}", BLOCK.repeat(20)));
        assert!(tripped);
        assert!(out.starts_with(intro));
        // The intro, one whole copy, and at most part of the next.
        assert!(out.matches("Let me think about this more carefully.").count() <= 2);
        assert!(out.len() < intro.len() + BLOCK.len() * 2);
    }

    #[test]
    fn a_short_repeated_phrase_is_caught_too() {
        let (out, tripped) = feed(&"I need to check. ".repeat(200));
        assert!(tripped);
        assert!(out.len() < 1000);
    }

    #[test]
    fn varied_text_and_a_few_repeats_pass() {
        let prose: String = (0..400).map(|i| format!("Point {i} covers something new about item {}. ", i * 7)).collect();
        assert!(!feed(&prose).1);
        // Saying the same thing three times is not yet a loop.
        assert!(!feed(&BLOCK.repeat(3)).1);
    }

    #[test]
    fn multibyte_text_does_not_panic() {
        let (_, tripped) = feed(&"思考中，再想一想。— ".repeat(300));
        assert!(tripped);
    }
}
