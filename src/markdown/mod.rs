//! Markdown for model replies, in two halves: `parse` reads streamed text
//! into pieces with no notion of how they will look, and `ansi` draws those
//! pieces for the terminal. Another front end draws the same pieces its own
//! way.

mod ansi;
pub mod parse;

pub use ansi::Markdown;
