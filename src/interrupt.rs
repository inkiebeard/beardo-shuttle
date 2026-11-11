//! Ctrl-C that always gets you out.
//!
//! A single Ctrl-C cancels the current turn, by dropping the turn's future.
//! That relies on the turn's task getting to run; if something blocks it,
//! Ctrl-C would do nothing. So a watcher task of its own quits the process
//! outright when Ctrl-C is pressed twice within a second.

use std::time::{Duration, Instant};

/// Start the watcher. Call once, from inside the runtime.
pub fn spawn_watcher() {
    tokio::spawn(async {
        let mut last: Option<Instant> = None;
        loop {
            if tokio::signal::ctrl_c().await.is_err() {
                return;
            }
            if last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
                quit();
            }
            last = Some(Instant::now());
        }
    });
}

/// Leave now, without waiting for other threads. The session is saved
/// during each turn, so only the interrupted turn is lost.
fn quit() -> ! {
    crate::ui::set_input_mode(crate::ui::InputMode::Cooked);
    eprintln!("\n{}", crate::ui::dim("[quit]"));
    crate::llamacpp::stop_all();
    std::process::exit(130);
}
