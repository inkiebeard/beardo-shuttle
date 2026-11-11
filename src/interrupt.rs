//! Ctrl-C that always gets you out.
//!
//! A single Ctrl-C normally cancels the current turn, which works by dropping
//! the turn's future. Work that runs on threads of its own, like mistral.rs
//! loading a model, keeps going after that, holding memory and the CPU, and
//! may block the very task that is listening for Ctrl-C. So a watcher task
//! of its own quits the process outright when Ctrl-C arrives during such
//! work, or when it is pressed twice within a second.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How many pieces of work that cannot be cancelled are running.
static UNCANCELLABLE: AtomicUsize = AtomicUsize::new(0);

/// Marks work that dropping its future will not stop, until dropped.
#[cfg_attr(not(feature = "local"), allow(dead_code))]
pub struct Uncancellable(());

#[cfg_attr(not(feature = "local"), allow(dead_code))]
pub fn uncancellable() -> Uncancellable {
    UNCANCELLABLE.fetch_add(1, Ordering::SeqCst);
    Uncancellable(())
}

impl Drop for Uncancellable {
    fn drop(&mut self) {
        UNCANCELLABLE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Start the watcher. Call once, from inside the runtime.
pub fn spawn_watcher() {
    tokio::spawn(async {
        let mut last: Option<Instant> = None;
        loop {
            if tokio::signal::ctrl_c().await.is_err() {
                return;
            }
            if UNCANCELLABLE.load(Ordering::SeqCst) > 0 {
                quit("[quit: a model load cannot be cancelled]");
            }
            if last.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
                quit("[quit]");
            }
            last = Some(Instant::now());
        }
    });
}

/// Leave now, without waiting for other threads. The session is saved after
/// each turn, so only the interrupted turn is lost.
fn quit(why: &str) -> ! {
    crate::ui::set_input_mode(crate::ui::InputMode::Cooked);
    eprintln!("\n{}", crate::ui::dim(why));
    std::process::exit(130);
}
