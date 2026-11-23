//! `shuttlew`: opens shuttle's window with no terminal window beside it,
//! for shortcuts and the Start menu (like `pythonw` beside `python`).
//!
//! Windows decides whether a program gets a console from a flag in the
//! program itself, before any code runs, and `shuttle` keeps one for the
//! REPL. So this launcher is built without a console and starts
//! `shuttle --gui` without one either. Arguments are passed on, e.g.
//! `shuttlew -s myproj`. With no terminal to show them, start-up errors go
//! to gui.log in shuttle's data directory.

#![windows_subsystem = "windows"]

use std::path::PathBuf;
use std::process::{Command, Stdio};

fn main() {
    // The shuttle installed beside this launcher, else the one on PATH.
    let name = if cfg!(windows) { "shuttle.exe" } else { "shuttle" };
    let shuttle = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(name)))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(name));

    let mut cmd = Command::new(shuttle);
    cmd.arg("--gui").args(std::env::args_os().skip(1)).stdin(Stdio::null()).stdout(Stdio::null());
    let log = dirs::data_local_dir().map(|d| d.join("beardo-shuttle"));
    if let Some(file) = log.and_then(|d| {
        std::fs::create_dir_all(&d).ok()?;
        std::fs::File::create(d.join("gui.log")).ok()
    }) {
        cmd.stderr(file);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd.spawn();
}
