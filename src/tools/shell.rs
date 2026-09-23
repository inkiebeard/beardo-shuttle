use super::{capture, Captured, Tool, MAX_OUTPUT};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct RunCommand { pub cwd: PathBuf }

#[derive(Deserialize)]
struct Args {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// Upper bound on a model-chosen timeout.
const MAX_TIMEOUT_SECS: u64 = 600;
/// How long to keep reading after the shell exits. A background process that
/// inherited stdout (`server &`) would otherwise hold the pipe open forever.
const DRAIN_GRACE: Duration = Duration::from_secs(2);

#[cfg(unix)]
fn shell_command(command: &str) -> (String, Vec<String>) {
    ("sh".to_owned(), vec!["-c".to_owned(), command.to_owned()])
}

#[cfg(windows)]
fn shell_command(command: &str) -> (String, Vec<String>) {
    ("cmd".to_owned(), vec!["/C".to_owned(), command.to_owned()])
}

/// Kills the child's whole process group if dropped while armed, so
/// cancelling a turn (Ctrl-C) takes down grandchildren too, not just `sh`.
struct GroupGuard(Option<u32>);

impl GroupGuard {
    fn kill(&mut self) {
        let Some(_id) = self.0.take() else { return };
        #[cfg(unix)]
        unsafe {
            libc::killpg(_id as i32, libc::SIGKILL);
        }
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &_id.to_string(), "/T", "/F"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

#[async_trait]
impl Tool for RunCommand {
    fn name(&self) -> &str { "run_command" }
    fn description(&self) -> &str {
        "Run a shell command in the working directory and return stdout, stderr and exit code. Requires user confirmation."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "The shell command line to run" },
                "timeout_secs": { "type": "integer", "description": "Kill after this many seconds (default 60, max 600)" }
            },
            "required": ["command"]
        })
    }
    fn needs_confirmation(&self, _: &Value) -> bool { true }
    async fn call(&self, args: Value) -> Result<String> {
        let a: Args = serde_json::from_value(args).context("invalid tool arguments")?;
        let timeout = Duration::from_secs(a.timeout_secs.unwrap_or(60).clamp(1, MAX_TIMEOUT_SECS));
        let (shell, args) = shell_command(&a.command);
        let mut child = tokio::process::Command::new(shell);
        child
            .args(args)
            .current_dir(&self.cwd)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        {
            // Own process group, so a timeout can take the whole tree down
            // rather than just the shell we spawned.
            child.process_group(0);
        }

        let mut child = child.spawn().context("spawning shell")?;
        let mut guard = GroupGuard(child.id());

        // Leave headroom under the output ceiling for the notes and exit code.
        const OUT_CAP: usize = MAX_OUTPUT - 4096;
        const ERR_CAP: usize = 4096;
        let out = Arc::new(Mutex::new(Captured::default()));
        let err = Arc::new(Mutex::new(Captured::default()));
        let mut out_task = tokio::spawn(capture(child.stdout.take().expect("piped"), OUT_CAP, out.clone()));
        let mut err_task = tokio::spawn(capture(child.stderr.take().expect("piped"), ERR_CAP, err.clone()));

        let status = match tokio::time::timeout(timeout, child.wait()).await {
            Ok(status) => {
                // Exited normally: anything it left running in the background
                // is the user's business, not ours to kill.
                guard.0 = None;
                status.ok()
            }
            Err(_) => {
                guard.kill();
                let _ = child.kill().await;
                None
            }
        };
        let drained = tokio::time::timeout(DRAIN_GRACE, async {
            let _ = (&mut out_task).await;
            let _ = (&mut err_task).await;
        })
        .await
        .is_ok();
        out_task.abort();
        err_task.abort();

        let (out, err) = (out.lock().unwrap(), err.lock().unwrap());
        let mut text = String::new();
        let stdout = out.text();
        if !stdout.trim().is_empty() {
            text.push_str(&stdout);
            text.push_str(&out.clip_note("stdout"));
        }
        let stderr = err.text();
        if !stderr.trim().is_empty() {
            text.push_str("\n[stderr]\n");
            text.push_str(&stderr);
            text.push_str(&err.clip_note("stderr"));
        }
        if !drained && status.is_some() {
            text.push_str("\n[output still open after the command exited (background process?); stopped reading]");
        }
        match status {
            Some(s) => text.push_str(&format!("\n[exit code {}]", s.code().unwrap_or(-1))),
            None => text.push_str(&format!("\n[command timed out after {}s and was killed]", timeout.as_secs())),
        }
        Ok(text)
    }
}
