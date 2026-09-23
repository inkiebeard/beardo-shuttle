use super::{Tool, MAX_OUTPUT};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};

/// Keep the first `cap` bytes but keep draining to the end, so a chatty child
/// never blocks on a full pipe and never costs us more than `cap` of memory.
/// Returns the kept text and the total byte count.
async fn capture(mut reader: impl AsyncRead + Unpin, cap: usize) -> (String, usize) {
    let mut kept: Vec<u8> = Vec::new();
    let mut total = 0usize;
    let mut buf = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                total += n;
                if kept.len() < cap {
                    let take = (cap - kept.len()).min(n);
                    kept.extend_from_slice(&buf[..take]);
                }
            }
        }
    }
    (String::from_utf8_lossy(&kept).into_owned(), total)
}

fn note_if_clipped(section: &str, kept: usize, total: usize) -> String {
    if total > kept {
        format!("\n[{section} truncated: kept {kept} of {total} bytes]")
    } else {
        String::new()
    }
}

pub struct RunCommand { pub cwd: PathBuf }

#[derive(Deserialize)]
struct Args {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[cfg(unix)]
fn shell_command(command: &str) -> (String, Vec<String>) {
    ("sh".to_owned(), vec!["-c".to_owned(), command.to_owned()])
}

#[cfg(windows)]
fn shell_command(command: &str) -> (String, Vec<String>) {
    ("cmd".to_owned(), vec!["/C".to_owned(), command.to_owned()])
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
                "timeout_secs": { "type": "integer", "description": "Kill after this many seconds (default 60)" }
            },
            "required": ["command"]
        })
    }
    fn needs_confirmation(&self, _: &Value) -> bool { true }
    async fn call(&self, args: Value) -> Result<String> {
        let a: Args = serde_json::from_value(args).context("invalid tool arguments")?;
        let timeout = Duration::from_secs(a.timeout_secs.unwrap_or(60));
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

        #[cfg(unix)]
        let group = child.id().map(|id| id as i32);
        let stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        // Leave headroom under the output ceiling for the notes and exit code.
        const OUT_CAP: usize = MAX_OUTPUT - 4096;
        const ERR_CAP: usize = 4096;
        let collect = async {
            tokio::join!(capture(stdout, OUT_CAP), capture(stderr, ERR_CAP), child.wait())
        };

        let ((stdout, out_total), (stderr, err_total), status) =
            match tokio::time::timeout(timeout, collect).await {
                Ok(res) => res,
                Err(_) => {
                    #[cfg(unix)]
                    if let Some(pgid) = group {
                        unsafe { libc::killpg(pgid, libc::SIGKILL) };
                    }
                    #[cfg(windows)]
                    {
                        let _ = child.kill().await;
                    }
                    return Ok(format!("command timed out after {}s and was killed", timeout.as_secs()));
                }
            };

        let mut out = String::new();
        if !stdout.trim().is_empty() {
            out.push_str(&stdout);
            out.push_str(&note_if_clipped("stdout", stdout.len(), out_total));
        }
        if !stderr.trim().is_empty() {
            out.push_str("\n[stderr]\n");
            out.push_str(&stderr);
            out.push_str(&note_if_clipped("stderr", stderr.len(), err_total));
        }
        let code = status.map(|s| s.code().unwrap_or(-1)).unwrap_or(-1);
        out.push_str(&format!("\n[exit code {code}]"));
        Ok(out)
    }
}
