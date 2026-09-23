use super::{capture, truncate, Captured, Tool, MAX_OUTPUT};
use crate::config::ExternalTool as Spec;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Wraps a config-declared executable as a tool. Arguments are passed as JSON
/// on stdin, stdout comes back as the result.
pub struct ExternalTool { spec: Spec }

impl ExternalTool {
    pub fn new(spec: Spec) -> Self { Self { spec } }
}

#[async_trait]
impl Tool for ExternalTool {
    fn name(&self) -> &str { &self.spec.name }
    fn description(&self) -> &str { &self.spec.description }
    fn parameters(&self) -> Value { self.spec.parameters.clone() }
    fn needs_confirmation(&self, _: &Value) -> bool { self.spec.confirm }
    async fn call(&self, args: Value) -> Result<String> {
        let mut child = tokio::process::Command::new(&self.spec.command)
            .args(&self.spec.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("spawning {}", self.spec.command))?;

        let out = Arc::new(Mutex::new(Captured::default()));
        let err = Arc::new(Mutex::new(Captured::default()));
        let stdout = child.stdout.take().expect("piped");
        let stderr = child.stderr.take().expect("piped");
        let stdin = child.stdin.take();
        let input = args.to_string();
        let run = async {
            // A tool that ignores stdin may exit before reading it; that is
            // not an error, so a broken pipe here is ignored.
            let feed = async {
                if let Some(mut stdin) = stdin {
                    let _ = stdin.write_all(input.as_bytes()).await;
                }
            };
            tokio::join!(
                feed,
                capture(stdout, MAX_OUTPUT, out.clone()),
                capture(stderr, 4096, err.clone()),
                child.wait()
            )
            .3
        };
        let timeout = Duration::from_secs(self.spec.timeout_secs);
        let status = match tokio::time::timeout(timeout, run).await {
            Ok(status) => status?,
            Err(_) => {
                let _ = child.kill().await;
                anyhow::bail!("{} timed out after {}s and was killed", self.spec.name, timeout.as_secs());
            }
        };

        let (out, err) = (out.lock().unwrap(), err.lock().unwrap());
        let mut text = out.text();
        text.push_str(&out.clip_note("stdout"));
        if !status.success() {
            text.push_str(&format!("\n[exit code {}]\n{}", status.code().unwrap_or(-1), err.text()));
        }
        Ok(truncate(text, MAX_OUTPUT))
    }
}
