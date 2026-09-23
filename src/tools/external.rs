use super::{truncate, Tool};
use crate::config::ExternalTool as Spec;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::Value;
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
            .spawn()
            .with_context(|| format!("spawning {}", self.spec.command))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(args.to_string().as_bytes()).await?;
        }
        let output = child.wait_with_output().await?;
        let mut out = String::from_utf8_lossy(&output.stdout).to_string();
        if !output.status.success() {
            out.push_str(&format!(
                "\n[exit code {}]\n{}",
                output.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(truncate(out, 24_000))
    }
}
