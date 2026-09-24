use crate::config::Config;
use crate::ollama::{ChatOptions, Client, Message, Role};
use crate::session::Session;
use crate::tools::Registry;
use anyhow::{bail, Result};
use tokio::sync::{mpsc, oneshot};

/// A request for the user to approve a tool call: prompt text plus the
/// channel the answer comes back on. Handled by the UI event loop so the
/// answer can be read from the same stdin stream as queued prompts.
pub type ConfirmRequest = (String, oneshot::Sender<bool>);

pub struct Agent {
    pub client: Client,
    pub registry: Registry,
    pub config: Config,
    pub confirm_tx: mpsc::UnboundedSender<ConfirmRequest>,
}

impl Agent {
    /// Run one user turn to completion: call the model, execute any tool
    /// calls it makes, feed results back, repeat until it answers in prose.
    pub async fn turn(&self, session: &mut Session, input: &str) -> Result<()> {
        session.push_user(input);
        let defs = self.registry.definitions();
        // Tool schemas ride along with every request, so they count too.
        let budget = self.config.context_tokens.saturating_sub(estimate_json_tokens(&defs));

        for _ in 0..self.config.max_tool_rounds {
            let window = session.window(budget);
            let mut reply = self.chat(&window, &defs, self.opts()).await?;
            let only_thinking = reply.content.is_empty()
                && reply.tool_calls.is_empty()
                && reply.thinking.as_deref().is_some_and(|t| !t.is_empty());
            if only_thinking && self.config.think != Some(false) {
                eprintln!("{}", crate::ui::dim("[model produced only thinking; retrying with thinking off]"));
                let opts = ChatOptions { think: Some(false), ..self.opts() };
                reply = self.chat(&window, &defs, opts).await?;
            }

            if reply.tool_calls.is_empty() {
                session.push(reply);
                println!();
                session.save()?;
                return Ok(());
            }

            // Run every call before touching history, so a turn cancelled
            // mid-round never leaves tool calls without their results.
            let mut results = Vec::with_capacity(reply.tool_calls.len());
            for call in &reply.tool_calls {
                let name = &call.function.name;
                let result = self.execute(name, call.function.arguments.clone()).await;
                results.push(Message::tool_result(name, result));
            }
            session.push(reply);
            for r in results {
                session.push(r);
            }
            session.save()?;
        }
        eprintln!("\n{}", crate::ui::dim(&format!("[stopped after {} tool rounds]", self.config.max_tool_rounds)));
        Ok(())
    }

    fn opts(&self) -> ChatOptions {
        ChatOptions {
            think: self.config.think,
            show_thinking: self.config.show_thinking,
            options: self.config.options_json(),
            markdown: self.config.markdown.then_some(self.config.wrap_width),
        }
    }

    async fn chat(&self, messages: &[Message], tools: &[serde_json::Value], opts: ChatOptions) -> Result<Message> {
        self.client.chat_stream(&self.config.model, messages, tools, opts).await
    }

    async fn execute(&self, name: &str, args: serde_json::Value) -> String {
        let Some(tool) = self.registry.get(name) else {
            return format!("error: unknown tool `{name}`");
        };
        let confirm = tool.needs_confirmation(&args) && !self.config.auto_approve;
        // When asking for approval, show every argument in full on its own
        // line: a one-line summary can hide the part that matters.
        let shown = if confirm { describe_args(&args) } else { compact_args(&args) };
        eprintln!("\n{}", crate::ui::paint(crate::ui::TOOL, &format!("⚙ {name} {shown}")));

        if confirm && !self.confirm(name).await {
            return "user declined to run this tool".into();
        }
        match tool.call(args).await {
            Ok(out) => out,
            Err(e) => {
                eprintln!("{}", crate::ui::paint(crate::ui::ERR, &format!("  ✗ {e:#}")));
                format!("error: {e:#}")
            }
        }
    }

    /// Ask the model to compress the session history into a summary.
    pub async fn compact(&self, session: &mut Session) -> Result<()> {
        let instruction = Message::new(
            Role::User,
            "Summarise our conversation so far in a compact form that preserves every fact, \
             file path, decision and open question needed to continue. Reply with only the summary.",
        );
        // Summarise what fits in the window; sending more would only have
        // Ollama silently cut the front of the prompt, system turn included.
        let budget = self.config.context_tokens.saturating_sub(Session::estimate_tokens(&instruction));
        let mut msgs = session.window(budget);
        msgs.push(instruction);
        let opts = ChatOptions { think: Some(false), show_thinking: false, ..self.opts() };
        let reply = self.chat(&msgs, &[], opts).await?;
        println!();
        if reply.content.trim().is_empty() {
            bail!("model returned an empty summary; history left unchanged");
        }
        session.replace_history_with_summary(&reply.content);
        session.save()
    }
}

fn estimate_json_tokens(v: &[serde_json::Value]) -> usize {
    serde_json::to_string(v).map_or(0, |s| s.len() / 4)
}

fn compact_args(args: &serde_json::Value) -> String {
    let s = args.to_string();
    if s.len() > 160 { format!("{}…", &s[..s.floor_char_boundary(160)]) } else { s }
}

/// One `key: value` line per argument, strings unquoted. Very long values
/// are clipped but say how much was left out.
fn describe_args(args: &serde_json::Value) -> String {
    const MAX: usize = 2000;
    let Some(obj) = args.as_object() else { return args.to_string() };
    let mut out = String::new();
    for (k, v) in obj {
        let text = match v {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let shown = if text.len() > MAX {
            let cut = text.floor_char_boundary(MAX);
            format!("{}… [{} more bytes]", &text[..cut], text.len() - cut)
        } else {
            text
        };
        out.push_str(&format!("\n  {k}: {}", shown.replace('\n', "\n    ")));
    }
    out
}

impl Agent {
    async fn confirm(&self, tool: &str) -> bool {
        let (tx, rx) = oneshot::channel();
        if self.confirm_tx.send((format!("  run {tool}? [y/N] "), tx)).is_err() {
            return false;
        }
        rx.await.unwrap_or(false)
    }
}
