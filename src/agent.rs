use crate::config::Config;
use crate::events::{Event, Events};
use crate::backend::Backend;
use crate::ollama::{ChatOptions, Message, Role};
use crate::session::Session;
use crate::tools::Registry;
use anyhow::{bail, Result};
use tokio::sync::oneshot;

pub struct Agent {
    pub client: Box<dyn Backend>,
    pub registry: Registry,
    pub config: Config,
    /// Everything the agent has to show goes out here; it never prints.
    pub events: Events,
    /// The model last reported as having no tool support, so the notice is
    /// shown once rather than every turn.
    no_tools_noted: std::sync::Mutex<Option<String>>,
}

impl Agent {
    pub fn new(client: Box<dyn Backend>, registry: Registry, config: Config, events: Events) -> Self {
        Self { client, registry, config, events, no_tools_noted: Default::default() }
    }

    /// Tool definitions to send: none for a model that cannot take them, which
    /// Ollama would reject outright. If the backend cannot say, assume it can.
    async fn tool_defs(&self) -> Vec<serde_json::Value> {
        let defs = self.registry.definitions();
        if defs.is_empty() {
            return defs;
        }
        let model = &self.config.model;
        match self.client.show(model).await {
            Ok(card) if !card.supports_tools() => {
                let mut noted = self.no_tools_noted.lock().unwrap();
                if noted.as_deref() != Some(model) {
                    *noted = Some(model.clone());
                    self.notice(&format!("[{model} does not support tools; chatting without them]"));
                }
                vec![]
            }
            _ => defs,
        }
    }

    /// Run one user turn to completion: call the model, execute any tool
    /// calls it makes, feed results back, repeat until it answers in prose.
    pub async fn turn(&self, session: &mut Session, input: &str) -> Result<()> {
        session.push_user(input);
        let defs = self.tool_defs().await;
        // Tool schemas ride along with every request, so they count too.
        let budget = self.config.context_tokens.saturating_sub(estimate_json_tokens(&defs));

        for _ in 0..self.config.max_tool_rounds {
            let window = session.window(budget);
            let mut reply = self.chat(&window, &defs, self.opts()).await?;
            let only_thinking = reply.content.is_empty()
                && reply.tool_calls.is_empty()
                && reply.thinking.as_deref().is_some_and(|t| !t.is_empty());
            if only_thinking && self.config.think != Some(false) {
                self.notice("[model produced only thinking; retrying with thinking off]");
                let opts = ChatOptions { think: Some(false), ..self.opts() };
                reply = self.chat(&window, &defs, opts).await?;
            }

            if reply.tool_calls.is_empty() {
                session.push(reply);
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
        self.notice(&format!("[stopped after {} tool rounds]", self.config.max_tool_rounds));
        Ok(())
    }

    fn opts(&self) -> ChatOptions {
        ChatOptions {
            think: self.config.think,
            options: self.config.options_json(),
        }
    }

    async fn chat(&self, messages: &[Message], tools: &[serde_json::Value], opts: ChatOptions) -> Result<Message> {
        self.client.chat_stream(&self.config.model, messages, tools, opts, &self.events).await
    }

    async fn execute(&self, name: &str, args: serde_json::Value) -> String {
        let Some(tool) = self.registry.get(name) else {
            return format!("error: unknown tool `{name}`");
        };
        let confirm = tool.needs_confirmation(&args) && !self.config.auto_approve;
        let preview = tool.preview(&args);
        let _ = self.events.send(Event::ToolCall { name: name.to_string(), args: args.clone(), confirm, preview });

        if confirm && !self.confirm(name).await {
            return "user declined to run this tool".into();
        }
        match tool.call(args).await {
            Ok(out) => out,
            Err(e) => {
                let _ = self.events.send(Event::ToolFailed(format!("{e:#}")));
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
        let opts = ChatOptions { think: Some(false), ..self.opts() };
        let reply = self.chat(&msgs, &[], opts).await?;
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

impl Agent {
    async fn confirm(&self, tool: &str) -> bool {
        let (reply, answer) = oneshot::channel();
        if self.events.send(Event::Confirm { tool: tool.to_string(), reply }).is_err() {
            return false;
        }
        answer.await.unwrap_or(false)
    }

    fn notice(&self, text: &str) {
        let _ = self.events.send(Event::Notice(text.to_string()));
    }
}
