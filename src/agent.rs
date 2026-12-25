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
    /// What the model can do (tools, vision, ...), as last found out:
    /// (model, capabilities). Asking costs an Ollama request or a read of
    /// the GGUF's header, and the answer doesn't change between turns.
    capabilities: std::sync::Mutex<Option<(String, Vec<String>)>>,
}

impl Agent {
    pub fn new(client: Box<dyn Backend>, registry: Registry, config: Config, events: Events) -> Self {
        Self { client, registry, config, events, no_tools_noted: Default::default(), capabilities: Default::default() }
    }

    /// Switch to another backend, forgetting what the old one said.
    pub fn set_client(&mut self, client: Box<dyn Backend>) {
        self.client = client;
        self.forget_models();
    }

    /// Ask the backend afresh next turn, as after a pull that may have
    /// replaced a model under the same name.
    pub fn forget_models(&self) {
        *self.capabilities.lock().unwrap() = None;
    }

    /// Whether `model` has `capability` (`tools`, `vision`); None when the
    /// backend can't say.
    async fn has(&self, model: &str, capability: &str) -> Option<bool> {
        let cached = self.capabilities.lock().unwrap().as_ref().filter(|(m, _)| m == model).map(|(_, c)| c.clone());
        let caps = match cached {
            Some(caps) => caps,
            None => {
                let caps = self.client.show(model).await.ok()?.capabilities;
                *self.capabilities.lock().unwrap() = Some((model.to_string(), caps.clone()));
                caps
            }
        };
        Some(caps.iter().any(|c| c == capability))
    }

    /// Whether `model` takes tools; None when the backend can't say.
    async fn supports_tools(&self, model: &str) -> Option<bool> {
        self.has(model, "tools").await
    }

    /// Whether `model` reads images; None when the backend can't say, in
    /// which case images are sent and the backend decides.
    pub async fn supports_vision(&self, model: &str) -> Option<bool> {
        self.has(model, "vision").await
    }

    /// Tool definitions to send: none for a model that cannot take them, which
    /// Ollama would reject outright. If the backend cannot say, assume it can.
    async fn tool_defs(&self) -> Vec<serde_json::Value> {
        let defs = self.registry.definitions();
        if defs.is_empty() {
            return defs;
        }
        let model = &self.config.model;
        match self.supports_tools(model).await {
            Some(false) => {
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
    /// `images` go with the prompt; a model that can't read them gets the
    /// text alone, and the user is told which models could.
    pub async fn turn(&self, session: &mut Session, input: &str, images: Vec<String>) -> Result<()> {
        let attached = !images.is_empty();
        session.push_user(input, images);
        // Images earlier in the history are left out too when the model
        // can't read them, but only this turn's are worth a notice.
        let blind = session.messages.iter().any(|m| !m.images.is_empty())
            && self.supports_vision(&self.config.model).await == Some(false);
        if blind && attached {
            let model = &self.config.model;
            let alternatives = crate::images::vision_models(&*self.client).await;
            self.notice(&format!(
                "[{}; sending the text without the image]",
                crate::images::no_vision_advice(model, &alternatives)
            ));
        }
        let defs = self.tool_defs().await;
        // Tool schemas ride along with every request, so they count too.
        let budget = self.config.context_tokens.saturating_sub(estimate_json_tokens(&defs));

        for _ in 0..self.config.max_tool_rounds {
            let mut window = session.window(budget);
            if blind {
                for m in &mut window {
                    m.images.clear();
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::{ModelCard, ModelDetails, RunningModel};
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// A backend whose only model, `tooled`, takes tools; counts `show`s.
    struct Counting(Arc<AtomicUsize>);

    #[async_trait]
    impl Backend for Counting {
        async fn list_models(&self) -> Result<Vec<String>> {
            Ok(vec![])
        }
        async fn show(&self, model: &str) -> Result<ModelCard> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let capabilities = if model == "tooled" { vec!["tools".to_string()] } else { vec![] };
            Ok(ModelCard { name: model.into(), capabilities, details: ModelDetails::default(), model_info: Default::default(), parameters: String::new() })
        }
        async fn running(&self) -> Result<Vec<RunningModel>> {
            Ok(vec![])
        }
        async fn chat_stream(&self, _: &str, _: &[Message], _: &[serde_json::Value], _: ChatOptions, _: &Events) -> Result<Message> {
            bail!("not used")
        }
        async fn pull(&self, _: &str, _: bool, _: &Events) -> Result<()> {
            Ok(())
        }
        async fn remove(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    /// A backend whose model `seeing` reads images; it records the
    /// messages of every chat and replies "ok".
    #[derive(Default)]
    struct Recording(Arc<Mutex<Vec<Vec<Message>>>>);

    #[async_trait]
    impl Backend for Recording {
        async fn list_models(&self) -> Result<Vec<String>> {
            Ok(vec!["seeing".into(), "blind".into()])
        }
        async fn show(&self, model: &str) -> Result<ModelCard> {
            let capabilities = if model == "seeing" { vec!["vision".to_string()] } else { vec![] };
            Ok(ModelCard { name: model.into(), capabilities, details: ModelDetails::default(), model_info: Default::default(), parameters: String::new() })
        }
        async fn running(&self) -> Result<Vec<RunningModel>> {
            Ok(vec![])
        }
        async fn chat_stream(&self, _: &str, messages: &[Message], _: &[serde_json::Value], _: ChatOptions, _: &Events) -> Result<Message> {
            self.0.lock().unwrap().push(messages.to_vec());
            Ok(Message::new(Role::Assistant, "ok"))
        }
        async fn pull(&self, _: &str, _: bool, _: &Events) -> Result<()> {
            Ok(())
        }
        async fn remove(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    /// One turn with an image on `model`: what reached the backend, and the
    /// notices shown.
    async fn turn_with_image(model: &str) -> (Vec<Message>, Vec<String>, Session) {
        let sent = Arc::new(Mutex::new(vec![]));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let config = Config { model: model.into(), ..Config::default() };
        let agent = Agent::new(Box::new(Recording(sent.clone())), Registry { tools: vec![] }, config, tx);
        let mut session = Session::new(&format!("vision-{model}"), model, "sys");
        agent.turn(&mut session, "what's this?", vec!["aW1n".into()]).await.unwrap();
        let mut notices = vec![];
        while let Ok(e) = rx.try_recv() {
            if let Event::Notice(n) = e {
                notices.push(n);
            }
        }
        let request = sent.lock().unwrap().pop().unwrap();
        (request, notices, session)
    }

    #[tokio::test]
    async fn images_reach_a_model_that_reads_them() {
        let (request, notices, _) = turn_with_image("seeing").await;
        assert_eq!(request.last().unwrap().images, ["aW1n"]);
        assert!(notices.is_empty());
    }

    #[tokio::test]
    async fn a_blind_model_gets_the_text_and_the_user_is_pointed_to_one_that_sees() {
        let (request, notices, session) = turn_with_image("blind").await;
        let prompt = request.last().unwrap();
        assert_eq!(prompt.content, "what's this?");
        assert!(prompt.images.is_empty());
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("blind can't read images") && notices[0].contains("/model seeing"), "{}", notices[0]);
        // The history keeps the image, for a retry on a model that can.
        assert_eq!(session.messages[1].images, ["aW1n"]);
    }

    #[tokio::test]
    async fn asks_whether_a_model_takes_tools_once_per_model_and_backend() {
        let shows = Arc::new(AtomicUsize::new(0));
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut agent = Agent::new(Box::new(Counting(shows.clone())), Registry { tools: vec![] }, Config::default(), tx);
        for _ in 0..3 {
            assert_eq!(agent.supports_tools("tooled").await, Some(true));
        }
        assert_eq!(shows.load(Ordering::SeqCst), 1);
        assert_eq!(agent.supports_tools("plain").await, Some(false));
        assert_eq!(agent.supports_tools("plain").await, Some(false));
        assert_eq!(shows.load(Ordering::SeqCst), 2);
        agent.forget_models();
        agent.supports_tools("plain").await;
        assert_eq!(shows.load(Ordering::SeqCst), 3);
        agent.set_client(Box::new(Counting(shows.clone())));
        agent.supports_tools("plain").await;
        assert_eq!(shows.load(Ordering::SeqCst), 4);
    }
}
