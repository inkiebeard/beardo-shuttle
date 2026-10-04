//! What the agent needs from a model provider. `ollama::Client` talks to an
//! Ollama server; `local::Local` (built with `--features local`) runs GGUF
//! models inside this process.

use crate::config::Config;
use crate::events::Events;
use crate::ollama::{ChatOptions, Client, Message, ModelCard, ModelDetails, RunningModel};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;
use std::time::Duration;

#[async_trait]
pub trait Backend: Send + Sync {
    async fn list_models(&self) -> Result<Vec<String>>;

    /// Full details for one model; errors if it does not exist.
    async fn show(&self, model: &str) -> Result<ModelCard>;

    /// Models resident right now, with their loaded context windows.
    async fn running(&self) -> Result<Vec<RunningModel>>;

    /// Stream a chat completion, reporting thinking and reply text through
    /// `events` as they arrive. Returns the fully assembled assistant message.
    async fn chat_stream(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[Value],
        opts: ChatOptions,
        events: &Events,
    ) -> Result<Message>;

    /// Every available model with its details, fetched concurrently.
    async fn list_cards(&self) -> Result<Vec<ModelCard>> {
        let names = self.list_models().await?;
        let cards = futures_util::future::join_all(names.iter().map(|n| self.show(n))).await;
        Ok(names
            .into_iter()
            .zip(cards)
            .map(|(name, card)| {
                card.unwrap_or_else(|_| ModelCard {
                    name,
                    capabilities: vec![],
                    details: ModelDetails::default(),
                    model_info: Default::default(),
                    parameters: String::new(),
                })
            })
            .collect())
    }
}

/// The backend a config asks for.
pub fn make(config: &Config) -> Result<Box<dyn Backend>> {
    match config.backend.as_str() {
        "ollama" => Ok(Box::new(Client::new(&config.host, Duration::from_secs(config.idle_timeout_secs)))),
        #[cfg(feature = "local")]
        "local" => Ok(Box::new(crate::local::Local::new(config))),
        #[cfg(not(feature = "local"))]
        "local" => anyhow::bail!(
            "this build has no in-process models; reinstall with `cargo install --path . --features local`"
        ),
        other => anyhow::bail!("unknown backend `{other}` (expected `ollama` or `local`)"),
    }
}
