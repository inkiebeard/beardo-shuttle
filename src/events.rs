//! What the core reports while it works. The agent and the Ollama client
//! send these instead of printing, so the front end (the terminal today)
//! decides how a turn is presented.

use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

pub enum Event {
    /// A request has gone to the model; nothing has come back yet.
    Request,
    /// A piece of the model's reasoning.
    Thinking(String),
    /// A piece of the reply text.
    Token(String),
    /// The model finished this response. Tool calls, if it made any, are
    /// reported next.
    ResponseEnd,
    /// The model called a tool. `confirm` means approval will be asked for.
    /// `preview` is what the call is about to do, when the tool can say: a
    /// diff for an edit, a warning for a read outside the working directory.
    ToolCall { name: String, args: Value, confirm: bool, preview: Option<String> },
    /// Approval for the tool call just reported; answer on `reply`. Dropping
    /// it counts as a no.
    Confirm { tool: String, reply: oneshot::Sender<bool> },
    ToolFailed(String),
    /// What the work before the reply is doing right now, such as a model
    /// server starting or the prompt being read. Each replaces the last; shown while waiting.
    Status(String),
    /// How far a long job such as a model download has got: what it is
    /// doing, and the share done when that is known. Each replaces the last.
    Progress {
        text: String,
        /// Only the window draws it, as a bar.
        #[cfg_attr(not(feature = "gui"), allow(dead_code))]
        fraction: Option<f32>,
    },
    /// Something the user should know that is not part of the reply.
    Notice(String),
}

pub type Events = mpsc::UnboundedSender<Event>;
