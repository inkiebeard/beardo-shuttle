mod agent;
mod config;
mod ollama;
mod session;
mod tools;
mod ui;

use agent::{Agent, ConfirmRequest};
use anyhow::Result;
use clap::{Parser, Subcommand};
use config::Config;
use ollama::{same_model, Client};
use session::Session;
use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tools::Registry;
#[derive(Parser)]
#[command(name = "shuttle", version, about = "Terminal <-> Ollama shuttle with tools and memory")]
struct Cli {
    /// Session name to resume or create
    #[arg(short, long, default_value = "default")]
    session: String,
    /// Override the model from config
    #[arg(short, long)]
    model: Option<String>,
    /// Override the Ollama host
    #[arg(long)]
    host: Option<String>,
    /// Auto-approve shell and write tools (no confirmation prompts)
    #[arg(short = 'y', long)]
    yes: bool,
    /// Disable all tools (plain chat)
    #[arg(long)]
    no_tools: bool,
    /// Show the model's thinking as it streams
    #[arg(short = 't', long)]
    show_thinking: bool,
    /// Disable the model's thinking phase entirely (faster, less reasoning)
    #[arg(long)]
    no_think: bool,
    /// One-shot prompt; omit for interactive REPL. Use "-" to read from stdin.
    prompt: Vec<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// List saved sessions
    Sessions,
    /// Delete a saved session
    Forget { name: String },
    /// List models available on the Ollama host
    Models,
    /// Write a default config file
    Init,
    /// Invoke one tool directly with JSON arguments, for testing
    Tool { name: String, args: Option<String> },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut config = Config::load()?;
    if let Some(m) = &cli.model { config.model = m.clone(); }
    if let Some(h) = cli.host { config.host = h; }
    if cli.yes { config.auto_approve = true; }
    if cli.show_thinking { config.show_thinking = true; }
    if cli.no_think { config.think = Some(false); }

    if let Some(cmd) = cli.cmd {
        return run_cmd(cmd, &config).await;
    }

    let mut registry = Registry::builtin(std::env::current_dir()?);
    for spec in config.tools.clone() {
        registry.register(Box::new(tools::external::ExternalTool::new(spec)));
    }
    if cli.no_tools {
        registry = Registry { tools: vec![] };
    }

    let mut session = Session::load_or_new(&cli.session, &config.model, &config.system_prompt)?;
    session.refresh_system(&config.system_prompt);

    let client = Client::new(&config.host, std::time::Duration::from_secs(config.idle_timeout_secs));
    // An explicit -m wins; otherwise the session resumes on the model it was
    // last used with, falling back to the config default.
    match &cli.model {
        Some(model) => session.model = model.clone(),
        None if !same_model(&session.model, &config.model) => {
            config.model = resolve_session_model(&client, &session.model, &config.model).await;
            session.model = config.model.clone();
        }
        None => {}
    }

    let (confirm_tx, confirm_rx) = mpsc::unbounded_channel();
    let agent = Agent { client, registry, config: config.clone(), confirm_tx };

    let one_shot = if cli.prompt.is_empty() {
        None
    } else if cli.prompt == ["-"] {
        Some(std::io::read_to_string(std::io::stdin())?)
    } else {
        Some(cli.prompt.join(" "))
    };

    let mut ui = Repl { agent, session, lines: ui::spawn_stdin_reader(), confirm_rx, queue: VecDeque::new(), stdin_closed: false, context_checked: false };
    let result = match one_shot {
        Some(prompt) => ui.run_turn(&prompt).await.map(|_| ()),
        None => ui.run().await,
    };
    // Persist even when nothing was said, so the chosen model is remembered.
    ui.session.save()?;
    ui::set_input_mode(ui::InputMode::Cooked);
    result
}

async fn run_cmd(cmd: Cmd, config: &Config) -> Result<()> {
    match cmd {
        Cmd::Sessions => {
            for (name, updated) in Session::list()? {
                println!("{name:<24} {}", updated.format("%Y-%m-%d %H:%M"));
            }
        }
        Cmd::Forget { name } => {
            Session::delete(&name)?;
            println!("forgot session `{name}`");
        }
        Cmd::Models => {
            let client = Client::new(&config.host, Duration::from_secs(config.idle_timeout_secs));
            print_model_list(&client, &config.model).await?
        }
        Cmd::Tool { name, args } => {
            let args: serde_json::Value = match args {
                Some(raw) => serde_json::from_str(&raw)?,
                None => serde_json::json!({}),
            };
            let mut registry = Registry::builtin(std::env::current_dir()?);
            for spec in config.tools.clone() {
                registry.register(Box::new(tools::external::ExternalTool::new(spec)));
            }
            let tool = registry.get(&name).ok_or_else(|| anyhow::anyhow!("unknown tool `{name}`"))?;
            println!("{}", tool.call(args).await?);
        }
        Cmd::Init => {
            let path = Config::write_default()?;
            println!("wrote {}", path.display());
        }
    }
    Ok(())
}

/// Run `fut` unless Ctrl-C arrives first. Once the REPL has installed its
/// Ctrl-C handler the default "kill the process" no longer applies, so any
/// slow call made outside a turn must be raced against it explicitly.
async fn cancellable<T>(fut: impl std::future::Future<Output = T>) -> Option<T> {
    tokio::select! {
        v = fut => Some(v),
        _ = tokio::signal::ctrl_c() => {
            eprintln!("\n{}", ui::dim("[cancelled]"));
            None
        }
    }
}

const HELP: &str = "\
/help              this message
/clear             wipe this session's history
/compact           summarise history into one turn to free context
/model             show the current model's card
/model --list      list installed models and their capabilities
/model <name>      switch model
/tools             list registered tools
/thinking          toggle display of the model's thinking
/think on|off      enable/disable the model's thinking phase
/sessions          list saved sessions
/quit              exit";

struct Repl {
    agent: Agent,
    session: Session,
    lines: mpsc::UnboundedReceiver<String>,
    confirm_rx: mpsc::UnboundedReceiver<ConfirmRequest>,
    /// Prompts typed while a turn was running; served in order afterwards.
    queue: VecDeque<String>,
    stdin_closed: bool,
    context_checked: bool,
}

enum Flow { Continue, Quit }

impl Repl {
    async fn run(&mut self) -> Result<()> {
        eprintln!(
            "shuttle · {} · session `{}` · {} msgs · /help for commands",
            self.agent.config.model,
            self.session.name,
            self.session.messages.len().saturating_sub(1)
        );
        loop {
            let input = match self.queue.pop_front() {
                Some(l) => { println!("{}{l}{}", ui::prompt_prefix(), ui::RESET); l }
                None => match self.read_idle().await { Some(l) => l, None => break },
            };
            let input = input.trim().to_string();
            if input.is_empty() { continue; }

            if let Some(cmd) = input.strip_prefix('/') {
                if let Flow::Quit = self.command(cmd).await? { break; }
                continue;
            }
            match self.run_turn(&input).await {
                Ok(Flow::Quit) => break,
                Ok(Flow::Continue) => {}
                Err(e) => eprintln!("\n{} {e:#}", ui::paint(ui::ERR, "error:")),
            }
        }
        Ok(())
    }

    /// Prompt and wait for a line while nothing else is running.
    async fn read_idle(&mut self) -> Option<String> {
        if self.stdin_closed {
            return None;
        }
        ui::set_input_mode(ui::InputMode::Cooked);
        print!("{}", ui::prompt_prefix());
        use std::io::Write;
        std::io::stdout().flush().ok();
        let line = tokio::select! {
            line = self.lines.recv() => line,
            _ = tokio::signal::ctrl_c() => { println!(); None }
        };
        print!("{}", ui::RESET);
        std::io::stdout().flush().ok();
        line
    }

    /// Drive one model turn while still servicing stdin: lines typed during
    /// the turn answer a pending tool confirmation if there is one, otherwise
    /// they're queued. Ctrl-C cancels the turn.
    async fn run_turn(&mut self, input: &str) -> Result<Flow> {
        ui::set_input_mode(ui::InputMode::Streaming);
        let turn = self.agent.turn(&mut self.session, input);
        tokio::pin!(turn);
        let mut pending: Option<oneshot::Sender<bool>> = None;
        loop {
            tokio::select! {
                res = &mut turn => {
                    res?;
                    if !self.context_checked {
                        self.context_checked = true;
                        warn_if_context_overruns(&self.agent).await;
                    }
                    return Ok(Flow::Continue);
                }
                Some((prompt, tx)) = self.confirm_rx.recv() => {
                    let queued_answer = self.queue.front().and_then(|l| parse_yes_no(l));
                    if let Some(answer) = queued_answer {
                        self.queue.pop_front();
                        let _ = tx.send(answer);
                    } else if self.stdin_closed {
                        let _ = tx.send(false);
                    } else {
                        ui::set_input_mode(ui::InputMode::Cooked);
                        eprint!("{prompt}");
                        pending = Some(tx);
                    }
                }
                line = self.lines.recv(), if !self.stdin_closed => match line {
                    None => {
                        self.stdin_closed = true;
                        if let Some(tx) = pending.take() { let _ = tx.send(false); }
                    }
                    Some(l) => match pending.take() {
                        Some(tx) => {
                            let _ = tx.send(parse_yes_no(&l).unwrap_or(false));
                            ui::set_input_mode(ui::InputMode::Streaming);
                        }
                        None if !l.trim().is_empty() => {
                            eprintln!("\n{}", ui::paint(ui::QUEUED, &format!("⏳ queued: {}", l.trim())));
                            self.queue.push_back(l);
                        }
                        None => {}
                    },
                },
                _ = tokio::signal::ctrl_c() => {
                    eprintln!("\n{}", ui::dim("[cancelled]"));
                    return Ok(Flow::Continue);
                }
            }
        }
    }

    async fn command(&mut self, cmd: &str) -> Result<Flow> {
        let agent = &mut self.agent;
        let session = &mut self.session;
        let mut parts = cmd.splitn(2, ' ');
        match (parts.next().unwrap_or(""), parts.next()) {
            ("quit" | "exit" | "q", _) => return Ok(Flow::Quit),
            ("help", _) => println!("{HELP}"),
            ("clear", _) => { session.clear(); session.save()?; println!("cleared"); }
            ("compact", _) => {
                if let Some(res) = cancellable(agent.compact(session)).await {
                    res?;
                }
            }
            ("model", None) => {
                cancellable(print_model_card(&agent.client, &agent.config.model)).await.transpose()?;
            }
            ("model", Some(arg)) if matches!(arg.trim(), "--list" | "-l" | "list") => {
                cancellable(print_model_list(&agent.client, &agent.config.model)).await.transpose()?;
            }
            ("model", Some(name)) => {
                let name = name.trim().to_string();
                let Some(shown) = cancellable(agent.client.show(&name)).await else { return Ok(Flow::Continue) };
                match shown {
                    Ok(card) => {
                        if !card.supports_tools() && !agent.registry.names().is_empty() {
                            println!("{}", ui::dim("note: this model does not advertise tool support"));
                        }
                        agent.config.model = name.clone();
                        session.model = name.clone();
                        session.save()?;
                        // A different model loads with its own window.
                        self.context_checked = false;
                        println!("model: {name}");
                    }
                    Err(e) => println!("{} {e:#}", ui::paint(ui::ERR, "cannot switch:")),
                }
            }
            ("tools", _) => println!("{}", agent.registry.names().join("\n")),
            ("thinking", _) => {
                agent.config.show_thinking = !agent.config.show_thinking;
                println!("show thinking: {}", if agent.config.show_thinking { "on" } else { "off" });
            }
            ("think", Some("off")) => { agent.config.think = Some(false); println!("thinking disabled"); }
            ("think", Some("on")) => { agent.config.think = Some(true); println!("thinking enabled"); }
            ("think", _) => println!("thinking: {}", match agent.config.think { Some(false) => "off", Some(true) => "on", None => "model default" }),
            ("sessions", _) => for (n, t) in Session::list()? { println!("{n:<24} {}", t.format("%Y-%m-%d %H:%M")); },
            _ => println!("unknown command; /help"),
        }
        Ok(Flow::Continue)
    }
}

/// Use the model a session remembers, unless it has since been removed from
/// Ollama, in which case say so and fall back to the configured default.
/// If Ollama can't be reached at all, keep the remembered model rather than
/// forgetting it over what may be a momentary outage.
async fn resolve_session_model(client: &Client, remembered: &str, default: &str) -> String {
    match client.show(remembered).await {
        Ok(_) => remembered.to_string(),
        Err(_) if client.list_models().await.is_err() => remembered.to_string(),
        Err(_) => {
            eprintln!(
                "{}",
                ui::dim(&format!("session's model `{remembered}` is unavailable; using {default}"))
            );
            default.to_string()
        }
    }
}

async fn print_model_card(client: &Client, model: &str) -> Result<()> {
    let card = client.show(model).await?;
    let row = |k: &str, v: String| println!("  {}{k:<16}{} {v}", ui::GRAY, ui::RESET);
    println!("{}", ui::paint(ui::PROMPT, model));
    row("family", card.details.family.clone());
    row("parameters", card.details.parameter_size.clone());
    row("quantization", card.details.quantization_level.clone());
    row("format", card.details.format.clone());
    if let Some(max) = card.max_context() {
        row("max context", max.to_string());
    }
    let caps = card.notable_capabilities();
    row("capabilities", if caps.is_empty() { "-".into() } else { caps.join(", ") });
    let defaults = card.default_params();
    if !defaults.is_empty() {
        row("model defaults", defaults.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", "));
    }
    if let Some(rm) = client.running().await.ok().and_then(|r| r.into_iter().find(|r| same_model(&r.name, model))) {
        if let Some(ctx) = rm.context_length {
            row("loaded context", format!("{ctx} (resident now)"));
        }
    }
    Ok(())
}

async fn print_model_list(client: &Client, current: &str) -> Result<()> {
    for card in client.list_cards().await? {
        let marker = if same_model(&card.name, current) { ui::paint(ui::PROMPT, "*") } else { " ".into() };
        let caps = card.notable_capabilities();
        let caps = if caps.is_empty() { "-".to_string() } else { caps.join(", ") };
        println!(
            "{marker} {:<52} {:>7}  {}",
            card.name,
            card.details.parameter_size,
            ui::paint(ui::GRAY, &caps)
        );
    }
    Ok(())
}

/// Compare our history budget against the window Ollama actually loaded, and
/// say so once if we would overrun it.
async fn warn_if_context_overruns(agent: &Agent) {
    let Ok(running) = agent.client.running().await else { return };
    let Some(loaded) = running
        .into_iter()
        .find(|r| same_model(&r.name, &agent.config.model))
        .and_then(|r| r.context_length)
    else {
        return;
    };
    let budget = agent.config.context_tokens as u64;
    if budget <= loaded {
        return;
    }
    let remedy = match agent.config.requested_num_ctx() {
        Some(n) => format!("raise num_ctx (currently {n}) or lower context_tokens"),
        None => "set num_ctx under [options] in config, or lower context_tokens".to_string(),
    };
    eprintln!(
        "{}",
        ui::dim(&format!(
            "note: history budget is {budget} tokens but {} loaded a {loaded}-token window, \
             so Ollama will truncate. To fix, {remedy}.",
            agent.config.model
        ))
    );
}

fn parse_yes_no(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Some(true),
        "n" | "no" => Some(false),
        _ => None,
    }
}
