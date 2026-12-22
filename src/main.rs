mod agent;
mod aliases;
mod backend;
mod config;
mod events;
mod gguf;
#[cfg(feature = "gui")]
mod gui;
mod images;
mod interrupt;
mod llamacpp;
mod markdown;
mod ollama;
mod repeat;
mod serve;
mod servers;
mod session;
mod shell;
mod store;
mod tools;
mod tts;
mod ui;

use agent::Agent;
use anyhow::Result;
use clap::{Parser, Subcommand};
use config::{Config, Overrides};
use events::Event;
use session::Session;
use shell::{Outcome, Shell, Tone};
use std::collections::VecDeque;
use std::io::IsTerminal;
use tokio::sync::{mpsc, oneshot};
use tools::Registry;
#[derive(Parser)]
#[command(name = "shuttle", version, about = "Terminal <-> Ollama shuttle with tools and memory")]
struct Cli {
    /// Session name to resume or create [default: "default"; the window
    /// reopens the session it last had open]
    #[arg(short, long)]
    session: Option<String>,
    /// Override the model from config
    #[arg(short, long)]
    model: Option<String>,
    /// Where models run: `ollama` (default) or `llamacpp` (a llama-server
    /// that shuttle starts on a model from Ollama's store)
    #[arg(long)]
    backend: Option<String>,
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
    /// Open a window instead of using the terminal (needs a build with
    /// `--features gui`)
    #[arg(long)]
    gui: bool,
    /// One-shot prompt; omit for interactive REPL. Use "-" to read from stdin.
    prompt: Vec<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// List saved sessions
    Sessions,
    /// Rename a saved session
    Rename { old: String, new: String },
    /// Delete a saved session
    Forget { name: String },
    /// List models available on the Ollama host
    Models,
    /// List local servers such as ComfyUI, or start, stop or open one:
    /// `servers start comfyui`
    Servers { args: Vec<String> },
    /// Write a default config file
    Init,
    /// Invoke one tool directly with JSON arguments, for testing
    Tool { name: String, args: Option<String> },
    /// Serve a web page your other devices can use over Tailscale
    Serve {
        /// Port to listen on, on this machine only
        #[arg(long, default_value_t = 8717)]
        port: u16,
        /// Remove every passkey that can unlock the page, then exit
        #[arg(long)]
        forget_passkeys: bool,
        /// Start it now and whenever you log in, in this folder and with
        /// these options (macOS)
        #[arg(long)]
        at_login: bool,
        /// Stop starting it when you log in, and stop the one running
        #[arg(long, conflicts_with = "at_login")]
        not_at_login: bool,
        /// Keep the computer awake while it runs and is plugged in (macOS)
        #[arg(long)]
        stay_awake: bool,
    },
    /// Download a model, e.g. `qwen3:4b` or `hf.co/<user>/<repo>:<quant>`
    Pull { name: String },
    /// Read text aloud with Piper, as the window does (tts.* settings apply)
    #[cfg(feature = "gui")]
    Say {
        /// What to say; "-" reads stdin
        text: Vec<String>,
        /// List the voices Piper can use instead
        #[arg(long)]
        voices: bool,
    },
}

// The work is waiting on the model, processes and the network, so two
// workers are plenty; the default is one per CPU core, each with its own
// stack. The window needs this runtime to be multi-threaded (see gui::run).
#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<()> {
    let mut cli = Cli::parse();
    let mut base = Config::load()?;
    cli.model = cli.model.map(|m| aliases::resolve(&m));
    base.model = aliases::resolve(&base.model);
    if let Some(m) = &cli.model { base.model = m.clone(); }
    let cli_settings = launch_settings(&cli);
    let (config, _) = base.with_overrides(&cli_settings);

    let serve = match cli.cmd {
        Some(Cmd::Serve { forget_passkeys: true, .. }) => return serve::forget_passkeys(),
        Some(Cmd::Serve { not_at_login: true, .. }) => return serve::not_at_login(),
        Some(Cmd::Serve { port, at_login, stay_awake, .. }) => Some((port, at_login, stay_awake)),
        Some(cmd) => return run_cmd(cmd, &config).await,
        None => None,
    };
    if serve.is_some() && config.auto_approve {
        // Every turn turns it off anyway (see serve.rs); say so up front.
        anyhow::bail!("`shuttle serve` always asks before running tools; drop -y, or auto_approve from the config");
    }
    if let Some((port, true, _)) = serve {
        return serve::at_login(port);
    }

    interrupt::spawn_watcher();
    let name = match &cli.session {
        Some(name) => name.clone(),
        None if cli.gui => session::last_in_window().unwrap_or_else(|| "default".into()),
        // Its own, so it doesn't write over one open in a terminal here.
        None if serve.is_some() => "remote".into(),
        None => "default".into(),
    };
    let session = Session::load_or_new(&name, &config.model, &config.system_prompt)?;
    let (events_tx, events) = mpsc::unbounded_channel();
    let client = backend::make(&config)?;
    let agent = Agent::new(client, Registry { tools: vec![] }, config, events_tx);

    let one_shot = if cli.prompt.is_empty() {
        None
    } else if cli.prompt == ["-"] {
        Some(std::io::read_to_string(std::io::stdin())?)
    } else {
        Some(cli.prompt.join(" "))
    };

    if !cli.no_tools {
        for note in tools::mcp::start(&agent.config.mcp_servers).await {
            eprintln!("{}", ui::dim(&note));
        }
    }
    let mut shell = Shell::new(agent, session, base, cli_settings, cli.no_tools);
    for problem in shell.apply_settings()? {
        eprintln!("{}", ui::dim(&format!("ignoring session setting {problem}")));
    }
    // An explicit -m wins; otherwise the session resumes on the model it was
    // last used with, falling back to the config default.
    match &cli.model {
        Some(model) => {
            shell.session.model = model.clone();
            shell.agent.config.model = model.clone();
        }
        None => {
            if let Some(note) = shell.resolve_model().await {
                eprintln!("{}", ui::dim(&note));
            }
        }
    }

    if let Some((port, _, stay_awake)) = serve {
        let result = serve::run(shell, events, port, stay_awake).await;
        llamacpp::stop_all();
        if let Err(e) = result {
            eprintln!("Error: {e:?}");
            std::process::exit(1);
        }
        std::process::exit(0);
    }
    if cli.gui {
        #[cfg(feature = "gui")]
        return gui::run(shell, events);
        #[cfg(not(feature = "gui"))]
        anyhow::bail!("this build has no GUI; reinstall with `cargo install --path . --features gui`");
    }
    let mut ui = Repl {
        shell, lines: ui::spawn_stdin_reader(), events, view: ui::TerminalView::default(),
        queue: VecDeque::new(), stdin_closed: false,
    };
    let result = match one_shot {
        Some(prompt) => ui.run_turn(&prompt).await.map(|_| ()),
        None => ui.run().await,
    };
    // Persist even when nothing was said, so the chosen model is remembered.
    ui.shell.session.save()?;
    ui::set_input_mode(ui::InputMode::Cooked);
    // Exit here rather than returning, so nothing still running on the
    // runtime's threads can hold up `/quit`.
    llamacpp::stop_all();
    if let Err(e) = result {
        eprintln!("Error: {e:?}");
        std::process::exit(1);
    }
    use std::io::Write;
    let _ = std::io::stdout().flush();
    std::process::exit(0)
}

async fn run_cmd(cmd: Cmd, config: &Config) -> Result<()> {
    match cmd {
        Cmd::Sessions => {
            for (name, updated) in Session::list()? {
                println!("{name:<24} {}", updated.format("%Y-%m-%d %H:%M"));
            }
        }
        Cmd::Rename { old, new } => {
            Session::rename(&old, &new)?;
            println!("renamed session `{old}` to `{new}`");
        }
        Cmd::Forget { name } => {
            Session::delete(&name)?;
            println!("forgot session `{name}`");
        }
        Cmd::Models => {
            let client = backend::make(config)?;
            print_lines(&shell::model_list(&*client, &config.model).await?)
        }
        Cmd::Tool { name, args } => {
            let args: serde_json::Value = match args {
                Some(raw) => serde_json::from_str(&raw)?,
                None => serde_json::json!({}),
            };
            for note in tools::mcp::start(&config.mcp_servers).await {
                eprintln!("{}", ui::dim(&note));
            }
            let registry = shell::build_registry(config)?;
            let tool = registry.get(&name).ok_or_else(|| anyhow::anyhow!("unknown tool `{name}`"))?;
            let out = tool.call(args).await?;
            // Piped output is left exactly as the tool gave it.
            if std::io::stdout().is_terminal() {
                println!("{}", ui::visible(&out));
            } else {
                println!("{out}");
            }
        }
        // main runs it, since it needs a session.
        Cmd::Serve { .. } => unreachable!("handled in main"),
        Cmd::Pull { name } => {
            let client = backend::make(config)?;
            let (events, mut progress) = mpsc::unbounded_channel();
            let mut view = ui::TerminalView::default();
            match drive(client.pull(&name, &events), &mut progress, &mut view, config).await {
                Some(result) => {
                    result?;
                    println!("pulled {name}");
                }
                None => eprintln!("{}", ui::dim("pull stopped; run it again to resume")),
            }
        }
        Cmd::Servers { args } => print_lines(&servers::command(config, &args.join(" ")).await?),
        Cmd::Init => {
            let path = Config::write_default()?;
            println!("wrote {}", path.display());
        }
        #[cfg(feature = "gui")]
        Cmd::Say { text, voices } => {
            let piper = tts::find_piper(&config.tts.piper)?;
            if voices {
                println!("piper: {}", piper.display());
                let all = tts::voices(Some(&piper));
                let chosen = tts::find_voice(&config.tts.voice, &all).ok();
                for v in &all {
                    let mark = if chosen.as_ref() == Some(v) { "*" } else { " " };
                    let note = if v.single_char_phonemes { "" } else { "  (needs a newer Piper than the 2023 release)" };
                    println!("{mark} {:<36} {} Hz{note}", v.name, v.sample_rate);
                }
                return Ok(());
            }
            let text = if text == ["-"] { std::io::read_to_string(std::io::stdin())? } else { text.join(" ") };
            let speaker = tts::Speaker::new();
            speaker.speak(&text, &config.tts);
            let started = std::time::Instant::now();
            while speaker.is_speaking() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if let Some(e) = speaker.take_error() {
                anyhow::bail!("{e}");
            }
            eprintln!("{}", ui::dim(&format!("[spoke for {:.1}s]", started.elapsed().as_secs_f32())));
        }
    }
    Ok(())
}

/// Launch flags as settings, layered over the session's own so a flag wins
/// for this run without being saved into the session.
fn launch_settings(cli: &Cli) -> Overrides {
    let mut o = Overrides::new();
    if let Some(b) = &cli.backend { o.insert("backend".into(), b.clone().into()); }
    if let Some(h) = &cli.host { o.insert("host".into(), h.clone().into()); }
    if cli.yes { o.insert("auto_approve".into(), true.into()); }
    if cli.show_thinking { o.insert("show_thinking".into(), true.into()); }
    if cli.no_think { o.insert("think".into(), false.into()); }
    o
}

/// Run a core call that reports through events but never asks for approval,
/// drawing them as they arrive. Ctrl-C abandons it.
async fn drive<T>(
    fut: impl std::future::Future<Output = T>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    view: &mut ui::TerminalView,
    config: &Config,
) -> Option<T> {
    tokio::pin!(fut);
    let result = loop {
        tokio::select! {
            v = &mut fut => break Some(v),
            Some(event) = events.recv() => view.show(event, config),
            _ = tokio::signal::ctrl_c() => break None,
        }
    };
    // Events sent after the last poll; a cancelled call's are dropped.
    while let Ok(event) = events.try_recv() {
        if result.is_some() {
            view.show(event, config);
        }
    }
    view.end_response();
    if result.is_none() {
        eprintln!("\n{}", ui::dim("[cancelled]"));
    }
    result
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

/// Command output on the terminal.
fn print_lines(lines: &[(Tone, String)]) {
    for (tone, text) in lines {
        match tone {
            Tone::Normal => println!("{}", ui::visible(text)),
            Tone::Dim => println!("{}", ui::dim(text)),
            Tone::Accent => println!("{}", ui::paint(ui::PROMPT, text)),
            Tone::Error => println!("{}", ui::paint(ui::ERR, text)),
        }
    }
}

struct Repl {
    shell: Shell,
    lines: mpsc::UnboundedReceiver<String>,
    /// What the agent reports while it works, drawn by `view`.
    events: mpsc::UnboundedReceiver<Event>,
    view: ui::TerminalView,
    /// Prompts typed while a turn was running; served in order afterwards.
    queue: VecDeque<String>,
    stdin_closed: bool,
}

enum Flow { Continue, Quit }

impl Repl {
    async fn run(&mut self) -> Result<()> {
        eprintln!(
            "shuttle · {} · session `{}` · {} msgs · /help for commands",
            aliases::Aliases::load().unwrap_or_default().label(&self.shell.agent.config.model),
            self.shell.session.name,
            self.shell.session.messages.len().saturating_sub(1)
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
        // The turn borrows the shell; scope it so the shell is free once
        // the turn is over.
        let result = {
            let shell = &mut self.shell;
            let images = std::mem::take(&mut shell.attachments);
            let turn = shell.agent.turn(&mut shell.session, input, images);
            tokio::pin!(turn);
            let mut pending: Option<oneshot::Sender<bool>> = None;
            let result = loop {
                tokio::select! {
                    res = &mut turn => break Some(res),
                    Some(event) = self.events.recv() => match event {
                        Event::Confirm { tool, reply } => {
                            let queued_answer = self.queue.front().and_then(|l| parse_yes_no(l));
                            if let Some(answer) = queued_answer {
                                self.queue.pop_front();
                                let _ = reply.send(answer);
                            } else if self.stdin_closed {
                                let _ = reply.send(false);
                            } else {
                                ui::set_input_mode(ui::InputMode::Cooked);
                                eprint!("  run {tool}? [y/N] ");
                                pending = Some(reply);
                            }
                        }
                        other => self.view.show(other, &shell.agent.config),
                    },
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
                    _ = tokio::signal::ctrl_c() => break None,
                }
            };
            // Events sent after the last poll; a cancelled turn's are dropped.
            while let Ok(event) = self.events.try_recv() {
                if result.is_some() {
                    self.view.show(event, &shell.agent.config);
                }
            }
            result
        };
        self.view.end_response();
        match result {
            Some(res) => {
                res?;
                println!();
                if let Some(warning) = self.shell.context_warning().await {
                    eprintln!("{}", ui::dim(&warning));
                }
            }
            None => eprintln!("\n{}", ui::dim("[cancelled]")),
        }
        Ok(Flow::Continue)
    }

    async fn command(&mut self, cmd: &str) -> Result<Flow> {
        let Some(outcome) = cancellable(self.shell.command(cmd)).await else { return Ok(Flow::Continue) };
        match outcome {
            Outcome::Quit => return Ok(Flow::Quit),
            Outcome::Show(lines) | Outcome::ModelsChanged(lines) | Outcome::ServersChanged(lines) => print_lines(&lines),
            Outcome::Cleared => println!("cleared"),
            Outcome::Opened(notes) => {
                print_lines(&notes);
                let session = &self.shell.session;
                println!("session `{}` · {} msgs", session.name, session.messages.len().saturating_sub(1));
            }
            Outcome::Compact => {
                let shell = &mut self.shell;
                let compact = shell.agent.compact(&mut shell.session);
                if let Some(res) = drive(compact, &mut self.events, &mut self.view, &shell.agent.config).await {
                    res?;
                    println!();
                }
            }
            Outcome::Pull(name) => {
                let shell = &self.shell;
                let pull = shell::pull(&shell.agent, &name);
                match drive(pull, &mut self.events, &mut self.view, &shell.agent.config).await {
                    Some(Ok(lines)) => print_lines(&lines),
                    Some(Err(e)) => eprintln!("{} {e:#}", ui::paint(ui::ERR, "error:")),
                    None => eprintln!("{}", ui::dim("pull stopped; /pull it again to resume")),
                }
            }
            Outcome::Rewound { prompt, retry, notes } => {
                print_lines(&notes);
                if retry {
                    // Shown as if typed again, then sent.
                    println!("{}{}{}", ui::prompt_prefix(), ui::visible(&prompt), ui::RESET);
                    return self.run_turn(&prompt).await;
                }
                // The terminal can't put it back in the input line, so show
                // it in full to copy, edit and send.
                println!("{}", ui::dim("the prompt was:"));
                println!("{}", ui::paint(ui::USER, &prompt));
                let n = self.shell.attachments.len();
                if n > 0 {
                    println!("{}", ui::dim(&format!("its {n} image(s) are attached to your next prompt again; /image clear drops them")));
                }
            }
        }
        Ok(Flow::Continue)
    }
}

fn parse_yes_no(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Some(true),
        "n" | "no" => Some(false),
        _ => None,
    }
}
