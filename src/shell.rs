//! What every front end shares beyond the agent itself: the session's
//! settings layered over the config, and the slash commands. Commands hand
//! back lines of text for the front end to show rather than printing them.

use crate::agent::Agent;
use crate::aliases::{self, Aliases};
use crate::config::{self, Config, Overrides};
use crate::backend::{self, Backend};
use crate::ollama::{same_model, Message};
use crate::pull::Pull;
use crate::session::Session;
use crate::tools::{self, Registry};
use anyhow::Result;

pub const HELP: &str = "\
/help              this message
/clear             wipe this session's history
/compact           summarise history into one turn to free context
/rewind            list this session's prompts, numbered
/rewind <n>        drop prompt n and everything after it
/retry [n] [model] drop prompt n (default: the last) and after, then send it
                   again, on another model if one is named
/branch <n>        copy this session up to prompt n into a new session
/model             show the current model's card
/model --list      list installed models and their capabilities
/model <name>      switch model
/image <path>      attach a PNG or JPEG to your next prompt
/image             list what's attached · /image clear drops it all
/pull <model>      download a model, e.g. qwen3:4b or hf.co/<user>/<repo>:<quant>
                   --quant <level> picks a Hugging Face quantization
                   --format gguf   finds the publisher's GGUF version
                   --insecure      allows a registry without a valid certificate
/remove <model>    delete an installed model from disk
/alias <name>      give the current model a short name to use in place of its
                   own (/alias <model> <name> for another; /alias lists them)
/unalias <name>    drop an alias
/servers           list this machine's local servers, such as ComfyUI
/servers <do> <name>  start, stop or open one, or show its log
/tools             list registered tools
/config            show the settings in effect
/set               list this session's settings
/set <key> <val>   override a config key for this session, e.g.
                   /set search.region au-en   /set options.temperature 0.2
/unset <key>       revert a key to the config value
/system            show the system prompt in effect
/system <text>     set this session's system prompt
/system reset      go back to the config's system prompt
/thinking          toggle display of the model's thinking (session setting)
/think on|off      enable/disable the model's thinking phase (session setting)
/sessions          list saved sessions
/session <name>    switch to a session, creating it if new
/rename <new>      rename this session (/rename <old> <new> for another)
/forget <name>     delete a saved session
/quit              exit";

/// How a line of command output should look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tone {
    Normal,
    Dim,
    Accent,
    Error,
}

pub type Lines = Vec<(Tone, String)>;

fn say(tone: Tone, text: impl Into<String>) -> Lines {
    vec![(tone, text.into())]
}

/// One setting in effect, by dotted key, as a settings panel shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Setting {
    pub key: String,
    pub value: serde_json::Value,
    /// This session sets it, rather than the config file.
    pub overridden: bool,
}

pub enum Outcome {
    Show(Lines),
    /// The history was wiped.
    Cleared,
    /// Another session is now open; notes about the switch.
    Opened(Lines),
    /// Summarise the history. The front end runs `agent.compact`, since the
    /// summary streams through events like a reply.
    Compact,
    /// The history now ends just before a prompt, here or in a new branch
    /// session; `prompt` is that prompt's text. Its images, if it had any,
    /// are in `Shell::attachments` again. With `retry` the front end sends it
    /// again now (a turn streams, like /compact); without, it hands the text
    /// back for editing.
    Rewound { prompt: String, retry: bool, notes: Lines },
    /// Download a model. The front end runs `pull`, since its progress
    /// streams through events like a reply.
    Pull(Pull),
    /// The installed models changed: what to show, as for `Show`.
    ModelsChanged(Lines),
    /// Local servers were looked at or changed: what to show.
    ServersChanged(Lines),
    Quit,
}

pub struct Shell {
    pub agent: Agent,
    pub session: Session,
    /// The config file plus -m: what session settings are layered over.
    base: Config,
    /// Launch flags, layered last. A /set of the same key replaces one.
    cli_settings: Overrides,
    no_tools: bool,
    /// Whether the loaded context window has been compared with our budget
    /// since the model or its settings last changed.
    context_checked: bool,
    /// Images (base64) to send with the next prompt: from /image, or put
    /// back by a rewind. Front ends take them when they start a turn.
    pub attachments: Vec<String>,
}

pub fn build_registry(config: &Config) -> Result<Registry> {
    let mut registry = Registry::builtin(std::env::current_dir()?, config.search.clone(), config.web.clone());
    for spec in config.tools.clone() {
        registry.register(Box::new(tools::external::ExternalTool::new(spec)));
    }
    // Started once at launch (see `tools::mcp::start`), since this runs again
    // on every /set and must not spawn the servers again.
    for tool in tools::mcp::tools() {
        registry.register(tool);
    }
    Ok(registry)
}

impl Shell {
    pub fn new(agent: Agent, session: Session, base: Config, cli_settings: Overrides, no_tools: bool) -> Self {
        Self { agent, session, base, cli_settings, no_tools, context_checked: false, attachments: vec![] }
    }

    /// Keep the model this session remembers unless Ollama no longer has
    /// it, in which case fall back to the configured default and say so. If
    /// Ollama can't be reached at all, keep it rather than forget it over
    /// what may be a momentary outage.
    pub async fn resolve_model(&mut self) -> Option<String> {
        let remembered = self.session.model.clone();
        let default = self.base.model.clone();
        let mut note = None;
        if !same_model(&remembered, &default) {
            let client = &self.agent.client;
            if client.show(&remembered).await.is_err() && client.list_models().await.is_ok() {
                note = Some(format!("session's model `{remembered}` is unavailable; using {default}"));
                self.session.model = default;
            }
        }
        self.agent.config.model = self.session.model.clone();
        note
    }

    /// Switch to another session, creating it if new: save this one, load
    /// that one and layer its settings. Returns anything worth telling the
    /// user about the switch.
    pub async fn open_session(&mut self, name: &str) -> Result<Lines> {
        let session = Session::load_or_new(name, &self.base.model, &self.base.system_prompt)?;
        self.session.save()?;
        self.session = session;
        let mut notes = Lines::new();
        notes.extend(self.resolve_model().await.map(|n| (Tone::Dim, n)));
        for problem in self.apply_settings()? {
            notes.push((Tone::Dim, format!("ignoring session setting {problem}")));
        }
        self.context_checked = false;
        Ok(notes)
    }

    /// Delete a saved session other than the open one.
    /// Rename a saved session, the open one included: it carries on under
    /// the new name.
    fn rename_session(&mut self, old: &str, new: &str) -> Result<()> {
        Session::rename(old, new)?;
        if old == self.session.name {
            self.session.name = new.to_string();
            self.session.save()?;
        }
        Ok(())
    }

    fn delete_session(&self, name: &str) -> Result<()> {
        if name == self.session.name {
            anyhow::bail!("can't delete the open session; switch to another first");
        }
        Session::delete(name)
    }

    /// Every setting in effect as dotted keys, except the model (which has
    /// /model) and the external tool list.
    pub fn settings(&self) -> Vec<Setting> {
        let mut flat = vec![];
        if let Ok(tree) = serde_json::to_value(&self.agent.config) {
            flatten("", &tree, &mut flat);
        }
        flat.into_iter()
            .filter(|(key, _)| key != "model" && key != "tools" && key != "mcp_servers" && key != "servers")
            .map(|(key, value)| Setting { overridden: self.session.settings.contains_key(&key), key, value })
            .collect()
    }

    /// Rebuild the effective config: the config file, then this session's
    /// settings, then launch flags. Returns the session settings that no
    /// longer apply, which are skipped.
    pub fn apply_settings(&mut self) -> Result<Vec<String>> {
        let (config, problems) = self.base.with_overrides(&self.session.settings);
        let (mut config, _) = config.with_overrides(&self.cli_settings);
        config.model = self.session.model.clone();
        self.session.refresh_system(&config.system_prompt);
        if !self.no_tools {
            self.agent.registry = build_registry(&config)?;
        }
        let c = &self.agent.config;
        if config.backend != c.backend
            || config.host != c.host
            || config.idle_timeout_secs != c.idle_timeout_secs
            // How llama-server is started; a new backend stops the running
            // one, and the next request starts it with these.
            || config.llama_server != c.llama_server
            || config.llama_args != c.llama_args
            || config.lora != c.lora
        {
            self.agent.set_client(backend::make(&config)?);
        }
        self.agent.config = config;
        Ok(problems)
    }

    /// Set (Some) or clear (None) one session setting and apply it now.
    pub fn change_setting(&mut self, key: &str, value: Option<serde_json::Value>) -> Result<()> {
        if key == "model" {
            anyhow::bail!("use /model to switch models");
        }
        match value {
            Some(value) => {
                self.agent.config.with_setting(key, &value)?;
                self.session.settings.insert(key.to_string(), value);
            }
            None if self.session.settings.remove(key).is_none() => {
                anyhow::bail!("`{key}` is not set in this session");
            }
            None => {}
        }
        // A choice made now beats the flag the shuttle was launched with.
        self.cli_settings.remove(key);
        self.apply_settings()?;
        self.session.save()?;
        // num_ctx or the host may have changed.
        self.context_checked = false;
        Ok(())
    }

    /// Once per model or settings change, after a turn: a warning if our
    /// history budget overruns the window Ollama actually loaded, which it
    /// would silently truncate.
    pub async fn context_warning(&mut self) -> Option<String> {
        if self.context_checked {
            return None;
        }
        self.context_checked = true;
        let agent = &self.agent;
        let running = agent.client.running().await.ok()?;
        let loaded = running.into_iter().find(|r| same_model(&r.name, &agent.config.model))?.context_length?;
        let budget = agent.config.context_tokens as u64;
        if budget <= loaded {
            return None;
        }
        let remedy = match agent.config.requested_num_ctx() {
            Some(n) => format!("raise num_ctx (currently {n}) or lower context_tokens"),
            None => "set num_ctx under [options] in config, or lower context_tokens".to_string(),
        };
        Some(format!(
            "note: history budget is {budget} tokens but {} loaded a {loaded}-token window, \
             so Ollama will truncate. To fix, {remedy}.",
            agent.config.model
        ))
    }

    /// Use another model from now on, in this session. Fails, changing
    /// nothing, if the backend doesn't have it.
    pub async fn switch_model(&mut self, name: &str) -> Result<Lines> {
        let name = &aliases::resolve(name);
        let card = self.agent.client.show(name).await?;
        let mut lines = Lines::new();
        if !card.supports_tools() && !self.agent.registry.names().is_empty() {
            lines.push((Tone::Dim, "note: this model does not advertise tool support".into()));
        }
        self.agent.config.model = name.to_string();
        self.session.model = name.to_string();
        self.session.save()?;
        // A different model loads with its own window.
        self.context_checked = false;
        lines.push((Tone::Normal, format!("model: {name}")));
        lines.extend(self.vision_warning().await);
        Ok(lines)
    }

    /// Delete an installed model other than the one in use.
    async fn remove_model(&self, name: &str) -> Result<()> {
        let name = &aliases::resolve(name);
        if same_model(name, &self.agent.config.model) {
            anyhow::bail!("can't remove the model in use; switch to another first");
        }
        self.agent.client.remove(name).await?;
        self.agent.forget_models();
        let mut aliases = Aliases::load()?;
        if aliases.forget(name) {
            aliases.save()?;
        }
        Ok(())
    }

    /// Give an installed model a short name.
    async fn alias_model(&self, model: &str, alias: &str) -> Result<Lines> {
        let mut aliases = Aliases::load()?;
        let model = aliases.resolve(model).to_string();
        self.agent.client.show(&model).await?;
        if let Some(m) = self.agent.client.list_models().await?.iter().find(|m| same_model(m, alias)) {
            anyhow::bail!("`{alias}` is the name of an installed model ({m})");
        }
        aliases.set(&model, alias)?;
        aliases.save()?;
        Ok(say(Tone::Normal, format!("{alias} = {model}")))
    }

    /// Drop prompt `n` (the last if None) and everything after it, switching
    /// to `model` first if one is given. Returns the prompt's text. Checks
    /// everything before changing anything: a bad number, a stale `expect`
    /// or an unknown model leaves the session as it was. The prompt's images
    /// become the attachments for the next prompt.
    pub async fn rewind(&mut self, n: Option<usize>, expect: Option<&str>, model: Option<&str>) -> Result<(String, Lines)> {
        let n = n.unwrap_or_else(|| self.session.prompts().len());
        self.session.check_prompt(n, expect)?;
        let mut notes = Lines::new();
        if let Some(model) = model {
            notes.extend(self.switch_model(model).await?);
        }
        let before = self.session.messages.len();
        let prompt = self.session.rewind_to(n, expect)?;
        self.session.save()?;
        let dropped = before - self.session.messages.len();
        notes.push((Tone::Dim, format!("rewound to before prompt {n} ({dropped} messages dropped)")));
        Ok((self.take_back(prompt), notes))
    }

    /// Copy this session up to (not including) prompt `n` into a new
    /// session and switch to it. This session is left as it is. Returns the
    /// prompt's text.
    pub async fn branch(&mut self, n: usize, expect: Option<&str>) -> Result<(String, Lines)> {
        let from = self.session.name.clone();
        let taken: Vec<String> = Session::list()?.into_iter().map(|(name, _)| name).collect();
        let base = format!("{from}-{n}");
        let mut name = base.clone();
        let mut k = 2;
        while name == from || taken.contains(&name) {
            name = format!("{base}-{k}");
            k += 1;
        }
        let (mut branch, prompt) = self.session.branch_before(n, expect, &name)?;
        branch.save()?;
        let mut notes = self.open_session(&name).await?;
        notes.insert(0, (Tone::Dim, format!("branched `{from}` before prompt {n} into session `{name}`")));
        Ok((self.take_back(prompt), notes))
    }

    /// A prompt taken out of the history: its images become the
    /// attachments again, and its text is returned.
    fn take_back(&mut self, prompt: Message) -> String {
        self.attachments = prompt.images;
        prompt.content
    }

    /// Attach an image file to the next prompt, warning if the model in use
    /// can't read it.
    async fn attach(&mut self, path: &str) -> Result<Lines> {
        let path = std::path::Path::new(path.trim_matches(|c| c == '"' || c == '\''));
        self.attachments.push(crate::images::read_file(path)?);
        let n = self.attachments.len();
        let mut lines = say(Tone::Dim, format!("attached {} ({n} image{} for your next prompt)", path.display(), if n == 1 { "" } else { "s" }));
        lines.extend(self.vision_warning().await);
        Ok(lines)
    }

    /// A warning, with models that could, when images are attached and the
    /// model in use can't read them.
    pub async fn vision_warning(&self) -> Option<(Tone, String)> {
        let model = &self.agent.config.model;
        if self.attachments.is_empty() || self.agent.supports_vision(model).await != Some(false) {
            return None;
        }
        let alternatives = crate::images::vision_models(&*self.agent.client).await;
        Some((Tone::Error, crate::images::no_vision_advice(model, &alternatives)))
    }

    /// Every prompt in this session, numbered for /rewind, /retry and /branch.
    fn prompt_list(&self) -> Lines {
        let prompts = self.session.prompts();
        if prompts.is_empty() {
            return say(Tone::Dim, "no prompts in this session yet");
        }
        let mut lines: Lines =
            prompts.iter().enumerate().map(|(i, p)| (Tone::Normal, format!("{:>3}  {}", i + 1, first_line(p)))).collect();
        lines.push((
            Tone::Dim,
            "/rewind <n> drops prompt n and everything after it · /retry <n> [model] sends it again · \
             /branch <n> copies the session up to it into a new one"
                .into(),
        ));
        lines
    }

    /// Run a slash command (without its `/`). Failures come back as error
    /// lines, so a bad command never ends the session.
    pub async fn command(&mut self, cmd: &str) -> Outcome {
        let mut parts = cmd.trim().splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or("");
        let arg = parts.next().map(str::trim).filter(|a| !a.is_empty());
        match self.run_command(name, arg).await {
            Ok(outcome) => outcome,
            Err(e) => Outcome::Show(say(Tone::Error, format!("error: {e:#}"))),
        }
    }

    async fn run_command(&mut self, name: &str, arg: Option<&str>) -> Result<Outcome> {
        let lines = match (name, arg) {
            ("quit" | "exit" | "q", _) => return Ok(Outcome::Quit),
            ("compact", _) => return Ok(Outcome::Compact),
            ("clear", _) => {
                self.session.clear();
                self.session.save()?;
                return Ok(Outcome::Cleared);
            }
            ("help", _) => say(Tone::Normal, HELP),
            ("model", None) => model_card(&*self.agent.client, &self.agent.config.model).await?,
            ("model", Some("--list" | "-l" | "list")) => model_list(&*self.agent.client, &self.agent.config.model).await?,
            ("model", Some(name)) => match self.switch_model(name).await {
                Ok(lines) => lines,
                Err(e) => say(Tone::Error, format!("cannot switch: {e:#}")),
            },
            ("image", None) if self.attachments.is_empty() => say(Tone::Dim, "nothing attached; /image <path> attaches a PNG or JPEG"),
            ("image", None) => {
                let mut lines = say(Tone::Normal, format!("{} image(s) attached to your next prompt; /image clear drops them", self.attachments.len()));
                lines.extend(self.vision_warning().await);
                lines
            }
            ("image", Some("clear")) => {
                self.attachments.clear();
                say(Tone::Dim, "attachments dropped")
            }
            ("image", Some(path)) => self.attach(path).await?,
            ("pull", None) => say(Tone::Error, crate::pull::USAGE),
            ("pull", Some(what)) => return Ok(Outcome::Pull(Pull::parse(what)?)),
            ("remove", None) => say(Tone::Error, "usage: /remove <model>; /model --list lists them"),
            ("remove", Some(name)) => {
                self.remove_model(name).await?;
                return Ok(Outcome::ModelsChanged(say(Tone::Normal, format!("removed {name}"))));
            }
            ("alias", None) => {
                let aliases = Aliases::load()?;
                let lines: Lines = aliases.iter().map(|(alias, model)| (Tone::Normal, format!("{alias} = {model}"))).collect();
                if lines.is_empty() { say(Tone::Dim, "no aliases; /alias <name> gives the current model one") } else { lines }
            }
            ("alias", Some(args)) => match args.split_whitespace().collect::<Vec<_>>()[..] {
                [alias] => self.alias_model(&self.agent.config.model, alias).await?,
                [model, alias] => self.alias_model(model, alias).await?,
                _ => say(Tone::Error, "usage: /alias <name> or /alias <model> <name>"),
            },
            ("unalias", None) => say(Tone::Error, "usage: /unalias <name>"),
            ("unalias", Some(name)) => {
                let mut aliases = Aliases::load()?;
                let model = aliases.resolve(name).to_string();
                if !aliases.forget(&model) {
                    anyhow::bail!("no alias `{name}`; /alias lists them");
                }
                aliases.save()?;
                say(Tone::Normal, format!("{model} has no alias now"))
            }
            ("rewind", None) => self.prompt_list(),
            ("rewind", Some(arg)) => {
                let (prompt, notes) = self.rewind(Some(prompt_number(arg)?), None, None).await?;
                return Ok(Outcome::Rewound { prompt, retry: false, notes });
            }
            ("retry", arg) => {
                // `/retry`, `/retry 3`, `/retry 3 qwen3:1.7b` or `/retry qwen3:1.7b`.
                let mut words = arg.unwrap_or("").split_whitespace();
                let (n, model) = match words.next() {
                    Some(w) if w.parse::<usize>().is_ok() => (Some(prompt_number(w)?), words.next()),
                    other => (None, other),
                };
                if words.next().is_some() {
                    anyhow::bail!("usage: /retry [n] [model]");
                }
                let (prompt, notes) = self.rewind(n, None, model).await?;
                return Ok(Outcome::Rewound { prompt, retry: true, notes });
            }
            ("branch", None) => say(Tone::Error, "usage: /branch <n>; /rewind lists the prompts"),
            ("branch", Some(arg)) => {
                let (prompt, notes) = self.branch(prompt_number(arg)?, None).await?;
                return Ok(Outcome::Rewound { prompt, retry: false, notes });
            }
            ("config", _) => say(Tone::Normal, toml::to_string_pretty(&self.agent.config)?.trim_end()),
            ("set", None) if self.session.settings.is_empty() => say(Tone::Dim, "no session settings; /set <key> <value>"),
            ("set", None) => self.session.settings.iter().map(|(k, v)| (Tone::Normal, format!("{k} = {v}"))).collect(),
            ("set", Some(arg)) => match arg.split_once(char::is_whitespace) {
                None => say(Tone::Error, "usage: /set <key> <value>"),
                Some((key, raw)) => match self.change_setting(key, Some(config::parse_setting_value(raw.trim()))) {
                    Ok(()) => say(Tone::Normal, format!("{key} = {} (this session)", self.session.settings[key])),
                    Err(e) => say(Tone::Error, format!("cannot set: {e:#}")),
                },
            },
            ("unset", None) => say(Tone::Error, "usage: /unset <key>"),
            ("unset", Some(key)) => match self.change_setting(key, None) {
                Ok(()) => say(Tone::Normal, format!("{key} reverted to the config value")),
                Err(e) => say(Tone::Error, format!("cannot unset: {e:#}")),
            },
            ("system", None) => {
                let from = if self.session.settings.contains_key("system_prompt") { "this session" } else { "config" };
                let mut lines = say(Tone::Dim, format!("system prompt (from {from}):"));
                lines.push((Tone::Normal, self.agent.config.system_prompt.clone()));
                lines
            }
            ("system", Some("reset" | "default")) => match self.change_setting("system_prompt", None) {
                Ok(()) => say(Tone::Normal, "system prompt reverted to the config's"),
                Err(_) => say(Tone::Dim, "this session already uses the config's system prompt"),
            },
            ("system", Some(text)) => {
                // Taken literally, not read as TOML like /set values.
                self.change_setting("system_prompt", Some(text.into()))?;
                say(Tone::Normal, "system prompt set for this session")
            }
            ("servers", arg) => {
                return Ok(Outcome::ServersChanged(crate::servers::command(&self.agent.config, arg.unwrap_or("")).await?));
            }
            ("tools", _) => say(Tone::Normal, self.agent.registry.names().join("\n")),
            ("thinking", _) => {
                let on = !self.agent.config.show_thinking;
                self.change_setting("show_thinking", Some(on.into()))?;
                say(Tone::Normal, format!("show thinking: {}", if on { "on" } else { "off" }))
            }
            ("think", Some(v @ ("on" | "off"))) => {
                self.change_setting("think", Some((v == "on").into()))?;
                say(Tone::Normal, format!("thinking {}", if v == "on" { "enabled" } else { "disabled" }))
            }
            ("think", _) => {
                let state = match self.agent.config.think {
                    Some(false) => "off",
                    Some(true) => "on",
                    None => "model default",
                };
                say(Tone::Normal, format!("thinking: {state}"))
            }
            ("session", None) => say(Tone::Normal, format!("session: {}", self.session.name)),
            ("session", Some(name)) => return Ok(Outcome::Opened(self.open_session(name).await?)),
            ("rename", Some(args)) if args.split_whitespace().count() <= 2 => {
                let mut words = args.split_whitespace().map(str::to_string);
                let first = words.next().unwrap_or_default();
                let (old, new) = match words.next() {
                    Some(new) => (first, new),
                    None => (self.session.name.clone(), first),
                };
                self.rename_session(&old, &new)?;
                say(Tone::Normal, format!("renamed session `{old}` to `{new}`"))
            }
            ("rename", Some(_)) => {
                say(Tone::Error, "session names can't contain spaces; use '-' or '_' instead (/rename <new> or /rename <old> <new>)")
            }
            ("rename", None) => say(Tone::Error, "usage: /rename <new> or /rename <old> <new>"),
            ("forget", None) => say(Tone::Error, "usage: /forget <name>"),
            ("forget", Some(name)) => {
                self.delete_session(name)?;
                say(Tone::Normal, format!("forgot session `{name}`"))
            }
            ("sessions", _) => Session::list()?
                .into_iter()
                .map(|(n, t)| (Tone::Normal, format!("{n:<24} {}", t.format("%Y-%m-%d %H:%M"))))
                .collect(),
            _ => say(Tone::Error, format!("unknown command /{name}; /help lists them")),
        };
        Ok(Outcome::Show(lines))
    }
}

/// Download a model with the session's backend, progress going out as
/// events. Takes the agent alone so a front end can drive it while still
/// reading the agent's config and events.
pub async fn pull(agent: &Agent, pull: &Pull) -> Result<Lines> {
    let name = pull.run(&*agent.client, &agent.events).await?;
    agent.forget_models();
    Ok(vec![(Tone::Normal, format!("pulled {name}")), (Tone::Dim, format!("switch to it with /model {name}"))])
}

fn prompt_number(arg: &str) -> Result<usize> {
    arg.trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("`{arg}` is not a prompt number; /rewind lists them"))
}

/// A prompt's first line, clipped, with `…` if anything was left out.
fn first_line(text: &str) -> String {
    let line = text.lines().next().unwrap_or("");
    let cut = line.floor_char_boundary(90);
    let mut out = line[..cut].to_string();
    if cut < line.len() || text.trim_end().lines().count() > 1 {
        out.push('…');
    }
    out
}

/// A model's details, and the window it is loaded with if it is resident.
async fn model_card(client: &dyn Backend, model: &str) -> Result<Lines> {
    let card = client.show(model).await?;
    let mut lines = say(Tone::Accent, model);
    let mut row = |k: &str, v: String| lines.push((Tone::Normal, format!("  {k:<16} {v}")));
    if let Some(alias) = Aliases::load().unwrap_or_default().of(model) {
        row("alias", alias.to_string());
    }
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
    Ok(lines)
}

/// Every installed model with its capabilities; `*` marks the current one.
pub async fn model_list(client: &dyn Backend, current: &str) -> Result<Lines> {
    let aliases = Aliases::load().unwrap_or_default();
    Ok(client
        .list_cards()
        .await?
        .into_iter()
        .map(|card| {
            let current = same_model(&card.name, current);
            let caps = card.notable_capabilities();
            let caps = if caps.is_empty() { "-".to_string() } else { caps.join(", ") };
            let marker = if current { "*" } else { " " };
            let alias = aliases.of(&card.name).map(|a| format!("  (alias {a})")).unwrap_or_default();
            let line = format!("{marker} {:<52} {:>7}  {caps}{alias}", card.name, card.details.parameter_size);
            (if current { Tone::Accent } else { Tone::Normal }, line)
        })
        .collect())
}

#[cfg_attr(not(feature = "gui"), allow(dead_code))]
fn flatten(prefix: &str, value: &serde_json::Value, out: &mut Vec<(String, serde_json::Value)>) {
    match value {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                flatten(&key, v, out);
            }
        }
        _ => out.push((prefix.to_string(), value.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};

    /// An Ollama with two models that only notes what it is asked to delete.
    fn fake_ollama() -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let host = format!("http://{}", listener.local_addr().unwrap());
        let deleted = Arc::new(Mutex::new(vec![]));
        let log = deleted.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut raw = vec![];
                let mut buf = [0; 4096];
                // Headers, then as much body as they promise.
                let (head, body) = loop {
                    let n = stream.read(&mut buf).unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw).into_owned();
                    let Some((head, body)) = text.split_once("\r\n\r\n") else { continue };
                    let length = head.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length: ")?.parse().ok());
                    if body.len() >= length.unwrap_or(0) {
                        break (head.to_string(), body.to_string());
                    }
                };
                let reply = if head.starts_with("GET /api/tags") {
                    r#"{"models":[{"name":"hf.co/u/Long-GGUF:Q4"},{"name":"phi3:mini"}]}"#
                } else {
                    "{}"
                };
                if head.starts_with("DELETE /api/delete") {
                    log.lock().unwrap().push(body);
                }
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{reply}", reply.len());
            }
        });
        (host, deleted)
    }

    #[tokio::test]
    async fn an_alias_stands_for_its_model_until_the_model_is_removed() {
        let (host, deleted) = fake_ollama();
        let config = Config { model: "phi3:mini".into(), host, ..Config::default() };
        let (events, _rx) = tokio::sync::mpsc::unbounded_channel();
        let agent = Agent::new(backend::make(&config).unwrap(), Registry { tools: vec![] }, config.clone(), events);
        let mut shell = Shell::new(agent, Session::new("alias-test", "phi3:mini", "sys"), config, Overrides::default(), true);
        let mut run = async |cmd: &str| match shell.command(cmd).await {
            Outcome::Show(lines) | Outcome::ModelsChanged(lines) => (lines[0].0 != Tone::Error, shell.agent.config.model.clone()),
            _ => panic!("{cmd}"),
        };
        let long = "hf.co/u/Long-GGUF:Q4".to_string();
        assert!(!run("alias hf.co/u/Long-GGUF:Q4 phi3:mini").await.0);
        assert!(run("alias hf.co/u/Long-GGUF:Q4 long").await.0);
        assert_eq!(run("model long").await, (true, long.clone()));
        // In use, whatever it is called.
        assert!(!run("remove long").await.0);
        assert!(deleted.lock().unwrap().is_empty());
        run("model phi3:mini").await;
        assert!(run("remove long").await.0);
        assert_eq!(*deleted.lock().unwrap(), [format!(r#"{{"model":"{long}"}}"#)]);
        assert!(!run("unalias long").await.0, "gone with its model");
    }
}
