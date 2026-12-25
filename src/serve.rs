//! Web front end (`shuttle serve`): the same agent, session and tools as the
//! terminal and the window, as a page other devices can open over Tailscale.
//!
//! The server listens on 127.0.0.1 only. `tailscale serve` passes tailnet
//! connections on to it and says who each one is from (see `access`). Some
//! things also need the page unlocked with a passkey (see `passkey`).
//!
//! As with the window, a worker task owns the shell. What there is to show
//! lives in a `Hub`, which every open page mirrors: a page gets the whole of
//! it when it connects and each change after that, so one that was asleep or
//! out of range comes back to the current state, approvals included.

mod access;
mod hub;
mod login;
mod passkey;

use crate::config::Config;
use crate::events::Event;
use crate::shell::{Lines, Outcome, Shell, Tone};
use access::{Access, Tailnet, Verdict};
use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{self, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::Stream;
pub use login::{at_login, not_at_login};
use hub::{How, Hub, Job, What};
use passkey::Passkeys;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::time::Duration;
use std::sync::{Arc, OnceLock};
use tokio::sync::{broadcast, mpsc, oneshot};

/// Commands any page may run. The rest need it unlocked: /set and /config
/// among them, since settings can name programs for shuttle to start.
const COMMANDS: &[&str] = &[
    // /servers alone, which lists them, is allowed too: see `permit`.
    "branch", "clear", "compact", "help", "model", "rename", "retry", "rewind", "session", "sessions", "think", "tools",
];

const HELP: &str = "\
/clear             wipe this session's history
/compact           summarise history into one turn to free context
/rewind            list this session's prompts, numbered
/rewind <n>        drop prompt n and everything after it
/retry [n] [model] drop prompt n (default: the last) and after, then send it again
/branch <n>        copy this session up to prompt n into a new session
/model             show the current model's card
/model --list      list installed models
/model <name>      switch model
/think on|off      enable/disable the model's thinking phase
/tools             list registered tools
/servers           list this machine's local servers, such as ComfyUI
/sessions          list saved sessions
/session <name>    switch to a session, creating it if new
/rename <new>      rename this session
With the page unlocked (the padlock):
/set, /unset, /config, /system, /thinking, /image <path>,
/pull, /remove, /alias, /unalias, /forget,
/servers start|stop|log <name>";

/// 20 MB: a few photos, which the page shrinks before sending.
const BODY: usize = 20 << 20;

#[derive(Clone)]
struct App {
    hub: Arc<Hub>,
    access: Arc<Access>,
    keys: Arc<Passkeys>,
    cancel: mpsc::UnboundedSender<()>,
}

/// Remove every passkey, for a lost phone.
pub fn forget_passkeys() -> Result<()> {
    println!("removed {} passkey(s)", Passkeys::new().forget()?);
    Ok(())
}

/// Serve until Ctrl-C, or until told to end.
pub async fn run(shell: Shell, events: mpsc::UnboundedReceiver<Event>, port: u16, stay_awake: bool) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .with_context(|| format!("listening on 127.0.0.1:{port}; --port picks another"))?;
    let port = listener.local_addr()?.port();
    if stay_awake {
        login::stay_awake()?;
    }
    let found = access::tailnet().await;
    let key = crate::llamacpp::random_key();

    eprintln!("shuttle · session `{}` · tools work in {}", shell.session.name, std::env::current_dir()?.display());
    // By name, since a passkey can't belong to a bare address.
    eprintln!("on this machine:  http://localhost:{port}/?key={key}");
    let tailnet = Arc::new(OnceLock::new());
    match found {
        Ok(t) => {
            announce(&t, port);
            let _ = tailnet.set(t);
        }
        Err(e) => {
            eprintln!("only this machine can connect until Tailscale does: {e:#}");
            // At login shuttle can well be up before it.
            let tailnet = tailnet.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    if let Ok(t) = access::tailnet().await {
                        announce(&t, port);
                        let _ = tailnet.set(t);
                        return;
                    }
                }
            });
        }
    }
    if stay_awake {
        eprintln!("keeping this machine awake while it is plugged in");
    }
    eprintln!("Ctrl-C stops it.");

    let access = Access::new(key, tailnet.clone());
    tokio::select! {
        res = async { axum::serve(listener, start(shell, events, access, Passkeys::new(), tailnet)).await } => res.context("serving"),
        // Open pages hold their connections, so don't wait for them.
        _ = tokio::signal::ctrl_c() => Ok(()),
        _ = ended() => Ok(()),
    }
}

/// Say where other devices can open the page.
fn announce(t: &Tailnet, port: u16) {
    let scheme = if t.https { "https" } else { "http" };
    eprintln!("on your tailnet:  {scheme}://{}:{port}/  (as {})", t.dns_name, t.login);
    eprintln!("  needs, once:    tailscale serve --bg --{scheme}={port} http://127.0.0.1:{port}");
    if !t.https {
        eprintln!("  unlocking it with a passkey needs HTTPS certificates turned on for your tailnet");
    }
}

/// Told to end by the system, as at logout. Ending properly stops any model
/// server shuttle started.
async fn ended() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        term.recv().await;
        return;
    }
    std::future::pending().await
}

/// Start the worker and make the routes that talk to it. `tailnet` is set
/// once this machine is on one.
fn start(shell: Shell, events: mpsc::UnboundedReceiver<Event>, access: Access, keys: Passkeys, tailnet: Arc<OnceLock<Tailnet>>) -> Router {
    let keys = Arc::new(keys);
    let hub = Arc::new(Hub::new(&shell, keys.clone()));
    let (cancel, cancel_rx) = mpsc::unbounded_channel();
    let run = Run { events, cancel: cancel_rx, hub: hub.clone() };
    tokio::spawn(Worker { shell, run, keys: keys.clone(), tailnet }.work());
    let app = App { hub, access: Arc::new(access), keys, cancel };
    Router::new()
        .route("/", get(|| async { asset("text/html; charset=utf-8", include_str!("serve/page.html")) }))
        .route("/app.js", get(|| async { asset("text/javascript; charset=utf-8", include_str!("serve/app.js")) }))
        .route("/markdown.js", get(|| async { asset("text/javascript; charset=utf-8", include_str!("serve/markdown.js")) }))
        .route("/style.css", get(|| async { asset("text/css; charset=utf-8", include_str!("serve/style.css")) }))
        .route("/icon.png", get(|| async { asset("image/png", include_bytes!("../assets/icon.png").as_slice()) }))
        .route("/image/{id}", get(image))
        .route("/events", get(stream))
        .route("/send", post(send))
        .route("/unqueue", post(unqueue))
        .route("/rewind", post(rewind))
        .route("/models", post(models))
        .route("/servers", post(servers))
        .route("/approve", post(approve))
        .route("/stop", post(stop))
        .route("/passkey/begin", post(passkey_begin))
        .route("/passkey/code", post(passkey_code))
        .route("/passkey/add", post(passkey_add))
        .route("/unlock", post(unlock))
        .route("/lock", post(lock))
        .route("/here", post(here))
        .route("/auto", post(auto))
        .route("/settings", post(settings))
        .route("/set", post(set))
        .layer(DefaultBodyLimit::max(BODY))
        // Outermost, so nothing at all is answered without passing it.
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

fn asset(kind: &'static str, body: impl IntoResponse) -> Response {
    ([(header::CONTENT_TYPE, kind)], body).into_response()
}

async fn guard(State(app): State<App>, request: Request, next: Next) -> Response {
    let mut response = match app.access.check(request.method(), request.uri(), request.headers()) {
        Verdict::Allow => next.run(request).await,
        Verdict::SignIn(cookie) => {
            (StatusCode::SEE_OTHER, [(header::SET_COOKIE, cookie), (header::LOCATION, "/".to_string())]).into_response()
        }
        Verdict::Deny(why) => (StatusCode::FORBIDDEN, why).into_response(),
    };
    for (name, value) in [
        // Only our own files run, and no other site can frame the page to
        // trick a click onto Approve.
        (
            "content-security-policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; \
             base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        ),
        ("x-frame-options", "DENY"),
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
    ] {
        response.headers_mut().insert(name, HeaderValue::from_static(value));
    }
    response
}

/// The whole state, then each change to it.
async fn stream(State(app): State<App>) -> Sse<impl Stream<Item = Result<sse::Event, Infallible>>> {
    let (first, changes) = app.hub.watch();
    let stream = futures_util::stream::unfold((Some(first), changes, app.hub), |(first, mut changes, hub)| async move {
        let (data, changes) = match first {
            Some(first) => (first, changes),
            None => match changes.recv().await {
                Ok(change) => (change, changes),
                // Too slow to keep up: start again from the whole state.
                Err(broadcast::error::RecvError::Lagged(_)) => hub.watch(),
                Err(broadcast::error::RecvError::Closed) => return None,
            },
        };
        Some((Ok(sse::Event::default().data(data)), (None, changes, hub)))
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn image(State(app): State<App>, Path(id): Path<u64>) -> Response {
    match app.hub.image(id).and_then(|b64| Some((crate::images::mime_of(&b64), crate::images::decode(&b64).ok()?))) {
        Some((mime, bytes)) => asset(mime, bytes),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

// ---------------------------------------------------------------------------
// What pages send.

type Answer = Result<StatusCode, (StatusCode, String)>;

fn refuse(status: StatusCode, why: impl Into<String>) -> (StatusCode, String) {
    (status, why.into())
}

fn locked() -> (StatusCode, String) {
    refuse(StatusCode::LOCKED, "unlock the page first (the padlock)")
}

fn busy(why: &'static str) -> (StatusCode, String) {
    refuse(StatusCode::CONFLICT, why)
}

fn header_of(headers: &HeaderMap, name: &str) -> String {
    headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_string()
}

impl App {
    /// The token a page sent, if it unlocks anything.
    fn token(&self, headers: &HeaderMap) -> Option<String> {
        Some(header_of(headers, "x-unlock")).filter(|t| self.keys.unlocked(t))
    }

    fn job(&self, headers: &HeaderMap, what: What) -> Job {
        Job { what, by: self.token(headers), page: header_of(headers, "x-page") }
    }
}

#[derive(Deserialize)]
struct Prompt {
    text: String,
    #[serde(default)]
    images: Vec<String>,
    /// From a drawer: a command whose output isn't wanted.
    #[serde(default)]
    quiet: bool,
}

async fn send(State(app): State<App>, headers: HeaderMap, Json(body): Json<Prompt>) -> Answer {
    let text = body.text.trim().to_string();
    if text.is_empty() && body.images.is_empty() {
        return Err(refuse(StatusCode::BAD_REQUEST, "nothing to send"));
    }
    if let Some(cmd) = text.strip_prefix('/') {
        permit(cmd, app.token(&headers).is_some()).map_err(|why| refuse(StatusCode::LOCKED, why))?;
    }
    let image = |b64: &String| crate::images::decode(b64).is_ok_and(|bytes| crate::images::sniff(&bytes).is_some());
    if !body.images.iter().all(image) {
        return Err(refuse(StatusCode::BAD_REQUEST, "only PNG and JPEG images can be sent"));
    }
    match text.strip_prefix('/') {
        Some(cmd) if body.quiet => app.hub.add_if_idle(app.job(&headers, What::Quiet(cmd.into()))),
        _ => app.hub.add(app.job(&headers, What::Say { text, images: body.images })),
    }
    .map_err(busy)?;
    Ok(StatusCode::ACCEPTED)
}

/// Whether a page may run a command, given whether it is unlocked.
fn permit(cmd: &str, unlocked: bool) -> Result<(), String> {
    let mut words = cmd.split_whitespace();
    match words.next().unwrap_or("") {
        "quit" | "exit" | "q" => Err("stop shuttle serve where it was started".into()),
        "set" if words.next() == Some("auto_approve") => Err(NO_AUTO.into()),
        // It would open on the machine's own screen.
        "servers" if words.clone().next() == Some("open") => Err("use the link under Servers to open one here".into()),
        "servers" if words.next().is_none() => Ok(()),
        name if unlocked || COMMANDS.contains(&name) => Ok(()),
        name => Err(format!("/{name} needs the page unlocked (the padlock)")),
    }
}

const NO_AUTO: &str = "auto_approve can't be set here; \"Stop asking\" on the unlocked page does it until it locks";

#[derive(Deserialize)]
struct Queued {
    id: u64,
}

async fn unqueue(State(app): State<App>, Json(body): Json<Queued>) -> Result<Json<Value>, (StatusCode, String)> {
    let (text, images) = app.hub.unqueue(body.id).ok_or_else(|| busy("that message has been sent already"))?;
    Ok(Json(json!({ "text": text, "images": images })))
}

#[derive(Deserialize)]
struct Rewind {
    n: usize,
    expect: String,
    how: How,
}

async fn rewind(State(app): State<App>, headers: HeaderMap, Json(body): Json<Rewind>) -> Answer {
    let what = What::Rewind { n: body.n, expect: body.expect, how: body.how };
    app.hub.add_if_idle(app.job(&headers, what)).map_err(busy)?;
    Ok(StatusCode::ACCEPTED)
}

async fn models(State(app): State<App>, headers: HeaderMap) -> Answer {
    app.hub.add_if_idle(app.job(&headers, What::Models)).map_err(busy)?;
    Ok(StatusCode::ACCEPTED)
}

async fn servers(State(app): State<App>, headers: HeaderMap) -> Answer {
    app.hub.add_if_idle(app.job(&headers, What::Servers)).map_err(busy)?;
    Ok(StatusCode::ACCEPTED)
}

#[derive(Deserialize)]
struct Approval {
    /// Which approval is being answered, so a tap meant for one call can
    /// never approve the next.
    id: u64,
    allow: bool,
}

async fn approve(State(app): State<App>, Json(body): Json<Approval>) -> Answer {
    match app.hub.answer(body.id, body.allow) {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(busy("that approval is no longer waiting")),
    }
}

async fn stop(State(app): State<App>) -> StatusCode {
    let _ = app.cancel.send(());
    StatusCode::NO_CONTENT
}

// ---------------------------------------------------------------------------
// Unlocking, and what it opens up.

/// The origin and host name a page is at. `access` has already checked that
/// they are ours and agree.
fn place(headers: &HeaderMap) -> Result<(String, String), (StatusCode, String)> {
    let origin = header_of(headers, "origin");
    let host = header_of(headers, "host");
    let name = host.rsplit_once(':').map_or(host.as_str(), |(name, _)| name).to_ascii_lowercase();
    if origin.is_empty() || name == "127.0.0.1" {
        return Err(refuse(StatusCode::BAD_REQUEST, "passkeys need the page opened by name: use localhost instead of 127.0.0.1"));
    }
    Ok((origin, name))
}

fn failed(e: anyhow::Error) -> (StatusCode, String) {
    refuse(StatusCode::BAD_REQUEST, format!("{e:#}"))
}

async fn passkey_begin(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, String)> {
    let (_, host) = place(&headers)?;
    let (challenge, ids) = app.keys.begin(&host).map_err(failed)?;
    Ok(Json(json!({ "challenge": challenge, "ids": ids, "host": host })))
}

async fn passkey_code(State(app): State<App>) -> Answer {
    let code = app.keys.new_code().map_err(failed)?;
    eprintln!("\ncode to add a passkey: {} {}", &code[..4], &code[4..]);
    eprintln!("Someone using the page asked for it. If that wasn't you, ignore it: it runs out in 5 minutes.");
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct NewPasskey {
    code: String,
    #[serde(flatten)]
    response: passkey::Response,
}

async fn passkey_add(State(app): State<App>, headers: HeaderMap, Json(body): Json<NewPasskey>) -> Answer {
    let (origin, host) = place(&headers)?;
    let code: String = body.code.split_whitespace().collect();
    app.keys.add(&code, &body.response, &origin, &host).map_err(failed)?;
    eprintln!("added a passkey; `shuttle serve --forget-passkeys` removes them all");
    Ok(StatusCode::NO_CONTENT)
}

async fn unlock(
    State(app): State<App>,
    headers: HeaderMap,
    Json(body): Json<passkey::Response>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let (origin, host) = place(&headers)?;
    let token = app.keys.unlock(&body, &origin, &host).map_err(failed)?;
    Ok(Json(json!({ "token": token, "seconds": passkey::UNLOCKED.as_secs() })))
}

async fn lock(State(app): State<App>, headers: HeaderMap) -> StatusCode {
    app.keys.lock(&header_of(&headers, "x-unlock"));
    StatusCode::NO_CONTENT
}

/// An unlocked page saying it is still in sight.
async fn here(State(app): State<App>, headers: HeaderMap) -> Answer {
    match app.keys.heard(&header_of(&headers, "x-unlock")) {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(locked()),
    }
}

#[derive(Deserialize)]
struct Switch {
    on: bool,
}

async fn auto(State(app): State<App>, headers: HeaderMap, Json(body): Json<Switch>) -> Answer {
    match app.hub.set_auto(&header_of(&headers, "x-unlock"), body.on) {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(locked()),
    }
}

async fn settings(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, (StatusCode, String)> {
    app.token(&headers).ok_or_else(locked)?;
    let (reply, answer) = oneshot::channel();
    app.hub.add_if_idle(app.job(&headers, What::Settings(reply))).map_err(busy)?;
    answer.await.map(Json).map_err(|_| locked())
}

#[derive(Deserialize)]
struct Change {
    key: String,
    /// As typed, read as for /set; left out to go back to the config's.
    raw: Option<String>,
}

async fn set(State(app): State<App>, headers: HeaderMap, Json(body): Json<Change>) -> Result<Json<Value>, (StatusCode, String)> {
    app.token(&headers).ok_or_else(locked)?;
    if body.key == "auto_approve" && body.raw.is_some() {
        return Err(refuse(StatusCode::BAD_REQUEST, NO_AUTO));
    }
    // Taken literally, as /system does.
    let value = body.raw.map(|raw| match body.key.as_str() {
        "system_prompt" => raw.into(),
        _ => crate::config::parse_setting_value(raw.trim()),
    });
    let (reply, answer) = oneshot::channel();
    app.hub.add_if_idle(app.job(&headers, What::Set { key: body.key, value, reply })).map_err(busy)?;
    let result = answer.await.map_err(|_| locked())?;
    result.map(Json).map_err(|why| refuse(StatusCode::BAD_REQUEST, why))
}

/// Whether text setting something sets a key or password.
fn holds_key(text: &str) -> bool {
    let text = text.to_ascii_lowercase().replace('-', "_");
    ["api_key", "password", "secret"].iter().any(|word| text.contains(word))
        // Whole words, since `context_tokens` is no secret. `-hft` is
        // llama-server's short form of `--hf-token`.
        || text.split(|c: char| !c.is_alphanumeric()).any(|word| matches!(word, "token" | "hft"))
}

/// Every key and password in a config, to keep off the page.
fn secrets(config: &Config) -> Vec<String> {
    let mut found: Vec<String> = config.search.brave_api_key.iter().cloned().collect();
    for server in &config.mcp_servers {
        found.extend(server.env.values().cloned());
    }
    for server in &config.servers {
        found.extend(server.env.iter().filter(|(k, _)| holds_key(k)).map(|(_, v)| v.clone()));
    }
    let commands = config.mcp_servers.iter().map(|s| &s.args).chain(config.tools.iter().map(|t| &t.args));
    let commands = commands.chain(config.servers.iter().map(|s| &s.args));
    for args in commands.chain([&config.llama_args]) {
        for (i, arg) in args.iter().enumerate().filter(|(_, arg)| holds_key(arg)) {
            // `--api-key=abc` or `--api-key abc`.
            found.extend(arg.split_once('=').map(|(_, v)| v.to_string()).or_else(|| args.get(i + 1).cloned()));
        }
    }
    // Anything shorter would blot out ordinary text.
    found.retain(|s| s.len() >= 4);
    found
}

fn scrub(text: &str, secrets: &[String]) -> String {
    secrets.iter().fold(text.to_string(), |text, secret| text.replace(secret.as_str(), "•••"))
}

fn settings_of(shell: &Shell) -> Value {
    let secrets = secrets(&shell.agent.config);
    let settings = shell.settings().into_iter().filter(|s| s.key != "auto_approve").map(|s| {
        // Say that it is set, not what to.
        let text = s.value.to_string();
        let secret = holds_key(&s.key) || scrub(&text, &secrets) != text;
        let set = !s.value.is_null();
        json!({ "key": s.key, "value": if secret { Value::Null } else { s.value }, "secret": secret, "set": set, "overridden": s.overridden })
    });
    settings.collect()
}

// ---------------------------------------------------------------------------
// Worker: owns the shell, runs one thing at a time.

struct Worker {
    shell: Shell,
    run: Run,
    keys: Arc<Passkeys>,
    tailnet: Arc<OnceLock<Tailnet>>,
}

/// What running something needs besides the shell, which it borrows.
struct Run {
    events: mpsc::UnboundedReceiver<Event>,
    cancel: mpsc::UnboundedReceiver<()>,
    hub: Arc<Hub>,
}

impl Run {
    /// Run a core call, passing on its events. Stop abandons it. A failure
    /// or a stop is shown, and gives None.
    async fn drive<T>(&mut self, fut: impl std::future::Future<Output = Result<T>>) -> Option<T> {
        tokio::pin!(fut);
        let result = loop {
            tokio::select! {
                res = &mut fut => break Some(res),
                Some(event) = self.events.recv() => self.hub.event(event),
                _ = self.cancel.recv() => break None,
            }
        };
        // Events sent after the last poll; a stopped call's are dropped.
        while let Ok(event) = self.events.try_recv() {
            if result.is_some() {
                self.hub.event(event);
            }
        }
        match result {
            Some(Ok(value)) => return Some(value),
            Some(Err(e)) => self.error(format!("{e:#}")),
            None => self.hub.output(vec![(Tone::Dim, "[stopped]".into())]),
        }
        None
    }

    fn error(&self, why: String) {
        self.hub.output(vec![(Tone::Error, format!("error: {why}"))]);
    }
}

impl Worker {
    async fn work(mut self) {
        let hub = self.run.hub.clone();
        self.list_models().await;
        self.list_servers().await;
        hub.finish(&self.shell);
        loop {
            let job = hub.next().await;
            // A Stop pressed after the last one ended is stale.
            while self.run.cancel.try_recv().is_ok() {}
            // Asked again here, since it may have waited a while.
            let unlocked = job.by.as_deref().is_some_and(|token| self.keys.unlocked(token));
            match job.what {
                What::Say { text, images } => match text.strip_prefix('/') {
                    Some(cmd) => {
                        hub.user(&text, &[], None);
                        self.command(cmd, unlocked, false, &job.page).await;
                    }
                    None => self.turn(&text, images).await,
                },
                What::Quiet(cmd) => self.command(&cmd, unlocked, true, &job.page).await,
                What::Rewind { n, expect, how } => self.rewind(n, &expect, how, &job.page).await,
                What::Models => self.list_models().await,
                What::Servers => self.list_servers().await,
                // Dropping `reply` says the page is locked.
                What::Settings(reply) if unlocked => drop(reply.send(settings_of(&self.shell))),
                What::Set { key, value, reply } if unlocked => {
                    let result = self.shell.change_setting(&key, value);
                    // The value itself might be in there.
                    let why = |e: anyhow::Error| if holds_key(&key) { "that value doesn't fit".into() } else { format!("{e:#}") };
                    let _ = reply.send(result.map(|()| settings_of(&self.shell)).map_err(why));
                }
                What::Settings(_) | What::Set { .. } => {}
            }
            hub.finish(&self.shell);
        }
    }

    async fn turn(&mut self, prompt: &str, mut images: Vec<String>) {
        let Self { shell, run, .. } = self;
        // A session can carry its own settings. Whatever they say, the hub
        // decides what runs without asking.
        shell.agent.config.auto_approve = false;
        // Anything /image attached.
        images.splice(0..0, std::mem::take(&mut shell.attachments));
        run.hub.user(prompt, &images, Some(shell.session.prompts().len() + 1));
        if run.drive(shell.agent.turn(&mut shell.session, prompt, images)).await.is_some() {
            if let Some(warning) = shell.context_warning().await {
                run.hub.output(vec![(Tone::Dim, warning)]);
            }
        }
    }

    async fn command(&mut self, cmd: &str, unlocked: bool, quiet: bool, page: &str) {
        let Self { shell, run, .. } = self;
        if let Err(why) = permit(cmd, unlocked) {
            return run.error(why);
        }
        if cmd.split_whitespace().next() == Some("help") {
            return run.hub.output(vec![(Tone::Normal, HELP.into())]);
        }
        let outcome = tokio::select! {
            outcome = shell.command(cmd) => outcome,
            _ = run.cancel.recv() => return run.hub.output(vec![(Tone::Dim, "[stopped]".into())]),
        };
        let show = |shell: &Shell, run: &Run, mut lines: Lines| {
            let secrets = secrets(&shell.agent.config);
            lines.iter_mut().for_each(|(_, text)| *text = scrub(text, &secrets));
            lines.retain(|(tone, _)| !quiet || *tone == Tone::Error);
            run.hub.output(lines);
        };
        match outcome {
            Outcome::Show(lines) => show(shell, run, lines),
            Outcome::ServersChanged(lines) => {
                show(shell, run, lines);
                self.list_servers().await;
            }
            Outcome::ModelsChanged(lines) => {
                show(shell, run, lines);
                self.list_models().await;
            }
            Outcome::Cleared => run.hub.reload(shell, vec![(Tone::Dim, "cleared".into())]),
            Outcome::Opened(notes) => run.hub.reload(shell, notes),
            Outcome::Compact => {
                if run.drive(shell.agent.compact(&mut shell.session)).await.is_some() {
                    run.hub.reload(shell, Lines::new());
                }
            }
            Outcome::Pull(pull) => {
                if let Some(lines) = run.drive(crate::shell::pull(&shell.agent, &pull)).await {
                    run.hub.output(lines);
                }
                self.list_models().await;
            }
            Outcome::Rewound { prompt, retry, notes } => self.rewound(prompt, retry, notes, page).await,
            // Refused by `permit`.
            Outcome::Quit => {}
        }
    }

    async fn rewind(&mut self, n: usize, expect: &str, how: How, page: &str) {
        let shell = &mut self.shell;
        let result = match &how {
            How::Edit => shell.rewind(Some(n), Some(expect), None).await,
            How::Retry(model) => shell.rewind(Some(n), Some(expect), model.as_deref()).await,
            How::Branch => shell.branch(n, Some(expect)).await,
        };
        match result {
            Ok((prompt, notes)) => self.rewound(prompt, matches!(how, How::Retry(_)), notes, page).await,
            Err(e) => self.run.error(format!("{e:#}")),
        }
    }

    /// The history now ends before `prompt`: send it again, or hand it back.
    async fn rewound(&mut self, prompt: String, retry: bool, notes: Lines, page: &str) {
        self.run.hub.reload(&self.shell, notes);
        let images = std::mem::take(&mut self.shell.attachments);
        match retry {
            true => self.turn(&prompt, images).await,
            false => self.run.hub.draft(page, &prompt, &images),
        }
    }

    async fn list_models(&mut self) {
        // With the backend down the list stays as it was; asking the model
        // something will say why.
        if let Ok(cards) = self.shell.agent.client.list_cards().await {
            let row = |c: &crate::ollama::ModelCard| {
                json!({
                    "name": c.name, "size": c.details.parameter_size, "can": c.notable_capabilities().join(", "), "vision": c.supports_vision(),
                    "family": c.details.family, "quant": c.details.quantization_level, "context": c.max_context(),
                })
            };
            self.run.hub.models(cards.iter().map(row).collect());
        }
    }

    async fn list_servers(&mut self) {
        let rows = crate::servers::rows(&self.shell.agent.config).await;
        let name = self.tailnet.get().map(|t| t.dns_name.as_str());
        let rows = rows.into_iter().map(|row| server_row(row, name));
        let rows = futures_util::future::join_all(rows).await;
        self.run.hub.servers(rows.into_iter().flatten().collect());
    }
}

/// A local server as the page lists it.
async fn server_row(row: crate::servers::Row, name: Option<&str>) -> Option<Value> {
    use crate::servers::Status;
    let (status, ours) = match row.status {
        Status::Missing(_) => return None,
        Status::Running { ours } => ("running", ours),
        Status::Starting => ("starting", true),
        Status::Exited => ("exited", false),
        Status::Stopped => ("stopped", false),
    };
    let running = status == "running";
    // An address of this machine's own is no use to another device, so see
    // whether the server is there under the tailnet name as well.
    let away = match name {
        Some(name) if running => tailnet_link(&row.url, name).await,
        _ => None,
    };
    let here = Some(row.url).filter(|u| running && (u.starts_with("http://") || u.starts_with("https://")));
    Some(json!({ "name": row.name, "status": status, "ours": ours, "here": here, "away": away }))
}

/// Where other devices on the tailnet can open the server at `url`: one that
/// listens on the tailnet itself, or that `tailscale serve` passes on.
async fn tailnet_link(url: &str, name: &str) -> Option<String> {
    let mut link = reqwest::Url::parse(url).ok()?;
    let port = link.port_or_known_default()?;
    link.set_host(Some(name)).ok()?;
    // HTTPS first, since an HTTPS port answers plain HTTP with an error page.
    for scheme in ["https", "http"] {
        link.set_scheme(scheme).ok()?;
        link.set_port(Some(port)).ok()?;
        if crate::servers::answers(link.as_str()).await {
            return Some(link.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests;
