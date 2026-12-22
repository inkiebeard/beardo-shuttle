//! Side-loaded local servers, such as ComfyUI: programs a machine may or may
//! not have, which shuttle can start, stop and open but never needs.
//!
//! What there is gets worked out afresh each time it is asked for: a ComfyUI
//! install is looked for, and `[[servers]]` in the config adds others. One
//! whose program or folder isn't on this machine is left out of the window.
//!
//! Unlike llama-server, these outlive shuttle: a render can run for longer
//! than the window is open. What shuttle started is noted on disk, so a later
//! run can stop it; one started any other way is never touched.

use crate::config::{data_dir, Config, ServerConfig};
use crate::shell::{Lines, Tone};
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

pub const USAGE: &str = "usage: /servers [start|stop|open|log] [name]";

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// Answering. `ours` if shuttle started it, and so may stop it.
    Running { ours: bool },
    /// Started by shuttle, not answering yet.
    Starting,
    Stopped,
    /// Started by shuttle, and ended without being asked to.
    Exited,
    /// Can't run on this machine, and why.
    Missing(String),
}

#[derive(Debug, Clone)]
pub struct Row {
    pub name: String,
    pub url: String,
    pub status: Status,
}

/// A process shuttle started. The start time tells it from a later process
/// that was given the same id.
#[derive(Serialize, Deserialize)]
struct Record {
    pid: u32,
    started: String,
}

/// Every server configured or found, whether or not it can run here.
pub fn all(config: &Config) -> Vec<ServerConfig> {
    let mut servers = config.servers.clone();
    if !servers.iter().any(|s| s.name == "comfyui") {
        servers.extend(find_comfyui());
    }
    servers
}

/// Every server and how it is doing.
pub async fn rows(config: &Config) -> Vec<Row> {
    futures_util::future::join_all(all(config).into_iter().map(|s| async move {
        let status = status(&s).await;
        Row { name: s.name, url: s.url, status }
    }))
    .await
}

/// `/servers ...` and `shuttle servers ...`.
pub async fn command(config: &Config, arg: &str) -> Result<Lines> {
    let words: Vec<&str> = arg.split_whitespace().collect();
    let (action, name) = match words[..] {
        [] => return Ok(list(&rows(config).await)),
        [action] => (action, None),
        [action, name] => (action, Some(name)),
        _ => bail!(USAGE),
    };
    if !["start", "stop", "open", "log"].contains(&action) {
        bail!(USAGE);
    }
    let server = pick(all(config), name)?;
    check_name(&server.name)?;
    let name = &server.name;
    Ok(match action {
        "start" => start(&server).await?,
        "stop" => stop(&server).await?,
        "open" => {
            if !matches!(status(&server).await, Status::Running { .. }) {
                bail!("{name} isn't answering at {}; /servers shows how it is doing", server.url);
            }
            open(&server.url)?;
            vec![(Tone::Normal, format!("opened {}", server.url))]
        }
        _ => vec![(Tone::Normal, log_tail(name, 30)?), (Tone::Dim, format!("full log: {}", log_path(name).display()))],
    })
}

fn list(rows: &[Row]) -> Lines {
    if rows.is_empty() {
        return vec![(Tone::Dim, "no local servers on this machine; add one as [[servers]] in the config".into())];
    }
    rows.iter()
        .map(|r| {
            let (tone, status) = match &r.status {
                Status::Running { ours: true } => (Tone::Accent, "running".to_string()),
                Status::Running { ours: false } => (Tone::Accent, "running (not started by shuttle)".into()),
                Status::Starting => (Tone::Normal, "starting".into()),
                Status::Stopped => (Tone::Normal, "stopped".into()),
                Status::Exited => (Tone::Error, format!("exited; /servers log {}", r.name)),
                Status::Missing(why) => (Tone::Dim, format!("not on this machine: {why}")),
            };
            (tone, format!("{:<16} {:<28} {status}", r.name, r.url))
        })
        .collect()
}

/// The server called `name`, or the only one there is.
fn pick(mut servers: Vec<ServerConfig>, name: Option<&str>) -> Result<ServerConfig> {
    match name {
        Some(name) => match servers.iter().position(|s| s.name == name) {
            Some(i) => Ok(servers.swap_remove(i)),
            None => bail!("no server `{name}`; /servers lists them"),
        },
        None if servers.len() == 1 => Ok(servers.remove(0)),
        None => bail!("which one? {USAGE}"),
    }
}

/// Names become file names.
fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("server name `{name}` may only have letters, digits, `-` and `_`");
    }
    Ok(())
}

async fn status(server: &ServerConfig) -> Status {
    let record = read_record(&server.name);
    let ours = record.as_ref().is_some_and(is_alive);
    if answers(&server.url).await {
        Status::Running { ours }
    } else if ours {
        Status::Starting
    } else if let Err(e) = program(server) {
        Status::Missing(format!("{e:#}"))
    } else if record.is_some() {
        Status::Exited
    } else {
        Status::Stopped
    }
}

/// Whether anything speaks HTTP there; which page it serves doesn't matter.
pub async fn answers(url: &str) -> bool {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(2))
        .build();
    match client {
        Ok(c) => c.get(url).send().await.is_ok(),
        Err(_) => false,
    }
}

/// The program to run, if it and its folder are on this machine.
fn program(server: &ServerConfig) -> Result<PathBuf> {
    if !server.dir.is_empty() && !crate::tts::expand(&server.dir).is_dir() {
        bail!("no folder {}", server.dir);
    }
    let command = crate::tts::expand(&server.command);
    if command.components().count() > 1 {
        if command.is_absolute() && command.is_file() {
            return Ok(command);
        }
        bail!("no program {} (it must be a full path or a name on PATH)", server.command);
    }
    let file = if cfg!(windows) && command.extension().is_none() { command.with_extension("exe") } else { command };
    std::env::var_os("PATH")
        .iter()
        .flat_map(std::env::split_paths)
        .map(|d| d.join(&file))
        .find(|p| !file.as_os_str().is_empty() && p.is_file())
        .with_context(|| format!("no `{}` on PATH", server.command))
}

async fn start(server: &ServerConfig) -> Result<Lines> {
    let name = &server.name;
    match status(server).await {
        Status::Running { .. } => return Ok(vec![(Tone::Dim, format!("{name} is already running at {}", server.url))]),
        Status::Starting => return Ok(vec![(Tone::Dim, format!("{name} is still starting"))]),
        Status::Missing(why) => bail!("{name} can't run on this machine: {why}"),
        Status::Stopped | Status::Exited => {}
    }
    std::fs::create_dir_all(state_dir())?;
    let log = std::fs::File::create(log_path(name))?;
    let mut cmd = tokio::process::Command::new(program(server)?);
    cmd.args(&server.args).envs(&server.env);
    if !server.dir.is_empty() {
        cmd.current_dir(crate::tts::expand(&server.dir));
    }
    cmd.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
    detach(&mut cmd);
    let mut child = cmd.spawn().with_context(|| format!("starting {name}"))?;
    let pid = child.id().context("it ended at once")?;
    // Long enough to catch a missing module or a bad argument; loading
    // carries on after this, and /servers tells when it is done.
    let since = Instant::now();
    let mut noted = false;
    while since.elapsed() < Duration::from_millis(1500) {
        if let Some(exit) = child.try_wait()? {
            let _ = std::fs::remove_file(record_path(name));
            bail!("{name} stopped straight away ({exit}). Its last lines:\n{}", log_tail(name, 12)?);
        }
        if !noted {
            if let Some(started) = started_at(pid) {
                std::fs::write(record_path(name), serde_json::to_string(&Record { pid, started })?)?;
                noted = true;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(vec![
        (Tone::Normal, format!("starting {name} at {}", server.url)),
        (Tone::Dim, "it keeps running when shuttle closes; /servers shows when it is ready".into()),
    ])
}

async fn stop(server: &ServerConfig) -> Result<Lines> {
    let name = &server.name;
    let Some(record) = read_record(name).filter(is_alive) else {
        let _ = std::fs::remove_file(record_path(name));
        if answers(&server.url).await {
            bail!("shuttle didn't start the {name} running at {}, so it won't stop it; stop it where it was started", server.url);
        }
        return Ok(vec![(Tone::Dim, format!("{name} isn't running"))]);
    };
    end(record.pid, false);
    let since = Instant::now();
    while is_alive(&record) {
        if since.elapsed() > Duration::from_secs(10) {
            end(record.pid, true);
            tokio::time::sleep(Duration::from_millis(500)).await;
            if is_alive(&record) {
                bail!("{name} (process {}) would not stop", record.pid);
            }
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let _ = std::fs::remove_file(record_path(name));
    Ok(vec![(Tone::Normal, format!("stopped {name}"))])
}

fn state_dir() -> PathBuf {
    data_dir().join("servers")
}

fn log_path(name: &str) -> PathBuf {
    state_dir().join(format!("{name}.log"))
}

fn record_path(name: &str) -> PathBuf {
    state_dir().join(format!("{name}.json"))
}

fn read_record(name: &str) -> Option<Record> {
    serde_json::from_str(&std::fs::read_to_string(record_path(name)).ok()?).ok()
}

fn log_tail(name: &str, n: usize) -> Result<String> {
    let bytes = std::fs::read(log_path(name)).with_context(|| format!("shuttle has no log for {name}"))?;
    // Colours meant for a terminal would show as codes.
    static CODES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]").unwrap());
    let text = String::from_utf8_lossy(&bytes);
    let text = CODES.replace_all(&text, "");
    let lines: Vec<&str> = text.lines().collect();
    Ok(lines[lines.len().saturating_sub(n)..].join("\n"))
}

fn is_alive(record: &Record) -> bool {
    started_at(record.pid).is_some_and(|s| s == record.started)
}

/// When process `pid` started, in whatever form the system gives it; None
/// if there is no such process.
#[cfg(target_os = "linux")]
fn started_at(pid: u32) -> Option<String> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The program's name, in brackets, may hold spaces and brackets itself.
    let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    (*fields.first()? != "Z").then(|| fields.get(19).map(|s| s.to_string()))?
}

#[cfg(all(unix, not(target_os = "linux")))]
fn started_at(pid: u32) -> Option<String> {
    let out = std::process::Command::new("/bin/ps")
        .args(["-o", "stat=,lstart=", "-p", &pid.to_string()])
        .env("LC_ALL", "C")
        .env("TZ", "UTC")
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let (state, started) = text.trim().split_once(char::is_whitespace)?;
    (!state.starts_with('Z')).then(|| started.trim().to_string())
}

#[cfg(windows)]
fn started_at(pid: u32) -> Option<String> {
    let script = format!("(Get-Process -Id {pid} -ErrorAction Stop).StartTime.Ticks");
    let out = quiet_command("powershell").args(["-NoProfile", "-Command", &script]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
fn quiet_command(program: &str) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    let mut cmd = std::process::Command::new(program);
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// Cut the server loose from this terminal, so neither Ctrl-C nor closing
/// the window reaches it.
fn detach(cmd: &mut tokio::process::Command) {
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    // SAFETY: setsid is async-signal-safe and touches no memory.
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| if libc::setsid() == -1 { Err(std::io::Error::last_os_error()) } else { Ok(()) });
    }
}

/// End a server and what it started: as Ctrl-C would, or by `force`.
fn end(pid: u32, force: bool) {
    // `detach` made it the leader of a process group with its own id.
    #[cfg(unix)]
    unsafe {
        libc::kill(-(pid as i32), if force { libc::SIGKILL } else { libc::SIGINT });
    }
    // Windows can't send Ctrl-C to a program with no console here.
    #[cfg(windows)]
    {
        let _ = force;
        let _ = quiet_command("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    }
}

/// Open a page in the default browser.
fn open(url: &str) -> Result<()> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        bail!("not a web address: {url}");
    }
    let (program, args): (&str, &[&str]) = if cfg!(target_os = "macos") {
        ("open", &[])
    } else if cfg!(windows) {
        ("rundll32", &["url.dll,FileProtocolHandler"])
    } else {
        ("xdg-open", &[])
    };
    let status = std::process::Command::new(program)
        .args(args)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .with_context(|| format!("running {program}"))?;
    if !status.success() {
        bail!("{program} could not open {url}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Finding ComfyUI.

/// An install in Comfy Desktop's own list of them.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct Install {
    install_path: String,
    adopted_base_dir: Option<String>,
    adopted_python_path: Option<PathBuf>,
    launch_args: String,
    input_dir: Option<String>,
    output_dir: Option<String>,
    use_shared_models: bool,
}

/// ComfyUI, if it is installed here: by Comfy Desktop, else in `~/ComfyUI`.
fn find_comfyui() -> Option<ServerConfig> {
    let desktop = dirs::config_dir().map(|d| d.join("Comfy Desktop"));
    desktop.and_then(|d| comfy_desktop(&d)).or_else(|| {
        let install = Install { install_path: dirs::home_dir()?.join("ComfyUI").display().to_string(), ..Default::default() };
        comfyui(&install, None)
    })
}

fn comfy_desktop(dir: &Path) -> Option<ServerConfig> {
    let raw = std::fs::read_to_string(dir.join("installations.json")).ok()?;
    // One entry of an unknown shape shouldn't hide the others.
    let installs: Vec<serde_json::Value> = serde_json::from_str(&raw).ok()?;
    let models = Some(dir.join("shared_model_paths.yaml")).filter(|p| p.is_file());
    installs.into_iter().filter_map(|v| serde_json::from_value(v).ok()).find_map(|i: Install| comfyui(&i, models.as_deref()))
}

/// How to run an install, if both ComfyUI and a Python for it are there.
fn comfyui(install: &Install, shared_models: Option<&Path>) -> Option<ServerConfig> {
    if install.install_path.is_empty() {
        return None; // Comfy Cloud
    }
    let root = Path::new(&install.install_path);
    let code = [root.join("ComfyUI"), root.to_path_buf()].into_iter().find(|d| d.join("main.py").is_file())?;
    let in_venv = if cfg!(windows) { "Scripts/python.exe" } else { "bin/python3" };
    let mut pythons: Vec<PathBuf> = install.adopted_python_path.iter().cloned().collect();
    for dir in [&code, root] {
        pythons.extend([dir.join(".venv").join(in_venv), dir.join("venv").join(in_venv)]);
    }
    pythons.push(root.join("python_embeded/python.exe")); // the Windows portable build, spelled so
    let python = pythons.into_iter().find(|p| p.is_file())?;

    let mut args = vec!["main.py".to_string()];
    let paths = [
        ("--base-directory", &install.adopted_base_dir),
        ("--input-directory", &install.input_dir),
        ("--output-directory", &install.output_dir),
    ];
    for (flag, path) in paths {
        if let Some(path) = path.as_ref().filter(|p| Path::new(p).is_dir()) {
            args.extend([flag.to_string(), path.clone()]);
        }
    }
    if let Some(models) = shared_models.filter(|_| install.use_shared_models) {
        args.extend(["--extra-model-paths-config".to_string(), models.display().to_string()]);
    }
    args.extend(install.launch_args.split_whitespace().map(str::to_string));
    let port = args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1)?.parse::<u16>().ok()).unwrap_or(8188);
    let mut env = std::collections::BTreeMap::new();
    if cfg!(target_os = "macos") {
        // Some models use operations Apple's GPU backend lacks.
        env.insert("PYTORCH_ENABLE_MPS_FALLBACK".to_string(), "1".to_string());
    }
    Some(ServerConfig {
        name: "comfyui".into(),
        url: format!("http://127.0.0.1:{port}"),
        command: python.display().to_string(),
        args,
        dir: code.display().to_string(),
        env,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = data_dir().join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: PathBuf) -> String {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "").unwrap();
        path.display().to_string()
    }

    #[test]
    fn comfyui_is_run_as_comfy_desktop_recorded_it() {
        let dir = temp("comfy-desktop");
        assert!(comfy_desktop(&dir).is_none(), "no Comfy Desktop");
        let write = |python: &str| {
            let installs = serde_json::json!([
                { "name": "Comfy Cloud", "remoteUrl": "https://cloud.comfy.org/" },
                { "installPath": dir.join("app"), "adoptedBaseDir": dir, "adoptedPythonPath": python,
                  "launchArgs": "--port 8000 --enable-manager", "useSharedModels": true, "inputDir": "/gone" },
            ]);
            std::fs::write(dir.join("installations.json"), installs.to_string()).unwrap();
        };
        let python = touch(dir.join("py/python3"));
        write(&python);
        assert!(comfy_desktop(&dir).is_none(), "recorded, but deleted since");
        touch(dir.join("app/ComfyUI/main.py"));
        let models = touch(dir.join("shared_model_paths.yaml"));
        let found = comfy_desktop(&dir).unwrap();
        assert_eq!(found.command, python);
        assert_eq!(found.url, "http://127.0.0.1:8000");
        let base = dir.display().to_string();
        let want = ["main.py", "--base-directory", &base, "--extra-model-paths-config", &models, "--port", "8000", "--enable-manager"];
        assert_eq!(found.args, want);
        write("/gone/python3");
        assert!(comfy_desktop(&dir).is_none(), "no Python to run it");
    }

    fn server(name: &str, command: &str, args: &[&str]) -> ServerConfig {
        // Port 9 (discard): nothing answers there.
        let args = args.iter().map(|a| a.to_string()).collect();
        ServerConfig { name: name.into(), url: "http://127.0.0.1:9".into(), command: command.into(), args, dir: String::new(), env: Default::default() }
    }

    #[tokio::test]
    async fn a_server_this_machine_lacks_is_missing_not_an_error() {
        assert!(matches!(status(&server("a", "no-such-program-here", &[])).await, Status::Missing(_)));
        let mut elsewhere = server("b", "sh", &[]);
        elsewhere.dir = "/no/such/folder".into();
        assert!(matches!(status(&elsewhere).await, Status::Missing(_)));
        assert!(start(&elsewhere).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn starts_and_stops_its_own() {
        let s = server("sleeper", "sh", &["-c", "printf '\\033[32mhello\\033[0m\\n'; sleep 60"]);
        start(&s).await.unwrap();
        assert_eq!(status(&s).await, Status::Starting);
        assert_eq!(log_tail("sleeper", 5).unwrap(), "hello");
        let record = read_record("sleeper").unwrap();
        stop(&s).await.unwrap();
        assert!(!is_alive(&record));
        assert_eq!(status(&s).await, Status::Stopped);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_start_shows_why() {
        let e = start(&server("broken", "sh", &["-c", "echo no module; exit 3"])).await.unwrap_err();
        assert!(e.to_string().contains("no module"), "{e}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn never_stops_what_it_did_not_start() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut s = server("foreign", "sh", &[]);
        s.url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let _ = stream.read(&mut [0; 1024]);
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nconnection: close\r\ncontent-length: 0\r\n\r\n");
            }
        });
        // A stale note whose process id now belongs to something else: us.
        std::fs::create_dir_all(state_dir()).unwrap();
        let stale = Record { pid: std::process::id(), started: "long ago".into() };
        std::fs::write(record_path("foreign"), serde_json::to_string(&stale).unwrap()).unwrap();
        assert_eq!(status(&s).await, Status::Running { ours: false });
        assert!(stop(&s).await.is_err());
    }
}
