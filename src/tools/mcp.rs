//! A small MCP (Model Context Protocol) client. Each configured server runs
//! as a child process speaking newline-delimited JSON-RPC over stdio. Its
//! tools are listed once at startup and registered as `<server>__<tool>`.
//!
//! Only what tools need is implemented: `initialize`, `tools/list` and
//! `tools/call`. A server's own requests (sampling, roots, ...) are refused
//! with "method not found", except `ping`.

use super::{truncate, Tool, MAX_OUTPUT};
use crate::config::McpServerConfig;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{oneshot, Mutex as AsyncMutex};

const PROTOCOL_VERSION: &str = "2025-06-18";

type Writer = AsyncMutex<Box<dyn AsyncWrite + Send + Unpin>>;
type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

/// One running server.
pub struct Client {
    server: String,
    writer: Arc<Writer>,
    pending: Pending,
    next_id: AtomicU64,
    /// The end of what the server wrote to stderr, for when it fails.
    stderr_tail: Arc<Mutex<String>>,
    /// Held so the process is killed if the client is ever dropped.
    _child: Option<Child>,
}

async fn write_line(writer: &Writer, msg: &Value) -> std::io::Result<()> {
    let mut line = msg.to_string();
    line.push('\n');
    let mut w = writer.lock().await;
    w.write_all(line.as_bytes()).await?;
    w.flush().await
}

impl Client {
    fn new(
        server: &str,
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: Box<dyn AsyncWrite + Send + Unpin>,
        child: Option<Child>,
    ) -> Arc<Self> {
        let writer = Arc::new(AsyncMutex::new(writer));
        let pending: Pending = Arc::default();
        tokio::spawn(read_loop(reader, writer.clone(), pending.clone()));
        Arc::new(Self {
            server: server.to_string(),
            writer,
            pending,
            next_id: AtomicU64::new(1),
            stderr_tail: Arc::default(),
            _child: child,
        })
    }

    fn watch_stderr(&self, stderr: impl AsyncRead + Send + Unpin + 'static) {
        let tail = self.stderr_tail.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut t = tail.lock().unwrap();
                t.push_str(&line);
                t.push('\n');
                if t.len() > 2000 {
                    let cut = t.ceil_char_boundary(t.len() - 2000);
                    t.drain(..cut);
                }
            }
        });
    }

    fn exited(&self) -> String {
        let tail = self.stderr_tail.lock().unwrap();
        match tail.trim() {
            "" => format!("MCP server `{}` exited", self.server),
            t => format!("MCP server `{}` exited; it said:\n{t}", self.server),
        }
    }

    async fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if write_line(&self.writer, &msg).await.is_err() {
            self.pending.lock().unwrap().remove(&id);
            bail!("{}", self.exited());
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok(result))) => Ok(result),
            Ok(Ok(Err(e))) if e == EXITED => bail!("{}", self.exited()),
            Ok(Ok(Err(e))) => bail!("MCP server `{}`: {e}", self.server),
            Ok(Err(_)) => bail!("{}", self.exited()),
            Err(_) => {
                self.pending.lock().unwrap().remove(&id);
                let _ = self.notify("notifications/cancelled", json!({ "requestId": id, "reason": "timed out" })).await;
                bail!("MCP server `{}` did not answer {method} within {}s", self.server, timeout.as_secs())
            }
        }
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        write_line(&self.writer, &msg).await.map_err(|_| anyhow::anyhow!("{}", self.exited()))
    }
}

/// Marks the failure handed to requests still waiting when the server goes.
const EXITED: &str = "\0exited";

/// Reads the server's output until it closes: answers go to whoever asked,
/// the server's own requests get a refusal, notifications are ignored.
async fn read_loop(reader: impl AsyncRead + Unpin, writer: Arc<Writer>, pending: Pending) {
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        // Servers sometimes log to stdout; anything that isn't JSON is noise.
        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
        match (msg.get("method").and_then(Value::as_str), msg.get("id")) {
            (Some(method), Some(id)) => {
                let reply = if method == "ping" {
                    json!({ "jsonrpc": "2.0", "id": id, "result": {} })
                } else {
                    json!({ "jsonrpc": "2.0", "id": id,
                            "error": { "code": -32601, "message": "method not supported by this client" } })
                };
                let _ = write_line(&writer, &reply).await;
            }
            (None, Some(id)) => {
                let Some(id) = id.as_u64() else { continue };
                let waiting = pending.lock().unwrap().remove(&id);
                if let Some(tx) = waiting {
                    let outcome = match msg.get("error") {
                        Some(e) => Err(e["message"].as_str().unwrap_or("request failed").to_string()),
                        None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(outcome);
                }
            }
            _ => {}
        }
    }
    let waiting: Vec<_> = pending.lock().unwrap().drain().collect();
    for (_, tx) in waiting {
        let _ = tx.send(Err(EXITED.to_string()));
    }
}

/// One of a server's tools, as the model sees it.
#[derive(Clone)]
pub struct McpTool {
    client: Arc<Client>,
    remote: String,
    local: String,
    description: String,
    schema: Value,
    confirm: bool,
    timeout: Duration,
}

/// Tool names go to the model as-is; keep them to what every API accepts.
fn local_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
    };
    let mut name = format!("{}__{}", clean(server), clean(tool));
    name.truncate(64);
    name
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str { &self.local }
    fn description(&self) -> &str { &self.description }
    fn parameters(&self) -> Value { self.schema.clone() }
    fn needs_confirmation(&self, _: &Value) -> bool { self.confirm }
    async fn call(&self, args: Value) -> Result<String> {
        let arguments = if args.is_object() { args } else { json!({}) };
        let result = self
            .client
            .request("tools/call", json!({ "name": self.remote, "arguments": arguments }), self.timeout)
            .await?;
        let text = render_content(&result);
        if result["isError"].as_bool() == Some(true) {
            bail!("{}", truncate(text, MAX_OUTPUT));
        }
        Ok(truncate(text, MAX_OUTPUT))
    }
}

/// A tool result's content blocks as the text the model can read.
fn render_content(result: &Value) -> String {
    let mut parts = vec![];
    for item in result["content"].as_array().into_iter().flatten() {
        let kind = item["type"].as_str().unwrap_or("");
        match kind {
            "text" => parts.push(item["text"].as_str().unwrap_or("").to_string()),
            "image" | "audio" => {
                parts.push(format!("[{kind} omitted: {}]", item["mimeType"].as_str().unwrap_or("unknown type")))
            }
            "resource" => {
                let r = &item["resource"];
                match r["text"].as_str() {
                    Some(text) => parts.push(text.to_string()),
                    None => parts.push(format!("[binary resource {}]", r["uri"].as_str().unwrap_or(""))),
                }
            }
            "resource_link" => parts.push(format!("[resource: {}]", item["uri"].as_str().unwrap_or(""))),
            _ => {}
        }
    }
    if parts.is_empty() {
        return match result.get("structuredContent") {
            Some(s) => s.to_string(),
            None => "(no output)".into(),
        };
    }
    parts.join("\n")
}

/// Initialise the connection and list the server's tools.
async fn handshake(client: &Arc<Client>, cfg: &McpServerConfig) -> Result<Vec<McpTool>> {
    let wait = Duration::from_secs(cfg.startup_timeout_secs);
    let init = client
        .request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "beardo-shuttle", "version": env!("CARGO_PKG_VERSION") },
            }),
            wait,
        )
        .await?;
    client.notify("notifications/initialized", json!({})).await?;
    if !init["capabilities"]["tools"].is_object() {
        return Ok(vec![]);
    }

    let mut tools = vec![];
    let mut cursor: Option<String> = None;
    loop {
        let params = cursor.as_ref().map_or_else(|| json!({}), |c| json!({ "cursor": c }));
        let page = client.request("tools/list", params, wait).await?;
        for t in page["tools"].as_array().into_iter().flatten() {
            let Some(remote) = t["name"].as_str() else { continue };
            let schema = match &t["inputSchema"] {
                s if s["type"] == "object" => s.clone(),
                _ => json!({ "type": "object", "properties": {} }),
            };
            let about = t["description"].as_str().or(t["title"].as_str()).unwrap_or("");
            tools.push(McpTool {
                client: client.clone(),
                remote: remote.to_string(),
                local: local_name(&cfg.name, remote),
                description: format!("{about} (MCP server: {})", cfg.name).trim_start().to_string(),
                schema,
                confirm: cfg.confirm && !cfg.allow.iter().any(|a| a == remote),
                timeout: Duration::from_secs(cfg.timeout_secs),
            });
        }
        cursor = page["nextCursor"].as_str().map(String::from);
        if cursor.is_none() {
            return Ok(tools);
        }
    }
}

fn spawn(cfg: &McpServerConfig) -> Result<Child> {
    let build = |via_cmd: bool| {
        let mut cmd = if via_cmd {
            // Windows only finds `npx` and friends (really `npx.cmd`) through cmd.
            let mut c = Command::new("cmd");
            c.arg("/C").arg(&cfg.command);
            c
        } else {
            Command::new(&cfg.command)
        };
        cmd.args(&cfg.args)
            .envs(&cfg.env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        // Its own group, so Ctrl-C at the terminal reaches shuttle alone.
        #[cfg(unix)]
        cmd.process_group(0);
        cmd
    };
    let child = match build(false).spawn() {
        Ok(child) => child,
        Err(e) if cfg!(windows) && e.kind() == std::io::ErrorKind::NotFound => {
            build(true).spawn().with_context(|| format!("starting `{}`", cfg.command))?
        }
        Err(e) => return Err(e).with_context(|| format!("starting `{}`", cfg.command)),
    };
    // shuttle exits without running destructors, so kill_on_drop is not enough.
    crate::llamacpp::reap_with_shuttle(&child);
    Ok(child)
}

async fn connect(cfg: &McpServerConfig) -> Result<Vec<McpTool>> {
    let mut child = spawn(cfg)?;
    let stdout = child.stdout.take().context("no stdout")?;
    let stdin = child.stdin.take().context("no stdin")?;
    let stderr = child.stderr.take().context("no stderr")?;
    let client = Client::new(&cfg.name, stdout, Box::new(stdin), Some(child));
    client.watch_stderr(stderr);
    let within = Duration::from_secs(cfg.startup_timeout_secs);
    match tokio::time::timeout(within, handshake(&client, cfg)).await {
        Ok(found) => found,
        Err(_) => bail!("no answer within {}s", within.as_secs()),
    }
}

static TOOLS: OnceLock<Vec<McpTool>> = OnceLock::new();

/// Start every configured server, in parallel, and keep their tools for
/// `tools()`. Returns a line per server for the user to see. A server that
/// fails is reported and skipped; it never stops shuttle starting.
pub async fn start(servers: &[McpServerConfig]) -> Vec<String> {
    if TOOLS.get().is_some() || servers.is_empty() {
        return vec![];
    }
    let mut notes = vec![];
    let mut seen = HashSet::new();
    let mut wanted = vec![];
    for s in servers {
        // The name is the prefix of every tool, so it has to be unique.
        if !seen.insert(local_name(&s.name, "")) {
            notes.push(format!("[mcp {}: skipped, another server has this name]", s.name));
        } else {
            wanted.push(s);
        }
    }
    let results = futures_util::future::join_all(wanted.iter().map(|s| async move { (*s, connect(s).await) })).await;
    let mut tools = vec![];
    for (cfg, result) in results {
        match result {
            Ok(found) => {
                notes.push(format!("[mcp {}: {} tool{}]", cfg.name, found.len(), if found.len() == 1 { "" } else { "s" }));
                tools.extend(found);
            }
            Err(e) => notes.push(format!("[mcp {} failed to start: {e:#}]", cfg.name)),
        }
    }
    let _ = TOOLS.set(tools);
    notes
}

/// The tools of every server `start` brought up, for a fresh registry.
pub fn tools() -> Vec<Box<dyn Tool>> {
    TOOLS.get().into_iter().flatten().cloned().map(|t| Box::new(t) as Box<dyn Tool>).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{duplex, split};

    fn config(confirm: bool, allow: &[&str]) -> McpServerConfig {
        McpServerConfig {
            name: "fake".into(),
            command: String::new(),
            args: vec![],
            env: Default::default(),
            confirm,
            allow: allow.iter().map(|s| s.to_string()).collect(),
            startup_timeout_secs: 5,
            timeout_secs: 5,
        }
    }

    /// A server in memory that answers like a real one.
    fn fake_server() -> Arc<Client> {
        let (client_io, server_io) = duplex(16 * 1024);
        let (cr, cw) = split(client_io);
        let (sr, mut sw) = split(server_io);
        tokio::spawn(async move {
            let mut lines = BufReader::new(sr).lines();
            while let Some(line) = lines.next_line().await.unwrap() {
                let m: Value = serde_json::from_str(&line).unwrap();
                let Some(id) = m.get("id") else { continue };
                let reply = match m["method"].as_str().unwrap() {
                    "initialize" => json!({ "protocolVersion": PROTOCOL_VERSION, "capabilities": { "tools": {} } }),
                    "tools/list" if m["params"].get("cursor").is_none() => json!({
                        "tools": [{ "name": "echo", "description": "Echo text back",
                                    "inputSchema": { "type": "object", "properties": { "text": { "type": "string" } } } }],
                        "nextCursor": "page2",
                    }),
                    "tools/list" => json!({ "tools": [{ "name": "needs.fix", "inputSchema": {} }] }),
                    "tools/call" if m["params"]["name"] == "echo" => {
                        json!({ "content": [{ "type": "text", "text": m["params"]["arguments"]["text"] }] })
                    }
                    "tools/call" => json!({ "isError": true, "content": [{ "type": "text", "text": "boom" }] }),
                    _ => {
                        let e = json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "nope" } });
                        sw.write_all(format!("{e}\n").as_bytes()).await.unwrap();
                        continue;
                    }
                };
                let r = json!({ "jsonrpc": "2.0", "id": id, "result": reply });
                sw.write_all(format!("{r}\n").as_bytes()).await.unwrap();
            }
        });
        Client::new("fake", cr, Box::new(cw), None)
    }

    #[tokio::test]
    async fn lists_tools_across_pages_and_calls_them() {
        let client = fake_server();
        let tools = handshake(&client, &config(true, &[])).await.unwrap();
        let names: Vec<_> = tools.iter().map(|t| t.name().to_string()).collect();
        assert_eq!(names, ["fake__echo", "fake__needs_fix"]);
        assert!(tools[0].description().contains("Echo text back"));
        // A schema without `type: object` is replaced so providers accept it.
        assert_eq!(tools[1].parameters()["type"], "object");

        assert_eq!(tools[0].call(json!({ "text": "hi" })).await.unwrap(), "hi");
        // A tool that reports isError becomes a failure carrying its text.
        let boom = McpTool { remote: "other".into(), ..tools[0].clone() };
        assert_eq!(boom.call(json!({})).await.unwrap_err().to_string(), "boom");
    }

    #[tokio::test]
    async fn confirmation_follows_the_server_config() {
        let client = fake_server();
        let asks = |t: &McpTool| t.needs_confirmation(&json!({}));
        let tools = handshake(&client, &config(true, &["echo"])).await.unwrap();
        assert!(!asks(&tools[0]) && asks(&tools[1]));
        let tools = handshake(&client, &config(false, &[])).await.unwrap();
        assert!(!asks(&tools[0]) && !asks(&tools[1]));
    }

    #[tokio::test]
    async fn a_server_that_never_answers_times_out_and_one_that_dies_is_reported() {
        let (client_io, server_io) = duplex(1024);
        let (cr, cw) = split(client_io);
        let client = Client::new("silent", cr, Box::new(cw), None);
        let err = client.request("tools/list", json!({}), Duration::from_millis(50)).await.unwrap_err();
        assert!(err.to_string().contains("did not answer"), "{err}");

        let waiting = tokio::spawn({
            let client = client.clone();
            async move { client.request("tools/list", json!({}), Duration::from_secs(5)).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(server_io);
        let err = waiting.await.unwrap().unwrap_err();
        assert!(err.to_string().contains("exited"), "{err}");
    }

    /// The same handshake against a real child process, to cover spawning,
    /// stdio plumbing and the stderr capture. Skipped where there is no Python.
    #[tokio::test]
    async fn talks_to_a_real_server_process_and_reports_one_that_fails() {
        const SERVER: &str = r#"
import sys, json
print("not json, ignored")
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize": r = {"capabilities": {"tools": {}}}
    elif m["method"] == "tools/list": r = {"tools": [{"name": "shout", "inputSchema": {"type": "object"}}]}
    else: r = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].upper()}]}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#;
        let Some(python) = ["python", "python3"].into_iter().find(|p| {
            std::process::Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success())
        }) else {
            return;
        };
        let cfg = |script: &str| McpServerConfig {
            command: python.into(),
            args: vec!["-c".into(), script.into()],
            ..config(true, &[])
        };

        let tools = connect(&cfg(SERVER)).await.unwrap();
        assert_eq!(tools[0].name(), "fake__shout");
        assert_eq!(tools[0].call(json!({ "text": "hi" })).await.unwrap(), "HI");

        let dies = "import sys; sys.stderr.write('bad config\\n'); sys.exit(3)";
        let err = format!("{:#}", connect(&cfg(dies)).await.err().unwrap());
        assert!(err.contains("exited") && err.contains("bad config"), "{err}");
        let missing = McpServerConfig { command: "no-such-program-xyz".into(), ..config(true, &[]) };
        assert!(connect(&missing).await.is_err());
    }

    #[test]
    fn names_are_safe_and_bounded() {
        assert_eq!(local_name("my server", "do.thing"), "my_server__do_thing");
        assert_eq!(local_name("s", &"x".repeat(100)).len(), 64);
    }

    #[test]
    fn renders_every_kind_of_content() {
        let r = json!({ "content": [
            { "type": "text", "text": "a" },
            { "type": "image", "mimeType": "image/png", "data": "..." },
            { "type": "resource", "resource": { "uri": "file:///x", "text": "body" } },
            { "type": "resource_link", "uri": "file:///y" },
        ]});
        assert_eq!(render_content(&r), "a\n[image omitted: image/png]\nbody\n[resource: file:///y]");
        assert_eq!(render_content(&json!({ "structuredContent": { "n": 1 } })), r#"{"n":1}"#);
        assert_eq!(render_content(&json!({})), "(no output)");
    }
}
