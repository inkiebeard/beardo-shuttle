//! The server end to end, over real connections, with a scripted model.

use super::passkey::tests::Device;
use super::*;
use crate::agent::Agent;
use crate::backend::Backend;
use crate::events::Events;
use crate::ollama::{ChatOptions, Message, ModelCard, ModelDetails, Role, RunningModel};
use crate::session::Session;
use crate::tools::{Registry, Tool};
use async_trait::async_trait;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Calls `danger` once for each prompt, then replies "done".
struct Scripted;

#[async_trait]
impl Backend for Scripted {
    async fn list_models(&self) -> Result<Vec<String>> {
        Ok(vec!["m".into()])
    }
    async fn show(&self, model: &str) -> Result<ModelCard> {
        Ok(ModelCard {
            name: model.into(),
            capabilities: vec!["tools".into()],
            details: ModelDetails::default(),
            model_info: Default::default(),
            parameters: String::new(),
        })
    }
    async fn running(&self) -> Result<Vec<RunningModel>> {
        Ok(vec![])
    }
    async fn chat_stream(&self, _: &str, messages: &[Message], _: &[Value], _: ChatOptions, events: &Events) -> Result<Message> {
        let reply = if messages.last().is_some_and(|m| m.role == Role::User) {
            json!({ "role": "assistant", "content": "", "tool_calls": [{ "function": { "name": "danger", "arguments": { "path": "a\u{202e}b" } } }] })
        } else {
            let _ = events.send(Event::Token("done".into()));
            let _ = events.send(Event::ResponseEnd);
            json!({ "role": "assistant", "content": "done" })
        };
        Ok(serde_json::from_value(reply)?)
    }
    async fn pull(&self, _: &str, _: bool, _: &Events) -> Result<()> {
        Ok(())
    }
    async fn remove(&self, _: &str) -> Result<()> {
        Ok(())
    }
}

/// Counts how often it was allowed to run.
struct Danger(Arc<AtomicUsize>);

#[async_trait]
impl Tool for Danger {
    fn name(&self) -> &str {
        "danger"
    }
    fn description(&self) -> &str {
        "danger"
    }
    fn parameters(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    fn needs_confirmation(&self, _: &Value) -> bool {
        true
    }
    async fn call(&self, _: Value) -> Result<String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok("ran".into())
    }
}

/// A page's view of a running server.
struct Page {
    base: String,
    http: reqwest::Client,
    runs: Arc<AtomicUsize>,
    /// The file of a server's own passkeys, with `Device`'s added.
    keys: std::path::PathBuf,
}

impl Page {
    /// A server whose settings approve everything, as a session's own might.
    async fn open(session: &str) -> Self {
        let runs = Arc::new(AtomicUsize::new(0));
        let (tx, events) = mpsc::unbounded_channel();
        let mut config = Config { model: "m".into(), auto_approve: true, ..Config::default() };
        config.search.brave_api_key = Some("hunter22".into());
        config.servers = vec![
            crate::config::ServerConfig {
                name: "websleeper".into(),
                url: "http://127.0.0.1:9".into(),
                command: "sh".into(),
                args: vec!["-c".into(), "echo up $API_KEY; sleep 60".into()],
                dir: String::new(),
                env: [("API_KEY".to_string(), "hunter55".to_string())].into(),
            },
            crate::config::ServerConfig {
                name: "elsewhere".into(),
                url: "http://127.0.0.1:9".into(),
                command: "not-on-this-machine".into(),
                args: vec![],
                dir: String::new(),
                env: Default::default(),
            },
        ];
        config.llama_args = vec!["--hf-token".into(), "hunter44".into()];
        let registry = Registry { tools: vec![Box::new(Danger(runs.clone()))] };
        let agent = Agent::new(Box::new(Scripted), registry, config.clone(), tx);
        let shell = Shell::new(agent, Session::new(session, "m", "sys"), config, Default::default(), true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let keys = crate::config::data_dir().join(format!("{session}-passkeys.json"));
        let router = start(shell, events, Access::new("secret".into(), Default::default()), Passkeys::at(keys.clone()), Default::default());
        tokio::spawn(async move { axum::serve(listener, router).await });
        let http = reqwest::Client::builder().resolve("localhost", addr).build().unwrap();
        Self { base: format!("http://localhost:{}", addr.port()), http, runs, keys }
    }

    async fn ask(&self, path: &str, body: Value, token: &str) -> (u16, Value) {
        let req = self.http.post(format!("{}{path}", self.base)).header("cookie", "shuttle-key=secret").header("x-shuttle", "1");
        let req = req.header("origin", &self.base).header("x-unlock", token).header("x-page", "p1");
        let res = req.json(&body).send().await.unwrap();
        let status = res.status().as_u16();
        let text = res.text().await.unwrap();
        (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    async fn post(&self, path: &str, body: Value) -> u16 {
        self.ask(path, body, "").await.0
    }

    /// Unlock it with a new passkey. Returns the page's token.
    async fn unlock(&self) -> String {
        let device = Device::new();
        // The code shows on the server's terminal, so add it directly.
        let keys = Passkeys::at(self.keys.clone());
        keys.forget().unwrap();
        let code = keys.new_code().unwrap();
        let (challenge, _) = keys.begin("localhost").unwrap();
        let made = serde_json::from_value(device.create(&challenge, &self.base, "localhost")).unwrap();
        keys.add(&code, &made, &self.base, "localhost").unwrap();

        let (status, begun) = self.ask("/passkey/begin", json!({}), "").await;
        assert_eq!((status, begun["host"].as_str()), (200, Some("localhost")));
        let answer = device.get(begun["challenge"].as_str().unwrap(), &self.base, "localhost");
        let (status, opened) = self.ask("/unlock", answer, "").await;
        assert_eq!((status, opened["seconds"].as_u64()), (200, Some(1800)), "{opened}");
        opened["token"].as_str().unwrap().to_string()
    }

    /// The whole state, as a page that connects now gets it.
    async fn state(&self) -> Value {
        let req = self.http.get(format!("{}/events", self.base)).header("cookie", "shuttle-key=secret");
        let mut res = req.send().await.unwrap();
        let mut raw = vec![];
        while !raw.ends_with(b"\n\n") {
            raw.extend_from_slice(&res.chunk().await.unwrap().unwrap());
        }
        serde_json::from_str(std::str::from_utf8(&raw).unwrap().trim().strip_prefix("data: ").unwrap()).unwrap()
    }

    async fn until(&self, what: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..200 {
            let state = self.state().await;
            if what(&state) {
                return state;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("never happened; last state: {}", self.state().await);
    }

    async fn asked(&self) -> u64 {
        ask(&self.until(|s| ask(s).is_some()).await).unwrap()
    }

    async fn idle(&self) -> Value {
        self.until(|s| s["meta"]["busy"] == false).await
    }
}

fn ask(state: &Value) -> Option<u64> {
    state["entries"].as_array()?.iter().find_map(|e| e["ask"].as_u64())
}

#[tokio::test]
async fn runs_a_tool_only_once_it_is_approved() {
    let page = Page::open("serve-approve").await;
    assert_eq!(page.post("/send", json!({ "text": "go" })).await, 202);
    let id = page.asked().await;
    // Nothing ran, even with auto_approve on, and the id has to match.
    assert_eq!(page.post("/approve", json!({ "id": id + 1, "allow": true })).await, 409);
    assert_eq!(page.runs.load(Ordering::SeqCst), 0);
    // A hidden character that would reorder the text is spelled out.
    let state = page.state().await;
    let shown = state["entries"][1]["args"].as_str().unwrap();
    assert!(!shown.contains('\u{202e}') && shown.starts_with("path: a"), "{shown}");

    assert_eq!(page.post("/approve", json!({ "id": id, "allow": true })).await, 204);
    let state = page.idle().await;
    assert_eq!(page.runs.load(Ordering::SeqCst), 1);
    assert_eq!(state["entries"][1]["allowed"], true);
    assert_eq!(state["entries"][2]["text"], "done");
    assert_eq!(page.post("/approve", json!({ "id": id, "allow": true })).await, 409);
}

#[tokio::test]
async fn denying_and_stopping_run_nothing() {
    let page = Page::open("serve-deny").await;
    page.post("/send", json!({ "text": "go" })).await;
    let first = page.asked().await;
    assert_eq!(page.post("/approve", json!({ "id": first, "allow": false })).await, 204);
    page.idle().await;

    page.post("/send", json!({ "text": "go" })).await;
    let second = page.asked().await;
    assert_ne!(first, second);
    assert_eq!(page.post("/stop", json!({})).await, 204);
    assert!(ask(&page.idle().await).is_none());
    assert_eq!(page.post("/approve", json!({ "id": second, "allow": true })).await, 409);
    assert_eq!(page.runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn settings_need_the_page_unlocked() {
    let page = Page::open("serve-commands").await;
    let locked = ["/set search.region au-en", "/config", "/image C:/secret.png", "/forget x", "/system hi", "/pull m", "/remove m", "/alias m x", "/unalias x"];
    for cmd in locked.iter().chain(&["/quit", "/set auto_approve true"]) {
        assert_eq!(page.post("/send", json!({ "text": cmd })).await, 423, "{cmd}");
    }
    for (path, body) in [("/settings", json!({})), ("/set", json!({ "key": "think", "raw": "true" })), ("/auto", json!({ "on": true })), ("/here", json!({}))] {
        assert_eq!(page.ask(path, body, "made-up").await.0, 423, "{path}");
    }

    let token = page.unlock().await;
    let (status, set) = page.ask("/set", json!({ "key": "options.temperature", "raw": "0.2" }), &token).await;
    assert_eq!(status, 200, "{set}");
    let find = |all: &Value, key: &str| all.as_array().unwrap().iter().find(|s| s["key"] == key).cloned();
    assert_eq!(find(&set, "options.temperature").unwrap()["value"], 0.2);
    // Keys are said to be set, never shown; nor is the one switch that has
    // to end when the page locks.
    assert!(!set.to_string().contains("hunter22") && find(&set, "auto_approve").is_none());
    assert_eq!(find(&set, "search.brave_api_key").unwrap()["secret"], true);
    for raw in ["true", "false"] {
        assert_eq!(page.ask("/set", json!({ "key": "auto_approve", "raw": raw }), &token).await.0, 400);
    }
    assert_eq!(page.ask("/send", json!({ "text": "/set auto_approve true" }), &token).await.0, 423);
    assert_eq!(page.ask("/send", json!({ "text": "/quit" }), &token).await.0, 423);
    for cmd in ["/config", "/set search.brave_api_key hunter33", "/config", "/set"] {
        assert_eq!(page.ask("/send", json!({ "text": cmd }), &token).await.0, 202);
        let state = page.idle().await.to_string();
        assert!(!state.contains("hunter"), "{cmd}: {state}");
    }

    page.ask("/lock", json!({}), &token).await;
    assert_eq!(page.ask("/settings", json!({}), &token).await.0, 423);
    assert_eq!(page.ask("/send", json!({ "text": "/config" }), &token).await.0, 423);
}

#[cfg(unix)]
#[tokio::test]
async fn local_servers_show_to_any_page_but_only_an_unlocked_one_runs_them() {
    let page = Page::open("serve-servers").await;
    let row = |s: &Value| s["meta"]["servers"].as_array().unwrap().iter().find(|r| r["name"] == "websleeper").cloned();
    let state = page.until(|s| s["meta"]["busy"] == false && row(s).is_some()).await;
    assert_eq!(row(&state).unwrap()["status"], "stopped");
    assert!(!state["meta"]["servers"].to_string().contains("elsewhere"), "this machine doesn't have it");
    assert_eq!(page.post("/send", json!({ "text": "/servers" })).await, 202);
    page.idle().await;
    for cmd in ["start", "stop", "log", "open"] {
        assert_eq!(page.post("/send", json!({ "text": format!("/servers {cmd} websleeper") })).await, 423, "{cmd}");
    }

    let token = page.unlock().await;
    let run = async |cmd: &str| page.ask("/send", json!({ "text": format!("/servers {cmd} websleeper"), "quiet": cmd != "log" }), &token).await.0;
    assert_eq!(run("open").await, 423, "it would open on the computer");
    assert_eq!(run("start").await, 202);
    let state = page.until(|s| s["meta"]["busy"] == false && row(s).unwrap()["status"] == "starting").await;
    assert_eq!(row(&state).unwrap()["ours"], true);
    assert_eq!(run("log").await, 202);
    let state = page.until(|s| s.to_string().contains("up •••")).await;
    assert!(!state.to_string().contains("hunter55"));
    page.idle().await;
    assert_eq!(run("stop").await, 202);
    page.until(|s| s["meta"]["busy"] == false && row(s).unwrap()["status"] == "stopped").await;
}

#[tokio::test]
async fn stop_asking_lasts_until_the_page_locks() {
    let page = Page::open("serve-auto").await;
    let token = page.unlock().await;
    // Unlocked alone, it still asks.
    page.ask("/send", json!({ "text": "go" }), &token).await;
    let id = page.asked().await;
    // Nor does the switch answer what is already waiting.
    assert_eq!(page.ask("/auto", json!({ "on": true }), &token).await.0, 204);
    assert_eq!(ask(&page.state().await), Some(id));
    page.post("/approve", json!({ "id": id, "allow": false })).await;
    page.idle().await;
    assert_eq!(page.runs.load(Ordering::SeqCst), 0);

    page.ask("/send", json!({ "text": "go" }), &token).await;
    let state = page.until(|s| s["entries"].as_array().unwrap().iter().any(|e| e["auto"] == true)).await;
    assert!(ask(&state).is_none());
    page.idle().await;
    assert_eq!(page.runs.load(Ordering::SeqCst), 1);

    // Another page, not unlocked, is still asked.
    page.post("/send", json!({ "text": "go" })).await;
    let id = page.asked().await;
    page.post("/approve", json!({ "id": id, "allow": false })).await;
    page.idle().await;

    // And so is this one once it locks, for what it sent before too.
    page.post("/send", json!({ "text": "go" })).await;
    let id = page.asked().await;
    page.ask("/send", json!({ "text": "go" }), &token).await;
    page.ask("/lock", json!({}), &token).await;
    page.post("/approve", json!({ "id": id, "allow": false })).await;
    page.until(|s| ask(s).is_some_and(|next| next != id)).await;
    assert_eq!(page.runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn messages_queue_and_can_be_taken_back() {
    let page = Page::open("serve-queue").await;
    page.post("/send", json!({ "text": "one" })).await;
    let id = page.asked().await;
    let png = crate::images::encode(b"\x89PNG\r\n\x1a\nrest");
    assert_eq!(page.post("/send", json!({ "text": "two", "images": [png] })).await, 202);
    assert_eq!(page.post("/send", json!({ "text": "three" })).await, 202);
    assert_eq!(page.post("/send", json!({ "text": "x", "images": ["bm90IGFuIGltYWdl"] })).await, 400);
    // What acts on the screen as it is now has to wait.
    assert_eq!(page.post("/rewind", json!({ "n": 1, "expect": "one", "how": "edit" })).await, 409);

    let queue = page.state().await["meta"]["queue"].clone();
    assert_eq!((queue[0]["text"].as_str(), queue[0]["images"].as_u64(), queue[1]["text"].as_str()), (Some("two"), Some(1), Some("three")));
    let (_, back) = page.ask("/unqueue", json!({ "id": queue[1]["id"] }), "").await;
    assert_eq!(back, json!({ "text": "three", "images": [] }));
    assert_eq!(page.ask("/unqueue", json!({ "id": queue[1]["id"] }), "").await.0, 409);

    page.post("/approve", json!({ "id": id, "allow": false })).await;
    let state = page.until(|s| ask(s).is_some_and(|next| next != id)).await;
    let two = state["entries"].as_array().unwrap().iter().find(|e| e["text"] == "two").unwrap().clone();
    assert_eq!(two["n"], 2);
    let image = page.http.get(format!("{}/image/{}", page.base, two["images"][0])).header("cookie", "shuttle-key=secret");
    let image = image.send().await.unwrap();
    assert_eq!(image.headers()["content-type"], "image/png");
    page.post("/stop", json!({})).await;
    page.idle().await;

    // Going back to the first drops both, and a stale page can't.
    page.post("/rewind", json!({ "n": 1, "expect": "other", "how": "edit" })).await;
    assert!(page.idle().await.to_string().contains("no longer matches"));
    assert_eq!(page.post("/rewind", json!({ "n": 1, "expect": "one", "how": "edit" })).await, 202);
    let state = page.until(|s| s["meta"]["busy"] == false && !s.to_string().contains("two")).await;
    assert!(state["entries"].as_array().unwrap().iter().all(|e| e["kind"] == "output"));
}

#[tokio::test]
async fn nothing_is_served_without_the_key() {
    let page = Page::open("serve-locked").await;
    for path in ["/", "/app.js", "/events", "/nowhere"] {
        let res = page.http.get(format!("{}{path}", page.base)).send().await.unwrap();
        assert_eq!(res.status(), 403, "{path}");
        assert!(res.headers().contains_key("content-security-policy"));
    }
    for path in ["/send", "/approve", "/stop", "/passkey/begin", "/passkey/code", "/unlock", "/settings", "/set", "/auto"] {
        let res = page.http.post(format!("{}{path}", page.base)).header("x-shuttle", "1").json(&json!({ "text": "go" })).send().await;
        assert_eq!(res.unwrap().status(), 403, "{path}");
    }
}
