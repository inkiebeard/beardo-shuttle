use super::{truncate, Tool, MAX_OUTPUT};
use futures_util::StreamExt;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

pub struct FetchUrl { http: reqwest::Client }

impl FetchUrl {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .user_agent("beardo-shuttle/0.1 (+terminal assistant)")
            .redirect(reqwest::redirect::Policy::limited(5))
            .build()
            .expect("reqwest client");
        Self { http }
    }
}

#[derive(Deserialize)]
struct Args {
    url: String,
    #[serde(default)]
    max_chars: Option<usize>,
}

#[async_trait]
impl Tool for FetchUrl {
    fn name(&self) -> &str { "fetch_url" }
    fn description(&self) -> &str {
        "Fetch a web page or article and return its readable text (HTML converted to plain text; JSON and text returned as-is)."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "Absolute http(s) URL" },
                "max_chars": { "type": "integer", "description": "Truncate the text to this length (default 20000)" }
            },
            "required": ["url"]
        })
    }
    async fn call(&self, args: Value) -> Result<String> {
        let a: Args = serde_json::from_value(args).context("invalid tool arguments")?;
        if !(a.url.starts_with("http://") || a.url.starts_with("https://")) {
            bail!("only http(s) URLs are supported");
        }
        let resp = self.http.get(&a.url).send().await.context("request failed")?;
        let status = resp.status();
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        // Cap the download rather than calling .text(), which would buffer a
        // response of any size in memory.
        const MAX_DOWNLOAD: usize = 4 * 1024 * 1024;
        let mut raw: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading response body")?;
            let take = MAX_DOWNLOAD.saturating_sub(raw.len()).min(chunk.len());
            raw.extend_from_slice(&chunk[..take]);
            if raw.len() >= MAX_DOWNLOAD {
                break;
            }
        }
        let body = String::from_utf8_lossy(&raw).into_owned();
        if !status.is_success() {
            bail!("HTTP {status}: {}", truncate(body, 500));
        }
        let text = if ctype.contains("html") || looks_like_html(&body) {
            html2text::from_read(body.as_bytes(), 100)
        } else {
            body
        };
        let collapsed = collapse_blank_lines(&text);
        Ok(truncate(collapsed, a.max_chars.unwrap_or(20_000).min(MAX_OUTPUT)))
    }
}

fn looks_like_html(s: &str) -> bool {
    let s = s.trim_start();
    let head = s[..s.floor_char_boundary(64)].to_ascii_lowercase();
    head.starts_with("<!doctype html") || head.starts_with("<html")
}

fn collapse_blank_lines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank_run = 0;
    for line in s.lines() {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run > 1 { continue; }
        } else {
            blank_run = 0;
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}
