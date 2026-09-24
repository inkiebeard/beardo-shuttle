use super::{truncate, Tool, MAX_OUTPUT};
use crate::config::{SafeSearch, SearchConfig, SearchProvider};
use futures_util::StreamExt;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::LazyLock;
use std::time::Duration;

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent("beardo-shuttle/0.1 (+terminal assistant)")
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .expect("reqwest client")
}

/// Read at most `max` bytes of a body. Unlike .text(), a response of any
/// size never costs more than that in memory.
async fn read_capped(resp: reqwest::Response, max: usize) -> Result<String> {
    let mut raw: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response body")?;
        let take = max.saturating_sub(raw.len()).min(chunk.len());
        raw.extend_from_slice(&chunk[..take]);
        if raw.len() >= max {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

pub struct FetchUrl { http: reqwest::Client }

impl FetchUrl {
    pub fn new() -> Self {
        Self { http: http_client() }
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
        let body = read_capped(resp, 4 * 1024 * 1024).await?;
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

pub struct WebSearch { http: reqwest::Client, settings: SearchConfig }

impl WebSearch {
    pub fn new(settings: SearchConfig) -> Self {
        Self { http: http_client(), settings }
    }
}

#[derive(Deserialize)]
struct SearchArgs {
    query: String,
    #[serde(default)]
    max_results: Option<usize>,
}

#[derive(Debug, PartialEq)]
struct Hit { title: String, url: String, snippet: String }

const MAX_RESULTS: usize = 20;

#[async_trait]
impl Tool for WebSearch {
    fn name(&self) -> &str { "web_search" }
    fn description(&self) -> &str {
        "Search the web and return the top results as title, URL and snippet. Use fetch_url on a result to read it."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "What to search for" },
                "max_results": { "type": "integer", "description": "How many results to return (default from settings, max 20)" }
            },
            "required": ["query"]
        })
    }
    async fn call(&self, args: Value) -> Result<String> {
        let a: SearchArgs = serde_json::from_value(args).context("invalid tool arguments")?;
        let query = a.query.trim();
        if query.is_empty() {
            bail!("empty query");
        }
        let cfg = &self.settings;
        let limit = a.max_results.unwrap_or(cfg.max_results).clamp(1, MAX_RESULTS);
        let mut hits = match cfg.provider {
            SearchProvider::DuckDuckGo => self.duckduckgo(query, cfg).await?,
            SearchProvider::Brave => self.brave(query, cfg, limit).await?,
            SearchProvider::SearXNG => self.searxng(query, cfg).await?,
        };
        hits.truncate(limit);
        if hits.is_empty() {
            return Ok(format!("No results for \"{query}\" ({}).", cfg.provider));
        }
        let mut out = format!("Results for \"{query}\" ({}):\n", cfg.provider);
        for (i, h) in hits.iter().enumerate() {
            out.push_str(&format!("\n{}. {}\n   {}\n", i + 1, h.title, h.url));
            if !h.snippet.is_empty() {
                out.push_str(&format!("   {}\n", h.snippet));
            }
        }
        Ok(truncate(out, MAX_OUTPUT))
    }
}

impl WebSearch {
    /// Send a search request and return the body, failing on an HTTP error.
    async fn fetch(&self, req: reqwest::RequestBuilder, what: &str) -> Result<(reqwest::StatusCode, String)> {
        let resp = req.send().await.with_context(|| format!("{what} request failed"))?;
        let status = resp.status();
        let body = read_capped(resp, 2 * 1024 * 1024).await?;
        if !status.is_success() {
            bail!("{what} returned HTTP {status}: {}", truncate(body, 300));
        }
        Ok((status, body))
    }

    /// DuckDuckGo's no-JavaScript results page. Not an official API, so it
    /// can change or rate-limit without notice.
    async fn duckduckgo(&self, query: &str, cfg: &SearchConfig) -> Result<Vec<Hit>> {
        let kp = match cfg.safe_search { SafeSearch::Strict => "1", SafeSearch::Moderate => "-1", SafeSearch::Off => "-2" };
        let mut params = vec![("q", query), ("kp", kp)];
        if let Some(r) = &cfg.region {
            params.push(("kl", r));
        }
        let req = self.http.get("https://html.duckduckgo.com/html/").query(&params);
        let (status, body) = self.fetch(req, "DuckDuckGo").await?;
        let hits = parse_duckduckgo(&body);
        // A challenge page instead of results: HTTP 202 or an "anomaly" form.
        if hits.is_empty() && (status.as_u16() == 202 || body.contains("anomaly")) {
            bail!("DuckDuckGo is rate-limiting these requests; wait a bit, or switch with /set search.provider");
        }
        Ok(hits)
    }

    async fn brave(&self, query: &str, cfg: &SearchConfig, limit: usize) -> Result<Vec<Hit>> {
        let key = cfg
            .brave_api_key
            .clone()
            .or_else(|| std::env::var("BRAVE_API_KEY").ok())
            .filter(|k| !k.is_empty())
            .context("Brave search needs brave_api_key under [search] in the config, or BRAVE_API_KEY")?;
        let count = limit.to_string();
        let mut params = vec![("q", query), ("count", &count), ("safesearch", safe_word(cfg.safe_search))];
        if let Some(r) = &cfg.region {
            params.push(("country", r));
        }
        let req = self
            .http
            .get("https://api.search.brave.com/res/v1/web/search")
            .header("X-Subscription-Token", key)
            .header(reqwest::header::ACCEPT, "application/json")
            .query(&params);
        let (_, body) = self.fetch(req, "Brave").await?;
        let v: Value = serde_json::from_str(&body).context("parsing Brave response")?;
        Ok(json_hits(&v["web"]["results"], "description"))
    }

    async fn searxng(&self, query: &str, cfg: &SearchConfig) -> Result<Vec<Hit>> {
        let base = cfg
            .searxng_url
            .as_deref()
            .filter(|u| !u.is_empty())
            .context("SearXNG search needs searxng_url under [search] in the config")?;
        let safe = match cfg.safe_search { SafeSearch::Off => "0", SafeSearch::Moderate => "1", SafeSearch::Strict => "2" };
        let mut params = vec![("q", query), ("format", "json"), ("safesearch", safe)];
        if let Some(r) = &cfg.region {
            params.push(("language", r));
        }
        let req = self.http.get(format!("{}/search", base.trim_end_matches('/'))).query(&params);
        let (_, body) = self.fetch(req, "SearXNG").await.map_err(|e| {
            if e.to_string().contains("HTTP 403") {
                e.context("enable the json format under search.formats in the instance's settings.yml")
            } else {
                e
            }
        })?;
        let v: Value = serde_json::from_str(&body).context("parsing SearXNG response")?;
        Ok(json_hits(&v["results"], "content"))
    }
}

fn safe_word(s: SafeSearch) -> &'static str {
    match s { SafeSearch::Off => "off", SafeSearch::Moderate => "moderate", SafeSearch::Strict => "strict" }
}

/// Results from a JSON API: an array of objects with title, url and a
/// snippet under `snippet_key`. Snippets may carry <strong> highlighting.
fn json_hits(results: &Value, snippet_key: &str) -> Vec<Hit> {
    let Some(items) = results.as_array() else { return vec![] };
    items
        .iter()
        .filter_map(|r| {
            let url = r["url"].as_str()?.to_string();
            Some(Hit {
                title: clean_html(r["title"].as_str().unwrap_or(&url)),
                snippet: clean_html(r[snippet_key].as_str().unwrap_or("")),
                url,
            })
        })
        .collect()
}

fn parse_duckduckgo(body: &str) -> Vec<Hit> {
    static TITLE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?s)<a([^>]*class="result__a"[^>]*)>(.*?)</a>"#).unwrap());
    static SNIPPET: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</(?:a|td|div)>"#).unwrap());
    static HREF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"href="([^"]*)""#).unwrap());

    let titles: Vec<_> = TITLE.captures_iter(body).collect();
    let mut hits = Vec::new();
    for (i, cap) in titles.iter().enumerate() {
        let whole = cap.get(0).unwrap();
        // A result's snippet sits between its title and the next title.
        let next = titles.get(i + 1).map_or(body.len(), |c| c.get(0).unwrap().start());
        let Some(href) = HREF.captures(&cap[1]) else { continue };
        let Some(url) = resolve_ddg_link(&decode_entities(&href[1])) else { continue };
        let snippet = SNIPPET
            .captures(&body[whole.end()..next])
            .map(|c| clean_html(&c[1]))
            .unwrap_or_default();
        hits.push(Hit { title: clean_html(&cap[2]), url, snippet });
    }
    hits
}

/// Result links go through a DuckDuckGo redirect carrying the real URL in
/// `uddg`. Ads redirect back to duckduckgo.com itself; those are dropped.
fn resolve_ddg_link(href: &str) -> Option<String> {
    let absolute = if href.starts_with("//") { format!("https:{href}") } else { href.to_string() };
    let mut url = reqwest::Url::parse(&absolute).ok()?;
    if url.host_str().is_some_and(|h| h.ends_with("duckduckgo.com")) && url.path() == "/l/" {
        let target = url.query_pairs().find(|(k, _)| k == "uddg")?.1.into_owned();
        url = reqwest::Url::parse(&target).ok()?;
    }
    let is_ddg = url.host_str().is_none_or(|h| h == "duckduckgo.com" || h.ends_with(".duckduckgo.com"));
    (!is_ddg && matches!(url.scheme(), "http" | "https")).then(|| url.to_string())
}

/// Strip tags, decode entities and collapse whitespace in an HTML fragment.
fn clean_html(s: &str) -> String {
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]*>").unwrap());
    let text = decode_entities(&TAG.replace_all(s, ""));
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_entities(s: &str) -> String {
    static ENTITY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"&(#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[a-zA-Z]+);").unwrap());
    ENTITY
        .replace_all(s, |c: &regex::Captures| {
            let e = &c[1];
            let ch = if let Some(hex) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
                u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
            } else if let Some(dec) = e.strip_prefix('#') {
                dec.parse().ok().and_then(char::from_u32)
            } else {
                match e {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ => None,
                }
            };
            ch.map_or_else(|| c[0].to_string(), String::from)
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_duckduckgo_results_and_drops_ads() {
        let page = r#"
            <div class="result result--ad"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad_domain%3Dx.com&amp;rut=1">Ad</a>
            <a class="result__snippet" href="x">Buy now</a></div>
            <div class="result"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FNiagara_Park%2C_New_South_Wales&amp;rut=2">Niagara Park, <b>NSW</b></a>
            <a class="result__snippet" href="x"><b>Niagara</b> <b>Park</b> is a suburb of
              Gosford &#x27;s CBD &amp; more</a></div>
            <div class="result"><a rel="nofollow" class="result__a" href="https://example.com/a">No snippet</a></div>
        "#;
        assert_eq!(
            parse_duckduckgo(page),
            vec![
                Hit {
                    title: "Niagara Park, NSW".into(),
                    url: "https://en.wikipedia.org/wiki/Niagara_Park,_New_South_Wales".into(),
                    snippet: "Niagara Park is a suburb of Gosford 's CBD & more".into(),
                },
                Hit { title: "No snippet".into(), url: "https://example.com/a".into(), snippet: String::new() },
            ]
        );
    }

    #[test]
    fn decodes_entities() {
        assert_eq!(decode_entities("a &amp; b &#39;c&#x27; &eacute; &#99999999;"), "a & b 'c' &eacute; &#99999999;");
    }
}
