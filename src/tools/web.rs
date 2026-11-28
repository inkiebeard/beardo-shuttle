use super::{truncate, Tool, MAX_OUTPUT};
use crate::config::{FetchConfirm, SafeSearch, SearchConfig, SearchProvider, WebConfig};
use futures_util::StreamExt;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

const USER_AGENT: &str = concat!("beardo-shuttle/", env!("CARGO_PKG_VERSION"), " (+terminal assistant)");

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent(USER_AGENT)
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

/// Addresses a fetch has no business reaching unless asked to: this machine,
/// the local network, link-local (where cloud metadata services live) and
/// anything else that isn't the public internet.
fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || (o[0] == 100 && o[1] & 0xc0 == 64) // carrier-grade NAT, 100.64.0.0/10
                || o[0] == 0
        }
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => is_private_ip(IpAddr::V4(v4)),
            None => {
                let s = v6.segments();
                let first = s[0];
                // Forms that carry an IPv4 address inside: NAT64
                // (64:ff9b::/96 and the local-use 64:ff9b:1::/48) at the
                // end, 6to4 (2002::/16) right after the prefix. A gateway
                // would pass them on to that address.
                let embedded = if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] || s[..3] == [0x64, 0xff9b, 1] {
                    Some(std::net::Ipv4Addr::from(((s[6] as u32) << 16) | s[7] as u32))
                } else if first == 0x2002 {
                    Some(std::net::Ipv4Addr::from(((s[1] as u32) << 16) | s[2] as u32))
                } else {
                    None
                };
                if let Some(v4) = embedded {
                    return is_private_ip(IpAddr::V4(v4));
                }
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || first & 0xfe00 == 0xfc00 // unique local, fc00::/7
                    || first & 0xffc0 == 0xfe80 // link-local, fe80::/10
            }
        },
    }
}

/// Whether the URL names a private destination outright: an IP address or
/// `localhost`. Names that merely resolve to one are caught by `PublicOnly`.
fn names_private_host(url: &reqwest::Url) -> bool {
    // The parser has already rewritten forms like `2130706433` or `0x7f.1`
    // as dotted addresses, so a plain parse sees what the socket would.
    let Some(host) = url.host_str() else { return true };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = host.parse::<IpAddr>() {
        return is_private_ip(ip);
    }
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "localhost" || host.ends_with(".localhost")
}

/// Resolves names for the client but drops private addresses, so a public
/// name pointing at 127.0.0.1 (or flipping to it between a check and the
/// connection) cannot get through. It sits in the connection path, so
/// redirects are covered as well.
struct PublicOnly;

impl reqwest::dns::Resolve for PublicOnly {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let found = tokio::net::lookup_host((name.as_str(), 0)).await?;
            let public: Vec<SocketAddr> = found.filter(|a| !is_private_ip(a.ip())).collect();
            if public.is_empty() {
                let why = format!("{} only resolves to private addresses; blocked (web.allow_private_hosts)", name.as_str());
                return Err(why.into());
            }
            Ok(Box::new(public.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

pub struct FetchUrl { http: reqwest::Client, policy: WebConfig }

impl FetchUrl {
    pub fn new(policy: WebConfig) -> Self {
        let allow_private = policy.allow_private_hosts;
        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .user_agent(USER_AGENT)
            .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                if attempt.previous().len() >= 5 {
                    attempt.error("too many redirects")
                } else if !allow_private && names_private_host(attempt.url()) {
                    attempt.error("redirected to a private address; blocked (web.allow_private_hosts)")
                } else {
                    attempt.follow()
                }
            }));
        if !allow_private {
            // Through a proxy (HTTP_PROXY and friends, which reqwest reads
            // by default) the proxy resolves the name, never PublicOnly, so
            // a public name pointing at 127.0.0.1 would get through.
            builder = builder.dns_resolver(Arc::new(PublicOnly)).no_proxy();
        }
        Self { http: builder.build().expect("reqwest client"), policy }
    }

    /// Why this fetch should be put to the user, if it should. A URL can
    /// carry data out as well as bring it in: with the model reading files
    /// and pages it did not write, `?q=<secret>` is how a hostile page would
    /// get something out. A path can too, which only `always` covers.
    fn ask_reason(&self, url: &str) -> Option<String> {
        let parsed = reqwest::Url::parse(url).ok()?;
        if names_private_host(&parsed) {
            return Some("private or local address".into());
        }
        let carries_data = parsed.query().is_some() || !parsed.username().is_empty() || parsed.password().is_some();
        match self.policy.fetch_confirm {
            FetchConfirm::Always => Some("fetch_confirm is `always`".into()),
            FetchConfirm::Queries if carries_data => Some("the URL carries a query string or credentials, which can send data out".into()),
            _ => None,
        }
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
    fn needs_confirmation(&self, args: &Value) -> bool {
        args["url"].as_str().is_some_and(|u| self.ask_reason(u).is_some())
    }
    fn preview(&self, args: &Value) -> Option<String> {
        let url = args["url"].as_str()?;
        let parsed = reqwest::Url::parse(url).ok()?;
        let reason = self.ask_reason(url)?;
        Some(format!("⚠ {reason}\n  host: {}", parsed.host_str().unwrap_or("?")))
    }
    async fn call(&self, args: Value) -> Result<String> {
        let a: Args = serde_json::from_value(args).context("invalid tool arguments")?;
        if !(a.url.starts_with("http://") || a.url.starts_with("https://")) {
            bail!("only http(s) URLs are supported");
        }
        let parsed = reqwest::Url::parse(&a.url).context("invalid URL")?;
        // The resolver and redirect check cover names and hops; this covers
        // an address typed straight into the URL, which never hits DNS.
        if !self.policy.allow_private_hosts && names_private_host(&parsed) {
            bail!("{} is a private or local address; fetch_url is blocked from it (set web.allow_private_hosts to allow)", parsed.host_str().unwrap_or("?"));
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
        let html = ctype.contains("html") || looks_like_html(&body);
        // Laying out up to 4 MiB of HTML is CPU work that can take a while;
        // on the runtime it would stall the other tasks sharing its threads
        // (input, Ctrl-C, the window's updates).
        let collapsed = tokio::task::spawn_blocking(move || {
            let text = if html { html2text::from_read(body.as_bytes(), 100) } else { body };
            collapse_blank_lines(&text)
        })
        .await
        .context("converting the page to text")?;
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

    fn fetcher(confirm: FetchConfirm, allow_private: bool) -> FetchUrl {
        FetchUrl::new(WebConfig { fetch_confirm: confirm, allow_private_hosts: allow_private })
    }

    fn asks(f: &FetchUrl, url: &str) -> bool {
        f.needs_confirmation(&json!({ "url": url }))
    }

    #[test]
    fn private_addresses_are_recognised() {
        for ip in ["127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "0.0.0.0",
                   "100.64.0.1", "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "::",
                   "64:ff9b::a9fe:a9fe", "64:ff9b::127.0.0.1", "64:ff9b:1::a00:1", "2002:7f00:1::", "2002:c0a8:101::1"] {
            assert!(is_private_ip(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["8.8.8.8", "1.1.1.1", "172.32.0.1", "100.128.0.1", "2606:4700::1111",
                   "64:ff9b::808:808", "2002:808:808::1"] {
            assert!(!is_private_ip(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn private_hosts_are_found_however_they_are_written() {
        for u in ["http://127.0.0.1/", "http://localhost:8080/x", "http://foo.localhost/", "http://[::1]/",
                  "http://2130706433/", "http://0x7f.1/", "http://169.254.169.254/latest/meta-data/", "http://LOCALHOST./"] {
            assert!(names_private_host(&reqwest::Url::parse(u).unwrap()), "{u}");
        }
        assert!(!names_private_host(&reqwest::Url::parse("https://example.com/").unwrap()));
    }

    #[test]
    fn fetch_asks_by_policy() {
        let queries = fetcher(FetchConfirm::Queries, false);
        assert!(!asks(&queries, "https://example.com/docs/page"));
        assert!(asks(&queries, "https://example.com/?q=secret"));
        assert!(asks(&queries, "https://user:pw@example.com/"));
        assert!(asks(&queries, "http://localhost:3000/"));
        assert!(asks(&fetcher(FetchConfirm::Always, false), "https://example.com/"));
        let never = fetcher(FetchConfirm::Never, true);
        assert!(!asks(&never, "https://example.com/?q=secret"));
        // Allowed, but still never silent.
        assert!(asks(&never, "http://127.0.0.1/"));
    }

    #[tokio::test]
    async fn fetch_refuses_private_addresses_unless_allowed() {
        let f = fetcher(FetchConfirm::Never, false);
        let err = f.call(json!({ "url": "http://127.0.0.1:9/" })).await.unwrap_err().to_string();
        assert!(err.contains("private or local"), "{err}");
        let err = f.call(json!({ "url": "http://localhost:9/" })).await.unwrap_err().to_string();
        assert!(err.contains("private or local"), "{err}");
    }

    #[tokio::test]
    async fn fetch_turns_html_into_text() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = [0u8; 1024];
            let _ = sock.read(&mut req).await;
            let body = "<html><body><h1>Title</h1><p>Hello <b>world</b></p>\n\n\n\n<p>after</p></body></html>";
            let head = format!("HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
            sock.write_all(format!("{head}{body}").as_bytes()).await.unwrap();
        });
        let f = fetcher(FetchConfirm::Never, true);
        let text = f.call(json!({ "url": format!("http://127.0.0.1:{port}/") })).await.unwrap();
        assert!(text.contains("Title") && text.contains("Hello") && text.contains("world"), "{text}");
        assert!(!text.contains("<p>") && !text.contains("\n\n\n"), "{text}");
    }

    #[test]
    fn decodes_entities() {
        assert_eq!(decode_entities("a &amp; b &#39;c&#x27; &eacute; &#99999999;"), "a & b 'c' &eacute; &#99999999;");
    }
}
