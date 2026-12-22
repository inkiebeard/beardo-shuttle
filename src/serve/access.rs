//! Who may use the page.
//!
//! Being let in means being able to run commands here (once approved), so
//! every request must pass, down to the stylesheet:
//!
//! - **From the tailnet**, `tailscale serve` adds a `Tailscale-User-Login`
//!   header saying whose device is connecting, and removes any the device
//!   sent itself. It must be the user this machine is signed in as.
//! - **From this machine**, the key printed at start-up, kept in a cookie.
//!
//! The other checks are against web pages. A browser that may reach shuttle
//! also runs other sites' scripts, which could try to send it requests.

use anyhow::{bail, Context, Result};
use axum::http::{header, HeaderMap, Method, Uri};
use std::sync::{Arc, OnceLock};

/// This machine on its tailnet.
pub struct Tailnet {
    /// The user it is signed in as.
    pub login: String,
    /// Its full MagicDNS name, e.g. `pc.tail1234.ts.net`.
    pub dns_name: String,
    /// Whether it can get HTTPS certificates.
    pub https: bool,
}

/// Ask Tailscale who and where this machine is.
pub async fn tailnet() -> Result<Tailnet> {
    let mut cmd = tokio::process::Command::new("tailscale");
    cmd.args(["status", "--json", "--peers=false"]).stdin(std::process::Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(std::time::Duration::from_secs(10), cmd.output())
        .await
        .context("`tailscale status` did not answer")?
        .context("running `tailscale` (is it installed and on PATH?)")?;
    if !out.status.success() {
        bail!("`tailscale status` failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    parse_status(&out.stdout)
}

fn parse_status(json: &[u8]) -> Result<Tailnet> {
    let status: serde_json::Value = serde_json::from_slice(json).context("reading `tailscale status`")?;
    if status["BackendState"] != "Running" {
        bail!("Tailscale is not connected");
    }
    let me = &status["Self"];
    let login = me["UserID"].as_u64().and_then(|id| status["User"][id.to_string()]["LoginName"].as_str()).unwrap_or("");
    let dns_name = me["DNSName"].as_str().unwrap_or("").trim_end_matches('.');
    // A tagged machine belongs to no user, so there is nobody to let in.
    if !login.contains('@') || dns_name.is_empty() {
        bail!("this machine isn't signed in to Tailscale as a user, with MagicDNS on");
    }
    let https = status["CertDomains"].as_array().is_some_and(|d| !d.is_empty());
    Ok(Tailnet { login: login.into(), dns_name: dns_name.to_ascii_lowercase(), https })
}

pub struct Access {
    key: String,
    /// Set once Tailscale is connected; nobody gets in from there before.
    tailnet: Arc<OnceLock<Tailnet>>,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Allow,
    /// The right key was given: set this cookie and load the page without it.
    SignIn(String),
    Deny(&'static str),
}

const COOKIE: &str = "shuttle-key";

impl Access {
    pub fn new(key: String, tailnet: Arc<OnceLock<Tailnet>>) -> Self {
        Self { key, tailnet }
    }

    pub fn check(&self, method: &Method, uri: &Uri, headers: &HeaderMap) -> Verdict {
        let get = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());

        // `tailscale funnel` opens a server to the whole internet.
        if headers.contains_key("tailscale-funnel-request") {
            return Verdict::Deny("shuttle can't be used through Tailscale Funnel");
        }
        // A site can point its own name at this machine's address (DNS
        // rebinding), making its requests same-origin with ours. The Host
        // header still has its name.
        let Some(host) = get("host") else { return Verdict::Deny("no Host header") };
        let name = host.rsplit_once(':').map_or(host, |(name, _)| name).to_ascii_lowercase();
        let local = matches!(name.as_str(), "127.0.0.1" | "localhost");
        let ours = self.tailnet.get().is_some_and(|t| name == t.dns_name || t.dns_name.split('.').next() == Some(&name));
        if !local && !ours {
            return Verdict::Deny("unknown host name");
        }
        if method != Method::GET {
            // Other sites can't set this header without a permission we
            // never give, nor send a request with our Origin.
            if get("x-shuttle") != Some("1") {
                return Verdict::Deny("not sent by the shuttle page");
            }
            if headers.contains_key(header::ORIGIN) {
                let from = get("origin").and_then(|o| o.split_once("://")).map(|(_, rest)| rest);
                if from != Some(host) {
                    return Verdict::Deny("sent from another site");
                }
            }
        }

        // With the header present the request came through Tailscale, and
        // only who it names counts.
        if headers.contains_key("tailscale-user-login") {
            let user = get("tailscale-user-login").unwrap_or("");
            return match self.tailnet.get() {
                Some(t) if t.login.eq_ignore_ascii_case(user) => Verdict::Allow,
                _ => Verdict::Deny("this Tailscale user may not use this shuttle"),
            };
        }
        if !local {
            return Verdict::Deny("Tailscale did not say who you are");
        }
        let given = uri.query().unwrap_or("").split('&').find_map(|p| p.strip_prefix("key="));
        if method == Method::GET && uri.path() == "/" && given.is_some_and(|k| same(k, &self.key)) {
            return Verdict::SignIn(format!("{COOKIE}={}; HttpOnly; SameSite=Strict; Path=/", self.key));
        }
        let cookies = get("cookie").unwrap_or("");
        let kept = cookies.split(';').find_map(|c| c.trim().strip_prefix(COOKIE)?.strip_prefix('='));
        if kept.is_some_and(|k| same(k, &self.key)) {
            return Verdict::Allow;
        }
        Verdict::Deny("open the address shuttle printed when it started, with its key")
    }
}

/// Compare without stopping at the first difference, so timing says nothing
/// about how much of a guess was right.
pub fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAME: &str = "pc.tail1234.ts.net:8717";
    const LOCAL: &str = "127.0.0.1:8717";
    const ME: (&str, &str) = ("tailscale-user-login", "me@example.com");

    fn check(method: Method, uri: &str, headers: &[(&'static str, &str)]) -> Verdict {
        let tailnet = Tailnet { login: "me@example.com".into(), dns_name: "pc.tail1234.ts.net".into(), https: true };
        let headers = headers.iter().map(|(k, v)| (header::HeaderName::from_static(k), v.parse().unwrap())).collect();
        Access::new("secret".into(), Arc::new(OnceLock::from(tailnet))).check(&method, &uri.parse().unwrap(), &headers)
    }

    fn denied(v: Verdict) -> bool {
        matches!(v, Verdict::Deny(_))
    }

    #[test]
    fn the_owner_gets_in_over_the_tailnet() {
        assert_eq!(check(Method::GET, "/", &[("host", NAME), ME]), Verdict::Allow);
        assert_eq!(check(Method::GET, "/", &[("host", "pc:8717"), ME]), Verdict::Allow);
        let post = [("host", NAME), ME, ("x-shuttle", "1"), ("origin", "http://pc.tail1234.ts.net:8717")];
        assert_eq!(check(Method::POST, "/send", &post), Verdict::Allow);
    }

    #[test]
    fn the_owner_gets_in_once_tailscale_connects() {
        let tailnet = Arc::new(OnceLock::new());
        let access = Access::new("secret".into(), tailnet.clone());
        let headers = [("host", NAME), ME].map(|(k, v)| (header::HeaderName::from_static(k), v.parse().unwrap()));
        let headers = HeaderMap::from_iter(headers);
        let check = || access.check(&Method::GET, &Uri::from_static("/"), &headers);
        assert!(denied(check()));
        let t = Tailnet { login: "me@example.com".into(), dns_name: "pc.tail1234.ts.net".into(), https: true };
        let _ = tailnet.set(t);
        assert_eq!(check(), Verdict::Allow);
    }

    #[test]
    fn nobody_else_does() {
        assert!(denied(check(Method::GET, "/", &[("host", NAME), ("tailscale-user-login", "you@example.com")])));
        // No name: a tagged device, or something other than Tailscale.
        assert!(denied(check(Method::GET, "/", &[("host", NAME)])));
        assert!(denied(check(Method::GET, "/", &[("host", NAME), ME, ("tailscale-funnel-request", "?1")])));
        // The local key is no way in from the tailnet.
        assert!(denied(check(Method::GET, "/?key=secret", &[("host", NAME)])));
        assert!(denied(check(Method::GET, "/", &[("host", NAME), ("cookie", "shuttle-key=secret")])));
        // Nor does it help someone Tailscale names.
        let other = [("host", LOCAL), ("tailscale-user-login", "you@example.com"), ("cookie", "shuttle-key=secret")];
        assert!(denied(check(Method::GET, "/", &other)));
    }

    #[test]
    fn this_machine_needs_the_key() {
        assert!(denied(check(Method::GET, "/", &[("host", LOCAL)])));
        assert!(denied(check(Method::GET, "/?key=wrong!", &[("host", LOCAL)])));
        assert!(denied(check(Method::GET, "/events?key=secret", &[("host", LOCAL)])));
        let Verdict::SignIn(cookie) = check(Method::GET, "/?key=secret", &[("host", LOCAL)]) else { panic!() };
        assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"));
        let kept = [("host", LOCAL), ("cookie", "a=b; shuttle-key=secret")];
        assert_eq!(check(Method::GET, "/events", &kept), Verdict::Allow);
    }

    #[test]
    fn other_sites_are_refused() {
        // Rebinding: their name, our address.
        assert!(denied(check(Method::GET, "/", &[("host", "evil.example:8717"), ME])));
        // A plain cross-site form or fetch.
        assert!(denied(check(Method::POST, "/send", &[("host", NAME), ME])));
        for origin in ["https://evil.example", "null", "http://pc.tail1234.ts.net:9999"] {
            let post = [("host", NAME), ME, ("x-shuttle", "1"), ("origin", origin)];
            assert!(denied(check(Method::POST, "/send", &post)), "{origin}");
        }
    }

    #[test]
    fn reads_tailscale_status() {
        let status = |login: &str, state: &str| {
            let v = serde_json::json!({
                "BackendState": state,
                "Self": { "UserID": 7, "DNSName": "PC.tail1234.ts.net." },
                "User": { "7": { "LoginName": login } },
            });
            parse_status(v.to_string().as_bytes())
        };
        let t = status("me@example.com", "Running").unwrap();
        assert_eq!((t.login.as_str(), t.dns_name.as_str()), ("me@example.com", "pc.tail1234.ts.net"));
        assert!(status("tagged-devices", "Running").is_err());
        assert!(status("me@example.com", "Stopped").is_err());
    }
}
