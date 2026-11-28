use super::{truncate, Tool, MAX_OUTPUT};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokio::io::AsyncBufReadExt;

fn resolve(root: &Path, p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/").or_else(|| (p == "~").then_some("")) {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    let path = Path::new(p);
    if path.is_absolute() { path.to_path_buf() } else { root.join(path) }
}

fn parse<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T> {
    serde_json::from_value(args).context("invalid tool arguments")
}

/// Fold `.` and `..` out of a path without touching the disk.
fn normalize(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The real location of a path, following symlinks, even if the file itself
/// does not exist yet: the deepest part that does is resolved and the rest
/// appended.
fn real_path(p: &Path) -> PathBuf {
    let p = normalize(p);
    let mut tail = vec![];
    let mut cur = p.as_path();
    loop {
        if let Ok(real) = cur.canonicalize() {
            return tail.iter().rev().fold(real, |acc, part| acc.join(part));
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_owned());
                cur = parent;
            }
            _ => return p,
        }
    }
}

/// Where `p` really points when it is outside the working directory, which
/// includes a symlink in it that leads out; None when it is inside.
fn outside_root(root: &Path, p: &str) -> Option<PathBuf> {
    let target = real_path(&resolve(root, p));
    (!target.starts_with(real_path(root))).then_some(target)
}

/// The path argument of a file tool call; list and search default to ".".
fn path_arg(args: &Value) -> &str {
    args.get("path").and_then(Value::as_str).unwrap_or(".")
}

/// Whether a file's name says it holds secrets: environment files, private
/// keys and certificates, credential stores. Templates such as
/// `.env.example` are meant to be read and don't count.
fn holds_secrets(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return false };
    let name = name.to_ascii_lowercase();
    if let Some(rest) = name.strip_prefix(".env") {
        return rest.is_empty()
            || (rest.starts_with('.') && !matches!(rest, ".example" | ".sample" | ".template" | ".dist"));
    }
    let ext = Path::new(&name).extension().and_then(|e| e.to_str()).unwrap_or("");
    matches!(ext, "pem" | "key" | "p12" | "pfx" | "jks" | "keystore" | "kdbx" | "ppk")
        || matches!(
            name.as_str(),
            "id_rsa" | "id_dsa" | "id_ecdsa" | "id_ed25519" | ".netrc" | "_netrc" | ".npmrc" | ".pypirc"
                | ".git-credentials" | "credentials" | "credentials.json" | ".htpasswd"
        )
}

/// Why reading `path` should be put to the user first, if it should.
/// Reads are free inside the working directory but ask outside it, and for
/// files that hold secrets: prompt injection in a file or web page could
/// otherwise send the model after `~/.ssh` or a project's `.env` and carry
/// it out through another tool.
fn read_warning(root: &Path, p: &str) -> Option<String> {
    if let Some(outside) = outside_root(root, p) {
        return Some(format!("⚠ outside the working directory: {}", outside.display()));
    }
    let target = real_path(&resolve(root, p));
    holds_secrets(&target).then(|| format!("⚠ may hold secrets: {}", target.display()))
}

/// Listing only shows names, so it asks outside the working directory alone.
fn outside_warning(root: &Path, args: &Value) -> Option<String> {
    outside_root(root, path_arg(args))
        .map(|p| format!("⚠ outside the working directory: {}", p.display()))
}

/// Longest single line any tool returns before clipping it.
const MAX_LINE: usize = 2000;

pub struct ReadFile { pub root: PathBuf }

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
}

#[async_trait]
impl Tool for ReadFile {
    fn name(&self) -> &str { "read_file" }
    fn description(&self) -> &str {
        "Read a text file, optionally only lines start_line..=end_line (1-based). Output is line-numbered."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute path, ~-relative path, or path relative to the working directory" },
                "start_line": { "type": "integer", "description": "First line to include (1-based)" },
                "end_line": { "type": "integer", "description": "Last line to include (inclusive)" }
            },
            "required": ["path"]
        })
    }
    fn needs_confirmation(&self, args: &Value) -> bool { read_warning(&self.root, path_arg(args)).is_some() }
    fn preview(&self, args: &Value) -> Option<String> { read_warning(&self.root, path_arg(args)) }
    async fn call(&self, args: Value) -> Result<String> {
        let a: ReadArgs = parse(args)?;
        let path = resolve(&self.root, &a.path);
        let start = a.start_line.unwrap_or(1).max(1);
        let end = a.end_line.unwrap_or(usize::MAX);
        if end < start {
            bail!("end_line {end} is before start_line {start}");
        }
        let file = tokio::fs::File::open(&path)
            .await
            .with_context(|| format!("reading {}", path.display()))?;

        // Stream the file so reading ten lines out of a huge log costs ten
        // lines of memory rather than the whole file.
        let mut lines = tokio::io::BufReader::new(file).lines();
        let mut body = String::new();
        let mut seen = 0usize;
        let mut kept = 0usize;
        let mut clipped = false;
        while let Some(line) = lines.next_line().await? {
            seen += 1;
            if seen < start {
                continue;
            }
            if seen > end {
                break;
            }
            // Clip each line too: one minified or log line can be megabytes.
            let text = if line.len() > MAX_LINE {
                let cut = line.floor_char_boundary(MAX_LINE);
                format!("{}…[line truncated, {} bytes]", &line[..cut], line.len())
            } else {
                line
            };
            let entry = format!("{seen:>5} | {text}\n");
            if kept > 0 && body.len() + entry.len() > MAX_OUTPUT {
                clipped = true;
                break;
            }
            body.push_str(&entry);
            kept += 1;
        }
        if kept == 0 {
            bail!("no lines in range (file has {seen} lines)");
        }
        let header = format!("{} (lines {start}-{})", path.display(), start + kept - 1);
        let footer = if clipped { "\n...[truncated; request a narrower line range]" } else { "" };
        Ok(format!("{header}\n{body}{footer}"))
    }
}

pub struct ListDir { pub root: PathBuf }

#[derive(Deserialize)]
struct ListArgs {
    #[serde(default = "dot")]
    path: String,
    #[serde(default)]
    max_depth: Option<usize>,
}
fn dot() -> String { ".".into() }

#[async_trait]
impl Tool for ListDir {
    fn name(&self) -> &str { "list_dir" }
    fn description(&self) -> &str {
        "List files and directories under a path. Skips hidden entries, target/ and node_modules/."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory to list; absolute, ~-relative, or relative to the working directory (default: working directory)" },
                "max_depth": { "type": "integer", "description": "Recursion depth (default 1)" }
            }
        })
    }
    fn needs_confirmation(&self, args: &Value) -> bool { outside_root(&self.root, path_arg(args)).is_some() }
    fn preview(&self, args: &Value) -> Option<String> { outside_warning(&self.root, args) }
    async fn call(&self, args: Value) -> Result<String> {
        let a: ListArgs = parse(args)?;
        let root = resolve(&self.root, &a.path);
        if root.is_file() {
            bail!("{} is a file, not a directory; use read_file", root.display());
        }
        if !root.exists() {
            bail!("{} does not exist", root.display());
        }
        let depth = a.max_depth.unwrap_or(1).clamp(1, 6);
        // Walking a big tree is blocking work; keep it off the async runtime
        // so Ctrl-C and typed input are still serviced meanwhile.
        tokio::task::spawn_blocking(move || list_tree(&root, depth)).await?
    }
}

fn list_tree(root: &Path, depth: usize) -> Result<String> {
    let mut lines = vec![];
    let mut total = 0usize;
    for entry in walkdir::WalkDir::new(root)
        .min_depth(1)
        .max_depth(depth)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| !is_noise(e.file_name().to_string_lossy().as_ref()))
        .filter_map(Result::ok)
    {
        let rel = entry.path().strip_prefix(root).unwrap_or(entry.path());
        let suffix = if entry.file_type().is_dir() { "/" } else { "" };
        total += rel.as_os_str().len() + 2;
        if total > MAX_OUTPUT {
            lines.push("...[truncated; narrow the path or reduce max_depth]".into());
            break;
        }
        lines.push(format!("{}{suffix}", rel.display()));
    }
    if lines.is_empty() {
        return Ok("(empty)".into());
    }
    Ok(truncate(lines.join("\n"), MAX_OUTPUT))
}

fn is_noise(name: &str) -> bool {
    name.starts_with('.') || name == "target" || name == "node_modules"
}

pub struct SearchFiles { pub root: PathBuf }

#[derive(Deserialize)]
struct SearchArgs {
    pattern: String,
    #[serde(default = "dot")]
    path: String,
    #[serde(default)]
    max_results: Option<usize>,
}

#[async_trait]
impl Tool for SearchFiles {
    fn name(&self) -> &str { "search_files" }
    fn description(&self) -> &str {
        "Search file contents recursively with a regular expression. Returns path:line: text matches."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression (Rust regex syntax)" },
                "path": { "type": "string", "description": "Directory or file to search; absolute, ~-relative, or relative to the working directory (default: working directory)" },
                "max_results": { "type": "integer", "description": "Stop after this many matches (default 50)" }
            },
            "required": ["pattern"]
        })
    }
    fn needs_confirmation(&self, args: &Value) -> bool { read_warning(&self.root, path_arg(args)).is_some() }
    fn preview(&self, args: &Value) -> Option<String> { read_warning(&self.root, path_arg(args)) }
    async fn call(&self, args: Value) -> Result<String> {
        let a: SearchArgs = parse(args)?;
        let re = regex::Regex::new(&a.pattern).context("invalid regex")?;
        let root = resolve(&self.root, &a.path);
        let limit = a.max_results.unwrap_or(50).min(500);
        let base = self.root.clone();
        tokio::task::spawn_blocking(move || search_tree(&re, &root, &base, limit)).await?
    }
}

/// Files bigger than this are skipped by search; they are almost always
/// logs, data or build output, and reading them whole is slow.
const MAX_SEARCH_FILE: u64 = 4 * 1024 * 1024;

fn search_tree(re: &regex::Regex, root: &Path, base: &Path, limit: usize) -> Result<String> {
    let mut hits = vec![];
    'outer: for entry in walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_noise(e.file_name().to_string_lossy().as_ref()))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
    {
        if entry.metadata().map_or(true, |m| m.len() > MAX_SEARCH_FILE) {
            continue;
        }
        // A secrets file named outright was approved; one met on the way
        // through a directory was not.
        if entry.depth() > 0 && holds_secrets(entry.path()) {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path()) else { continue };
        // A NUL near the start means binary; skip it without decoding.
        if bytes[..bytes.len().min(8192)].contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else { continue };
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                let rel = entry.path().strip_prefix(base).unwrap_or(entry.path());
                let line = line.trim();
                let line = &line[..line.floor_char_boundary(400)];
                hits.push(format!("{}:{}: {}", rel.display(), i + 1, line));
                if hits.len() >= limit {
                    break 'outer;
                }
            }
        }
    }
    if hits.is_empty() {
        return Ok("no matches".into());
    }
    Ok(truncate(hits.join("\n"), MAX_OUTPUT))
}

pub struct WriteFile { pub root: PathBuf }

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
    #[serde(default)]
    append: bool,
}

#[async_trait]
impl Tool for WriteFile {
    fn name(&self) -> &str { "write_file" }
    fn description(&self) -> &str {
        "Write (or append) text to a file, creating parent directories. Requires user confirmation."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute, ~-relative, or relative to the working directory" },
                "content": { "type": "string" },
                "append": { "type": "boolean", "description": "Append instead of overwrite" }
            },
            "required": ["path", "content"]
        })
    }
    fn needs_confirmation(&self, _: &Value) -> bool { true }
    fn preview(&self, args: &Value) -> Option<String> {
        let a: WriteArgs = serde_json::from_value(args.clone()).ok()?;
        let path = resolve(&self.root, &a.path);
        let old = match std::fs::read(&path) {
            Ok(bytes) => String::from_utf8(bytes).ok()?,
            Err(_) => String::new(),
        };
        let new = if a.append { format!("{old}{}", a.content) } else { a.content };
        let mut out = String::new();
        if let Some(p) = outside_root(&self.root, &a.path) {
            out.push_str(&format!("⚠ outside the working directory: {}\n", p.display()));
        }
        if !path.exists() {
            out.push_str("new file\n");
        }
        let diff = super::diff::unified(&old, &new);
        out.push_str(if diff.is_empty() { "no change" } else { &diff });
        Some(out)
    }
    async fn call(&self, args: Value) -> Result<String> {
        let a: WriteArgs = parse(args)?;
        let path = resolve(&self.root, &a.path);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if a.append {
            use tokio::io::AsyncWriteExt;
            let mut f = tokio::fs::OpenOptions::new().append(true).create(true).open(&path).await?;
            f.write_all(a.content.as_bytes()).await?;
        } else {
            tokio::fs::write(&path, &a.content).await?;
        }
        Ok(format!("wrote {} bytes to {}", a.content.len(), path.display()))
    }
}

pub struct EditFile { pub root: PathBuf }

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    replace_all: bool,
}

/// The file's text after the edit, or why it can't be made. Fails rather
/// than guessing: no match, or several when only one was asked for.
fn apply_edit(content: &str, a: &EditArgs) -> Result<(String, usize)> {
    if a.old_string.is_empty() {
        bail!("old_string is empty; to create or replace a whole file use write_file");
    }
    if a.old_string == a.new_string {
        bail!("old_string and new_string are the same; nothing to change");
    }
    // Models write \n; a CRLF file would never match it.
    let crlf = content.contains("\r\n");
    let fit = |s: &str| if crlf { s.replace("\r\n", "\n").replace('\n', "\r\n") } else { s.to_string() };
    let (old, new) = (fit(&a.old_string), fit(&a.new_string));
    let found = content.matches(&old).count();
    match found {
        0 => bail!(
            "old_string was not found in the file. Read the file again and copy the text exactly, \
             including indentation and blank lines"
        ),
        1 => {}
        n if !a.replace_all => bail!(
            "old_string appears {n} times; include more surrounding lines to make it unique, \
             or set replace_all to change every one"
        ),
        _ => {}
    }
    Ok((content.replace(&old, &new), found))
}

#[async_trait]
impl Tool for EditFile {
    fn name(&self) -> &str { "edit_file" }
    fn description(&self) -> &str {
        "Edit a file by replacing old_string with new_string. old_string must match the file exactly \
         (whitespace included) and be unique unless replace_all is set; it fails otherwise, so read the \
         file first. Prefer this to write_file for changes to an existing file. Requires user confirmation."
    }
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Absolute, ~-relative, or relative to the working directory" },
                "old_string": { "type": "string", "description": "Exact text to replace, with enough surrounding lines to be unique" },
                "new_string": { "type": "string", "description": "What to put there instead" },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence instead of requiring exactly one" }
            },
            "required": ["path", "old_string", "new_string"]
        })
    }
    fn needs_confirmation(&self, _: &Value) -> bool { true }
    fn preview(&self, args: &Value) -> Option<String> {
        let a: EditArgs = serde_json::from_value(args.clone()).ok()?;
        let mut out = String::new();
        if let Some(p) = outside_root(&self.root, &a.path) {
            out.push_str(&format!("⚠ outside the working directory: {}\n", p.display()));
        }
        let path = resolve(&self.root, &a.path);
        let old = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) => return Some(format!("{out}✗ can't read {}: {e}", path.display())),
        };
        match apply_edit(&old, &a) {
            Ok((new, _)) => out.push_str(&super::diff::unified(&old, &new)),
            Err(e) => out.push_str(&format!("✗ this edit will fail: {e}")),
        }
        Some(out)
    }
    async fn call(&self, args: Value) -> Result<String> {
        let a: EditArgs = parse(args)?;
        let path = resolve(&self.root, &a.path);
        let old = tokio::fs::read_to_string(&path)
            .await
            .with_context(|| format!("reading {}", path.display()))?;
        let (new, found) = apply_edit(&old, &a)?;
        // Same temp-file-and-rename the sessions use, so an interrupted write
        // can't leave half a source file behind.
        let tmp = path.with_extension("shuttle-tmp");
        tokio::fs::write(&tmp, &new).await?;
        if let Ok(meta) = tokio::fs::metadata(&path).await {
            let _ = tokio::fs::set_permissions(&tmp, meta.permissions()).await;
        }
        tokio::fs::rename(&tmp, &path).await.with_context(|| format!("writing {}", path.display()))?;
        Ok(format!("edited {}: replaced {found} occurrence{}", path.display(), if found == 1 { "" } else { "s" }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit(old: &str, new: &str, all: bool) -> EditArgs {
        EditArgs { path: "f".into(), old_string: old.into(), new_string: new.into(), replace_all: all }
    }

    #[test]
    fn edit_needs_exactly_one_match_unless_replace_all() {
        let text = "a\nb\na\n";
        assert!(apply_edit(text, &edit("zzz", "x", false)).is_err());
        assert!(apply_edit(text, &edit("a", "x", false)).unwrap_err().to_string().contains("2 times"));
        assert_eq!(apply_edit(text, &edit("b", "x", false)).unwrap(), ("a\nx\na\n".into(), 1));
        assert_eq!(apply_edit(text, &edit("a", "x", true)).unwrap(), ("x\nb\nx\n".into(), 2));
        assert!(apply_edit(text, &edit("", "x", false)).is_err());
        assert!(apply_edit(text, &edit("a", "a", false)).is_err());
    }

    #[test]
    fn edit_matches_through_crlf_and_keeps_it() {
        let text = "one\r\ntwo\r\nthree\r\n";
        let (new, _) = apply_edit(text, &edit("one\ntwo", "1\n2\n2b", false)).unwrap();
        assert_eq!(new, "1\r\n2\r\n2b\r\nthree\r\n");
    }

    #[test]
    fn secret_files_ask_even_inside_the_working_directory() {
        for name in [".env", ".env.local", ".ENV.production", "server.pem", "tls.key", "id_ed25519", ".npmrc",
                     "credentials.json", "store.p12", "deploy/.env"] {
            assert!(holds_secrets(Path::new(name)), "{name}");
        }
        for name in [".env.example", ".env.sample", "id_ed25519.pub", "keys.rs", "README.md", "environment.ts", ".envrc"] {
            assert!(!holds_secrets(Path::new(name)), "{name}");
        }
        let root = std::env::current_dir().unwrap();
        let read = ReadFile { root: root.clone() };
        assert!(read.needs_confirmation(&json!({ "path": ".env" })));
        assert!(read.preview(&json!({ "path": "config/.env" })).unwrap().contains("may hold secrets"));
        assert!(!read.needs_confirmation(&json!({ "path": "src/main.rs" })));
        assert!(SearchFiles { root: root.clone() }.needs_confirmation(&json!({ "pattern": "x", "path": ".env" })));
        assert!(!ListDir { root }.needs_confirmation(&json!({ "path": "." })));
    }

    #[test]
    fn search_skips_secret_files_found_in_a_directory() {
        let dir = std::env::temp_dir().join(format!("shuttle-search-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), "token here\n").unwrap();
        std::fs::write(dir.join("prod.pem"), "token here\n").unwrap();
        let re = regex::Regex::new("token").unwrap();
        let found = search_tree(&re, &dir, &dir, 50).unwrap();
        let named = search_tree(&re, &dir.join("prod.pem"), &dir, 50).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(found.contains("notes.txt") && !found.contains("prod.pem"), "{found}");
        assert!(named.contains("prod.pem"), "{named}");
    }

    #[test]
    fn detects_paths_outside_the_working_directory() {
        let root = std::env::current_dir().unwrap();
        assert!(outside_root(&root, "src/main.rs").is_none());
        assert!(outside_root(&root, "new/dir/file.txt").is_none());
        assert!(outside_root(&root, "./src/../Cargo.toml").is_none());
        assert!(outside_root(&root, "../elsewhere").is_some());
        assert!(outside_root(&root, "src/../../elsewhere").is_some());
        let home = dirs::home_dir().unwrap();
        let outside = if home.starts_with(&root) { root.parent().unwrap().to_path_buf() } else { home };
        assert!(outside_root(&root, &outside.display().to_string()).is_some());
    }
}
