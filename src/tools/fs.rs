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

/// Reads are free inside the working directory but ask outside it: prompt
/// injection in a file or web page could otherwise send the model after
/// `~/.ssh` or `.env` files elsewhere and carry them out through another tool.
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
    fn needs_confirmation(&self, args: &Value) -> bool { outside_root(&self.root, path_arg(args)).is_some() }
    fn preview(&self, args: &Value) -> Option<String> { outside_warning(&self.root, args) }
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
    fn needs_confirmation(&self, args: &Value) -> bool { outside_root(&self.root, path_arg(args)).is_some() }
    fn preview(&self, args: &Value) -> Option<String> { outside_warning(&self.root, args) }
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

#[cfg(test)]
mod tests {
    use super::*;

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
