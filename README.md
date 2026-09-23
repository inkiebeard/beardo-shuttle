# beardo-shuttle

A small Rust CLI that sits between your terminal and a local Ollama model. It
gives the model tools (files, shell, web), keeps per-session memory on disk, and
lets you bolt on new integrations with a few lines of config or Rust.

## Build

```bash
cargo build --release   # binary at target/release/shuttle
```

Requires a running Ollama and a model that supports tool calling
(`qwen3.5:4b` is the default; `mistral-small` also works). `shuttle models`
lists what's installed.

## Use

```bash
shuttle                                          # interactive REPL, session "default"
shuttle -s myproj "what does src/agent.rs do?"   # one-shot, remembered in "myproj"
git diff | shuttle -                             # read prompt from stdin
shuttle -y "run the tests and summarise"         # auto-approve shell/write tools
shuttle --no-tools "plain chat"
shuttle -t "..."                                 # show the model's thinking as it streams
shuttle --no-think "..."                         # disable the thinking phase (faster)
shuttle sessions | forget <name> | models | init
```

REPL commands: `/help /clear /compact /model /tools /thinking /think on|off /sessions /quit`.

`/model` with no argument prints the current model's card: family, parameter
count, quantization, maximum context, capabilities, the model's own default
sampling parameters, and the context window it is loaded with right now.
`/model --list` lists every installed model with its capabilities, and
`/model <name>` switches, warning if that model does not advertise tools.

While the model is working you can keep typing: each line you enter is queued
(shown as `⏳ queued: …`) and runs in order once the current turn finishes.
If a tool is waiting on `run …? [y/N]`, the next line answers it instead.
A spinner with elapsed time shows while the model is loading or thinking.
Ctrl-C cancels the current turn; Ctrl-C at the prompt (or Ctrl-D) exits.

Input handling switches stdin between cooked mode at the prompt and a mode with
both echo and kernel line editing off during a response, with backspace handled
in the reader itself. Suppressing echo alone would match the heuristic Ghostty
and iTerm2 use to spot a password prompt (canonical mode with echo off), which
made every response turn on macOS secure keyboard entry and show the lock icon.

## Thinking models

Reasoning models such as qwen3.5 stream a separate `thinking` field before the
answer. It's hidden by default; `-t` / `/thinking` shows it dimmed, and
`--no-think` / `/think off` turns the phase off entirely (`think = false` in
config). Occasionally such a model spends its whole turn thinking and returns no
answer; when that happens the shuttle retries once with thinking disabled.

## Tools

| tool           | does                                                     | confirm? |
|----------------|----------------------------------------------------------|----------|
| `read_file`    | read a file or a line range, line-numbered               |          |
| `list_dir`     | list a directory tree (skips hidden/target/node_modules) |          |
| `search_files` | regex search across files, `path:line: text`             |          |
| `write_file`   | write or append a file                                   | yes      |
| `run_command`  | `sh -c` (`cmd /C` on Windows) in the working dir, with timeout | yes |
| `fetch_url`    | fetch a page, HTML converted to readable text            |          |

Tools with side effects prompt `run this? [y/N]` unless `-y` is passed or
`auto_approve = true` is set in config. When asking, the shuttle prints every
argument in full on its own line, so a long command or file path can't hide
past the edge of a summary. Tool output is capped at ~24k chars (and single
lines at 2k) so one call can't swamp the context. `run_command` timeouts are
capped at 600s and keep whatever output arrived before the kill.

## Environment context

On every session load the system turn is rebuilt from your configured
`system_prompt` plus a block of machine facts: working directory, home
directory, platform, and today's date, along with a note that relative tool
paths resolve against the working directory and `~` expands to home. Without it
models guess Linux conventions like `/home/<user>` and waste tool rounds. It is
refreshed on load, so resuming a session in a different directory is correct.

## Memory

Each session remembers the model it was last used with, so resuming one comes
back on that model rather than the config default. An explicit `-m` overrides it
and becomes the new remembered model, as does `/model <name>` in the REPL. If a
remembered model has since been removed from Ollama, the shuttle says so and
falls back to the configured default.

Sessions are JSON files in `~/Library/Application Support/beardo-shuttle/sessions/`
(or `$XDG_DATA_HOME/beardo-shuttle/sessions/` on Linux). The full history is kept
on disk; before each model call only the oldest turns that don't fit
`context_tokens` are left out of the request (the current question and its tool
rounds are always sent). Reasoning from earlier turns is not kept. Session
names may contain letters, digits, `-`, `_` and `.`. `/compact` asks the model to summarise the history into one
turn when you want to free context without losing the thread.

## Config

`shuttle init` writes `~/Library/Application Support/beardo-shuttle/config.toml`:

```toml
host = "http://localhost:11434"
model = "qwen3.5:4b"
system_prompt = "..."
context_tokens = 24000
max_tool_rounds = 12
auto_approve = false
show_thinking = false
# think = false        # uncomment to disable the thinking phase

idle_timeout_secs = 600
[options]              # passed verbatim to Ollama
num_ctx = 32768
# temperature = 0.7
```

`idle_timeout_secs` bounds how long Ollama may send *nothing* before the
shuttle gives up. It only measures silence, so long generations are fine; the
default is generous because a cold load of a large model is silent for minutes.
Without it a wedged connection hangs the session forever.

Anything under `[options]` goes straight to Ollama's `options` object, so
`num_ctx`, `temperature`, `top_p`, `num_predict` and `repeat_penalty` all work.
`num_ctx` matters: `context_tokens` is only the shuttle's own trimming budget,
and if it exceeds the window Ollama loaded, Ollama silently truncates the
prompt. After the first turn the shuttle compares the two and warns once.

Note that the `capabilities` array from Ollama's `/api/tags` listing is
incomplete; the shuttle reads `/api/show` per model instead, which is why
`/model --list` may disagree with other tools.

## Extending

**Without recompiling:** declare an executable as a tool in config. It receives
the arguments as JSON on stdin and whatever it prints to stdout goes back to the
model.

```toml
[[tools]]
name = "jira_issue"
description = "Fetch a Jira issue by key"
command = "/usr/local/bin/jira-fetch.sh"
confirm = false
timeout_secs = 60      # killed after this long (default 60)
parameters = { type = "object", properties = { key = { type = "string" } }, required = ["key"] }
```

**In Rust:** implement `tools::Tool` (name, description, JSON-schema
parameters, `async fn call`) and register it in `Registry::builtin` in
`src/tools/mod.rs`. `fetch_url` in `src/tools/web.rs` is a compact example.
