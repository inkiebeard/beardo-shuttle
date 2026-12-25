# beardo-shuttle

A small Rust CLI that sits between your terminal and a local model, run by
Ollama or by llama.cpp. It
gives the model tools (files, shell, web), keeps per-session memory on disk, and
lets you bolt on new integrations with a few lines of config or Rust.

## Quick setup

One script sets up a whole machine: Ollama, `shuttle` with its window,
[Piper](#reading-aloud) and the voices in [setup/voices.txt](setup/voices.txt),
and the models in [setup/models.txt](setup/models.txt) (`qwen3.5:4b`,
`gemma4:e4b`, `lfm3-omni`).

```bash
powershell -ExecutionPolicy Bypass -File setup\setup.ps1   # Windows
sh setup/setup.sh                                          # macOS, Linux
```

Everything it downloads is kept in `setup/cache/` and reused, so after one run
this folder can set up another machine with no network. Copy the repo to an SSD,
run the script once while online, then run it on each new machine with
`-Offline` (`--offline`). Running it again is safe: it skips what is installed,
resumes cut-off downloads, and rebuilds only after code changes.

Downloads are checked before use, cached ones included. Piper and the voices
must match the SHA-256 in `setup/checksums.txt`, and one that doesn't is deleted
from the cache. A voice you add to `voices.txt` without a checksum line installs
with a warning. Ollama isn't pinned to a version, so its Windows installer must
carry a valid Ollama Inc. code signature and its macOS app must pass `codesign`.
The Linux archive has neither and is trusted on HTTPS alone.

The cache holds:

- **Crates:** the Rust crates, vendored so the build needs no network.
- **Prebuilt program:** `shuttle` for each OS and CPU it was built on. A machine
  of the same kind needs no Rust at all.
- **Downloads:** the Piper and Ollama downloads, and the voices.
- **Models:** copied from Ollama's store. They are most of its size, about
  12 GB for the three; `-NoExport` (`--no-export`) leaves them out.
- **Build files:** the build's working files.

`-AllPlatforms` (`--all-platforms`) also caches Piper and Ollama for the other
OSes. Without Rust on the target machine, that OS still needs a cached build,
so run the script on one machine of each kind while online.

| Option (Windows / macOS, Linux) | Effect |
| --- | --- |
| `-Offline` / `--offline` | Use only the cache |
| `-Models a,b` / `--models "a b"` | Set up these models instead of the list |
| `-SkipBuild`, `-SkipVoices`, `-SkipModels` / `--skip-…` | Leave that part alone; skipping models also leaves Ollama alone |
| `-Cache DIR` / `--cache DIR` | Keep the cache elsewhere |

Online, a machine with no Rust gets it through rustup. Windows also needs the
Visual Studio C++ build tools, which winget installs; this is a large download.
On Linux the build also needs a C compiler and the ALSA headers. The script
installs them with apt, dnf, pacman or zypper, which asks for sudo.

## Build

```bash
cargo install --path .  # installs `shuttle` into ~/.cargo/bin, which is on PATH
```

Re-run it after pulling changes. To build without installing, use
`cargo build --release` and run `./target/release/shuttle`.

Requires a running Ollama, or llama.cpp's `llama-server` (see
[Running models with llama.cpp](#running-models-with-llamacpp)), and a model
that supports tool calling (`qwen3.5:4b` is the default; `mistral-small` also
works). `shuttle models` lists what's installed.

## Use

```bash
shuttle                                          # interactive REPL, session "default"
shuttle -s myproj "what does src/agent.rs do?"   # one-shot, remembered in "myproj"
git diff | shuttle -                             # read prompt from stdin
shuttle -y "run the tests and summarise"         # auto-approve shell/write tools
shuttle --no-tools "plain chat"
shuttle -t "..."                                 # show the model's thinking as it streams
shuttle --no-think "..."                         # disable the thinking phase (faster)
shuttle sessions | rename <old> <new> | forget <name> | models | pull <model> | init
shuttle serve                                    # a web page for your other devices (see below)
```

REPL commands: `/help /clear /compact /rewind /retry /branch /model /pull /remove /alias /unalias /image <path> /tools /servers /config /set /unset /system /thinking /think on|off /sessions /session <name> /rename <new> /forget <name> /quit`.

`/model` with no argument prints the current model's card: family, parameter
count, quantization, maximum context, capabilities, the model's own default
sampling parameters, and the context window it is loaded with right now.
`/model --list` lists every installed model with its capabilities, and
`/model <name>` switches, warning if that model does not advertise tools.

`/pull <model>` (or `shuttle pull <model>`) downloads a model: a name from the
[Ollama library](https://ollama.com/library) such as `qwen3:4b`, or a GGUF on
Hugging Face as `hf.co/<user>/<repo>:<quant>`. `--quant Q4_K_M` is another way
to give the quantization. If a repository isn't GGUF, shuttle lists the GGUF
versions Hugging Face knows of, and `--format gguf` takes the one from the same
publisher, if there is one; nothing is converted on your machine. `--insecure`
allows a registry without a valid certificate. Progress shows as it goes, and
Ctrl-C (Stop in the window) stops it; pulling the same model again resumes
where it left off. In the window, **⬇ pull a model…** at the bottom of the
model list starts the command in the input. Downloads go through Ollama, so
it must be running to pull, even with the llama.cpp backend; once pulled, a
model works with either backend and needs no network. `/remove <model>` deletes
one from disk, also through Ollama; the model in use can't be removed.

`/alias <name>` gives the current model a short name, and
`/alias <model> <name>` another one, so `hf.co/someone/Long-Model-GGUF:Q4_K_M`
can be `long`. An alias works wherever a model is chosen (`/model long`,
`-m long`, `model = "long"` in the config) and the window shows it in place of
the full name. `/alias` lists them and `/unalias <name>` drops one. They belong
to shuttle, so Ollama doesn't see them.

While the model is working you can keep typing: each line you enter is queued
(shown as `⏳ queued: …`) and runs in order once the current turn finishes.
If a tool is waiting on `run …? [y/N]`, the next line answers it instead.
A spinner with elapsed time shows while the model is loading or thinking.
Ctrl-C cancels the current turn; Ctrl-C at the prompt (or Ctrl-D) exits.
Two Ctrl-Cs within a second always quit at once, whatever is running.

Input handling switches stdin between cooked mode at the prompt and a mode with
both echo and kernel line editing off during a response, with backspace handled
in the reader itself. Suppressing echo alone would match the heuristic Ghostty
and iTerm2 use to spot a password prompt (canonical mode with echo off), which
made every response turn on macOS secure keyboard entry and show the lock icon.

Replies are rendered for the terminal as they stream: tables are drawn with
aligned columns (long cells wrap, and the table shrinks to fit the window),
`**bold**`, `*italic*` and `` `code` `` become terminal styles, headings are
highlighted, lists get bullets with hanging indents, and prose wraps at word
boundaries at `wrap_width` columns (default 100, or the window if narrower).
Text still appears word by word; only a table waits until its last row has
arrived. `/set markdown false` shows the raw text, and output piped to a file
or another program is never rendered.

## Window

A build with the `gui` feature can open a window instead of using the
terminal. It uses the same agent, sessions, settings and tools:

```bash
cargo install --path . --features gui
shuttle --gui                 # or: shuttle --gui -s myproj -m qwen3.5:4b
shuttlew                      # the same with no terminal window (Windows); takes the same options
```

`shuttle` is a console program, so on Windows starting it from a shortcut also
opens a terminal. `shuttlew`, installed beside it, opens only the window: point
shortcuts and taskbar pins at it. The setup script adds a Start menu entry for
it. Since there's no terminal to show them, its start-up errors go to `gui.log`
in shuttle's data directory.

On macOS the setup script makes `~/Applications/Shuttle.app` instead, which
opens the window from Spotlight, Launchpad or the Dock with no Terminal beside
it. It takes `PATH` from your login shell, so `run_command` finds the same
programs it would in a terminal, and sends start-up errors to the same
`gui.log`. Re-running the setup script refreshes it.

The window reopens the session it last had open; `-s <name>` opens another. (The
REPL always starts in `default` unless given `-s`.)

The window keeps the terminal's look (dark, monospace) but is a real GUI:
selectable text, real table grids, collapsible thinking and tool arguments,
and Approve/Deny buttons for tools that need confirmation. Enter sends,
Shift+Enter adds a line, and Esc (or Stop) cancels a turn. As in the terminal,
messages entered while a turn runs are queued and sent in order after it. They
are listed above the input, where ✎ takes one back to change it and ✕ drops it.
Every slash command
works as in the terminal. The sidebar (☰) has drawers that open and close by
their headers: **Sessions** to switch between, create, rename or delete, and
**Models** to switch between or pull (right-click one to set its alias or remove
it), and **Servers** if this machine has any [local servers](#local-servers). The model name in the top bar is a picker too, and the settings
panel (⚙) edits this session's settings, including a multi-line editor for
its system prompt. Right-click selected text in the transcript to reply
quoting it, start a new session from it, or copy it. Builds without the
feature stay terminal-only and small.

### Images

Attach images to a prompt with 📎 (the system's file dialog), by dropping
them on the window, or by pasting: a screenshot or copied image, or image
files copied in Finder or Explorer. PNG and JPEG are read. They show above the
input, where ✕ drops one, and go with the next prompt; a prompt can be images
alone. Images bigger than 1568px on a side are shrunk first, since models scale
them down anyway, and photos stay JPEG. In the terminal, `/image <path>`
attaches a file to the next prompt (`/image` lists them, `/image clear` drops
them).

Only models with the `vision` capability can read images (the picker's tooltip
lists each model's capabilities). If the one in use can't, the window warns
above the input and offers the installed models that can, one click to switch,
or a small one to pull when none is installed; the terminal says the same when
you attach. Sent anyway, the prompt goes as text alone and a notice says so;
the images stay in the history, so `⟳ Retry with model` can send them again to
one that reads them. Edit, retry and branch bring a prompt's images back with
its text. Each image counts as about 1,000 tokens of context, and images are
kept in the session file.

### Reading aloud

The window can read replies aloud with [Piper](https://github.com/rhasspy/piper),
an offline neural text-to-speech program. Each reply gets a `🔊 read aloud`
button, `⏹ stop reading` appears in the top bar while it speaks, and with
`tts.auto_read` on, every reply is read as it finishes. Code blocks, rules and
link targets are skipped; tables are read row by row. Speech starts after the
first sentence rather than waiting for the whole reply.

Piper is side-loaded, not built in, so any platform's release works. shuttle
looks for it in this order:

1. `tts.piper`, if set: the program or the folder holding it
2. a `piper` folder beside the shuttle program, for shipping the two together
3. a `piper` folder in shuttle's data directory (`%LOCALAPPDATA%\beardo-shuttle`
   on Windows, `~/Library/Application Support/beardo-shuttle` on macOS,
   `$XDG_DATA_HOME/beardo-shuttle` on Linux)
4. `piper` on PATH

Unpack a [Piper release](https://github.com/rhasspy/piper/releases/tag/2023.11.14-2)
into one of those so that `piper/piper` (`piper\piper.exe` on Windows) sits
beside its libraries and `espeak-ng-data`, then put voices from
[piper-voices](https://huggingface.co/rhasspy/piper-voices) in `piper/voices/`.
Each voice is an `.onnx` file with its `.onnx.json`, both needed.

The 2023 Piper release reads only voices exported in Piper's older format.
Several voices have since been re-exported in a newer one that it rejects
(`en_GB-alba-medium`, `en_GB-cori-medium`, `en_GB-jenny_dioco-medium` and
`en_GB-vctk-medium` among them). `shuttle say --voices` marks them. Voices that
work with it include `en_GB-cori-high`, `en_GB-alan-medium`,
`en_GB-northern_english_male-medium` and `en_US-lessac-medium`.

```toml
[tts]
piper = ""             # empty: search as above
voice = ""             # a voice's name (en_GB-cori-high) or .onnx path; empty: the first found
speed = 1.0            # 1.25 is a quarter faster
auto_read = false
```

All four can be changed per session with `/set` or in the settings panel.
`shuttle say "some text"` reads text aloud from the command line with the same
settings, and `shuttle say --voices` lists the voices found, marking the one
in use. Both need a build with the `gui` feature.

Playback uses the system's default audio output. Building on Linux needs the
ALSA development package (`libasound2-dev` or `alsa-lib-devel`).

## From your other devices

`shuttle serve` offers shuttle as a web page, so a phone or another computer on
your [Tailscale](https://tailscale.com) network can use the models, files and
commands of the machine it runs on:

```bash
cd ~/notes && shuttle serve                               # tools work in this folder
tailscale serve --bg --https=8717 http://127.0.0.1:8717   # once: pass your tailnet on to it
```

The second command needs HTTPS certificates turned on for your tailnet (in
Tailscale's admin console, under DNS). That puts the machine's full Tailscale
name in public certificate logs, which shows the name but lets nobody in.
Without certificates use `--http=8717`: everything works but unlocking (below),
and Tailscale still encrypts the traffic, though browsers say "not secure".
`shuttle serve` prints the right command, the address to open on your other
devices, and another, holding a key, for a browser on the machine itself.

Tailscale remembers its command, restarts included; the same one ending in
`off` (`tailscale serve --https=8717 off`) undoes it, and has to come before
changing from `--http` to `--https` on the same port. `--port` picks another
port (change it in both). The page works only while `shuttle serve` runs and
the machine is awake.

On a Mac, shuttle can see to both:

```bash
cd ~/notes && shuttle serve --at-login --stay-awake   # now, and at every login
shuttle serve --not-at-login                          # undo it, and stop it
```

`--at-login` keeps the folder and options it was given (run it again to change
them), and starts shuttle again if it fails. It starts once you have logged in,
not when the machine turns on. There is no terminal, so the addresses and
passkey codes go to `serve.log` in shuttle's data directory, which only you can
read. macOS may ask before it can use a folder in Documents, Desktop or
Downloads.

`--stay-awake` works without `--at-login` too. It stops the Mac sleeping while
it is plugged in, though the screen still turns off. On battery, or with the lid
shut, it sleeps as usual.

The page does most of what the window does: formatted replies, sessions (☰),
models, photos (📎), queued messages, and Copy, Edit,
Retry and Branch on each prompt. Replies can be read aloud with the device's own
voices; Piper isn't used. Tool calls show their arguments and diff with
Approve/Deny buttons.

Tap the name at the top for the models: tap one to switch to it, or ⋯ beside it
for its details, to give it a short name or to remove it from disk. Downloads
start there too, with their progress; a Hugging Face name brings up the options
`/pull` takes for one.

A turn carries on if the phone locks or loses its connection, and the page
catches up when it returns, with any approval still waiting. Every open page
shows the same session: `remote` unless given `-s`. Avoid having one session
open here and in a terminal or the window too, since the last to save wins.

### Who can use it

Anyone who can use the page can run commands on the machine, so:

- It listens on 127.0.0.1 only. Nothing on your local network or the internet
  can reach it except through Tailscale.
- From the tailnet, only the Tailscale user the machine is signed in as gets
  in. Other users, shared-in guests and tagged devices are refused, and so is
  anything arriving through Tailscale Funnel, which is public. This trusts the
  name Tailscale puts on each request; a program already running on the machine
  could forge it, though such a program could as well run commands itself.
- On the machine itself the page needs the key, which changes at every start.
- Other web sites open in the same browser can't send it requests.
- `-y` and `auto_approve` in the config are refused, and one in a session's
  settings is ignored. Reads that don't normally ask still don't (see
  [Safety](#safety)).

### Unlocking

Settings, the system prompt, pulling, naming and removing models, deleting sessions,
starting and stopping [local servers](#local-servers), and the commands that go
with them need the page unlocked (🔒) with a passkey: your
phone's fingerprint, face or PIN check. The first time on each device, the page
asks for a code that shuttle shows in the terminal it runs in, so holding your
unlocked phone isn't enough to add one. Phones and Macs work; a Windows PC may
have to use your phone's passkey instead.

It stays unlocked for 30 minutes at most. It locks sooner if the page goes out
of sight, which happens when the screen locks but also when you switch to
another app (a web page can't tell which), or if shuttle hasn't heard from it
for 20 seconds. Only the page that unlocked is unlocked, and only one can be at
a time. API keys are never shown, only whether they are set.

**Stop asking** on an unlocked page lets tools run without approval. It is off
at every unlock, ends when the page locks, and is never saved. It covers what
that page sends and whatever is running when it is turned on; calls made after
it ends wait for you again. A passkey proves who you are, not that the model's
next command is a good idea: a file or web page it reads could still talk it
into something, so turn this on only for work you'd trust with `-y`.

`shuttle serve --forget-passkeys` removes every passkey, say for a lost phone
(sign the phone out of Tailscale too). `/quit` and `/set auto_approve` never
work on the page.

## Local servers

shuttle can start, stop and open other local servers a machine has, such as
[ComfyUI](https://github.com/Comfy-Org/ComfyUI) for making images and video.
They are side-loaded: nothing is built in, there is nothing to switch on, and
a machine without them just doesn't show them.

```
/servers                 list them and how they are doing
/servers start comfyui   also: stop, open (in the browser), log
```

`shuttle servers ...` does the same from the command line. In the window they
are the sidebar's **Servers** drawer, and on the
[web page](#from-your-other-devices) they are under 🖥; both are there only if
this machine has one.

The web page needs unlocking to start, stop or read the log of a server. On
another device it links to one only if that answers at this machine's Tailscale
name, on the same port: a server that listens on the tailnet itself, or one you
pass on, as with `tailscale serve --bg --http=8188 http://127.0.0.1:8188`.

ComfyUI needs no setup if Comfy Desktop installed it: shuttle reads where it
is, its Python and its launch options from Comfy Desktop's own records. A copy
in `~/ComfyUI` with its own `.venv` or `venv` is found too. List anything else
in that machine's config; an entry named `comfyui` replaces the one found:

```toml
[[servers]]
name = "clips"
url = "http://127.0.0.1:8765"      # where it answers once it is up
command = "python3"                # on PATH, or a full path
args = ["web.py"]
dir = "~/clips"                    # optional, as are args and env
env = { SOME_SETTING = "1" }
```

An entry whose program or folder isn't there is left out of the window, and
`/servers` says what is missing, so one config can be shared between machines.

A server keeps running when shuttle closes, so a long render isn't lost, and a
later shuttle can stop it. shuttle only stops servers it started: one opened
some other way shows as running and can be opened, not stopped. Output goes to
`servers/<name>.log` in shuttle's data directory.

On macOS, a server kept in Documents, Desktop or Downloads makes the system ask
once whether Shuttle may use that folder. Until that is answered the server
stays at `starting`.

## Running models with llama.cpp

Instead of an Ollama server, shuttle can run the models Ollama has pulled with
llama.cpp's `llama-server`, which it starts and stops itself:

```
winget install ggml.llamacpp    # or: brew install llama.cpp
shuttle --backend llamacpp -m qwen3:1.7b
```

`model` is the name of a model Ollama has pulled (`qwen3:1.7b`,
`hf.co/user/repo:Q4_K_M`), read straight from Ollama's store (`OLLAMA_MODELS`
or `~/.ollama/models`), or a path to a `.gguf` file. Ollama itself need not be
running. llama-server loads it onto the GPU when its build supports one (the
winget build uses Vulkan), applies the model's own chat template, and parses
its tool calls and thinking. Set `backend = "llamacpp"` in the config to make
it the default.

One server runs at a time, on a free port on 127.0.0.1; switching models
replaces it, and it stops when shuttle exits. Once it is up shuttle prints
where the model went and the context it got, e.g. `[llama-server ready in 3s:
qwen3:1.7b, offloaded 29/29 layers to GPU, 32768-token context]`. While it
starts the spinner shows its latest log line, and while a long prompt is read
it shows `reading prompt · 12000/21318 tokens`. The server keeps the last
prompt cached, so later turns only read what is new. Its full output goes to
`llama-server.log` in shuttle's data directory, and if it fails to start,
shuttle shows the last lines.

The model's sampling defaults from Ollama (`temperature`, `top_k`, `stop`, ...)
are applied, and `[options]` overrides them. `num_ctx` becomes the server's
context size. `llama_server` names the program (default `llama-server` on
PATH) and `llama_args` adds arguments, e.g. `["--n-gpu-layers", "20"]`.

Images need the model's vision projector as a separate file, which is how
Ollama stores many vision models (`llava`, `gemma3`); shuttle passes it to
llama-server as `--mmproj`. A model whose vision is built into its one file
for Ollama's own engine shows no `vision` capability here.

Some models Ollama ships in a form only Ollama can read (`qwen3.5` at the
time of writing); llama-server then fails to load them and shuttle says so. A
GGUF of the same model from Hugging Face usually works.

### LoRA adapters

A LoRA adapter can be added to a model in two ways. Both work only with the
llamacpp backend.

- **Built into an Ollama model.** A model made with `ollama create` from a
  Modelfile with an `ADAPTER` line (`FROM qwen3:4b` then
  `ADAPTER ./style.gguf`) carries its adapter. shuttle loads it at full
  strength with the model, as Ollama does.
- **Listed in the config.** These are added on top, at the strength you give
  (`scale`, 1 by default). `model` keeps an adapter to one model. Without it,
  the adapter goes with every model.

```toml
[[lora]]
path = "C:/loras/style.gguf"
scale = 0.8
model = "qwen3:4b"
```

An adapter must be a GGUF made for that exact base model. llama.cpp's
`convert_lora_to_gguf.py` converts a Hugging Face (PEFT) adapter. The ready
notice names the adapters in use (`LoRA style.gguf ×0.8`). Changing `lora` or
`llama_args`, in the config or with `/set`, stops the running llama-server,
and the next prompt starts it again with the new settings. The Ollama backend
ignores `lora`: there, build the adapter into a model with `ollama create`.

## Thinking models

Reasoning models such as qwen3.5 stream a separate `thinking` field before the
answer. It's hidden by default; `-t` / `/thinking` shows it dimmed, and
`--no-think` / `/think off` turns the phase off entirely (`think = false` in
config). Occasionally such a model spends its whole turn thinking and returns no
answer; when that happens the shuttle retries once with thinking disabled.

## Tools

| tool           | does                                                     | confirm? |
|----------------|----------------------------------------------------------|----------|
| `read_file`    | read a file or a line range, line-numbered               | outside the working dir, secrets files |
| `list_dir`     | list a directory tree (skips hidden/target/node_modules) | outside the working dir |
| `search_files` | regex search across files, `path:line: text`             | outside the working dir, secrets files |
| `write_file`   | write or append a file; shows a diff                     | yes      |
| `edit_file`    | replace exact text in a file; shows a diff               | yes      |
| `run_command`  | `sh -c` (`cmd /C` on Windows) in the working dir, with timeout | yes |
| `web_search`   | search the web; top results as title, URL, snippet       |          |
| `fetch_url`    | fetch a page, HTML converted to readable text            | query strings, private hosts |

Tools with side effects prompt `run this? [y/N]` unless `-y` is passed or
`auto_approve = true` is set in config. When asking, the shuttle prints every
argument in full on its own line, so a long command or file path can't hide
past the edge of a summary. Tool output is capped at ~24k chars (and single
lines at 2k) so one call can't swamp the context. `run_command` timeouts are
capped at 600s and keep whatever output arrived before the kill.

### Edits and diffs

`edit_file` takes `path`, `old_string`, `new_string` and optionally
`replace_all`. It fails, changing nothing, if `old_string` isn't in the file
or appears more than once (unless `replace_all`), and the error tells the model
what to fix. Small models are unreliable at reproducing whole files, so the
system prompt steers them to `edit_file` for changes and `write_file` for new
files. A CRLF file matches text written with plain newlines and stays CRLF,
and the write goes through a temp file and rename.

Before you approve a `write_file` or `edit_file` call, the terminal and the
window show what it will do as a diff (green `+`, red `-`, three lines of
context, clipped at 80 lines). If an edit can't apply, the preview says so
before you're asked.

### Safety

A model that reads files and web pages it didn't write can be talked into
things by their contents, so reads that could carry data out are put to you:

- **Outside the working directory.** `read_file`, `list_dir` and `search_files`
  ask before touching a path that really lies outside it, after resolving `..`
  and symlinks, and say where it points. Writes always ask.
- **Files that hold secrets, anywhere.** `read_file` and `search_files` also
  ask before a file named like one: `.env` and `.env.*` (but not
  `.env.example` and other templates), private keys and certificates (`.pem`,
  `.key`, `.p12`, `.pfx`, `id_rsa`, `id_ed25519`, ...), and credential stores
  (`.netrc`, `.npmrc`, `.pypirc`, `.git-credentials`, `credentials.json`).
  A search through a directory skips such files rather than asking.
- **`fetch_url` can't reach private addresses.** Loopback, private ranges,
  link-local (cloud metadata at 169.254.169.254), carrier-grade NAT and IPv6
  equivalents (NAT64 and 6to4 addresses wrapping one included) are refused,
  including through redirects and through public names that resolve to one.
  To keep that check in the path, `fetch_url` ignores `HTTP_PROXY` /
  `HTTPS_PROXY`, since a proxy would resolve names itself. Set
  `web.allow_private_hosts = true` to allow private addresses (and proxies);
  such a fetch still asks every time.
- **`fetch_url` asks before a URL that can send data out**: one with a query
  string or credentials. `web.fetch_confirm` is `"queries"` (default),
  `"always"` or `"never"`. Data can also be hidden in a URL's path, which only
  `"always"` covers.

`-y` / `auto_approve` skips these prompts along with the others; the blocks on
private addresses stay.

`web_search` uses DuckDuckGo's no-JavaScript results page by default, which
needs no key but is not an official API: it can change or rate-limit, and the
tool says so when it does. Brave (API key) and SearXNG (your own instance, with
the `json` format enabled) are the sturdier options; see `[search]` below.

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

`/rename <new>` renames the open session, and `/rename <old> <new>` renames
another (`shuttle rename <old> <new>` from the command line). In the window,
right-click a session in the sidebar and choose **Rename…**. A session's name is
its file name, so renaming the file by hand works too.

### Rewinding, retrying and branching

Any earlier prompt can be gone back to:

```
/rewind                  # list this session's prompts, numbered
/rewind 3                # drop prompt 3 and everything after it
/retry                   # drop the last prompt and its answer, and send it again
/retry 3 qwen3:1.7b      # same from prompt 3, switching the session to that model first
/branch 3                # copy the session up to prompt 3 into a new session and open it
```

`/rewind` and `/retry` discard what came after the prompt, for good;
`/branch` leaves the original session as it was, under its own name, and
opens the copy as `<session>-<n>`. After `/rewind` or `/branch` the prompt's
text is printed to edit and send again. A model named in `/retry` stays the
session's model afterwards, as with `/model`. Nothing changes if the prompt
number or model is wrong.

In the window, each prompt has a `⋯` menu with the same actions: **Edit from
here** (rewind and put the prompt back in the input), **Retry**, **Retry with
model** (a list of installed models) and **Branch to a new session**.

## Config

`shuttle init` writes `~/Library/Application Support/beardo-shuttle/config.toml`:

```toml
backend = "ollama"     # or "llamacpp"
host = "http://localhost:11434"
llama_server = "llama-server"
llama_args = []
lora = []              # LoRA adapters for llamacpp; see "LoRA adapters"
model = "qwen3.5:4b"
system_prompt = "..."
context_tokens = 24000
max_tool_rounds = 12
auto_approve = false
show_thinking = false
markdown = true        # render replies' Markdown in the terminal
wrap_width = 100       # prose wrap column; 0 = full terminal width
# think = false        # uncomment to disable the thinking phase

idle_timeout_secs = 600

[web]                    # limits on fetch_url, see Safety
fetch_confirm = "queries"  # always | queries | never
allow_private_hosts = false

[options]              # passed verbatim to Ollama
num_ctx = 32768
# temperature = 0.7

[search]
provider = "duckduckgo"  # or "brave", "searxng"
# region = "au-en"       # provider's own format: DuckDuckGo kl, Brave country, SearXNG language
safe_search = "moderate" # off | moderate | strict
max_results = 8
# brave_api_key = "..."  # or set BRAVE_API_KEY
# searxng_url = "http://localhost:8080"
```

`idle_timeout_secs` bounds how long the model server may send *nothing* before
the shuttle gives up, and how long llama-server may take to load a model. It only measures silence, so long generations are fine; the
default is generous because a cold load of a large model is silent for minutes.
Without it a wedged connection hangs the session forever.

Anything under `[options]` goes straight to Ollama's `options` object, so
`num_ctx`, `temperature`, `top_p`, `num_predict` and `repeat_penalty` all work.
`num_ctx` matters: `context_tokens` is only the shuttle's own trimming budget,
and if it exceeds the window Ollama loaded, Ollama silently truncates the
prompt. After the first turn the shuttle compares the two and warns once.

### Per-session settings

Any config key can be overridden for one session with `/set`, using its dotted
path. The value is read as TOML, so numbers, booleans and arrays keep their
type and anything else is taken as a string; `null` clears an optional key.

```
/set search.region au-en
/set options.temperature 0.2
/set system_prompt "You are terse."
/set               # list this session's settings
/unset search.region
/config            # show everything in effect
```

The system prompt has its own command, since it is usually long: `/system`
shows the one in effect, `/system <text>` sets this session's, and
`/system reset` returns to the config's. In the window, the settings panel
has a multi-line editor for it.

Settings are saved with the session and applied on top of the config file each
time it loads; launch flags such as `--no-think` apply on top of both, until a
`/set` of the same key. `/think` and `/thinking` are session settings too.
Unknown keys and values of the wrong type are refused, and a saved setting
that stops fitting (after a config change, say) is skipped with a warning.
Keys under `options` are free-form since they go to Ollama verbatim. The model
is the one exception: switch it with `/model`.

Note that the `capabilities` array from Ollama's `/api/tags` listing is
incomplete; the shuttle reads `/api/show` per model instead, which is why
`/model --list` may disagree with other tools.

## MCP servers

Any [MCP](https://modelcontextprotocol.io) server that speaks stdio can supply
tools. Declare it in config; shuttle starts it at launch, lists its tools, and
registers each as `<server>__<tool>`:

```toml
[[mcp_servers]]
name = "files"                       # prefix for its tools; letters, digits, - and _
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
env = { LOG_LEVEL = "warn" }         # added to shuttle's own environment
confirm = true                       # ask before its tools run (default)
allow = ["read_text_file"]           # tools, by the server's names, that never ask
startup_timeout_secs = 30
timeout_secs = 120                   # per tool call
```

At startup each server prints a line such as `[mcp files: 14 tools]`; one that
fails is reported with what it wrote to stderr and skipped. `/tools` lists
what's registered. `--no-tools` starts none. The servers stop when shuttle
does. Servers are started once per launch, so changing `mcp_servers` takes a
restart.

Tools ask for confirmation by default, since a server's tools do whatever its
author decided and their descriptions are text the model will read. Turn
`confirm` off only for servers you trust. Text results are passed through
(clipped like any tool's); images and audio are noted but not shown. Resources,
prompts, sampling and HTTP transports are not supported. On Windows, commands
like `npx` are found through `cmd`.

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
parameters, `async fn call`; optionally `needs_confirmation(args)` and
`preview(args)` for the text shown with the call) and register it in
`Registry::builtin` in `src/tools/mod.rs`. `fetch_url` in `src/tools/web.rs` is a compact example.
