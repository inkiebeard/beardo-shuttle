//! Reading replies aloud with Piper, an offline neural text-to-speech
//! program (https://github.com/rhasspy/piper).
//!
//! Piper is side-loaded rather than built in: shuttle runs the program and
//! plays the raw audio it writes, so any platform's Piper release works and
//! none of it is compiled into shuttle. It is looked for in a `piper` folder
//! beside the shuttle program (for bundling), then in shuttle's data
//! directory, then on PATH; voices are `.onnx` files (with their `.onnx.json`)
//! in a `voices` folder beside it.

// Only the window reads aloud; the text and discovery parts are compiled
// (and tested) everywhere.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::config::data_dir;
use anyhow::{bail, Context, Result};
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

fn program_name() -> &'static str {
    if cfg!(windows) { "piper.exe" } else { "piper" }
}

/// Where a side-loaded Piper may live: beside the shuttle program, so a
/// bundle can ship it, then shuttle's own data directory.
fn sideload_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![];
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        dirs.push(exe_dir.join("piper"));
    }
    dirs.push(data_dir().join("piper"));
    dirs
}

/// `~/` at the start of a path stands for the home directory.
pub fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/").zip(dirs::home_dir()) {
        Some((rest, home)) => home.join(rest),
        None => PathBuf::from(p),
    }
}

/// The Piper program: `tts.piper` if set (the program or its folder), else
/// the first side-load folder that has it, else PATH.
pub fn find_piper(configured: &str) -> Result<PathBuf> {
    let exe = program_name();
    if !configured.trim().is_empty() {
        let p = expand(configured.trim());
        if p.is_dir() && p.join(exe).is_file() {
            return Ok(p.join(exe));
        }
        if p.is_file() {
            return Ok(p);
        }
        bail!("tts.piper is `{configured}`, which is neither the Piper program nor a folder holding {exe}");
    }
    if let Some(p) = sideload_dirs().into_iter().map(|d| d.join(exe)).find(|p| p.is_file()) {
        return Ok(p);
    }
    if let Some(p) = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|d| d.join(exe))
        .find(|p| p.is_file())
    {
        return Ok(p);
    }
    let places: Vec<String> = sideload_dirs().iter().map(|d| d.display().to_string()).collect();
    bail!(
        "Piper was not found. Unpack a Piper release so that {exe} is in {}, put it on PATH, or set tts.piper",
        places.join(" or ")
    )
}

/// A voice: its model, and what its `.onnx.json` says about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice {
    pub name: String,
    pub model: PathBuf,
    pub sample_rate: u32,
    /// Older Piper programs (the 2023 release among them) can only read
    /// voices whose phonemes are single characters; newer exports use
    /// multi-character ones.
    pub single_char_phonemes: bool,
}

impl Voice {
    /// Read a model's `.onnx.json`; None if it has none or it isn't a voice's.
    fn load(model: &Path) -> Option<Voice> {
        let config = PathBuf::from(format!("{}.json", model.display()));
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config).ok()?).ok()?;
        let phonemes = json.get("phoneme_id_map")?.as_object()?;
        Some(Voice {
            name: model.file_stem()?.to_string_lossy().into_owned(),
            model: model.to_path_buf(),
            sample_rate: json["audio"]["sample_rate"].as_u64().and_then(|r| u32::try_from(r).ok()).unwrap_or(22_050),
            single_char_phonemes: phonemes.keys().all(|k| k.chars().count() == 1),
        })
    }
}

/// Every voice in `dirs` (each dir and its `voices` subfolder), sorted by
/// name, the first of any name winning.
fn voices_in(dirs: &[PathBuf]) -> Vec<Voice> {
    let mut found: Vec<Voice> = vec![];
    for dir in dirs.iter().flat_map(|d| [d.join("voices"), d.clone()]) {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "onnx") {
                if let Some(v) = Voice::load(&path).filter(|v| !found.iter().any(|f| f.name == v.name)) {
                    found.push(v);
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

/// The voices Piper can be given, looking beside `piper` too.
pub fn voices(piper: Option<&Path>) -> Vec<Voice> {
    let mut dirs: Vec<PathBuf> = piper.and_then(Path::parent).map(Path::to_path_buf).into_iter().collect();
    dirs.extend(sideload_dirs());
    voices_in(&dirs)
}

/// `tts.voice` if set (a model path, or a voice's name), else the first
/// voice found, preferring ones any Piper can read.
pub fn find_voice(configured: &str, available: &[Voice]) -> Result<Voice> {
    let wanted = configured.trim();
    if wanted.is_empty() {
        return available
            .iter()
            .find(|v| v.single_char_phonemes)
            .or(available.first())
            .cloned()
            .context("no Piper voices found; put a voice's .onnx and .onnx.json files in the `voices` folder beside Piper");
    }
    let as_path = expand(wanted);
    if as_path.extension().is_some_and(|e| e == "onnx") {
        return Voice::load(&as_path).with_context(|| format!("{} is not a Piper voice (it needs its .onnx.json beside it)", as_path.display()));
    }
    let name = wanted.trim_end_matches(".onnx");
    if let Some(v) = available.iter().find(|v| v.name == name) {
        return Ok(v.clone());
    }
    let names: Vec<&str> = available.iter().map(|v| v.name.as_str()).collect();
    bail!("no voice `{wanted}`; available: {}", if names.is_empty() { "none".into() } else { names.join(", ") })
}

/// Turn a reply's Markdown into text worth hearing, one utterance per line:
/// code blocks and rules are skipped, tables read row by row, and markup,
/// link targets and bare URLs dropped.
pub fn speakable(markdown: &str) -> String {
    static LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"!?\[([^\]]*)\]\([^)]*\)").unwrap());
    static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://\S+").unwrap());
    static LIST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:[-*+]|\d+[.)])\s+").unwrap());
    static RULE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:-{3,}|\*{3,}|_{3,})$").unwrap());
    static TABLE_RULE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\|?[\s:|-]+\|?$").unwrap());

    let mut out: Vec<String> = vec![];
    let mut fence: Option<&str> = None;
    for raw in markdown.lines() {
        let line = raw.trim();
        // Inside a code block until the same fence closes it.
        if let Some(f) = fence {
            if line.starts_with(f) {
                fence = None;
            }
            continue;
        }
        if let Some(f) = ["```", "~~~"].into_iter().find(|f| line.starts_with(f)) {
            fence = Some(f);
            continue;
        }
        if line.is_empty() || RULE.is_match(line) {
            continue;
        }
        let mut text = if line.starts_with('|') {
            if TABLE_RULE.is_match(line) {
                continue;
            }
            let cells: Vec<&str> = line.split('|').map(str::trim).filter(|c| !c.is_empty()).collect();
            cells.join(", ")
        } else {
            let line = line.trim_start_matches('>').trim_start();
            let line = line.trim_start_matches('#').trim_start();
            LIST.replace(line, "").into_owned()
        };
        text = LINK.replace_all(&text, "$1").into_owned();
        text = URL.replace_all(&text, "a link").into_owned();
        text = text.replace("**", "").replace("__", "").replace(['*', '`'], "");
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            continue;
        }
        // A pause after headings, list items and table rows, which rarely
        // end in punctuation of their own.
        let ends_sentence = text.ends_with(['.', '!', '?', ':', ';']);
        out.push(if ends_sentence { text } else { format!("{text}.") });
    }
    out.join("\n")
}

/// Explain a Piper failure from what it wrote to stderr.
fn explain(stderr: &str, voice: &Voice) -> String {
    if stderr.contains("is not a single codepoint") {
        return format!(
            "voice `{}` was made for a newer Piper than this one; pick another voice (set tts.voice) or use a newer Piper",
            voice.name
        );
    }
    let tail: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    match tail.last() {
        Some(last) => format!("Piper failed: {}", last.trim()),
        None => "Piper produced no audio".into(),
    }
}

#[cfg(feature = "gui")]
pub use player::Speaker;

#[cfg(feature = "gui")]
mod player {
    use super::*;
    use crate::config::TtsConfig;
    use std::io::{Read, Write};
    use std::num::NonZero;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{mpsc, Arc, Mutex};

    enum Cmd {
        Speak { text: String, config: TtsConfig, generation: u64 },
        Stop,
    }

    #[derive(Default)]
    struct Shared {
        /// Bumped by every speak and stop; work from an older one stops.
        generation: AtomicU64,
        /// Piper is still producing audio for the current request.
        producing: AtomicBool,
        player: Mutex<Option<Arc<rodio::Player>>>,
        error: Mutex<Option<String>>,
    }

    /// Reads text aloud, one thing at a time. Audio is handled on a thread
    /// of its own, which opens the output device on first use.
    pub struct Speaker {
        commands: mpsc::Sender<Cmd>,
        shared: Arc<Shared>,
    }

    impl Speaker {
        pub fn new() -> Self {
            let (commands, rx) = mpsc::channel();
            let shared = Arc::new(Shared::default());
            let worker = shared.clone();
            std::thread::Builder::new()
                .name("tts".into())
                .spawn(move || audio_thread(rx, worker))
                .expect("spawning the tts thread");
            Self { commands, shared }
        }

        /// Read `markdown` aloud, cutting off anything already playing.
        pub fn speak(&self, markdown: &str, config: &TtsConfig) {
            let text = speakable(markdown);
            if text.is_empty() {
                return;
            }
            let generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
            // Speaking from now, so a front end polling sees it at once.
            self.shared.producing.store(true, Ordering::SeqCst);
            let _ = self.commands.send(Cmd::Speak { text, config: config.clone(), generation });
        }

        pub fn stop(&self) {
            self.shared.generation.fetch_add(1, Ordering::SeqCst);
            self.shared.producing.store(false, Ordering::SeqCst);
            if let Some(p) = self.shared.player.lock().unwrap().as_ref() {
                p.stop();
            }
            let _ = self.commands.send(Cmd::Stop);
        }

        /// Audio is being made or still playing.
        pub fn is_speaking(&self) -> bool {
            self.shared.producing.load(Ordering::SeqCst)
                || self.shared.player.lock().unwrap().as_ref().is_some_and(|p| !p.empty())
        }

        /// Why the last request failed, once.
        pub fn take_error(&self) -> Option<String> {
            self.shared.error.lock().unwrap().take()
        }
    }

    fn audio_thread(rx: mpsc::Receiver<Cmd>, shared: Arc<Shared>) {
        let mut device: Option<rodio::MixerDeviceSink> = None;
        let mut piper: Option<Child> = None;
        for cmd in rx {
            // Whatever comes next replaces what is playing.
            if let Some(mut child) = piper.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if let Some(p) = shared.player.lock().unwrap().take() {
                p.stop();
            }
            let Cmd::Speak { text, config, generation } = cmd else { continue };
            if shared.generation.load(Ordering::SeqCst) != generation {
                continue; // already superseded
            }
            if device.is_none() {
                match rodio::DeviceSinkBuilder::open_default_sink() {
                    Ok(mut d) => {
                        d.log_on_drop(false);
                        device = Some(d);
                    }
                    Err(e) => {
                        fail(&shared, generation, format!("no audio output: {e}"));
                        continue;
                    }
                }
            }
            let mixer = device.as_ref().expect("opened above").mixer();
            match start(&text, &config, mixer, generation, &shared) {
                Ok(child) => piper = Some(child),
                Err(e) => fail(&shared, generation, format!("{e:#}")),
            }
        }
    }

    fn fail(shared: &Shared, generation: u64, message: String) {
        if shared.generation.load(Ordering::SeqCst) == generation {
            shared.producing.store(false, Ordering::SeqCst);
            *shared.error.lock().unwrap() = Some(message);
        }
    }

    /// Start Piper on `text` and stream what it writes into a new player.
    fn start(text: &str, config: &TtsConfig, mixer: &rodio::mixer::Mixer, generation: u64, shared: &Arc<Shared>) -> Result<Child> {
        let program = find_piper(&config.piper)?;
        let voice = find_voice(&config.voice, &voices(Some(&program)))?;
        let length_scale = 1.0 / config.speed.clamp(0.5, 3.0);
        let mut cmd = Command::new(&program);
        cmd.arg("--model")
            .arg(&voice.model)
            .arg("--output_raw")
            .arg("--length_scale")
            .arg(format!("{length_scale:.3}"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Piper finds its libraries and espeak-ng data beside itself.
        if let Some(dir) = program.parent() {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().with_context(|| format!("starting {}", program.display()))?;
        let mut stdin = child.stdin.take().context("no stdin")?;
        let mut stdout = child.stdout.take().context("no stdout")?;
        let mut stderr = child.stderr.take().context("no stderr")?;

        // Each line is synthesised as it is read, so audio starts after
        // the first one. Closing stdin tells Piper there is no more.
        let text = format!("{text}\n");
        std::thread::spawn(move || {
            let _ = stdin.write_all(text.as_bytes());
        });
        let errors = Arc::new(Mutex::new(String::new()));
        let sink = errors.clone();
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            *sink.lock().unwrap() = s;
        });

        let player = Arc::new(rodio::Player::connect_new(mixer));
        *shared.player.lock().unwrap() = Some(player.clone());
        let shared = shared.clone();
        let rate = NonZero::new(voice.sample_rate).context("voice has a zero sample rate")?;
        std::thread::spawn(move || {
            // Raw 16-bit little-endian mono, in pieces of about a fifth of
            // a second.
            let mut buf = vec![0u8; (voice.sample_rate as usize / 5) * 2];
            let mut carry: Option<u8> = None;
            let mut produced = 0usize;
            loop {
                let n = match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                if shared.generation.load(Ordering::SeqCst) != generation {
                    return;
                }
                let mut bytes: Vec<u8> = carry.take().into_iter().collect();
                bytes.extend_from_slice(&buf[..n]);
                if bytes.len() % 2 == 1 {
                    carry = bytes.pop();
                }
                let samples: Vec<f32> =
                    bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
                produced += samples.len();
                player.append(rodio::buffer::SamplesBuffer::new(NonZero::new(1).unwrap(), rate, samples));
            }
            if produced == 0 {
                // Give stderr's reader a moment to finish.
                std::thread::sleep(std::time::Duration::from_millis(100));
                let stderr = errors.lock().unwrap().clone();
                fail(&shared, generation, explain(&stderr, &voice));
            } else if shared.generation.load(Ordering::SeqCst) == generation {
                shared.producing.store(false, Ordering::SeqCst);
            }
        });
        Ok(child)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speakable_drops_markup_code_and_urls() {
        let md = "## The Lag Problem\n\
                  Rate hikes are **just** starting to `bite`.\n\
                  \n\
                  ```rust\nfn main() {}\n```\n\
                  - Inflation stays *sticky*\n\
                  1. See [the RBA](https://rba.gov.au) or https://example.com/x\n\
                  ---\n\
                  > quoted words\n\
                  | What | Reality |\n|---|:--:|\n| Cool demand | Costs rise |\n";
        assert_eq!(
            speakable(md),
            "The Lag Problem.\n\
             Rate hikes are just starting to bite.\n\
             Inflation stays sticky.\n\
             See the RBA or a link.\n\
             quoted words.\n\
             What, Reality.\n\
             Cool demand, Costs rise."
        );
    }

    #[test]
    fn speakable_keeps_snake_case_and_skips_unclosed_code() {
        assert_eq!(speakable("call read_file now"), "call read_file now.");
        assert_eq!(speakable("before\n~~~\nhidden\n"), "before.");
        assert_eq!(speakable("```\nonly code\n```"), "");
    }

    fn write_voice(dir: &Path, name: &str, phonemes: &str, rate: u32) {
        std::fs::write(dir.join(format!("{name}.onnx")), b"model").unwrap();
        let json = format!(r#"{{"audio": {{"sample_rate": {rate}}}, "phoneme_id_map": {phonemes}}}"#);
        std::fs::write(dir.join(format!("{name}.onnx.json")), json).unwrap();
    }

    #[test]
    fn voices_are_found_and_older_format_ones_preferred() {
        let root = std::env::temp_dir().join(format!("shuttle-tts-{}", std::process::id()));
        let voices_dir = root.join("voices");
        std::fs::create_dir_all(&voices_dir).unwrap();
        write_voice(&voices_dir, "a_new", r#"{"a": [1], "aɪ": [2]}"#, 22050);
        write_voice(&voices_dir, "b_old", r#"{"a": [1], "ɪ": [2]}"#, 16000);
        // A model without its .onnx.json is not a voice.
        std::fs::write(voices_dir.join("c_bare.onnx"), b"model").unwrap();

        let found = voices_in(&[root.clone()]);
        let names: Vec<_> = found.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["a_new", "b_old"]);
        assert!(!found[0].single_char_phonemes && found[1].single_char_phonemes);

        assert_eq!(find_voice("", &found).unwrap().name, "b_old");
        let chosen = find_voice("a_new", &found).unwrap();
        assert_eq!((chosen.name.as_str(), chosen.sample_rate), ("a_new", 22050));
        let by_path = find_voice(&voices_dir.join("b_old.onnx").display().to_string(), &found).unwrap();
        assert_eq!(by_path.sample_rate, 16000);
        assert!(find_voice("nope", &found).unwrap_err().to_string().contains("a_new, b_old"));
        assert!(find_voice("", &[]).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn piper_failures_are_explained() {
        let v = Voice { name: "x".into(), model: "x.onnx".into(), sample_rate: 22050, single_char_phonemes: false };
        assert!(explain("[error] \"aɪ\" is not a single codepoint", &v).contains("newer Piper"));
        assert_eq!(explain("info\nboom\n\n", &v), "Piper failed: boom");
        assert_eq!(explain("", &v), "Piper produced no audio");
    }
}
