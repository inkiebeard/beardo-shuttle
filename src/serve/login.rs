//! Keeping the page available: `--at-login` starts it whenever you log in,
//! and `--stay-awake` keeps the machine from sleeping while it runs. Both
//! are macOS only so far.

use anyhow::Result;

#[cfg(target_os = "macos")]
pub use mac::{at_login, not_at_login, stay_awake};

#[cfg(not(target_os = "macos"))]
mod other {
    use super::*;

    pub fn at_login(_: u16) -> Result<()> {
        anyhow::bail!("--at-login works only on macOS so far; use your system's own way to start `shuttle serve`")
    }
    pub fn not_at_login() -> Result<()> {
        anyhow::bail!("--not-at-login works only on macOS so far")
    }
    pub fn stay_awake() -> Result<()> {
        anyhow::bail!("--stay-awake works only on macOS so far; change your system's sleep settings instead")
    }
}
#[cfg(not(target_os = "macos"))]
pub use other::{at_login, not_at_login, stay_awake};

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use anyhow::{bail, Context};
    use std::net::{TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    const LABEL: &str = "com.beardo-shuttle.serve";

    fn plist_path() -> Result<PathBuf> {
        Ok(dirs::home_dir().context("no home folder")?.join("Library/LaunchAgents").join(format!("{LABEL}.plist")))
    }

    fn domain() -> String {
        // SAFETY: getuid only returns a number.
        format!("gui/{}", unsafe { libc::getuid() })
    }

    fn launchctl(args: &[&str]) -> Result<()> {
        let out = Command::new("/bin/launchctl").args(args).output().context("running launchctl")?;
        if !out.status.success() {
            bail!("launchctl {}: {}", args[0], String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(())
    }

    /// Whether `check` came true within `secs`.
    fn within(secs: u64, mut check: impl FnMut() -> bool) -> bool {
        for _ in 0..secs * 5 {
            if check() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        check()
    }

    /// Stop the one launchd runs, if it does, and wait until it is gone.
    fn unload() -> Result<()> {
        let service = format!("{}/{LABEL}", domain());
        if launchctl(&["print", &service]).is_err() {
            return Ok(());
        }
        launchctl(&["bootout", &service])?;
        if !within(10, || launchctl(&["print", &service]).is_err()) {
            bail!("the one running already did not stop");
        }
        Ok(())
    }

    /// Start `shuttle serve` at every login, and now, in this folder and with
    /// the options this was run with.
    pub fn at_login(port: u16) -> Result<()> {
        let args: Vec<String> = std::env::args().skip(1).filter(|a| a != "--at-login").collect();
        let exe = std::env::current_exe()?;
        let dir = std::env::current_dir()?;
        let log = crate::config::data_dir().join("serve.log");
        // launchd's own PATH lacks Homebrew, `tailscale` and the rest.
        let path = std::env::var("PATH").unwrap_or_default();
        let plist = plist(&exe, &args, &dir, &log, &path);

        unload()?;
        private(&log)?;
        let file = plist_path()?;
        std::fs::create_dir_all(file.parent().context("no LaunchAgents folder")?)?;
        std::fs::write(&file, plist).with_context(|| format!("writing {}", file.display()))?;
        let taken = TcpListener::bind(("127.0.0.1", port)).is_err();
        launchctl(&["bootstrap", &domain(), &file.to_string_lossy()])?;

        println!("shuttle serve now starts when you log in, working in {}", dir.display());
        if taken {
            println!("port {port} is in use, likely by a `shuttle serve` you started; stop that and this one takes over within 10 seconds");
        } else if within(15, || TcpStream::connect(("127.0.0.1", port)).is_ok()) {
            println!("it is running now, on port {port}");
        } else {
            println!("it has not started yet; its log should say why");
        }
        println!("addresses and passkey codes: tail -n 20 {}", quoted(&log));
        println!("undo: shuttle serve --not-at-login");
        Ok(())
    }

    pub fn not_at_login() -> Result<()> {
        let file = plist_path()?;
        let was = file.exists();
        unload()?;
        if was {
            std::fs::remove_file(&file).with_context(|| format!("removing {}", file.display()))?;
        }
        println!("{}", if was { "shuttle serve no longer starts when you log in, and has stopped" } else { "it wasn't set to start when you log in" });
        Ok(())
    }

    /// The log holds the key and passkey codes, so make it ours alone before
    /// launchd writes to it, and start it afresh.
    fn private(log: &Path) -> Result<()> {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(log)?;
        // `mode` counts only for a new file.
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    fn quoted(path: &Path) -> String {
        format!("'{}'", path.to_string_lossy().replace('\'', r"'\''"))
    }

    fn plist(exe: &Path, args: &[String], dir: &Path, log: &Path, path: &str) -> String {
        let text = |s: &str| format!("<string>{}</string>", s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;"));
        let file = |p: &Path| text(&p.to_string_lossy());
        let command: String = std::iter::once(file(exe)).chain(args.iter().map(|a| text(a))).collect();
        // KeepAlive: again if it fails, but not if it is stopped properly.
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- Written by `shuttle serve --at-login`; `shuttle serve --not-at-login` removes it. -->
<plist version="1.0"><dict>
<key>Label</key><string>{LABEL}</string>
<key>ProgramArguments</key><array>{command}</array>
<key>WorkingDirectory</key>{dir}
<key>EnvironmentVariables</key><dict><key>PATH</key>{path}</dict>
<key>StandardOutPath</key>{log}
<key>StandardErrorPath</key>{log}
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
<key>ProcessType</key><string>Interactive</string>
</dict></plist>
"#,
            dir = file(dir),
            path = text(path),
            log = file(log),
        )
    }

    /// Keep the machine awake until this process ends, however it ends. On
    /// battery it sleeps as usual, as it does with the lid shut.
    pub fn stay_awake() -> Result<()> {
        Command::new("/usr/bin/caffeinate")
            .args(["-s", "-w", &std::process::id().to_string()])
            .stdin(Stdio::null())
            .spawn()
            .context("running caffeinate")?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn launchd_reads_back_what_was_asked_for() {
            let args = ["-s", "a&b", "serve", "--port", "9"].map(String::from);
            let text = plist(Path::new("/x/<shuttle>"), &args, Path::new("/my notes"), Path::new("/log"), "/a:/b");
            let file = std::env::temp_dir().join(format!("shuttle-plist-{}.plist", std::process::id()));
            std::fs::write(&file, text).unwrap();
            let out = Command::new("/usr/bin/plutil").args(["-convert", "json", "-o", "-"]).arg(&file).output().unwrap();
            std::fs::remove_file(&file).unwrap();
            let read: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(read["ProgramArguments"], serde_json::json!(["/x/<shuttle>", "-s", "a&b", "serve", "--port", "9"]));
            assert_eq!(read["WorkingDirectory"], "/my notes");
            assert_eq!(read["EnvironmentVariables"]["PATH"], "/a:/b");
            assert_eq!(read["KeepAlive"]["SuccessfulExit"], false);
        }

        #[test]
        fn the_log_is_private_even_if_it_was_not() {
            use std::os::unix::fs::PermissionsExt;
            let log = std::env::temp_dir().join(format!("shuttle-log-{}", std::process::id()));
            std::fs::write(&log, "old").unwrap();
            std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o644)).unwrap();
            private(&log).unwrap();
            let meta = std::fs::metadata(&log).unwrap();
            std::fs::remove_file(&log).unwrap();
            assert_eq!((meta.permissions().mode() & 0o777, meta.len()), (0o600, 0));
        }
    }
}
