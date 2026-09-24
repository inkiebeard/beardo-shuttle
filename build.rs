fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    // Give the Windows executable the shuttle icon, for Explorer and taskbar
    // pins. The window sets its own icon at runtime from assets/icon.png.
    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        if let Err(e) = res.compile() {
            println!("cargo:warning=could not embed the icon: {e}");
        }
    }
}
