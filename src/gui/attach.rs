//! Images attached to a prompt in the window: from the file dialog, a drop
//! or the clipboard. Each is decoded once, shrunk if a model would never
//! need it that big, and kept with a thumbnail to show.

use crate::images;
use anyhow::{anyhow, bail, Context, Result};
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use image::{DynamicImage, GenericImageView, ImageFormat};
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// Vision models scale images down to around this anyway; sending more
/// only makes every request bigger.
const MAX_SIDE: u32 = 1568;
/// Thumbnails are drawn small, and larger on hover.
const THUMB_SIDE: u32 = 256;

/// An image ready to send, with its thumbnail.
#[derive(Clone)]
pub struct Attachment {
    /// Base64 PNG or JPEG, as the backends take it.
    pub b64: String,
    pub thumb: TextureHandle,
    /// What to call it: the file's name, or "pasted image".
    pub label: String,
    /// Its size as sent.
    pub width: u32,
    pub height: u32,
}

impl Attachment {
    /// From a file's bytes, or anything else PNG or JPEG.
    pub fn from_bytes(ctx: &egui::Context, bytes: &[u8], label: String) -> Result<Self> {
        let Some(kind) = images::sniff(bytes) else {
            bail!("{label} isn't a PNG or JPEG image");
        };
        let format = if kind == "png" { ImageFormat::Png } else { ImageFormat::Jpeg };
        let img = image::load_from_memory_with_format(bytes, format).with_context(|| format!("reading {label}"))?;
        let (w, h) = img.dimensions();
        if w.max(h) <= MAX_SIDE {
            // Small enough: send the file exactly as it is.
            return Ok(Self::made(ctx, images::encode(bytes), &img, label));
        }
        // Photos stay JPEG, which is a fraction of the size as PNG.
        let img = img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Triangle);
        let b64 = encode(&img, format)?;
        Ok(Self::made(ctx, b64, &img, label))
    }

    pub fn from_file(ctx: &egui::Context, path: &Path) -> Result<Self> {
        let label = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_bytes(ctx, &bytes, label)
    }

    /// One already prepared, such as a prompt's taken back by a rewind.
    pub fn from_b64(ctx: &egui::Context, b64: String) -> Result<Self> {
        let bytes = images::decode(&b64)?;
        let img = image::load_from_memory(&bytes).context("reading an attached image")?;
        Ok(Self::made(ctx, b64, &img, "image".into()))
    }

    /// Raw pixels, as the clipboard gives them.
    fn from_rgba(ctx: &egui::Context, width: usize, height: usize, rgba: Vec<u8>) -> Result<Self> {
        let buffer = image::RgbaImage::from_raw(width as u32, height as u32, rgba)
            .ok_or_else(|| anyhow!("the clipboard's image is malformed"))?;
        let mut img = DynamicImage::ImageRgba8(buffer);
        if img.width().max(img.height()) > MAX_SIDE {
            img = img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Triangle);
        }
        let b64 = encode(&img, ImageFormat::Png)?;
        Ok(Self::made(ctx, b64, &img, "pasted image".into()))
    }

    fn made(ctx: &egui::Context, b64: String, img: &DynamicImage, label: String) -> Self {
        let (width, height) = img.dimensions();
        let thumb = ctx.load_texture(format!("attachment:{label}"), thumbnail(img), TextureOptions::LINEAR);
        Self { b64, thumb, label, width, height }
    }
}

fn encode(img: &DynamicImage, format: ImageFormat) -> Result<String> {
    let mut out = Cursor::new(Vec::new());
    match format {
        ImageFormat::Jpeg => {
            // JPEG has no alpha; flatten first or the encoder refuses.
            let rgb = DynamicImage::ImageRgb8(img.to_rgb8());
            rgb.write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85))?;
        }
        _ => img.write_to(&mut out, ImageFormat::Png)?,
    }
    Ok(images::encode(out.get_ref()))
}

/// The thumbnail of a base64 image, for a prompt in the transcript.
pub fn thumbnail_of(ctx: &egui::Context, b64: &str) -> Option<TextureHandle> {
    let bytes = images::decode(b64).ok()?;
    let img = image::load_from_memory(&bytes).ok()?;
    Some(ctx.load_texture("prompt image", thumbnail(&img), TextureOptions::LINEAR))
}

fn thumbnail(img: &DynamicImage) -> ColorImage {
    let small = img.thumbnail(THUMB_SIDE, THUMB_SIDE).to_rgba8();
    ColorImage::from_rgba_unmultiplied([small.width() as usize, small.height() as usize], small.as_raw())
}

/// What a paste holds that should become attachments, if anything: image
/// files copied in a file manager, or else an image itself. With `text`
/// (the paste also carried text) only files count, so pasting text from an
/// app that also offers a picture of it still pastes the text.
pub enum Pasted {
    Files(Vec<PathBuf>),
    Image(Box<dyn FnOnce(&egui::Context) -> Result<Attachment>>),
}

pub fn from_clipboard(text: bool) -> Option<Pasted> {
    let mut clipboard = arboard::Clipboard::new().ok()?;
    if let Ok(files) = clipboard.get().file_list() {
        let images: Vec<PathBuf> = files.into_iter().filter(|p| looks_like_image(p)).collect();
        if !images.is_empty() {
            return Some(Pasted::Files(images));
        }
    }
    if text {
        return None;
    }
    let image = clipboard.get_image().ok()?;
    let (width, height, rgba) = (image.width, image.height, image.bytes.into_owned());
    Some(Pasted::Image(Box::new(move |ctx| Attachment::from_rgba(ctx, width, height, rgba))))
}

/// By its name: whether a file is worth trying as an image.
pub fn looks_like_image(path: &Path) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
    matches!(ext.as_deref(), Some("png" | "jpg" | "jpeg"))
}

/// Ask for image files with the system's own dialog. Blocks until it
/// closes, so run it off the UI thread. Empty if cancelled.
pub fn pick_files() -> Result<Vec<PathBuf>> {
    let output = picker_command()?.output().context("opening the file dialog")?;
    // Cancelling exits non-zero with nothing chosen.
    let chosen = String::from_utf8_lossy(&output.stdout);
    Ok(chosen.lines().map(str::trim).filter(|l| !l.is_empty()).map(PathBuf::from).collect())
}

#[cfg(target_os = "macos")]
fn picker_command() -> Result<std::process::Command> {
    let script = r#"
set chosen to choose file of type {"public.png", "public.jpeg"} with prompt "Attach images" with multiple selections allowed
set out to ""
repeat with f in chosen
    set out to out & POSIX path of f & linefeed
end repeat
return out"#;
    let mut cmd = std::process::Command::new("osascript");
    cmd.arg("-e").arg(script);
    Ok(cmd)
}

#[cfg(windows)]
fn picker_command() -> Result<std::process::Command> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = "Add-Type -AssemblyName System.Windows.Forms; \
        $d = New-Object System.Windows.Forms.OpenFileDialog; \
        $d.Title = 'Attach images'; $d.Filter = 'Images|*.png;*.jpg;*.jpeg'; $d.Multiselect = $true; \
        if ($d.ShowDialog() -eq 'OK') { $d.FileNames -join \"`n\" }";
    let mut cmd = std::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-STA", "-Command", script]).creation_flags(CREATE_NO_WINDOW);
    Ok(cmd)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn picker_command() -> Result<std::process::Command> {
    let on_path = |name: &str| {
        std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(name).is_file()))
    };
    if on_path("zenity") {
        let mut cmd = std::process::Command::new("zenity");
        cmd.args(["--file-selection", "--multiple", "--separator=\n", "--title=Attach images"])
            .arg("--file-filter=Images | *.png *.jpg *.jpeg *.PNG *.JPG *.JPEG");
        Ok(cmd)
    } else if on_path("kdialog") {
        let mut cmd = std::process::Command::new("kdialog");
        cmd.args(["--getopenfilename", ".", "image/png image/jpeg", "--multiple", "--separate-output"]);
        Ok(cmd)
    } else {
        bail!("no file dialog found (install zenity or kdialog); drop images on the window or paste them instead")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encoded(img: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        images::decode(&encode(img, format).unwrap()).unwrap()
    }

    #[test]
    fn small_images_are_sent_as_they_are() {
        let ctx = egui::Context::default();
        let png = encoded(&DynamicImage::new_rgba8(300, 200), ImageFormat::Png);
        let a = Attachment::from_bytes(&ctx, &png, "small.png".into()).unwrap();
        assert_eq!(images::decode(&a.b64).unwrap(), png);
        assert_eq!((a.width, a.height), (300, 200));
        assert_eq!(a.thumb.size(), [256, 171]);
    }

    #[test]
    fn big_photos_shrink_and_stay_jpeg() {
        let ctx = egui::Context::default();
        let jpeg = encoded(&DynamicImage::new_rgb8(2000, 1500), ImageFormat::Jpeg);
        let a = Attachment::from_bytes(&ctx, &jpeg, "photo.jpg".into()).unwrap();
        assert_eq!((a.width, a.height), (MAX_SIDE, MAX_SIDE * 3 / 4));
        assert_eq!(images::mime_of(&a.b64), "image/jpeg");
    }

    #[test]
    fn pasted_pixels_become_a_png_and_other_files_are_refused() {
        let ctx = egui::Context::default();
        let a = Attachment::from_rgba(&ctx, 2, 1, vec![255; 8]).unwrap();
        assert_eq!(images::mime_of(&a.b64), "image/png");
        assert!(Attachment::from_rgba(&ctx, 2, 2, vec![255; 8]).is_err());
        assert!(Attachment::from_bytes(&ctx, b"GIF89a", "x.gif".into()).is_err());
        let b = Attachment::from_b64(&ctx, a.b64.clone()).unwrap();
        assert_eq!(b.b64, a.b64);
        assert!(looks_like_image(Path::new("a/B.JPG")) && !looks_like_image(Path::new("a.gif")));
    }
}
