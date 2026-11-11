//! The few facts shuttle needs from a GGUF file's metadata header: the
//! architecture, its trained context length, its size and quantization, and
//! the chat template llama.cpp will apply.
//!
//! The header is `GGUF`, a version, the tensor and key-value counts, then
//! the key-value pairs. Everything is little-endian; strings are a u64
//! length and UTF-8 bytes. Only versions 2 and 3 are read.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Debug, Default)]
pub struct Meta {
    pub architecture: String,
    pub context_length: Option<u64>,
    pub chat_template: Option<String>,
    /// `general.size_label`, e.g. `1.7B`.
    pub size_label: Option<String>,
    /// `general.file_type`, llama.cpp's quantization number.
    pub file_type: Option<u64>,
}

impl Meta {
    /// The quantization's usual name, for the common ones.
    pub fn quantization(&self) -> Option<&'static str> {
        Some(match self.file_type? {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            8 => "Q5_0",
            9 => "Q5_1",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            32 => "BF16",
            _ => return None,
        })
    }
}

enum Value {
    Str(String),
    Int(u64),
    Other,
}

/// Strings longer than this are not metadata anyone wrote on purpose.
const MAX_STRING: u64 = 64 << 20;

pub fn read(path: &Path) -> Result<Meta> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("{} is not a GGUF file", path.display());
    }
    let version = u32_(&mut r)?;
    if !(2..=3).contains(&version) {
        bail!("{}: unsupported GGUF version {version}", path.display());
    }
    let _tensors = u64_(&mut r)?;
    let pairs = u64_(&mut r)?;
    let mut meta = Meta::default();
    let mut contexts = vec![];
    for _ in 0..pairs {
        let key = string(&mut r)?;
        let ty = u32_(&mut r)?;
        let value = value(&mut r, ty)?;
        match (key.as_str(), value) {
            ("general.architecture", Value::Str(s)) => meta.architecture = s,
            ("tokenizer.chat_template", Value::Str(s)) => meta.chat_template = Some(s),
            ("general.size_label", Value::Str(s)) => meta.size_label = Some(s),
            ("general.file_type", Value::Int(n)) => meta.file_type = Some(n),
            (k, Value::Int(n)) if k.ends_with(".context_length") => contexts.push((k.to_string(), n)),
            _ => {}
        }
    }
    // The architecture key may come after its own `<arch>.context_length`.
    let wanted = format!("{}.context_length", meta.architecture);
    meta.context_length = contexts.into_iter().find(|(k, _)| *k == wanted).map(|(_, n)| n);
    Ok(meta)
}

fn u32_(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn u64_(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn string(r: &mut BufReader<File>) -> Result<String> {
    let len = u64_(r)?;
    if len > MAX_STRING {
        bail!("corrupt GGUF metadata (string of {len} bytes)");
    }
    let mut b = vec![0u8; len as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn skip(r: &mut BufReader<File>, n: u64) -> Result<()> {
    r.seek_relative(n as i64)?;
    Ok(())
}

/// Size in bytes of a fixed-size value type.
fn width(ty: u32) -> Option<u64> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

fn value(r: &mut BufReader<File>, ty: u32) -> Result<Value> {
    Ok(match ty {
        // Unsigned integers are the ones worth keeping.
        4 => Value::Int(u32_(r)? as u64),
        10 => Value::Int(u64_(r)?),
        8 => Value::Str(string(r)?),
        9 => {
            let elem = u32_(r)?;
            let n = u64_(r)?;
            match (elem, width(elem)) {
                (_, Some(w)) => skip(r, w * n)?,
                (8, None) => {
                    for _ in 0..n {
                        let len = u64_(r)?;
                        skip(r, len)?;
                    }
                }
                _ => bail!("corrupt GGUF metadata (array of type {elem})"),
            }
            Value::Other
        }
        t => match width(t) {
            Some(w) => {
                skip(r, w)?;
                Value::Other
            }
            None => bail!("corrupt GGUF metadata (value type {t})"),
        },
    })
}
