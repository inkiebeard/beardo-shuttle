//! Short names for models, so `hf.co/someone/Long-Model-GGUF:Q4_K_M` can be
//! `long`. They are shuttle's own and work with either backend. Whatever
//! takes a model name resolves it here first; sessions store the real name,
//! so changing an alias never breaks one.

use crate::ollama::same_model;
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Alias to model. A model has one alias at most.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Aliases(BTreeMap<String, String>);

fn file() -> PathBuf {
    crate::config::data_dir().join("aliases.json")
}

/// The model `name` stands for, or `name` itself if it isn't an alias.
pub fn resolve(name: &str) -> String {
    Aliases::load().unwrap_or_default().resolve(name).to_string()
}

/// Aliases are typed as command arguments, so they must not read as
/// anything else there: a flag, a prompt number, or a full model name.
pub fn check_name(alias: &str) -> Result<()> {
    let ok = alias.starts_with(char::is_alphanumeric)
        && alias.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !ok {
        bail!("invalid alias `{alias}`: use letters, digits, '-', '_' or '.', starting with a letter or digit");
    }
    if alias == "list" || alias.chars().all(|c| c.is_ascii_digit()) {
        bail!("`{alias}` can't be an alias: commands read it as something else");
    }
    Ok(())
}

impl Aliases {
    pub fn load() -> Result<Self> {
        let path = file();
        match std::fs::read_to_string(&path) {
            Ok(raw) => Ok(Self(serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = file();
        std::fs::create_dir_all(crate::config::data_dir())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.0)?).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))
    }

    pub fn resolve<'a>(&'a self, name: &'a str) -> &'a str {
        self.0.iter().find(|(alias, _)| alias.eq_ignore_ascii_case(name)).map_or(name, |(_, model)| model)
    }

    pub fn of(&self, model: &str) -> Option<&str> {
        self.0.iter().find(|(_, m)| same_model(m, model)).map(|(alias, _)| alias.as_str())
    }

    /// What to call `model`: its alias, or its name if it has none.
    pub fn label<'a>(&'a self, model: &'a str) -> &'a str {
        self.of(model).unwrap_or(model)
    }

    /// Call `model` `alias` from now on, in place of any alias it had.
    pub fn set(&mut self, model: &str, alias: &str) -> Result<()> {
        check_name(alias)?;
        let taken = self.0.iter().find(|(a, m)| a.eq_ignore_ascii_case(alias) && !same_model(m, model));
        if let Some((alias, other)) = taken {
            bail!("`{alias}` is already an alias, for {other}");
        }
        self.forget(model);
        self.0.insert(alias.to_string(), model.to_string());
        Ok(())
    }

    /// Drop `model`'s alias; false if it had none.
    pub fn forget(&mut self, model: &str) -> bool {
        let before = self.0.len();
        self.0.retain(|_, m| !same_model(m, model));
        self.0.len() < before
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &String)> {
        self.0.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_has_one_alias_and_an_alias_one_model() {
        let mut a = Aliases::default();
        a.set("hf.co/u/Long-GGUF:Q4", "long").unwrap();
        assert_eq!(a.resolve("LONG"), "hf.co/u/Long-GGUF:Q4");
        assert_eq!(a.resolve("phi3:mini"), "phi3:mini");
        assert_eq!(a.label("hf.co/u/Long-GGUF:Q4"), "long");
        assert!(a.set("phi3:mini", "Long").is_err());
        a.set("hf.co/u/Long-GGUF:Q4", "l").unwrap();
        assert_eq!(a.resolve("long"), "long");
        assert!(a.forget("hf.co/u/Long-GGUF:Q4"));
        assert_eq!(a, Aliases::default());
    }

    #[test]
    fn aliases_never_read_as_something_else() {
        for bad in ["", "3", "list", "--list", "a b", "qwen3:4b", "hf.co/x"] {
            assert!(check_name(bad).is_err(), "{bad}");
        }
        assert!(check_name("qwen3.5-big").is_ok());
    }
}
