//! Installed models: switch between them, give them short names, pull new
//! ones and remove old ones.

use super::{confirm, edit_in_place, entry, App, Drawer};
use crate::ollama::same_model;
use eframe::egui::{self, RichText};

#[derive(Default)]
pub struct Models {
    /// The name being typed for a model to pull.
    pull: String,
    /// A model the user asked to remove, awaiting confirmation.
    remove: Option<String>,
    /// A model being given an alias, and the alias as typed so far.
    aliasing: Option<(String, String)>,
}

impl Drawer for Models {
    fn title(&self) -> &'static str {
        "Models"
    }

    fn controls(&mut self, app: &mut App, ui: &mut egui::Ui) {
        let idle = app.state.busy.is_none();
        let hover = "Download a model: an Ollama library name (qwen3:4b) or hf.co/<user>/<repo>:<quant>. Takes /pull's options, such as --format gguf";
        if let Some(name) = entry(ui, idle, &mut self.pull, "pull a model, Enter", hover) {
            app.send_text(format!("/pull {name}"), vec![]);
        }
        if let Some(name) = confirm(ui, idle, "Remove", "This deletes it from disk.", &mut self.remove) {
            app.quiet(format!("remove {name}"));
        }
    }

    fn list(&mut self, app: &mut App, ui: &mut egui::Ui) {
        let idle = app.state.busy.is_none();
        let mut switch = None;
        let mut alias = None;
        let aliases = &app.state.snapshot.aliases;
        match &app.state.models {
            None => {
                ui.label(RichText::new("loading…").weak());
            }
            Some(Err(e)) => {
                ui.label(RichText::new(e.as_str()).small().color(ui.visuals().error_fg_color));
            }
            Some(Ok(models)) => {
                if models.is_empty() {
                    ui.label(RichText::new("none installed").weak());
                }
                for m in models {
                    let current = same_model(&m.name, &app.state.snapshot.model);
                    if self.aliasing.as_ref().is_some_and(|(model, _)| *model == m.name) {
                        // Left empty, the model goes back to its own name.
                        let new = edit_in_place(ui, &mut self.aliasing, |new| {
                            if new.is_empty() { None } else { crate::aliases::check_name(new).err().map(|e| e.to_string()) }
                        });
                        let old = aliases.of(&m.name).unwrap_or_default();
                        alias = new.filter(|new| new != old).map(|new| match new.as_str() {
                            "" => format!("unalias {old}"),
                            new => format!("alias {} {new}", m.name),
                        });
                        continue;
                    }
                    let button = egui::Button::selectable(current, aliases.label(&m.name))
                        .right_text(RichText::new(&m.size).small().weak())
                        .truncate()
                        .min_size(egui::vec2(ui.available_width(), 0.0));
                    let response = ui
                        .add_enabled(idle || current, button)
                        .on_hover_text(format!("{}\nRight-click to set an alias or remove it", m.about()));
                    if response.clicked() && !current {
                        switch = Some(m.name.clone());
                    }
                    response.context_menu(|ui| {
                        if ui.add_enabled(idle, egui::Button::new("Alias…")).on_hover_text("A short name to use in place of its own").clicked() {
                            self.aliasing = Some((m.name.clone(), aliases.of(&m.name).unwrap_or_default().to_string()));
                            ui.close();
                        }
                        let remove = ui
                            .add_enabled(!current && idle, egui::Button::new("Remove…"))
                            .on_disabled_hover_text("Switch to another model first");
                        if remove.clicked() {
                            self.remove = Some(m.name.clone());
                            ui.close();
                        }
                    });
                }
            }
        }
        if app.state.models.is_some() && ui.add_enabled(idle, egui::Button::new("↻ refresh").small()).clicked() {
            app.refresh_models();
        }
        if let Some(cmd) = alias {
            app.quiet(cmd);
        }
        if let Some(name) = switch {
            // Shown in the transcript, as it may come with a warning.
            app.send_text(format!("/model {name}"), vec![]);
        }
    }
}
