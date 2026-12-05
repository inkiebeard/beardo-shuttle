//! Saved sessions: open, create, rename and delete them.

use super::{confirm, edit_in_place, entry, App, Drawer};
use eframe::egui;

#[derive(Default)]
pub struct Sessions {
    /// The name being typed for a new session.
    new: String,
    /// A session the user asked to delete, awaiting confirmation.
    forget: Option<String>,
    /// A session being renamed: its name, and the new name as typed so far.
    renaming: Option<(String, String)>,
}

impl Drawer for Sessions {
    fn title(&self) -> &'static str {
        "Sessions"
    }

    fn controls(&mut self, app: &mut App, ui: &mut egui::Ui) {
        let idle = app.state.busy.is_none();
        if let Some(name) = entry(ui, idle, &mut self.new, "new session name, Enter", "Create a session and open it") {
            app.quiet(format!("session {name}"));
        }
        if let Some(name) = confirm(ui, idle, "Delete", "This can't be undone.", &mut self.forget) {
            app.send_text(format!("/forget {name}"), vec![]);
        }
    }

    fn list(&mut self, app: &mut App, ui: &mut egui::Ui) {
        let idle = app.state.busy.is_none();
        let mut open = None;
        let mut rename = None;
        let sessions = &app.state.snapshot.sessions;
        for (name, updated) in sessions {
            let current = *name == app.state.snapshot.session;
            if self.renaming.as_ref().is_some_and(|(old, _)| old == name) {
                let new = edit_in_place(ui, &mut self.renaming, |new| {
                    if new == name {
                        None
                    } else if let Err(e) = crate::session::check_name(new) {
                        Some(e.to_string())
                    } else {
                        let taken = sessions.iter().any(|(n, _)| n.eq_ignore_ascii_case(new) && n != name);
                        taken.then(|| format!("`{new}` is taken"))
                    }
                });
                rename = new.filter(|new| new != name).map(|new| (name.clone(), new));
                continue;
            }
            let response = ui
                .add_enabled(idle || current, egui::Button::selectable(current, name.as_str()))
                .on_hover_text(format!("last used {updated}"));
            if response.clicked() && !current {
                open = Some(name.clone());
            }
            response.context_menu(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Rename…")).clicked() {
                    self.renaming = Some((name.clone(), name.clone()));
                    ui.close();
                }
                if ui.add_enabled(!current && idle, egui::Button::new("Delete…")).clicked() {
                    self.forget = Some(name.clone());
                    ui.close();
                }
            });
        }
        if let Some(name) = open {
            app.quiet(format!("session {name}"));
        }
        if let Some((old, new)) = rename {
            app.quiet(format!("rename {old} {new}"));
        }
    }
}
