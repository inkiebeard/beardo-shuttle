//! Local servers this machine has, such as ComfyUI: start, stop and open
//! them. Not shown at all where there are none.

use super::{App, Drawer};
use crate::servers::{Row, Status};
use eframe::egui::{self, RichText};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Servers {
    /// When a starting server was last asked after.
    asked: Option<Instant>,
}

const POLL: Duration = Duration::from_secs(2);

/// Whether this machine can do anything with it.
fn here(row: &Row) -> bool {
    !matches!(row.status, Status::Missing(_))
}

impl Drawer for Servers {
    fn title(&self) -> &'static str {
        "Servers"
    }

    fn shown(&self, app: &App) -> bool {
        app.state.servers.iter().any(here)
    }

    fn list(&mut self, app: &mut App, ui: &mut egui::Ui) {
        let idle = app.state.busy.is_none();
        let mut command = None;
        for row in app.state.servers.iter().filter(|r| here(r)) {
            let name = &row.name;
            let (color, state, hover) = match row.status {
                Status::Running { ours: true } => (egui::Color32::from_rgb(110, 200, 120), "running", "Keeps running when shuttle closes"),
                Status::Running { ours: false } => (egui::Color32::from_rgb(110, 200, 120), "running", "Not started by shuttle, so stop it where it was started"),
                Status::Starting => (egui::Color32::from_rgb(220, 180, 90), "starting", "Loading; not answering yet"),
                Status::Exited => (ui.visuals().error_fg_color, "exited", "It ended by itself; see its log"),
                Status::Stopped | Status::Missing(_) => (ui.visuals().weak_text_color(), "stopped", "Installed on this machine"),
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new("●").small().color(color));
                ui.add(egui::Label::new(name).truncate()).on_hover_text(&row.url);
                ui.label(RichText::new(state).small().weak()).on_hover_text(hover);
            });
            ui.horizontal(|ui| {
                let mut button = |label: &str, action: &str| {
                    if ui.add_enabled(idle, egui::Button::new(label).small()).clicked() {
                        command = Some(format!("servers {action} {name}"));
                    }
                };
                match row.status {
                    Status::Running { ours } => {
                        button("Open", "open");
                        if ours {
                            button("Stop", "stop");
                        }
                    }
                    Status::Starting => button("Stop", "stop"),
                    Status::Exited => button("Start", "start"),
                    Status::Stopped | Status::Missing(_) => button("Start", "start"),
                }
                if matches!(row.status, Status::Starting | Status::Exited | Status::Running { ours: true }) {
                    button("Log", "log");
                }
            });
        }
        if ui.add_enabled(idle, egui::Button::new("↻ refresh").small()).clicked() {
            app.refresh_servers();
        }
        if app.state.servers.iter().any(|r| r.status == Status::Starting) {
            if idle && self.asked.is_none_or(|t| t.elapsed() >= POLL) {
                self.asked = Some(Instant::now());
                app.refresh_servers();
            }
            ui.ctx().request_repaint_after(POLL);
        }
        match command {
            // A log is there to be read; the rest show here.
            Some(cmd) if cmd.starts_with("servers log") => app.send_text(format!("/{cmd}"), vec![]),
            Some(cmd) => app.quiet(cmd),
            None => {}
        }
    }
}
