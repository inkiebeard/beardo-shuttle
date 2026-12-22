//! The left sidebar: a stack of drawers that open and close on their own.
//!
//! To add one (LoRAs, workflows...), implement `Drawer` in a file of its own
//! under `sidebar/` and list it in `drawers`. A drawer keeps its own state
//! and reaches everything else through `App`: read `app.state`, and change
//! things with slash commands (`app.quiet`, `app.send_text`).

mod models;
mod servers;
mod sessions;

use super::App;
use eframe::egui::{self, Align2, CornerRadius, Frame, Rect, RichText, ScrollArea, Sense, TextStyle};

/// Every drawer, top to bottom, and whether it starts open.
pub(super) fn drawers() -> Vec<Slot> {
    vec![
        Slot::new(sessions::Sessions::default(), true),
        Slot::new(models::Models::default(), true),
        Slot::new(servers::Servers::default(), true),
    ]
}

pub(super) trait Drawer {
    fn title(&self) -> &'static str;

    /// Whether it has a place in the sidebar at all just now.
    fn shown(&self, _app: &App) -> bool {
        true
    }

    /// What stays put above the list: a text field, a question to answer.
    fn controls(&mut self, _app: &mut App, _ui: &mut egui::Ui) {}

    /// The contents, which scroll when there isn't room for them all.
    fn list(&mut self, app: &mut App, ui: &mut egui::Ui);
}

/// A drawer's place in the sidebar.
pub(super) struct Slot {
    drawer: Box<dyn Drawer>,
    open: bool,
    /// How tall its controls and whole list were when last drawn.
    wants: f32,
}

impl Slot {
    fn new(drawer: impl Drawer + 'static, open: bool) -> Self {
        Self { drawer: Box::new(drawer), open, wants: 0.0 }
    }
}

const HEADER: f32 = 26.0;
/// An open drawer is never squeezed below this; past that the whole sidebar
/// scrolls.
const MIN_BODY: f32 = 120.0;

impl App {
    pub(super) fn sidebar(&mut self, ui: &mut egui::Ui) {
        // Out of `self` while they draw, so each can be handed the app.
        let mut slots = std::mem::take(&mut self.sidebar);
        let gap = ui.spacing().item_spacing.y;
        let shown: Vec<bool> = slots.iter().map(|s| s.drawer.shown(self)).collect();
        let visible = || slots.iter().zip(&shown).filter(|(_, shown)| **shown).map(|(s, _)| s);
        let open = visible().filter(|s| s.open).count();
        // A gap follows every header and every open body.
        let chrome = visible().count() as f32 * (HEADER + gap) + open as f32 * gap;
        let wants: Vec<f32> = visible().filter(|s| s.open).map(|s| s.wants).collect();
        let mut heights = share(ui.available_height() - chrome, &wants).into_iter();
        ScrollArea::vertical().id_salt("sidebar").auto_shrink(false).show(ui, |ui| {
            for (slot, _) in slots.iter_mut().zip(&shown).filter(|(_, shown)| **shown) {
                let title = slot.drawer.title();
                // Settled before the header's click, which takes effect next
                // frame, when the heights are shared out afresh.
                let height = if slot.open { heights.next() } else { None };
                if header(ui, title, slot.open).clicked() {
                    slot.open = !slot.open;
                    ui.ctx().request_repaint();
                }
                if let Some(height) = height {
                    let wants = ui.push_id(title, |ui| body(self, ui, &mut *slot.drawer, height)).inner;
                    if (wants - slot.wants).abs() > 0.5 {
                        slot.wants = wants;
                        ui.ctx().request_repaint();
                    }
                }
            }
        });
        self.sidebar = slots;
    }
}

/// Draw an open drawer in `height`; returns the height it would like.
fn body(app: &mut App, ui: &mut egui::Ui, drawer: &mut dyn Drawer, height: f32) -> f32 {
    let gap = ui.spacing().item_spacing.y;
    let top = ui.cursor().top();
    drawer.controls(app, ui);
    // Includes the gap before the list, when there are controls.
    let controls = ui.cursor().top() - top;
    let list = ScrollArea::vertical()
        .auto_shrink([false, true])
        .min_scrolled_height(0.0)
        .max_height((height - controls).max(2.0 * HEADER))
        .show(ui, |ui| drawer.list(app, ui));
    // A little over, so rounding never makes a list that fits scroll.
    controls + list.content_size.y + gap
}

/// Split `total` between open drawers: one that wants less than an even
/// share gets what it wants, and the rest share what that leaves.
fn share(total: f32, wants: &[f32]) -> Vec<f32> {
    let mut order: Vec<usize> = (0..wants.len()).collect();
    order.sort_by(|&a, &b| wants[a].total_cmp(&wants[b]));
    let mut heights = vec![0.0; wants.len()];
    let mut left = total;
    for (done, &i) in order.iter().enumerate() {
        let even = (left / (wants.len() - done) as f32).max(MIN_BODY);
        heights[i] = wants[i].min(even);
        left -= heights[i];
    }
    heights
}

/// A drawer's title bar: all of it opens and closes the drawer.
fn header(ui: &mut egui::Ui, title: &str, open: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), HEADER), Sense::click());
    response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::CollapsingHeader, true, open, title));
    let visuals = ui.style().interact(&response);
    ui.painter().rect_filled(rect, CornerRadius::same(3), visuals.weak_bg_fill);
    let arrow = Rect::from_center_size(rect.left_center() + egui::vec2(12.0, 0.0), egui::Vec2::splat(10.0));
    egui::collapsing_header::paint_default_icon(ui, if open { 1.0 } else { 0.0 }, &response.clone().with_new_rect(arrow));
    let color = ui.visuals().strong_text_color();
    ui.painter().text(rect.left_center() + egui::vec2(24.0, 0.0), Align2::LEFT_CENTER, title, TextStyle::Body.resolve(ui.style()), color);
    response
}

/// Ask before something that can't be undone. `asked` holds what it would
/// happen to; returns that once the user agrees.
fn confirm(ui: &mut egui::Ui, idle: bool, verb: &str, note: &str, asked: &mut Option<String>) -> Option<String> {
    let name = asked.clone()?;
    let mut agreed = None;
    Frame::new().fill(ui.visuals().faint_bg_color).inner_margin(6.0).corner_radius(4.0).show(ui, |ui| {
        ui.label(format!("{verb} `{name}`? {note}"));
        ui.horizontal(|ui| {
            if ui.add_enabled(idle, egui::Button::new(verb)).clicked() {
                agreed = asked.take();
            }
            if ui.button("Cancel").clicked() {
                *asked = None;
            }
        });
    });
    agreed
}

/// A list item being edited in place. `editing` is the item and the text so
/// far. Enter hands over the text once `problem` finds nothing wrong with it;
/// Esc or clicking away leaves the item as it was.
fn edit_in_place(ui: &mut egui::Ui, editing: &mut Option<(String, String)>, problem: impl Fn(&str) -> Option<String>) -> Option<String> {
    let (_, typed) = editing.as_mut()?;
    let edit = ui.add(egui::TextEdit::singleline(typed).desired_width(f32::INFINITY));
    // Checked as it is typed, so a bad name is caught here rather than
    // failing once sent.
    let new = typed.trim().to_string();
    let problem = problem(&new);
    if let Some(problem) = &problem {
        ui.label(RichText::new(problem).small().color(ui.visuals().error_fg_color));
    }
    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    if enter && problem.is_some() {
        // Stay open to fix it; focus returns next frame.
    } else if edit.lost_focus() {
        *editing = None;
        return enter.then_some(new);
    } else if !edit.has_focus() {
        edit.request_focus();
    }
    None
}

/// A one-line field that hands over what was typed on Enter.
fn entry(ui: &mut egui::Ui, idle: bool, text: &mut String, hint: &str, hover: &str) -> Option<String> {
    let edit = egui::TextEdit::singleline(text).hint_text(hint).desired_width(f32::INFINITY);
    let response = ui.add_enabled(idle, edit).on_hover_text(hover);
    let entered = response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !text.trim().is_empty();
    entered.then(|| std::mem::take(text).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::{ModelRow, Request, Snapshot, State};

    #[test]
    fn small_drawers_leave_their_room_to_big_ones() {
        assert_eq!(share(600.0, &[2000.0, 100.0]), [500.0, 100.0]);
        assert_eq!(share(600.0, &[2000.0, 900.0]), [300.0, 300.0]);
        assert_eq!(share(600.0, &[50.0, 100.0]), [50.0, 100.0]);
        assert_eq!(share(600.0, &[]), [0.0; 0]);
        // Too short for them all: readable, and the sidebar scrolls.
        assert_eq!(share(100.0, &[2000.0, 2000.0]), [MIN_BODY, MIN_BODY]);
    }

    /// The sidebar with no window: what it draws can be found by its text
    /// and clicked, and what it asks of the worker read back.
    struct Headless {
        ctx: egui::Context,
        app: App,
        requests: tokio::sync::mpsc::UnboundedReceiver<Request>,
    }

    impl Headless {
        fn new(models: &[&str]) -> Self {
            let (requests, asked) = tokio::sync::mpsc::unbounded_channel();
            let rows = models.iter().map(|m| ModelRow { name: m.to_string(), size: "4B".into(), capabilities: String::new(), vision: false });
            let snapshot = Snapshot { model: models[0].into(), ..Default::default() };
            let app = App {
                state: State { models: Some(Ok(rows.collect())), snapshot, ..Default::default() },
                events: tokio::sync::mpsc::unbounded_channel().1,
                updates: std::sync::mpsc::channel().1,
                requests,
                cancel: tokio::sync::mpsc::unbounded_channel().0,
                grab: Default::default(),
                speaker: crate::tts::Speaker::new(),
                sidebar: drawers(),
            };
            let mut this = Self { ctx: egui::Context::default(), app, requests: asked };
            this.frame(vec![]);
            this.frame(vec![]);
            this
        }

        /// Draw once; returns every piece of text and where it is.
        fn frame(&mut self, events: Vec<egui::Event>) -> Vec<(String, egui::Pos2)> {
            let screen_rect = Some(Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 600.0)));
            let input = egui::RawInput { screen_rect, events, ..Default::default() };
            let mut out = self.ctx.run_ui(input, |ui| self.app.sidebar(ui));
            out.textures_delta.clear();
            let mut found = vec![];
            for s in out.shapes {
                collect(s.shape, &mut found);
            }
            found
        }

        fn click(&mut self, text: &str, button: egui::PointerButton) {
            let shown = self.frame(vec![]);
            let pos = shown.iter().find(|(t, _)| t == text).unwrap_or_else(|| panic!("no {text:?} in {shown:?}")).1;
            self.frame(vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                self.frame(vec![egui::Event::PointerButton { pos, button, pressed, modifiers: Default::default() }]);
            }
            self.frame(vec![]);
        }

        fn enter(&mut self, text: &str) {
            self.frame(vec![egui::Event::Text(text.into())]);
            let key = egui::Key::Enter;
            self.frame(vec![egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }]);
        }

        fn asked(&mut self) -> Option<String> {
            match self.requests.try_recv().ok()? {
                Request::Command { cmd, .. } => Some(cmd),
                _ => None,
            }
        }
    }

    fn collect(shape: egui::Shape, found: &mut Vec<(String, egui::Pos2)>) {
        match shape {
            egui::Shape::Text(t) => found.push((t.galley.text().to_string(), t.visual_bounding_rect().center())),
            egui::Shape::Vec(shapes) => shapes.into_iter().for_each(|s| collect(s, found)),
            _ => {}
        }
    }

    const LONG: &str = "hf.co/u/L:Q4";

    #[test]
    fn a_model_gets_an_alias_from_its_menu_and_shows_by_it() {
        let mut ui = Headless::new(&["phi3:mini", LONG]);
        ui.click(LONG, egui::PointerButton::Secondary);
        ui.click("Alias…", egui::PointerButton::Primary);
        ui.enter("long");
        assert_eq!(ui.asked().as_deref(), Some("alias hf.co/u/L:Q4 long"));
        ui.app.state.busy = None;
        ui.app.state.snapshot.aliases.set(LONG, "long").unwrap();
        ui.click("long", egui::PointerButton::Primary);
        assert_eq!(ui.asked().as_deref(), Some("model hf.co/u/L:Q4"));
    }

    #[test]
    fn removing_a_model_asks_first() {
        let mut ui = Headless::new(&["phi3:mini", LONG]);
        ui.click(LONG, egui::PointerButton::Secondary);
        ui.click("Remove…", egui::PointerButton::Primary);
        assert_eq!(ui.asked(), None);
        ui.click("Remove", egui::PointerButton::Primary);
        assert_eq!(ui.asked().as_deref(), Some("remove hf.co/u/L:Q4"));
    }

    #[test]
    fn servers_show_only_where_there_are_some() {
        use crate::servers::{Row, Status};
        let mut ui = Headless::new(&["phi3:mini"]);
        let shown = |ui: &mut Headless, text: &str| ui.frame(vec![]).iter().any(|(t, _)| t == text);
        let row = |status| Row { name: "comfyui".into(), url: "http://127.0.0.1:8188".into(), status };
        assert!(!shown(&mut ui, "Servers"));
        ui.app.state.servers = vec![row(Status::Missing("no folder".into()))];
        assert!(!shown(&mut ui, "Servers"));
        ui.app.state.servers = vec![row(Status::Stopped)];
        ui.frame(vec![]);
        ui.click("Start", egui::PointerButton::Primary);
        assert_eq!(ui.asked().as_deref(), Some("servers start comfyui"));
        // Someone else's can be opened but not stopped.
        ui.app.state.servers = vec![row(Status::Running { ours: false })];
        assert!(shown(&mut ui, "Open") && !shown(&mut ui, "Stop"));
    }

    #[test]
    fn a_drawer_closes_and_opens_by_its_header() {
        let mut ui = Headless::new(&["phi3:mini"]);
        let shown = |ui: &mut Headless| ui.frame(vec![]).iter().any(|(t, _)| t == "phi3:mini");
        assert!(shown(&mut ui));
        ui.click("Models", egui::PointerButton::Primary);
        assert!(!shown(&mut ui));
        ui.click("Models", egui::PointerButton::Primary);
        assert!(shown(&mut ui));
    }
}
