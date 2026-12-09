//! Look of the app: palette, fonts (Segoe UI when available), spacing, and a few reusable widgets.
use eframe::egui::{self, *};

// light theme in the palette of the GNR Finder logo: deep purple, lavender, mint
pub const LOGO_BG: Color32 = Color32::from_rgb(62, 44, 92); // logo background (header bar)
pub const BG: Color32 = Color32::from_rgb(244, 241, 248);
pub const PANEL: Color32 = Color32::from_rgb(236, 231, 243);
pub const CARD: Color32 = Color32::from_rgb(255, 255, 255);
pub const CARD_HI: Color32 = Color32::from_rgb(237, 232, 245);
pub const STROKE: Color32 = Color32::from_rgb(218, 208, 232);
pub const TEXT: Color32 = Color32::from_rgb(38, 27, 58);
pub const MUTED: Color32 = Color32::from_rgb(104, 92, 128);
pub const ACCENT: Color32 = Color32::from_rgb(118, 84, 168); // lavender, darkened for text on white
pub const MINT: Color32 = Color32::from_rgb(184, 209, 205); // mint (logo lens): on the purple header only
/// marks on the map (selected line, marker crosses, mini-map frame) and the Export button: #6a994e, more
/// contrast on the grey SEM map than the light mint
pub const MARK: Color32 = Color32::from_rgb(0x6a, 0x99, 0x4e);
pub const PRIMARY: Color32 = Color32::from_rgb(62, 44, 92);
pub const PRIMARY_TEXT: Color32 = Color32::WHITE;
pub const OK: Color32 = Color32::from_rgb(38, 140, 120);
pub const WARN: Color32 = Color32::from_rgb(150, 84, 170);
pub const ERR: Color32 = Color32::from_rgb(196, 52, 52);
pub const AFTER: Color32 = Color32::from_rgb(128, 92, 186); // lavender of the logo ring, darker for text
pub const BEFORE: Color32 = Color32::from_rgb(38, 140, 120);
pub const UNCHECKED: Color32 = Color32::from_rgb(140, 126, 164);
pub const GNR: Color32 = Color32::from_rgb(62, 44, 92); // logo purple
/// selected line whose ends were corrected by hand
pub const GNR_EDIT: Color32 = Color32::from_rgb(226, 150, 255); // bright violet: on the map
/// a corrected line in the list / panel (text on white)
pub const EDIT_TEXT: Color32 = Color32::from_rgb(150, 60, 190);
pub const ROW_ALT: Color32 = Color32::from_rgb(248, 245, 252);
pub const SELECT_BG: Color32 = Color32::from_rgba_premultiplied(118, 84, 168, 40);
pub const HELP: Color32 = Color32::from_rgb(118, 106, 142);
pub const MAP_BG: Color32 = Color32::from_rgb(226, 221, 234);

pub fn sb() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// Fonts, colours and spacing for the whole app.
pub fn setup(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    let read = |n: &str| std::fs::read(format!(r"C:\Windows\Fonts\{n}")).ok();
    let mut sb_list: Vec<String> = vec![];
    if let Some(b) = read("segoeui.ttf") {
        fonts.font_data.insert("segoe".into(), FontData::from_owned(b));
        fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "segoe".into());
    }
    if let Some(b) = read("seguisb.ttf").or_else(|| read("segoeuib.ttf")) {
        fonts.font_data.insert("segoe_sb".into(), FontData::from_owned(b));
        sb_list.push("segoe_sb".into());
    }
    if let Some(b) = read("CascadiaMono.ttf").or_else(|| read("consola.ttf")) {
        fonts.font_data.insert("mono".into(), FontData::from_owned(b));
        fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "mono".into());
    }
    sb_list.extend(fonts.families[&FontFamily::Proportional].iter().cloned());
    fonts.families.insert(sb(), sb_list);
    ctx.set_fonts(fonts);

    ctx.set_theme(egui::Theme::Light);
    ctx.style_mut_of(egui::Theme::Light, |s| {
        s.interaction.resize_grab_radius_side = 8.0; // side panel borders easier to grab
        use TextStyle::*;
        s.text_styles = [
            (Heading, FontId::new(18.0, sb())),
            (Body, FontId::new(14.0, FontFamily::Proportional)),
            (Button, FontId::new(14.0, FontFamily::Proportional)),
            (Small, FontId::new(12.0, FontFamily::Proportional)),
            (Monospace, FontId::new(13.0, FontFamily::Monospace)),
        ]
        .into();
        s.spacing.item_spacing = vec2(8.0, 7.0);
        s.spacing.button_padding = vec2(12.0, 5.0);
        s.spacing.interact_size.y = 26.0;
        s.spacing.indent = 14.0;
        s.spacing.scroll.bar_width = 8.0;
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.window_fill = CARD;
        v.window_stroke = Stroke::new(1.0_f32, STROKE);
        v.window_rounding = Rounding::same(10.0);
        v.menu_rounding = Rounding::same(8.0);
        v.extreme_bg_color = Color32::from_rgb(250, 248, 253);
        v.faint_bg_color = CARD;
        v.code_bg_color = CARD_HI;
        v.hyperlink_color = ACCENT;
        v.selection.bg_fill = Color32::from_rgba_unmultiplied(118, 84, 168, 60);
        v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
        v.warn_fg_color = WARN;
        v.error_fg_color = ERR;
        let r = Rounding::same(6.0);
        let w = &mut v.widgets;
        w.noninteractive.bg_fill = CARD;
        w.noninteractive.weak_bg_fill = CARD;
        w.noninteractive.bg_stroke = Stroke::new(1.0_f32, STROKE);
        w.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
        w.noninteractive.rounding = r;
        w.inactive.bg_fill = CARD_HI;
        w.inactive.weak_bg_fill = CARD_HI;
        w.inactive.bg_stroke = Stroke::new(1.0_f32, STROKE);
        w.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
        w.inactive.rounding = r;
        w.hovered.bg_fill = Color32::from_rgb(226, 216, 241);
        w.hovered.weak_bg_fill = Color32::from_rgb(226, 216, 241);
        w.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(170, 146, 206));
        w.hovered.fg_stroke = Stroke::new(1.5_f32, TEXT);
        w.hovered.rounding = r;
        w.hovered.expansion = 0.0;
        w.active.bg_fill = Color32::from_rgb(211, 196, 234);
        w.active.weak_bg_fill = Color32::from_rgb(211, 196, 234);
        w.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
        w.active.fg_stroke = Stroke::new(1.5_f32, TEXT);
        w.active.rounding = r;
        w.active.expansion = 0.0;
        w.open = w.active;
    });
}

/// A rounded panel ("card") that groups one part of the left column.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::none()
        .fill(CARD)
        .stroke(Stroke::new(1.0_f32, STROKE))
        .rounding(10.0)
        .inner_margin(Margin::symmetric(14.0, 12.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// "(1)  Maps" - numbered step title; the number turns green when the step is done.
pub fn step_header(ui: &mut Ui, n: usize, title: &str, done: bool) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
        let col = if done { OK } else { ACCENT };
        ui.painter().circle_filled(rect.center(), 11.0, col.gamma_multiply(0.22));
        ui.painter().circle_stroke(rect.center(), 10.5, Stroke::new(1.2_f32, col));
        let txt = if done { "\u{2714}".to_string() } else { n.to_string() };
        ui.painter().text(rect.center(), Align2::CENTER_CENTER, txt, FontId::new(12.5, sb()), col);
        ui.add_space(2.0);
        ui.label(RichText::new(title).family(sb()).size(16.0).color(TEXT));
    });
    ui.add_space(2.0);
}

/// Small rounded label with a coloured tint.
pub fn chip(ui: &mut Ui, text: impl Into<String>, color: Color32) -> Response {
    Frame::none()
        .fill(color.gamma_multiply(0.16))
        .rounding(10.0)
        .inner_margin(Margin::symmetric(8.0, 2.0))
        .show(ui, |ui| ui.label(RichText::new(text.into()).size(12.0).color(color)))
        .response
}

/// Segmented control (one of several). Returns true when the selection changed.
pub fn segmented(ui: &mut Ui, sel: &mut usize, labels: &[&str], colors: Option<&[Color32]>, full_width: bool) -> bool {
    let mut changed = false;
    Frame::none().fill(Color32::from_rgb(250, 248, 253)).stroke(Stroke::new(1.0_f32, STROKE)).rounding(8.0).inner_margin(Margin::same(3.0)).show(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        ui.horizontal(|ui| {
            let w = if full_width { ((ui.available_width() - 2.0 * (labels.len() as f32 - 1.0)) / labels.len() as f32 - 1.0).max(40.0) } else { 0.0 };
            for (i, l) in labels.iter().enumerate() {
                let on = *sel == i;
                let col = colors.map_or(if on { TEXT } else { MUTED }, |c| if on { c[i] } else { c[i].gamma_multiply(0.6) });
                let mut b = Button::new(RichText::new(*l).color(col).family(if on { sb() } else { FontFamily::Proportional }))
                    .fill(if on { CARD_HI } else { Color32::TRANSPARENT })
                    .stroke(if on { Stroke::new(1.0_f32, STROKE) } else { Stroke::NONE })
                    .rounding(6.0);
                if full_width {
                    b = b.min_size(vec2(w, 26.0));
                }
                if ui.add(b).clicked() && !on {
                    *sel = i;
                    changed = true;
                }
            }
        });
    });
    changed
}

/// Toggle drawn as a pill button (on = tinted).
pub fn toggle(ui: &mut Ui, on: &mut bool, text: &str, color: Color32) -> Response {
    let b = Button::new(RichText::new(text).color(if *on { color } else { MUTED }))
        .fill(if *on { color.gamma_multiply(0.16) } else { Color32::TRANSPARENT })
        .stroke(Stroke::new(1.0_f32, if *on { color.gamma_multiply(0.5) } else { STROKE }))
        .rounding(13.0);
    let r = ui.add(b);
    if r.clicked() {
        *on = !*on;
    }
    r
}

pub fn primary(text: &str, width: f32) -> Button<'static> {
    Button::new(RichText::new(text.to_string()).family(sb()).size(15.0).color(PRIMARY_TEXT))
        .fill(PRIMARY)
        .rounding(8.0)
        .min_size(vec2(width, 38.0))
}

/// Explanation text under a setting (always visible, not only on hover).
pub fn help(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).color(HELP).size(12.0));
}

pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(MUTED).size(12.5)
}

/// Window / taskbar icon (the same picture as the .exe icon).
pub fn icon() -> egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/app_icon.png")).map(|i| i.to_rgba8());
    match img {
        Ok(i) => egui::IconData { width: i.width(), height: i.height(), rgba: i.into_raw() },
        Err(_) => egui::IconData::default(),
    }
}

/// The GNR Finder logo (banner) for the header bar, `height` = shown height in points.
pub fn banner(ui: &mut Ui, height: f32) {
    let tex = ui.ctx().memory_mut(|m| m.data.get_temp::<TextureHandle>(Id::new("logo_banner")));
    let tex = match tex {
        Some(t) => t,
        None => {
            let Ok(img) = image::load_from_memory(include_bytes!("../assets/logo_banner.png")).map(|i| i.to_rgba8()) else { return };
            let ci = ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            let t = ui.ctx().load_texture("logo_banner", ci, TextureOptions::LINEAR);
            ui.ctx().memory_mut(|m| m.data.insert_temp(Id::new("logo_banner"), t.clone()));
            t
        }
    };
    let s = tex.size_vec2();
    ui.add(egui::Image::new(egui::load::SizedTexture::new(tex.id(), s * (height / s.y))));
}
