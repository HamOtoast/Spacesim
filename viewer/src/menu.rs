//! Esc menu: pick a body from a dropdown, type an orbit height, go.
//! Small immediate-mode widgets drawn with the same look as the HUD.

use macroquad::prelude::*;
use space_physics::system::BodyId;

pub enum MenuAction {
    None,
    Orbit { body: BodyId, altitude: f64, inclination: f64 },
    Land(BodyId),
    Resume,
    Quit,
}

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Altitude,
    Inclination,
}

pub struct Menu {
    pub open: bool,
    body: usize,
    last_body: usize,
    dropdown: bool,
    focus: Option<Field>,
    altitude_km: String,
    inclination: String,
    error: Option<String>,
}

const BG: Color = Color::new(0.04, 0.05, 0.08, 0.94);
const FIELD: Color = Color::new(0.12, 0.15, 0.20, 1.0);
const FIELD_HOT: Color = Color::new(0.17, 0.21, 0.28, 1.0);
const EDGE: Color = Color::new(0.35, 0.42, 0.52, 1.0);
const ACCENT: Color = Color::new(1.0, 0.8, 0.45, 1.0);
const TEXT: Color = Color::new(0.88, 0.93, 1.0, 1.0);
const DIM: Color = Color::new(0.55, 0.62, 0.72, 1.0);
const BUTTON: Color = Color::new(0.17, 0.30, 0.46, 1.0);
const BUTTON_HOT: Color = Color::new(0.24, 0.42, 0.64, 1.0);

fn mouse() -> Vec2 {
    let (x, y) = mouse_position();
    vec2(x, y)
}

fn clicked(r: Rect) -> bool {
    is_mouse_button_pressed(MouseButton::Left) && r.contains(mouse())
}

fn button(r: Rect, label: &str, fs: f32) -> bool {
    let hot = r.contains(mouse());
    draw_rectangle(r.x, r.y, r.w, r.h, if hot { BUTTON_HOT } else { BUTTON });
    draw_rectangle_lines(r.x, r.y, r.w, r.h, 1.0, EDGE);
    let m = measure_text(label, None, fs as u16, 1.0);
    draw_text(label, r.x + (r.w - m.width) * 0.5, r.y + (r.h + m.offset_y) * 0.5 - 1.0, fs, WHITE);
    clicked(r)
}

impl Menu {
    pub fn new(body: usize) -> Self {
        Self {
            open: false,
            body,
            last_body: usize::MAX,
            dropdown: std::env::var("VIEWER_MENU").is_ok_and(|v| v == "list"),
            focus: Some(Field::Altitude),
            altitude_km: String::new(),
            inclination: "28".into(),
            error: None,
        }
    }

    /// `default_alt(i)`: suggested orbit altitude [m] for body `i` of `ids`.
    pub fn draw(&mut self, names: &[String], ids: &[BodyId], solid: &[bool], default_alt: impl Fn(usize) -> f64) -> MenuAction {
        if !self.open {
            return MenuAction::None;
        }
        if self.body != self.last_body {
            self.altitude_km = format!("{:.0}", default_alt(self.body) / 1e3);
            self.last_body = self.body;
            self.error = None;
        }
        let fs = (screen_height() / 45.0).clamp(15.0, 22.0);
        let row = fs * 1.9;
        let (w, h) = (fs * 24.0, row * 9.6);
        let x = ((screen_width() - w) * 0.5).round();
        let y = ((screen_height() - h) * 0.4).round();
        draw_rectangle(0.0, 0.0, screen_width(), screen_height(), Color::new(0.0, 0.0, 0.0, 0.35));
        draw_rectangle(x, y, w, h, BG);
        draw_rectangle_lines(x, y, w, h, 1.5, EDGE);
        draw_text("TELEPORT", x + 14.0, y + fs * 1.4, fs * 1.1, ACCENT);
        let pad = 14.0;
        let inner = w - 2.0 * pad;
        let mut cy = y + row * 1.1;
        let mut action = MenuAction::None;

        // ---- body dropdown (opened list is drawn last, on top)
        draw_text("Body", x + pad, cy + fs, fs, DIM);
        cy += fs * 1.3;
        let drop = Rect::new(x + pad, cy, inner, row);
        draw_rectangle(drop.x, drop.y, drop.w, drop.h, if drop.contains(mouse()) || self.dropdown { FIELD_HOT } else { FIELD });
        draw_rectangle_lines(drop.x, drop.y, drop.w, drop.h, 1.0, EDGE);
        draw_text(&names[self.body], drop.x + 10.0, drop.y + row * 0.5 + fs * 0.35, fs, TEXT);
        let (ax, ay, s) = (drop.x + drop.w - fs * 1.1, drop.y + row * 0.5, fs * 0.35);
        if self.dropdown {
            draw_triangle(vec2(ax - s, ay + s * 0.5), vec2(ax + s, ay + s * 0.5), vec2(ax, ay - s * 0.6), DIM);
        } else {
            draw_triangle(vec2(ax - s, ay - s * 0.5), vec2(ax + s, ay - s * 0.5), vec2(ax, ay + s * 0.6), DIM);
        }
        let mut list_click = false;
        cy += row + fs * 0.6;

        // ---- text fields
        let field = |label: &str, f: Field, value: &mut String, cy: &mut f32, focus: &mut Option<Field>| {
            draw_text(label, x + pad, *cy + fs, fs, DIM);
            *cy += fs * 1.3;
            let r = Rect::new(x + pad, *cy, inner, row);
            let active = *focus == Some(f);
            draw_rectangle(r.x, r.y, r.w, r.h, if active { FIELD_HOT } else { FIELD });
            draw_rectangle_lines(r.x, r.y, r.w, r.h, if active { 2.0 } else { 1.0 }, if active { ACCENT } else { EDGE });
            let caret = if active && (get_time() * 2.0) as i64 % 2 == 0 { "|" } else { "" };
            draw_text(&format!("{value}{caret}"), r.x + 10.0, r.y + row * 0.5 + fs * 0.35, fs, TEXT);
            if clicked(r) {
                *focus = Some(f);
            }
            *cy += row + fs * 0.6;
        };
        if !self.dropdown {
            field("Orbit height above the surface (km)", Field::Altitude, &mut self.altitude_km, &mut cy, &mut self.focus);
            field("Inclination to the equator (deg)", Field::Inclination, &mut self.inclination, &mut cy, &mut self.focus);
        } else {
            cy += 2.0 * (fs * 1.3 + row + fs * 0.6);
        }

        // typing
        if let Some(f) = self.focus.filter(|_| !self.dropdown) {
            let s = match f {
                Field::Altitude => &mut self.altitude_km,
                Field::Inclination => &mut self.inclination,
            };
            while let Some(c) = get_char_pressed() {
                if (c.is_ascii_digit() || c == '.' || c == '-' || c == ',') && s.len() < 12 {
                    s.push(c);
                }
            }
            if is_key_pressed(KeyCode::Backspace) {
                s.pop();
            }
            if is_key_pressed(KeyCode::Tab) {
                self.focus = Some(if f == Field::Altitude { Field::Inclination } else { Field::Altitude });
            }
        }
        if !self.dropdown && is_key_pressed(KeyCode::Up) {
            self.body = (self.body + ids.len() - 1) % ids.len();
        }
        if !self.dropdown && is_key_pressed(KeyCode::Down) {
            self.body = (self.body + 1) % ids.len();
        }

        // ---- buttons
        let bw = (inner - 10.0) * 0.5;
        let go = Rect::new(x + pad, cy, bw, row);
        let land = Rect::new(x + pad + bw + 10.0, cy, bw, row);
        let enter = is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter);
        if !self.dropdown {
            if button(go, "Go to orbit  [Enter]", fs) || enter {
                let alt = self.altitude_km.trim().replace(',', ".").parse::<f64>();
                let inc = self.inclination.trim().replace(',', ".").parse::<f64>().unwrap_or(28.0);
                match alt {
                    Ok(a) if a.is_finite() && a >= 0.0 => {
                        action = MenuAction::Orbit { body: ids[self.body], altitude: a * 1e3, inclination: inc };
                    }
                    _ => self.error = Some("Type the height in kilometres".into()),
                }
            }
            if solid[self.body] {
                if button(land, "Land on the surface", fs) {
                    action = MenuAction::Land(ids[self.body]);
                }
            } else {
                draw_rectangle(land.x, land.y, land.w, land.h, FIELD);
                let t = "no solid surface";
                let m = measure_text(t, None, fs as u16, 1.0);
                draw_text(t, land.x + (land.w - m.width) * 0.5, land.y + (land.h + m.offset_y) * 0.5 - 1.0, fs, DIM);
            }
            cy += row + 10.0;
            if button(Rect::new(x + pad, cy, bw, row), "Resume  [Esc]", fs) {
                action = MenuAction::Resume;
            }
            if button(Rect::new(x + pad + bw + 10.0, cy, bw, row), "Quit", fs) {
                action = MenuAction::Quit;
            }
            cy += row + 6.0;
            if let Some(e) = &self.error {
                draw_text(e, x + pad, cy + fs, fs, Color::new(1.0, 0.45, 0.25, 1.0));
            }
        }

        // ---- the open dropdown list (columns, on top of everything)
        if self.dropdown {
            let cols = 3;
            let rows = names.len().div_ceil(cols);
            let ih = fs * 1.6;
            let lw = inner.max(fs * 30.0);
            let lx = (screen_width() - lw) * 0.5;
            let ly = drop.y + drop.h + 2.0;
            let lh = rows as f32 * ih + 8.0;
            draw_rectangle(lx, ly, lw, lh, Color::new(0.07, 0.09, 0.13, 0.98));
            draw_rectangle_lines(lx, ly, lw, lh, 1.0, EDGE);
            let cw = lw / cols as f32;
            for (i, n) in names.iter().enumerate() {
                let r = Rect::new(lx + (i / rows) as f32 * cw + 4.0, ly + 4.0 + (i % rows) as f32 * ih, cw - 8.0, ih);
                let hot = r.contains(mouse());
                if hot || i == self.body {
                    draw_rectangle(r.x, r.y, r.w, r.h, if hot { BUTTON_HOT } else { FIELD_HOT });
                }
                draw_text(n, r.x + 8.0, r.y + ih * 0.5 + fs * 0.35, fs, if solid[i] { TEXT } else { DIM });
                if clicked(r) {
                    self.body = i;
                    list_click = true;
                }
            }
            if list_click || (is_mouse_button_pressed(MouseButton::Left) && !Rect::new(lx, ly, lw, lh).contains(mouse()) && !drop.contains(mouse())) {
                self.dropdown = false;
            }
        }
        if clicked(drop) {
            self.dropdown = !self.dropdown;
        }
        action
    }
}

/// The "Graphics" button (top right, or F2) and its panel of quality presets.
/// Returns true while the panel is open (the game ignores the mouse then).
pub fn graphics_panel(open: &mut bool) -> bool {
    let fs = (screen_height() / 50.0).clamp(14.0, 20.0);
    let bw = fs * 7.5;
    let gear = Rect::new(screen_width() - bw - 10.0, 30.0, bw, fs * 1.6);
    if button(gear, "Graphics  [F2]", fs * 0.85) || is_key_pressed(KeyCode::F2) {
        *open = !*open;
    }
    if !*open {
        return false;
    }
    let g = crate::gfx::get();
    let row = fs * 2.0;
    let (w, h) = (fs * 27.0, row * 8.2);
    let x = (screen_width() - w - 10.0).round();
    let y = (gear.y + gear.h + 8.0).round();
    draw_rectangle(x, y, w, h, BG);
    draw_rectangle_lines(x, y, w, h, 1.5, EDGE);
    draw_text("GRAPHICS", x + 14.0, y + fs * 1.5, fs * 1.1, ACCENT);
    let pad = 14.0;
    let mut cy = y + row;
    let info = [
        "clouds 1/4 res, half steps; no ground scatter",
        "clouds 1/2 res, 3/4 steps; scatter nearby",
        "clouds 1/2 res, full steps; full scatter",
        "clouds full res, 1.5x steps; scatter farther",
    ];
    for (i, name) in crate::gfx::NAMES.iter().enumerate() {
        let r = Rect::new(x + pad, cy, fs * 6.0, row * 0.8);
        let on = g.preset == i;
        if on {
            draw_rectangle(r.x - 3.0, r.y - 3.0, r.w + 6.0, r.h + 6.0, ACCENT);
        }
        if button(r, name, fs) {
            crate::gfx::set_preset(i);
        }
        draw_text(info[i], r.x + r.w + 10.0, r.y + r.h * 0.5 + fs * 0.35, fs * 0.8, if on { TEXT } else { DIM });
        cy += row;
    }
    cy += fs * 0.2;
    let g = crate::gfx::get();
    let lines = [
        format!("Cloud resolution: 1/{} ({}x{} per pixel block)", g.cloud_k, g.cloud_k, g.cloud_k),
        format!("Cloud steps: {:.0} %   Ground scatter: {:.0} %", g.cloud_steps * 100.0, g.scatter * 100.0),
        format!("Terrain detail: split at {:.0} px", g.terrain_px),
    ];
    for l in &lines {
        draw_text(l, x + pad, cy + fs, fs * 0.8, DIM);
        cy += fs * 1.3;
    }
    if button(Rect::new(x + w - pad - fs * 6.0, y + h - row * 0.8 - 10.0, fs * 6.0, row * 0.8), "Close", fs) {
        *open = false;
    }
    true
}
