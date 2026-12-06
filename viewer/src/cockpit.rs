//! 2D cockpit overlay: window frame, dashboard and instruments.

use macroquad::prelude::*;

pub struct Readout {
    pub body_name: String,
    pub altitude: f64,
    pub orbital_speed: f64,
    pub surface_speed: f64,
    pub apoapsis: f64,
    pub periapsis: f64,
    pub inclination_deg: f64,
    pub period: f64,
    pub time_to_ap: Option<f64>,
    pub pitch_deg: f64,
    pub roll_deg: f64,
    pub heading_deg: f64,
    pub ut: f64,
    pub warp: f64,
    pub on_rails: bool,
    pub sas: &'static str,
    pub in_shadow: bool,
    pub rotation_rate_dps: f64,
    pub ship_clock_lag: f64,
}

const FRAME: Color = Color::new(0.115, 0.122, 0.135, 1.0);
const FRAME_DARK: Color = Color::new(0.075, 0.08, 0.09, 1.0);
const EDGE: Color = Color::new(0.30, 0.32, 0.35, 1.0);
const SCREEN_BG: Color = Color::new(0.02, 0.035, 0.03, 1.0);
const GREEN: Color = Color::new(0.40, 1.0, 0.55, 1.0);
const DIM_GREEN: Color = Color::new(0.20, 0.55, 0.30, 1.0);
const AMBER: Color = Color::new(1.0, 0.72, 0.25, 1.0);
const RED: Color = Color::new(1.0, 0.3, 0.25, 1.0);

fn poly(points: &[Vec2], color: Color) {
    // convex polygon fan
    for i in 1..points.len() - 1 {
        draw_triangle(points[0], points[i], points[i + 1], color);
    }
}

fn outline(points: &[Vec2], thickness: f32, color: Color) {
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        draw_line(a.x, a.y, b.x, b.y, thickness, color);
    }
}

pub fn fmt_dist(m: f64) -> String {
    if !m.is_finite() {
        "  ---".into()
    } else if m.abs() >= 1.0e9 {
        format!("{:>8.3} Gm", m / 1.0e9)
    } else if m.abs() >= 1.0e6 {
        format!("{:>8.3} Mm", m / 1.0e6)
    } else {
        format!("{:>8.2} km", m / 1.0e3)
    }
}

pub fn fmt_time(s: f64) -> String {
    if !s.is_finite() {
        return "---".into();
    }
    let s = s.max(0.0);
    let d = (s / 86400.0).floor();
    let rem = s - d * 86400.0;
    let h = (rem / 3600.0).floor();
    let m = ((rem - h * 3600.0) / 60.0).floor();
    let sec = rem - h * 3600.0 - m * 60.0;
    if d > 0.0 {
        format!("{d:.0}d {h:02.0}:{m:02.0}:{sec:02.0}")
    } else {
        format!("{h:02.0}:{m:02.0}:{sec:02.0}")
    }
}

struct Panel {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Panel {
    fn draw_bezel(&self, title: &str, fs: f32) {
        draw_rectangle(self.x - 4.0, self.y - 4.0, self.w + 8.0, self.h + 8.0, FRAME_DARK);
        draw_rectangle(self.x, self.y, self.w, self.h, SCREEN_BG);
        draw_rectangle_lines(self.x - 4.0, self.y - 4.0, self.w + 8.0, self.h + 8.0, 2.0, EDGE);
        // scanline texture
        let mut yy = self.y;
        while yy < self.y + self.h {
            draw_line(self.x, yy, self.x + self.w, yy, 1.0, Color::new(0.0, 0.0, 0.0, 0.25));
            yy += 3.0;
        }
        draw_text(title, self.x + fs * 0.5, self.y + fs * 1.1, fs * 0.9, DIM_GREEN);
        draw_line(self.x + fs * 0.4, self.y + fs * 1.45, self.x + self.w - fs * 0.4, self.y + fs * 1.45, 1.0, DIM_GREEN);
    }

    fn row(&self, i: usize, label: &str, value: &str, fs: f32, color: Color) {
        let y = self.y + fs * (2.9 + i as f32 * 1.35);
        draw_text(label, self.x + fs * 0.5, y, fs, DIM_GREEN);
        let dims = measure_text(value, None, fs as u16, 1.0);
        draw_text(value, self.x + self.w - fs * 0.5 - dims.width, y, fs, color);
    }
}

/// Draw the cockpit structure over the 3D view.
pub fn draw_frame() {
    let (w, h) = (screen_width(), screen_height());
    let dash_top = h * 0.70;
    let top = h * 0.055;
    let pillar_top = w * 0.055;
    let pillar_bot = w * 0.115;

    // window pane edge glow / tint
    draw_rectangle(0.0, 0.0, w, h, Color::new(0.4, 0.6, 0.8, 0.025));

    // top bar
    let top_bar = [vec2(0.0, 0.0), vec2(w, 0.0), vec2(w - pillar_top, top), vec2(pillar_top, top)];
    poly(&top_bar, FRAME);
    // pillars
    let left = [vec2(0.0, 0.0), vec2(pillar_top, top), vec2(pillar_bot, dash_top), vec2(0.0, dash_top)];
    let right = [vec2(w, 0.0), vec2(w, dash_top), vec2(w - pillar_bot, dash_top), vec2(w - pillar_top, top)];
    poly(&left, FRAME);
    poly(&right, FRAME);
    // centre strut splitting the window in two panes
    let cs = w * 0.006;
    poly(&[vec2(w * 0.5 - cs, top), vec2(w * 0.5 + cs, top), vec2(w * 0.5 + cs * 1.6, dash_top), vec2(w * 0.5 - cs * 1.6, dash_top)], FRAME);

    // dashboard
    draw_rectangle(0.0, dash_top, w, h - dash_top, FRAME);
    poly(&[vec2(0.0, dash_top), vec2(w, dash_top), vec2(w, dash_top + h * 0.02), vec2(0.0, dash_top + h * 0.02)], Color::new(0.16, 0.17, 0.19, 1.0));

    // inner window edges (bevel highlight)
    let pane = [vec2(pillar_top, top), vec2(w - pillar_top, top), vec2(w - pillar_bot, dash_top), vec2(pillar_bot, dash_top)];
    outline(&pane, 3.0, EDGE);
    draw_line(w * 0.5 - cs, top, w * 0.5 - cs * 1.6, dash_top, 2.0, EDGE);
    draw_line(w * 0.5 + cs, top, w * 0.5 + cs * 1.6, dash_top, 2.0, EDGE);

    // rivets
    let rivet = |x: f32, y: f32| {
        draw_circle(x, y, 2.6, Color::new(0.2, 0.21, 0.23, 1.0));
        draw_circle(x - 0.6, y - 0.6, 1.0, Color::new(0.4, 0.42, 0.45, 1.0));
    };
    for i in 0..18 {
        let x = pillar_top + (w - 2.0 * pillar_top) * (i as f32 + 0.5) / 18.0;
        rivet(x, top * 0.5);
    }
    for i in 0..8 {
        let f = (i as f32 + 0.5) / 8.0;
        let y = top + (dash_top - top) * f;
        let xl = (pillar_top + (pillar_bot - pillar_top) * f) * 0.5;
        rivet(xl, y);
        rivet(w - xl, y);
    }
}

/// Instruments on the dashboard.
pub fn draw_instruments(r: &Readout, ship_name: &str) {
    let (w, h) = (screen_width(), screen_height());
    let dash_top = h * 0.70;
    let fs = (h / 46.0).max(11.0);
    let pad = w * 0.03;
    let ph = h - dash_top - h * 0.07;
    let py = dash_top + h * 0.045;

    // ---- left: orbit
    let left = Panel { x: pad + w * 0.05, y: py, w: w * 0.25, h: ph };
    left.draw_bezel(&format!("ORBIT  ·  {}", r.body_name.to_uppercase()), fs);
    let pe_color = if r.periapsis < 0.0 { RED } else if r.periapsis < 140_000.0 { AMBER } else { GREEN };
    left.row(0, "ALTITUDE", &fmt_dist(r.altitude), fs, GREEN);
    left.row(1, "ORB SPEED", &format!("{:>9.1} m/s", r.orbital_speed), fs, GREEN);
    left.row(2, "APOAPSIS", &fmt_dist(r.apoapsis), fs, GREEN);
    left.row(3, "PERIAPSIS", &fmt_dist(r.periapsis), fs, pe_color);
    left.row(4, "INCLINATION", &format!("{:>8.2}°", r.inclination_deg), fs, GREEN);
    left.row(5, "PERIOD", &fmt_time(r.period), fs, GREEN);
    if let Some(t) = r.time_to_ap {
        left.row(6, "TIME TO AP", &fmt_time(t), fs, GREEN);
    }

    // ---- centre: attitude indicator
    let cx = w * 0.5;
    let cy = py + ph * 0.47;
    let rad = ph * 0.40;
    draw_circle(cx, cy, rad + 10.0, FRAME_DARK);
    draw_circle_lines(cx, cy, rad + 10.0, 2.0, EDGE);
    attitude_ball(cx, cy, rad, r.pitch_deg, r.roll_deg);
    let info = format!("HDG {:03.0}°   PITCH {:+05.1}°   ROLL {:+06.1}°", r.heading_deg.rem_euclid(360.0), r.pitch_deg, r.roll_deg);
    let d = measure_text(&info, None, fs as u16, 1.0);
    draw_text(&info, cx - d.width * 0.5, py + ph + fs * 0.2, fs, GREEN);

    // ---- right: mission
    let right = Panel { x: w - pad - w * 0.05 - w * 0.25, y: py, w: w * 0.25, h: ph };
    right.draw_bezel(&format!("MISSION  ·  {}", ship_name.to_uppercase()), fs);
    let day = (r.ut / 86400.0).floor();
    right.row(0, "UT", &format!("Y1 D{:03.0} {}", day + 1.0, fmt_time(r.ut - day * 86400.0)), fs, GREEN);
    let warp_col = if r.warp > 1.0 { AMBER } else { GREEN };
    right.row(1, "TIME WARP", &format!("x{}{}", r.warp, if r.on_rails { "  RAILS" } else { "  PHYS" }), fs, warp_col);
    right.row(2, "SAS", r.sas, fs, if r.sas != "OFF" { GREEN } else { AMBER });
    right.row(3, "ROT RATE", &format!("{:>6.2}°/s", r.rotation_rate_dps), fs, if r.rotation_rate_dps > 5.0 { AMBER } else { GREEN });
    right.row(4, "SURF SPEED", &format!("{:>9.1} m/s", r.surface_speed), fs, GREEN);
    right.row(5, "SUN", if r.in_shadow { "ECLIPSE" } else { "DIRECT" }, fs, if r.in_shadow { AMBER } else { GREEN });
    right.row(6, "SHIP CLOCK", &format!("-{:.6} s", r.ship_clock_lag), fs, DIM_GREEN);
}

/// Sky/ground ball with a convex ground polygon clipped to the disc.
fn attitude_ball(cx: f32, cy: f32, rad: f32, pitch_deg: f64, roll_deg: f64) {
    let sky = Color::new(0.10, 0.32, 0.62, 1.0);
    let ground = Color::new(0.42, 0.27, 0.12, 1.0);
    draw_circle(cx, cy, rad, sky);
    let px_per_deg = rad / 45.0;
    let roll = -(roll_deg as f32).to_radians(); // rolling right tilts the horizon counter-clockwise
    let offset = pitch_deg as f32 * px_per_deg; // horizon moves down when pitching up
    // horizon line in instrument coordinates: points with (rotated) y > offset are ground
    let (s, c) = roll.sin_cos();
    let to_local = |p: Vec2| vec2(p.x * c + p.y * s, -p.x * s + p.y * c);
    let to_screen = |l: Vec2| vec2(cx + l.x * c - l.y * s, cy + l.x * s + l.y * c);
    let n = 72;
    let pts: Vec<Vec2> = (0..n).map(|i| {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        vec2(a.cos() * rad, a.sin() * rad)
    }).collect();
    let inside = |p: Vec2| to_local(p).y > offset;
    let mut poly_pts = Vec::new();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let (ia, ib) = (inside(a), inside(b));
        if ia {
            poly_pts.push(a);
        }
        if ia != ib {
            let la = to_local(a);
            let lb = to_local(b);
            let t = (offset - la.y) / (lb.y - la.y);
            poly_pts.push(a + (b - a) * t);
        }
    }
    if poly_pts.len() >= 3 {
        let sp: Vec<Vec2> = poly_pts.iter().map(|p| vec2(cx + p.x, cy + p.y)).collect();
        poly(&sp, ground);
    }
    // horizon line + pitch ladder
    let half = (rad * rad - offset * offset).max(0.0).sqrt();
    if half > 0.0 {
        let a = to_screen(vec2(-half, offset));
        let b = to_screen(vec2(half, offset));
        draw_line(a.x, a.y, b.x, b.y, 2.0, WHITE);
    }
    for k in [-60, -45, -30, -20, -10, 10, 20, 30, 45, 60] {
        let y = offset - k as f32 * px_per_deg;
        if y.abs() > rad * 0.85 {
            continue;
        }
        let len = if k % 30 == 0 { rad * 0.35 } else { rad * 0.18 };
        let a = to_screen(vec2(-len, y));
        let b = to_screen(vec2(len, y));
        draw_line(a.x, a.y, b.x, b.y, 1.0, Color::new(1.0, 1.0, 1.0, 0.75));
    }
    // fixed aircraft symbol
    let ys = Color::new(1.0, 0.85, 0.2, 1.0);
    draw_line(cx - rad * 0.45, cy, cx - rad * 0.15, cy, 3.0, ys);
    draw_line(cx + rad * 0.15, cy, cx + rad * 0.45, cy, 3.0, ys);
    draw_line(cx - rad * 0.15, cy, cx, cy + rad * 0.1, 3.0, ys);
    draw_line(cx + rad * 0.15, cy, cx, cy + rad * 0.1, 3.0, ys);
    draw_circle(cx, cy, 2.5, ys);
    draw_circle_lines(cx, cy, rad, 2.0, EDGE);
}

pub fn draw_help(fs: f32) {
    let lines = [
        "W/S  pitch      A/D  yaw      Q/E  roll",
        "T    SAS on/off       G   SAS mode: HORIZON / STABILITY",
        ",/.  time warp down / up",
        "Right mouse drag: look around    Wheel: zoom    C: centre view",
        "F2   hide cockpit    H   hide this help    Esc  quit",
    ];
    let x = screen_width() * 0.13;
    let mut y = screen_height() * 0.10;
    draw_rectangle(x - 10.0, y - fs * 1.2, fs * 30.0, fs * 1.35 * lines.len() as f32 + 12.0, Color::new(0.0, 0.0, 0.0, 0.55));
    for l in lines {
        draw_text(l, x, y, fs, Color::new(0.85, 0.9, 0.95, 0.95));
        y += fs * 1.35;
    }
}

pub fn draw_crosshair(color: Color) {
    let (cx, cy) = (screen_width() * 0.5, screen_height() * 0.5);
    draw_line(cx - 14.0, cy, cx - 5.0, cy, 1.5, color);
    draw_line(cx + 5.0, cy, cx + 14.0, cy, 1.5, color);
    draw_line(cx, cy - 14.0, cx, cy - 5.0, 1.5, color);
    draw_line(cx, cy + 5.0, cx, cy + 14.0, 1.5, color);
}
