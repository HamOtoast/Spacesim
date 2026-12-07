//! Flight HUD: telemetry panel, attitude indicator, help.

use crate::map::fmt_dist;
use macroquad::prelude::*;

const PANEL: Color = Color::new(0.02, 0.03, 0.05, 0.72);
const TEXT: Color = Color::new(0.85, 0.92, 1.0, 1.0);
const DIM: Color = Color::new(0.55, 0.62, 0.72, 1.0);
const WARN: Color = Color::new(1.0, 0.45, 0.25, 1.0);
const EDGE: Color = Color::new(0.35, 0.40, 0.48, 1.0);

pub struct Telemetry {
    pub date: String,
    pub warp: f64,
    pub on_rails: bool,
    pub body: String,
    pub altitude: f64,
    pub terrain_alt: Option<f64>,
    pub lat: f64,
    pub lon: f64,
    pub orbital_speed: f64,
    pub surface_speed: f64,
    pub vertical_speed: f64,
    pub apoapsis: f64,
    pub periapsis: f64,
    pub eccentricity: f64,
    pub inclination: f64,
    pub period: Option<f64>,
    pub atmo: Option<(f64, f64, f64, f64, f64)>, // pressure, density, temperature, mach, q
    pub heat_flux: f64,
    pub throttle: f64,
    pub thrust: f64,
    pub twr: f64,
    pub mass: f64,
    pub propellant: f64,
    pub delta_v: f64,
    pub sas: String,
    pub pitch: f64,
    pub roll: f64,
    pub heading: f64,
    pub status: Option<String>,
    pub teleport_target: String,
    pub landed: bool,
}

pub fn fmt_time(s: f64) -> String {
    let s = s.max(0.0);
    if s > 86_400.0 * 2.0 {
        format!("{:.1} d", s / 86_400.0)
    } else {
        let h = (s / 3600.0) as u64;
        let m = ((s % 3600.0) / 60.0) as u64;
        let sec = (s % 60.0) as u64;
        if h > 0 { format!("{h}h {m:02}m {sec:02}s") } else { format!("{m}m {sec:02}s") }
    }
}

/// UT seconds since J2000 (2000-01-01 12:00) → calendar date/time.
pub fn fmt_date(ut: f64) -> String {
    let total = ut + 12.0 * 3600.0;
    let days = (total / 86_400.0).floor();
    let secs = total - days * 86_400.0;
    // civil-from-days (Howard Hinnant), day 0 = 2000-01-01
    let z = days as i64 + 10_957 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    let (h, mi, s) = ((secs / 3600.0) as u32, ((secs % 3600.0) / 60.0) as u32, (secs % 60.0) as u32);
    format!("{y:04}-{m:02}-{d:02} {h:02}:{mi:02}:{s:02}")
}

fn speed(v: f64) -> String {
    if v.abs() >= 10_000.0 { format!("{:.2} km/s", v / 1e3) } else { format!("{:.1} m/s", v) }
}

pub fn draw_panel(t: &Telemetry, map_mode: bool) {
    let fs = (screen_height() / 52.0).clamp(13.0, 22.0);
    let lh = fs * 1.18;
    let x = 14.0;
    let mut y = 14.0 + fs;
    let mut lines: Vec<(String, Color)> = vec![
        (format!("APOLLO CSM   {}", if map_mode { "[MAP]" } else { "" }), Color::new(1.0, 0.8, 0.45, 1.0)),
        (format!("{} UT   warp x{}{}", t.date, t.warp, if t.on_rails { " (rails)" } else { "" }), DIM),
        (String::new(), DIM),
        (format!("{}   lat {:+.2}  lon {:+.2}", t.body, t.lat, t.lon), TEXT),
        (format!("Altitude  {}", fmt_dist(t.altitude)), TEXT),
    ];
    if let Some(a) = t.terrain_alt {
        lines.push((format!("Radar alt {}", fmt_dist(a)), TEXT));
    }
    lines.extend([
        (format!("Orbital   {}", speed(t.orbital_speed)), TEXT),
        (format!("Surface   {}   vert {}", speed(t.surface_speed), speed(t.vertical_speed)), TEXT),
        (String::new(), DIM),
        (
            if t.landed { "Orbit: on the surface".to_string() } else { format!("Ap {}   Pe {}", fmt_dist(t.apoapsis), fmt_dist(t.periapsis)) },
            TEXT,
        ),
        (
            format!(
                "e {:.4}  inc {:.2}°  T {}",
                t.eccentricity,
                t.inclination,
                t.period.map(fmt_time).unwrap_or_else(|| "escape".into())
            ),
            TEXT,
        ),
        (String::new(), DIM),
    ]);
    match t.atmo {
        Some((p, rho, temp, mach, q)) => {
            lines.push((format!("Air  p {} Pa  rho {:.3e}", sig(p), rho), TEXT));
            lines.push((format!("     T {:.0} K  Mach {:.2}  q {} Pa", temp, mach, sig(q)), TEXT));
            if t.heat_flux > 1.0e4 {
                lines.push((format!("     heating {:.0} kW/m²", t.heat_flux / 1e3), WARN));
            }
        }
        None => lines.push(("Air  vacuum".into(), DIM)),
    }
    lines.extend([
        (String::new(), DIM),
        (format!("SPS throttle {:3.0}%  thrust {:.1} kN  TWR {:.2}", t.throttle * 100.0, t.thrust / 1e3, t.twr), TEXT),
        (format!("Mass {:.0} kg  prop {:.0} kg  dv {:.0} m/s", t.mass, t.propellant, t.delta_v), TEXT),
        (format!("SAS {}", t.sas), if t.sas == "OFF" { DIM } else { Color::new(0.5, 1.0, 0.6, 1.0) }),
        (format!("Teleport target [ ]: {}", t.teleport_target), DIM),
    ]);
    if let Some(s) = &t.status {
        lines.push((s.clone(), WARN));
    }
    let w = fs * 24.0;
    draw_rectangle(x - 8.0, y - fs - 6.0, w, lh * lines.len() as f32 + 12.0, PANEL);
    for (l, c) in &lines {
        draw_text(l, x, y, fs, *c);
        y += lh;
    }

    if !map_mode {
        let rad = (screen_height() * 0.11).clamp(60.0, 130.0);
        let cx = screen_width() - rad - 24.0;
        let cy = screen_height() - rad - 24.0;
        draw_circle(cx, cy, rad + 8.0, PANEL);
        attitude_ball(cx, cy, rad, t.pitch, t.roll);
        draw_text(format!("HDG {:03.0}", t.heading.rem_euclid(360.0)), cx - fs * 2.2, cy - rad - 14.0, fs, TEXT);
    }
}

fn sig(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e5 || v.abs() < 0.1 {
        format!("{v:.2e}")
    } else {
        format!("{v:.1}")
    }
}

fn attitude_ball(cx: f32, cy: f32, rad: f32, pitch_deg: f64, roll_deg: f64) {
    let sky = Color::new(0.10, 0.32, 0.62, 1.0);
    let ground = Color::new(0.42, 0.27, 0.12, 1.0);
    draw_circle(cx, cy, rad, sky);
    let px_per_deg = rad / 45.0;
    let roll = -(roll_deg as f32).to_radians();
    let offset = pitch_deg as f32 * px_per_deg;
    let (s, c) = roll.sin_cos();
    let to_local = |p: Vec2| vec2(p.x * c + p.y * s, -p.x * s + p.y * c);
    let to_screen = |l: Vec2| vec2(cx + l.x * c - l.y * s, cy + l.x * s + l.y * c);
    let n = 72;
    let pts: Vec<Vec2> = (0..n)
        .map(|i| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            vec2(a.cos() * rad, a.sin() * rad)
        })
        .collect();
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
            let (la, lb) = (to_local(a), to_local(b));
            let t = (offset - la.y) / (lb.y - la.y);
            poly_pts.push(a + (b - a) * t);
        }
    }
    if poly_pts.len() >= 3 {
        let c0 = vec2(cx, cy) + poly_pts.iter().fold(Vec2::ZERO, |s, p| s + *p) / poly_pts.len() as f32;
        for i in 0..poly_pts.len() {
            let a = vec2(cx, cy) + poly_pts[i];
            let b = vec2(cx, cy) + poly_pts[(i + 1) % poly_pts.len()];
            draw_triangle(c0, a, b, ground);
        }
    }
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
    let ys = Color::new(1.0, 0.85, 0.2, 1.0);
    draw_line(cx - rad * 0.45, cy, cx - rad * 0.15, cy, 3.0, ys);
    draw_line(cx + rad * 0.15, cy, cx + rad * 0.45, cy, 3.0, ys);
    draw_line(cx - rad * 0.15, cy, cx, cy + rad * 0.1, 3.0, ys);
    draw_line(cx + rad * 0.15, cy, cx, cy + rad * 0.1, 3.0, ys);
    draw_circle(cx, cy, 2.5, ys);
    draw_circle_lines(cx, cy, rad, 2.0, EDGE);
}

pub fn draw_help() {
    let fs = (screen_height() / 55.0).clamp(12.0, 20.0);
    let lines = [
        "W/S pitch   A/D yaw   Q/E roll        Shift/Ctrl throttle   Z full  X cut",
        "T  SAS on/off    G  SAS mode (stability / prograde / retrograde / normal / radial)",
        ", .  time warp       M  map view       Tab  map focus (ship / bodies)",
        "Right-drag  orbit camera      Wheel  zoom      [ ]  pick body",
        "Enter  teleport to orbit around picked body     L  teleport landed on it",
        "H  hide help     Esc  menu (pick a body + orbit height, land, quit)",
    ];
    let w = fs * 37.0;
    let x = (screen_width() - w) * 0.5;
    let mut y = screen_height() - fs * 1.3 * lines.len() as f32 - 16.0;
    draw_rectangle(x - 10.0, y - fs - 6.0, w + 20.0, fs * 1.3 * lines.len() as f32 + 12.0, PANEL);
    for l in lines {
        draw_text(l, x, y, fs, TEXT);
        y += fs * 1.3;
    }
}
