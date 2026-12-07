//! Map view: real-scale solar system with orbit lines, the ship's predicted
//! N-body trajectory, apsis markers and labels.

use crate::render::View;
use macroquad::prelude::*;
use space_physics::integrator::Dopri5;
use space_physics::math::DVec3;
use space_physics::orbit::OrbitalElements;
use space_physics::system::{BodyId, StarSystem};
use space_physics::trajectory::{OrbitalState, Propagator};
use space_physics::UniversalTime;
use std::sync::mpsc::{channel, Receiver};

#[derive(Clone, Copy, PartialEq)]
pub enum Focus {
    Ship,
    Body(BodyId),
}

pub struct MapCamera {
    pub focus: Focus,
    pub yaw: f64,
    pub pitch: f64,
    pub dist: f64,
}

pub struct Prediction {
    pub frame: BodyId,
    pub points: Vec<(UniversalTime, DVec3)>,
}

pub struct Predictor {
    rx: Option<Receiver<Prediction>>,
    pub latest: Option<Prediction>,
    last_request: f64,
}

impl Predictor {
    pub fn new() -> Self {
        Self { rx: None, latest: None, last_request: -1e9 }
    }

    pub fn invalidate(&mut self) {
        self.latest = None;
        self.last_request = -1e9;
        self.rx = None;
    }

    /// Kick off a background prediction when the previous one is done.
    pub fn poll(&mut self, sys: &StarSystem, state: OrbitalState, mass: f64, t: UniversalTime, now: f64) {
        if let Some(rx) = &self.rx {
            if let Ok(p) = rx.try_recv() {
                self.latest = Some(p);
                self.rx = None;
            } else {
                return;
            }
        }
        if now - self.last_request < 0.5 {
            return;
        }
        self.last_request = now;
        let sys = sys.clone();
        let (tx, rx) = channel();
        self.rx = Some(rx);
        std::thread::spawn(move || {
            let body = sys.body(state.frame);
            let el = OrbitalElements::from_state(body.mu, state.position, state.velocity);
            let bound = el.eccentricity < 1.0 && el.apoapsis() < body.soi_radius;
            let duration = if bound {
                // exactly one revolution: more would retrace (and, with J2 and
                // the Moon's pull, draw a second, slightly shifted line)
                el.period(body.mu).min(2.0 * 365.25 * 86_400.0)
            } else {
                // escaping: follow it long enough to see where it goes
                (state.position.length() / state.velocity.length().max(1.0) * 6.0).clamp(86_400.0, 400.0 * 86_400.0)
            };
            let prop = Propagator { integrator: Dopri5::with_tolerance(1e-10, 1e-4) };
            let points = prop.predict(&sys, state, mass, t, duration, 500, state.frame);
            let _ = tx.send(Prediction { frame: state.frame, points });
        });
    }
}

/// Orbit shapes of every body relative to its parent (fixed, precomputed).
pub struct OrbitLines {
    pub lines: Vec<Vec<DVec3>>,
}

impl OrbitLines {
    pub fn new(sys: &StarSystem) -> Self {
        let lines = sys
            .bodies
            .iter()
            .map(|b| match &b.orbit {
                Some(o) => {
                    let n = 360;
                    (0..=n)
                        .map(|i| {
                            let mut el = o.elements;
                            el.true_anomaly = i as f64 / n as f64 * std::f64::consts::TAU;
                            el.to_state(o.mu).0
                        })
                        .collect()
                }
                None => vec![],
            })
            .collect();
        Self { lines }
    }
}

/// Camera-relative spheres (centre, radius) that hide lines behind them.
struct Occluders(Vec<(DVec3, f64)>);

impl Occluders {
    fn hides(&self, p: DVec3) -> bool {
        let d = p.length();
        let dir = p / d;
        self.0.iter().any(|&(c, r)| {
            let tc = c.dot(dir);
            tc > 0.0 && tc < d && (c - dir * tc).length() < r && (p - c).length() > r * 0.999
        })
    }
}

fn polyline(view: &View, occ: &Occluders, pts: impl Iterator<Item = DVec3>, color: Color, width: f32) {
    let mut prev: Option<(Vec2, DVec3)> = None;
    let (w, h) = (screen_width(), screen_height());
    for p in pts {
        let s = view.project(p);
        if let (Some((a, pa)), Some(b)) = (prev, s) {
            let on = |v: Vec2| v.x > -w && v.x < 2.0 * w && v.y > -h && v.y < 2.0 * h;
            if (on(a) || on(b)) && !occ.hides((pa + p) * 0.5) {
                draw_line(a.x, a.y, b.x, b.y, width, color);
            }
        }
        prev = s.map(|s| (s, p));
    }
}

pub fn fmt_dist(m: f64) -> String {
    let a = m.abs();
    if a >= 0.1 * space_physics::constants::AU {
        format!("{:.3} AU", m / space_physics::constants::AU)
    } else if a >= 1.0e6 {
        format!("{:.0} km", m / 1e3)
    } else if a >= 1.0e4 {
        format!("{:.1} km", m / 1e3)
    } else {
        format!("{:.0} m", m)
    }
}

/// Screen-space label placement: a label is skipped when it would overlap
/// one placed earlier (earlier = more important).
struct Labels {
    placed: Vec<Rect>,
    fs: f32,
}

impl Labels {
    fn put(&mut self, text: &str, x: f32, y: f32, color: Color) -> bool {
        let m = measure_text(text, None, self.fs as u16, 1.0);
        let r = Rect::new(x - 2.0, y - m.offset_y - 2.0, m.width + 4.0, m.height + 4.0);
        if self.placed.iter().any(|p| p.overlaps(&r)) {
            return false;
        }
        self.placed.push(r);
        draw_text(text, x, y, self.fs, color);
        true
    }
    /// Reserve an icon's area without text.
    fn block(&mut self, x: f32, y: f32, r: f32) {
        self.placed.push(Rect::new(x - r, y - r, 2.0 * r, 2.0 * r));
    }
}

pub struct ShipInfo {
    pub frame: BodyId,
    pub position: DVec3,
    pub velocity: DVec3,
}

/// Draw all 2D overlays of the map view. `cam` is relative to `frame`.
pub fn draw_overlay(sys: &StarSystem, frame: BodyId, cam: DVec3, view: &View, t: UniversalTime, orbits: &OrbitLines, ship: &ShipInfo, pred: Option<&Prediction>, focus: Focus) {
    let body_pos = sys.positions_relative_to(frame, t);
    let fs = (screen_height() / 60.0).max(12.0);
    let occ = Occluders(
        sys.bodies
            .iter()
            .enumerate()
            .map(|(i, b)| (body_pos[i] - cam, b.radius))
            .filter(|(c, r)| (r / c.length()) as f32 * view.focal_px() > 3.0)
            .collect(),
    );

    // body orbits: only when the ellipse is at least a few pixels across
    for (i, b) in sys.bodies.iter().enumerate().skip(1) {
        let Some(o) = &b.orbit else { continue };
        let parent = b.parent.unwrap();
        let pp = body_pos[parent.0] - cam;
        let size_px = (o.elements.semi_major_axis.abs() / pp.length().max(1.0)) * view.focal_px() as f64;
        if size_px < 12.0 {
            continue;
        }
        let c = b.color;
        let col = Color::new(c[0] * 0.8 + 0.2, c[1] * 0.8 + 0.2, c[2] * 0.8 + 0.2, 0.45);
        polyline(view, &occ, orbits.lines[i].iter().map(|p| pp + *p), col, 1.2);
    }

    // predicted ship trajectory (N-body, drawn relative to its frame body's current position)
    if let Some(p) = pred {
        let base = body_pos[p.frame.0] - cam;
        polyline(view, &occ, p.points.iter().map(|(_, x)| base + *x), Color::new(1.0, 0.62, 0.15, 0.95), 2.0);
        if let Some(&(_, last)) = p.points.last() {
            let b = sys.body(p.frame);
            if last.length() < b.radius + b.max_surface_height() + 1000.0
                && let Some(s) = view.project(base + last) {
                    draw_text("IMPACT", s.x + 6.0, s.y - 4.0, fs, Color::new(1.0, 0.3, 0.2, 1.0));
                    draw_circle_lines(s.x, s.y, 6.0, 2.0, Color::new(1.0, 0.3, 0.2, 1.0));
                }
        }
    }

    let mut labels = Labels { placed: Vec::new(), fs };
    // the ship first: its label wins any overlap
    let sp = ship.position + body_pos[ship.frame.0] - cam;
    let ship_screen = view.project(sp);
    if let Some(s) = ship_screen {
        let col = Color::new(1.0, 0.75, 0.3, 1.0);
        draw_triangle_lines(vec2(s.x, s.y - 7.0), vec2(s.x - 6.0, s.y + 5.0), vec2(s.x + 6.0, s.y + 5.0), 2.0, col);
        labels.block(s.x, s.y, 7.0);
        labels.put("Apollo CSM", s.x + 9.0, s.y + 4.0, col);
    }

    // apsides of the osculating orbit around the ship's frame body
    let fb = sys.body(ship.frame);
    let el = OrbitalElements::from_state(fb.mu, ship.position, ship.velocity);
    let h = ship.position.cross(ship.velocity);
    let e_vec = ship.velocity.cross(h) / fb.mu - ship.position.normalize();
    let center = body_pos[ship.frame.0] - cam;
    if el.eccentricity > 1e-4 {
        let pe_dir = e_vec.normalize();
        let mut marks = vec![("Pe", pe_dir * el.periapsis(), el.periapsis() - fb.radius)];
        if el.eccentricity < 1.0 {
            marks.push(("Ap", -pe_dir * el.apoapsis(), el.apoapsis() - fb.radius));
        }
        // only when the orbit is big enough on screen for the markers to mean something
        let orbit_px = match (view.project(center + pe_dir * el.periapsis()), view.project(center - pe_dir * el.periapsis().max(el.semi_major_axis.abs()))) {
            (Some(a), Some(b)) => a.distance(b),
            _ => f32::INFINITY,
        };
        for (name, p, alt) in marks {
            if orbit_px < 60.0 {
                break;
            }
            if let Some(s) = view.project(center + p) {
                let col = Color::new(0.4, 0.8, 1.0, 1.0);
                draw_poly(s.x, s.y, 4, 5.0, 45.0, col);
                labels.put(&format!("{name} {}", fmt_dist(alt)), s.x + 8.0, s.y + 4.0, col);
            }
        }
    }

    // bodies: icon + label (skip labels of tiny moons around far planets)
    for (i, b) in sys.bodies.iter().enumerate() {
        let rel = body_pos[i] - cam;
        let Some(s) = view.project(rel) else { continue };
        let ang_px = (b.radius / rel.length()) as f32 * view.focal_px();
        if b.parent.is_some() && i != frame.0 {
            let parent = b.parent.unwrap();
            let sep_px = ((body_pos[i] - body_pos[parent.0]).length() / rel.length()) as f32 * view.focal_px();
            if sep_px < 10.0 && parent.0 != 0 {
                continue;
            }
        }
        let c = b.color;
        let col = Color::new(c[0] * 0.7 + 0.3, c[1] * 0.7 + 0.3, c[2] * 0.7 + 0.3, 1.0);
        if ang_px < 4.0 {
            draw_circle(s.x, s.y, 4.0, col);
        }
        let focused = focus == Focus::Body(BodyId(i));
        let label_col = if focused { Color::new(1.0, 1.0, 0.6, 1.0) } else { Color::new(0.85, 0.9, 1.0, 0.85) };
        labels.put(&b.name, s.x + ang_px.max(4.0) + 4.0, s.y - 4.0, label_col);
    }

}
