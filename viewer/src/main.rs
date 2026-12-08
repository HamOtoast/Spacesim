//! Test viewer for space_physics: third-person Apollo CSM, map view, and the
//! real solar system (elevation, imagery and atmospheres from real data).
//!
//! Run from the repository root:   cargo run --release -p viewer
//! (real data lives in `assets/`; `python3 tools/fetch_assets.py` rebuilds it,
//! and `cargo run --release -p earthdata` builds the 500 m Earth pyramid)
//!
//! Screenshot mode (for testing without a display):
//!   VIEWER_SCREENSHOT=out.png  [VIEWER_FRAMES=n]  [VIEWER_TARGET=Mars] [VIEWER_LANDED=1]
//!   [VIEWER_ALT=m] [VIEWER_MAP=1] [VIEWER_FOCUS=Earth] [VIEWER_MAP_DIST=m]
//!   [VIEWER_MAP_YAW/PITCH] [VIEWER_CAM_YAW/PITCH/DIST] [VIEWER_ADVANCE=seconds]
//!   [VIEWER_CAM_SUN_YAW=deg] (chase camera's angle from the sun line after a teleport; default 35)
//!   [VIEWER_NO_HELP=1] [VIEWER_THROTTLE=0..1] [VIEWER_STEP=1] [VIEWER_MENU=1]
//!   [VIEWER_GLOBE_DEBUG=1] (prints level-of-detail statistics)
//!   [VIEWER_INC=deg] [VIEWER_NU_OFFSET=deg] (orbit inclination / move along the orbit)
//!   [VIEWER_SHOT_SEQ=n] (also save the n frames before the last, to check for flicker)
//!   [VIEWER_CLOUDS=x] (cloud coverage multiplier; 0 = no clouds) [VIEWER_CLOUD_RES=0.1..1]

mod assets;
mod atmo;
mod gfx;
mod globe;
mod hud;
mod map;
mod menu;
mod render;
mod scatter;
mod ship;

use macroquad::prelude::*;
use map::{Focus, MapCamera, Predictor};
use render::{Renderer, View};
use space_physics::aero;
use space_physics::constants::{AU, G0};
use space_physics::math::{DQuat, DVec3};
use space_physics::orbit::OrbitalElements;
use space_physics::presets;
use space_physics::system::{BodyId, StarSystem};
use space_physics::trajectory::OrbitalState;
use space_physics::universe::{Craft, CraftLocation, Universe};
use space_physics::vessel::Vessel;

const WARPS: [f64; 12] = [1.0, 2.0, 3.0, 4.0, 10.0, 50.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0, 10_000_000.0];
const MAX_TORQUE: f64 = 12_000.0; // N·m, RCS quads
const SHIP: usize = 0;

fn window_conf() -> macroquad::conf::Conf {
    macroquad::conf::Conf {
        miniquad_conf: macroquad::miniquad::conf::Conf {
            window_title: "space_physics — Apollo test viewer".into(),
            window_width: 1600,
            window_height: 900,
            sample_count: 4,
            window_resizable: true,
            ..Default::default()
        },
        draw_call_vertex_capacity: 70_000,
        draw_call_index_capacity: 330_000,
        ..Default::default()
    }
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SasMode {
    Stability,
    Prograde,
    Retrograde,
    Normal,
    AntiNormal,
    RadialOut,
    RadialIn,
}

impl SasMode {
    fn next(self) -> Self {
        use SasMode::*;
        match self {
            Stability => Prograde,
            Prograde => Retrograde,
            Retrograde => Normal,
            Normal => AntiNormal,
            AntiNormal => RadialOut,
            RadialOut => RadialIn,
            RadialIn => Stability,
        }
    }
}

/// The frame as a photo: the framebuffer's alpha (left over from blending passes
/// such as the scatter shadows) is not part of the picture, and viewers showed it as white.
fn opaque_screen() -> Image {
    let mut img = get_screen_data();
    for px in img.bytes.chunks_exact_mut(4) {
        px[3] = 255;
    }
    img
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn new_vessel(frame: BodyId) -> Vessel {
    let mut v = Vessel::new("Apollo CSM", ship::apollo_parts(), frame, DVec3::new(1e7, 0.0, 0.0), DVec3::ZERO, DQuat::IDENTITY);
    v.max_control_torque = MAX_TORQUE;
    v
}

/// Orientation with the nose (+Y) along `nose` and the vessel's +Z toward `roof`.
fn orient(nose: DVec3, roof: DVec3) -> DQuat {
    let nose = nose.normalize();
    let q1 = DQuat::from_rotation_arc(DVec3::Y, nose);
    let z1 = q1.rotate(DVec3::Z);
    let roof = (roof - nose * roof.dot(nose)).normalize_or_zero();
    let roll = nose.dot(z1.cross(roof)).atan2(z1.dot(roof));
    DQuat::from_axis_angle(nose, roll) * q1
}

/// Lowest comfortable circular-orbit altitude: above the terrain and the
/// draggy part of the atmosphere.
fn safe_orbit_altitude(sys: &StarSystem, id: BodyId) -> f64 {
    let b = sys.body(id);
    let mut alt = b.max_surface_height().max(0.0) + 0.05 * b.radius;
    if let Some(a) = &b.atmosphere {
        let mut h = a.bottom_altitude().max(0.0);
        while h < a.top_altitude && a.sample(h).density > 1e-11 {
            h += 5_000.0;
        }
        alt = alt.max(h);
    }
    alt
}

struct App {
    universe: Universe,
    warp_idx: usize,
    sas: bool,
    sas_mode: SasMode,
    throttle: f64,
    cam_yaw: f64,
    cam_pitch: f64,
    cam_dist: f64,
    map_mode: bool,
    map_cam: MapCamera,
    predictor: Predictor,
    show_help: bool,
    last_mouse: Vec2,
    targets: Vec<BodyId>,
    target_idx: usize,
    status: Option<String>,
    menu: menu::Menu,
}

impl App {
    fn sys(&self) -> &StarSystem {
        &self.universe.systems[0]
    }
    fn vessel(&self) -> &Vessel {
        &self.universe.crafts[SHIP].vessel
    }

    fn reset_craft(&mut self, v: Vessel) {
        let c = &mut self.universe.crafts[SHIP];
        c.vessel = v;
        c.location = CraftLocation::InSystem(0);
        c.destroyed = false;
        c.loaded = true;
        self.throttle = 0.0;
        self.warp_idx = 0;
        self.predictor.invalidate();
        self.status = None;
    }

    /// Circular orbit at `alt` with inclination `inc_deg` to the body's equator, on the day side.
    fn teleport_orbit(&mut self, id: BodyId, alt: Option<f64>, inc_deg: f64) {
        let t = self.universe.time;
        let sys = self.sys();
        let b = sys.body(id);
        let floor = b.max_surface_height().max(0.0) + 1_000.0;
        let alt = alt.unwrap_or_else(|| safe_orbit_altitude(sys, id)).max(floor);
        let r = b.radius + alt;
        let eq = b.rotation.equator_frame();
        let (bp, _) = sys.state_relative(id, StarSystem::ROOT, t);
        let sun = -bp.normalize();
        let elements = |nu: f64| OrbitalElements {
            semi_major_axis: r,
            eccentricity: 0.0,
            inclination: inc_deg.to_radians(),
            longitude_of_ascending_node: 0.0,
            argument_of_periapsis: 0.0,
            true_anomaly: nu,
        };
        // place the ship ~45° from the sub-solar point (day side, long
        // shadows), preferring a spot above land where the body has an ocean
        let rot = b.rotation.orientation(t);
        let score = |nu: f64| {
            let p = eq.rotate(elements(nu).to_state(b.mu).0).normalize();
            let sun_err = (p.dot(sun).clamp(-1.0, 1.0).acos() - 45f64.to_radians()).abs();
            let wet = b.ocean && b.terrain.as_ref().is_some_and(|m| m.sample_lod(rot.conjugate().rotate(p), 20_000.0).water_depth > 0.0);
            sun_err + if wet { 0.6 } else { 0.0 }
        };
        let nu = (0..360).map(|k| (k as f64).to_radians()).min_by(|&a, &c| score(a).total_cmp(&score(c))).unwrap()
            + env_f64("VIEWER_NU_OFFSET").unwrap_or(0.0).to_radians();
        let (p, v) = elements(nu).to_state(b.mu);
        let (p, v) = (eq.rotate(p), eq.rotate(v));
        let mut vessel = new_vessel(id);
        vessel.set_orbital_state(OrbitalState { frame: id, position: p, velocity: v });
        vessel.body.orientation = orient(v, p);
        vessel.body.set_angular_velocity(p.cross(v) / p.length_squared());
        let name = b.name.clone();
        self.reset_craft(vessel);
        self.camera_toward_sun();
        self.status = Some(format!("Teleported to a {:.0} km orbit around {name}", alt / 1e3));
    }

    /// Swing the chase camera to the sunlit side of the ship.
    fn camera_toward_sun(&mut self) {
        let v = self.vessel();
        let (sun, _) = self.sys().state_relative(StarSystem::ROOT, v.frame, self.universe.time);
        let up = v.body.position.normalize();
        let vel_h = v.body.velocity - up * v.body.velocity.dot(up);
        let fwd = if vel_h.length() > 1.0 {
            vel_h.normalize()
        } else {
            let axis = self.sys().body(v.frame).rotation.axis;
            (axis - up * axis.dot(up)).normalize_or_zero()
        };
        let right = fwd.cross(up);
        let s = (sun - v.body.position).normalize();
        // camera offset direction is −fwd·cos(yaw) + right·sin(yaw): put it 35° off the sun line
        // (VIEWER_CAM_SUN_YAW: another angle from the sun line, e.g. 180 to look into the sun)
        let yaw = s.dot(right).atan2(-s.dot(fwd)).to_degrees();
        self.cam_yaw = yaw + env_f64("VIEWER_CAM_SUN_YAW").unwrap_or(35.0);
    }

    fn teleport_landed(&mut self, id: BodyId) {
        let b = self.sys().body(id);
        if b.crush_altitude.is_some() {
            self.status = Some(format!("{} has no solid surface", b.name));
            return;
        }
        let t = self.universe.time;
        let rot = b.rotation.orientation(t);
        let (bp, _) = self.sys().state_relative(id, StarSystem::ROOT, t);
        let sun_bf = rot.conjugate().rotate(-bp).normalize();
        let dir = |lat: f64, lon: f64| {
            let (lat, lon) = (f64::to_radians(lat), f64::to_radians(lon));
            DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
        };
        // famous sites when they're in daylight, else a sunlit (dry) spot
        let named: Option<(f64, f64, &str)> = match b.name.as_str() {
            "Earth" => Some((28.573, -80.649, "Kennedy Space Center")),
            "Moon" => Some((0.674, 23.473, "Tranquility Base")),
            "Mars" => Some((-4.59, 137.44, "Gale crater")),
            _ => None,
        };
        let score = |lat: f64, lon: f64| {
            let d = dir(lat, lon);
            let wet = b.ocean && b.terrain.as_ref().is_some_and(|m| m.sample_lod(d, 20_000.0).water_depth > 0.0);
            (d.dot(sun_bf).clamp(-1.0, 1.0).acos() - 40f64.to_radians()).abs() + if wet { 1.0 } else { 0.0 }
        };
        let (lat, lon, site) = match named.filter(|&(la, lo, _)| dir(la, lo).dot(sun_bf) > 0.35) {
            Some((la, lo, n)) => (la, lo, n.to_string()),
            None => {
                let mut best = (f64::INFINITY, 0.0, 0.0);
                for i in -16..=16 {
                    for j in 0..72 {
                        let (la, lo) = (i as f64 * 5.0, j as f64 * 5.0 - 180.0);
                        let sc = score(la, lo);
                        if sc < best.0 {
                            best = (sc, la, lo);
                        }
                    }
                }
                (best.1, best.2, format!("{:.1}°, {:.1}°", best.1, best.2))
            }
        };
        let name = b.name.clone();
        let mut vessel = new_vessel(id);
        vessel.place_on_surface(&self.universe.systems[0], id, lat.to_radians(), lon.to_radians(), t);
        self.reset_craft(vessel);
        self.camera_toward_sun();
        self.status = Some(format!("{name}: {site}"));
    }

    fn input(&mut self) {
        if is_key_pressed(KeyCode::Period) {
            self.warp_idx = (self.warp_idx + 1).min(WARPS.len() - 1);
        }
        if is_key_pressed(KeyCode::Comma) {
            self.warp_idx = self.warp_idx.saturating_sub(1);
        }
        if is_key_pressed(KeyCode::T) {
            self.sas = !self.sas;
        }
        if is_key_pressed(KeyCode::G) {
            self.sas = true;
            self.sas_mode = self.sas_mode.next();
        }
        if is_key_pressed(KeyCode::H) {
            self.show_help = !self.show_help;
        }
        if is_key_pressed(KeyCode::RightBracket) {
            self.target_idx = (self.target_idx + 1) % self.targets.len();
        }
        if is_key_pressed(KeyCode::LeftBracket) {
            self.target_idx = (self.target_idx + self.targets.len() - 1) % self.targets.len();
        }
        if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
            self.teleport_orbit(self.targets[self.target_idx], None, 28.0);
        }
        if is_key_pressed(KeyCode::L) {
            self.teleport_landed(self.targets[self.target_idx]);
        }
        if is_key_pressed(KeyCode::M) {
            self.map_mode = !self.map_mode;
            if self.map_mode {
                self.map_cam.focus = Focus::Ship;
                self.map_cam.dist = self.vessel().body.position.length() * 3.5;
            }
        }
        if self.map_mode && is_key_pressed(KeyCode::Tab) {
            // ship → each planet/moon → the Sun → ship
            let n = self.sys().bodies.len();
            self.map_cam.focus = match self.map_cam.focus {
                Focus::Ship => Focus::Body(BodyId(1)),
                Focus::Body(StarSystem::ROOT) => Focus::Ship,
                Focus::Body(BodyId(i)) if i + 1 < n => Focus::Body(BodyId(i + 1)),
                Focus::Body(_) => Focus::Body(StarSystem::ROOT),
            };
            self.map_cam.dist = match self.map_cam.focus {
                Focus::Body(StarSystem::ROOT) => 4.0 * AU,
                Focus::Body(id) => self.sys().body(id).radius * 8.0,
                Focus::Ship => self.vessel().body.position.length() * 3.5,
            };
        }

        // camera: right-drag orbits, wheel zooms
        let m = vec2(mouse_position().0, mouse_position().1);
        if is_mouse_button_down(MouseButton::Right) {
            let d = m - self.last_mouse;
            let (yaw, pitch) = if self.map_mode { (&mut self.map_cam.yaw, &mut self.map_cam.pitch) } else { (&mut self.cam_yaw, &mut self.cam_pitch) };
            *yaw -= d.x as f64 * 0.3;
            *pitch = (*pitch + d.y as f64 * 0.3).clamp(-89.0, 89.0);
        }
        self.last_mouse = m;
        let wheel = mouse_wheel().1;
        if wheel != 0.0 {
            let k = if wheel > 0.0 { 0.85 } else { 1.0 / 0.85 };
            if self.map_mode {
                let min = match self.map_cam.focus {
                    Focus::Ship => 30.0,
                    Focus::Body(id) => self.sys().body(id).radius * 1.05,
                };
                self.map_cam.dist = (self.map_cam.dist * k).clamp(min, 2_000.0 * AU);
            } else {
                self.cam_dist = (self.cam_dist * k).clamp(12.0, 5_000.0);
            }
        }

        // throttle
        let dt = get_frame_time() as f64;
        if is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift) {
            self.throttle = (self.throttle + 0.6 * dt).min(1.0);
        }
        if is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl) {
            self.throttle = (self.throttle - 0.6 * dt).max(0.0);
        }
        if is_key_pressed(KeyCode::Z) {
            self.throttle = 1.0;
        }
        if is_key_pressed(KeyCode::X) {
            self.throttle = 0.0;
        }

        // attitude: player torque overrides SAS
        let key = |k| if is_key_down(k) { 1.0 } else { 0.0 };
        let cmd = DVec3::new(
            key(KeyCode::S) - key(KeyCode::W), // pitch
            key(KeyCode::E) - key(KeyCode::Q), // roll (about the nose axis)
            key(KeyCode::A) - key(KeyCode::D), // yaw
        );
        let (sas, mode, throttle) = (self.sas, self.sas_mode, self.throttle);
        let frame_omega = self.sys().body(self.vessel().frame).rotation.angular_velocity();
        let v = &mut self.universe.crafts[SHIP].vessel;
        v.set_throttle(throttle);
        let (p, vel) = (v.body.position, v.body.velocity);
        // low and slow: prograde is relative to the (rotating) surface
        let surface_vel = vel - frame_omega.cross(p);
        let ref_vel = if surface_vel.length() < 0.9 * vel.length() { surface_vel } else { vel };
        let h = p.cross(vel);
        v.attitude_hold = None;
        v.control_torque = DVec3::ZERO;
        if cmd.length() > 0.0 {
            v.control_torque = cmd * MAX_TORQUE;
        } else if sas {
            let target = match mode {
                SasMode::Stability => None,
                SasMode::Prograde => Some(ref_vel),
                SasMode::Retrograde => Some(-ref_vel),
                SasMode::Normal => Some(h),
                SasMode::AntiNormal => Some(-h),
                SasMode::RadialOut => Some(p),
                SasMode::RadialIn => Some(-p),
            };
            match target {
                Some(dir) if dir.length() > 1e-6 => v.attitude_hold = Some(dir.normalize()),
                _ => {
                    // stability: kill rotation (rate damping)
                    let q = v.body.orientation;
                    let w_local = q.conjugate().rotate(v.body.angular_velocity());
                    let t = v.body.props.inertia.mul_vec(-w_local) * 3.0;
                    let l = t.length();
                    v.control_torque = if l > MAX_TORQUE { t * (MAX_TORQUE / l) } else { t };
                }
            }
        }
    }

    /// Chase-camera position (relative to the ship's frame body) and view.
    fn chase_view(&self) -> (DVec3, View) {
        let v = self.vessel();
        let target = v.body.position;
        let up = target.normalize();
        let vel_h = v.body.velocity - up * v.body.velocity.dot(up);
        let fwd = if vel_h.length() > 1.0 {
            vel_h.normalize()
        } else {
            let axis = self.sys().body(v.frame).rotation.axis;
            let n = axis - up * axis.dot(up);
            if n.length() > 1e-6 { n.normalize() } else { up.any_orthonormal() }
        };
        let right = fwd.cross(up);
        let (y, p) = (self.cam_yaw.to_radians(), self.cam_pitch.to_radians());
        let dir = -fwd * (p.cos() * y.cos()) + right * (p.cos() * y.sin()) + up * p.sin();
        let mut cam = target + dir * self.cam_dist;
        // never under the ground: lift the camera above the terrain below it (5 m:
        // the drawn mesh between its vertices can sit a few metres above the
        // sampled height, and from 1.5 m a low camera looked up from inside it)
        let b = self.sys().body(v.frame);
        if b.crush_altitude.is_none() {
            let floor = b.radius + self.sys().surface_height_at(v.frame, cam, self.universe.time) + 5.0;
            if cam.length() < floor {
                cam = cam.normalize() * floor;
            }
        }
        (cam, View::looking(target - cam, up, 60f32.to_radians()))
    }

    fn map_view(&self) -> (DVec3, View) {
        let sys = self.sys();
        let v = self.vessel();
        let t = self.universe.time;
        let focus = match self.map_cam.focus {
            Focus::Ship => v.body.position,
            Focus::Body(id) => sys.state_relative(id, v.frame, t).0,
        };
        let (y, p) = (self.map_cam.yaw.to_radians(), self.map_cam.pitch.to_radians());
        let dir = DVec3::new(p.cos() * y.cos(), p.cos() * y.sin(), p.sin());
        let cam = focus + dir * self.map_cam.dist;
        (cam, View::looking(focus - cam, DVec3::Z, 50f32.to_radians()))
    }

    /// Sky colours, star visibility and daylight at the camera.
    fn sky(&self, cam: DVec3) -> render::Sky {
        let up = cam.normalize();
        let space = render::Sky { zenith: Color::new(0.0, 0.0, 0.003, 1.0), horizon: Color::new(0.0, 0.0, 0.003, 1.0), up, stars: 1.0, daylight: 0.0, glow: 0.0 };
        let sys = self.sys();
        let v = self.vessel();
        let b = sys.body(v.frame);
        let Some(atmo) = &b.atmosphere else { return space };
        let alt = cam.length() - b.radius;
        if alt > atmo.top_altitude {
            return space;
        }
        let p = atmo.sample(alt).pressure;
        let thick = 1.0 - (-p / 8_000.0).exp();
        let (bp, _) = sys.state_relative(StarSystem::ROOT, v.frame, self.universe.time);
        let sun_elev = up.dot((bp - cam).normalize());
        let day = smoothstep(-0.12, 0.12, sun_elev);
        let sunset = smoothstep(-0.12, 0.0, sun_elev) * smoothstep(0.3, 0.02, sun_elev);
        // the sky itself is drawn by the atmosphere pass: only dim the stars here
        let _ = sunset;
        let k = (thick * day) as f32;
        render::Sky { stars: (1.0 - (thick * day * 1.6).min(0.98)) as f32, daylight: k, ..space }
    }

    fn sun_occluded(&self, from: DVec3) -> bool {
        let sys = self.sys();
        let v = self.vessel();
        let pos = sys.positions_relative_to(v.frame, self.universe.time);
        let to_sun = pos[0] - from;
        let dir = to_sun.normalize();
        sys.bodies.iter().enumerate().skip(1).any(|(i, b)| {
            let c = pos[i] - from;
            let tc = c.dot(dir);
            tc > 0.0 && tc < to_sun.length() && (c - dir * tc).length() < b.radius
        })
    }

    fn telemetry(&self) -> hud::Telemetry {
        let u = &self.universe;
        let sys = self.sys();
        let c = &u.crafts[SHIP];
        let v = &c.vessel;
        let b = sys.body(v.frame);
        let t = u.time;
        let (p, vel) = (v.body.position, v.body.velocity);
        let el = OrbitalElements::from_state(b.mu, p, vel);
        let (lat, lon, alt) = sys.lat_lon_alt(v.frame, p, t);
        let ground = sys.surface_height_at(v.frame, p, t);
        let surface_vel = vel - sys.surface_velocity(v.frame, p);
        let up = p.normalize();
        let axis = b.rotation.axis;
        let h = p.cross(vel);
        let q = v.body.orientation;
        let (fwd, right, top) = (q.rotate(DVec3::Y), q.rotate(DVec3::X), q.rotate(DVec3::Z));
        let north = (axis - up * axis.dot(up)).normalize_or_zero();
        let east = north.cross(up);
        // Apollo heat shield: 4.69 m nose radius
        let atmo = b.atmosphere.as_ref().filter(|a| alt < a.top_altitude).map(|a| {
            let s = a.sample(alt);
            let r = aero::drag(&s, surface_vel, 1.2, 12.0, 4.69);
            (s.pressure, s.density, s.temperature, r.mach, r.dynamic_pressure, r.heat_flux)
        });
        let pressure = atmo.map_or(0.0, |a| a.0);
        let (thrust_vec, _) = v.thrust(pressure);
        let mass = v.mass();
        let g_local = b.mu / p.length_squared();
        let isp = v.parts[0].engine.map_or(1.0, |e| e.isp(pressure));
        let delta_v = isp * G0 * (mass / (mass - v.propellant())).ln();
        let period = (el.eccentricity < 1.0).then(|| el.period(b.mu));
        let sas = if self.sas { format!("{:?}", self.sas_mode).to_uppercase() } else { "OFF".to_string() };
        let status = if c.destroyed {
            Some("DESTROYED - press Enter (orbit) or L (landed) to teleport".to_string())
        } else if v.landed.is_some() {
            Some(format!("LANDED  {}", self.status.clone().unwrap_or_default()))
        } else {
            self.status.clone()
        };
        let radar = alt - ground;
        hud::Telemetry {
            date: hud::fmt_date(t.as_f64()),
            warp: WARPS[self.warp_idx],
            on_rails: WARPS[self.warp_idx] > u.max_physics_warp,
            body: b.name.clone(),
            altitude: alt,
            terrain_alt: (b.crush_altitude.is_none() && radar < 200_000.0).then_some(radar),
            lat: lat.to_degrees(),
            lon: lon.to_degrees(),
            orbital_speed: vel.length(),
            surface_speed: surface_vel.length(),
            vertical_speed: vel.dot(up),
            apoapsis: el.apoapsis() - b.radius,
            periapsis: el.periapsis() - b.radius,
            eccentricity: el.eccentricity,
            inclination: (h.dot(axis) / h.length()).clamp(-1.0, 1.0).acos().to_degrees(),
            period,
            atmo: atmo.map(|a| (a.0, a.1, a.2, a.3, a.4)),
            heat_flux: atmo.map_or(0.0, |a| a.5),
            throttle: self.throttle,
            thrust: thrust_vec.length(),
            twr: thrust_vec.length() / (mass * g_local),
            mass,
            propellant: v.propellant(),
            delta_v,
            sas,
            pitch: fwd.dot(up).clamp(-1.0, 1.0).asin().to_degrees(),
            roll: (-right.dot(up)).atan2(top.dot(up)).to_degrees(),
            heading: fwd.dot(east).atan2(fwd.dot(north)).to_degrees(),
            status,
            teleport_target: sys.body(self.targets[self.target_idx]).name.clone(),
            landed: v.landed.is_some(),
        }
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    gfx::init();
    let screenshot = std::env::var("VIEWER_SCREENSHOT").ok();
    let shot_frames = env_f64("VIEWER_FRAMES").unwrap_or(4.0) as u32;

    let dir = assets::asset_dir();
    let sys = match &dir {
        Some(d) => presets::sol_system_with_terrain(d),
        None => {
            eprintln!("assets/ not found: running without real elevation/imagery (run tools/fetch_assets.py)");
            presets::sol_system()
        }
    };
    let earth = sys.find("Earth").unwrap();
    let targets = presets::body_ids(&sys);
    let mut renderer = Renderer::new(&sys, dir.as_deref());
    let mut ship_model = ship::ShipModel::new();
    let orbit_lines = map::OrbitLines::new(&sys);

    let mut universe = Universe::new(vec![sys]);
    let id = universe.add_craft(Craft::new(new_vessel(earth), 0));
    universe.crafts[id].loaded = true;
    let mut app = App {
        universe,
        warp_idx: 0,
        sas: true,
        sas_mode: SasMode::Prograde,
        throttle: 0.0,
        cam_yaw: env_f64("VIEWER_CAM_YAW").unwrap_or(-35.0),
        cam_pitch: env_f64("VIEWER_CAM_PITCH").unwrap_or(22.0),
        cam_dist: env_f64("VIEWER_CAM_DIST").unwrap_or(32.0),
        map_mode: false,
        map_cam: MapCamera { focus: Focus::Ship, yaw: -60.0, pitch: 35.0, dist: 2.5e7 },
        predictor: Predictor::new(),
        show_help: std::env::var("VIEWER_NO_HELP").is_err(),
        last_mouse: vec2(mouse_position().0, mouse_position().1),
        target_idx: targets.iter().position(|&b| b == earth).unwrap_or(0),
        targets,
        status: None,
        menu: menu::Menu::new(0),
    };
    app.menu = menu::Menu::new(app.target_idx);
    let mut globes = globe::Globes::new(dir.as_deref());
    let earth_terrain = app.universe.systems[0].body(earth).terrain.clone();
    let mut scatter = scatter::Scatter::new();
    let mut atmos = atmo::Atmospheres::new(earth_terrain.as_deref(), dir.as_deref());
    // which Earth dataset tools/earthdata built (a pyramid without a marker is a --full one)
    let earth_quality = dir.as_ref().filter(|d| d.join("earth/pyramid.txt").exists()).map(|d| {
        std::fs::read_to_string(d.join("earth/quality.txt")).map_or("full".to_string(), |s| s.trim().to_string())
    });
    // Apollo 11 parking orbit: 185 km, 32.5°
    app.teleport_orbit(earth, Some(185_000.0), 32.5);

    if let Ok(name) = std::env::var("VIEWER_TARGET")
        && let Some(id) = app.sys().find(&name) {
            app.target_idx = app.targets.iter().position(|&b| b == id).unwrap_or(0);
            if std::env::var("VIEWER_LANDED").is_ok() {
                app.teleport_landed(id);
            } else {
                app.teleport_orbit(id, env_f64("VIEWER_ALT"), env_f64("VIEWER_INC").unwrap_or(28.0));
            }
        }
    if let Some(th) = env_f64("VIEWER_THROTTLE") {
        app.throttle = th;
        app.universe.crafts[SHIP].vessel.set_throttle(th);
    }
    if let Some(adv) = env_f64("VIEWER_ADVANCE") {
        app.universe.warp = 1_000.0;
        app.universe.advance(adv / 1_000.0);
        app.universe.warp = 1.0;
    }
    if std::env::var("VIEWER_MAP").is_ok() {
        app.map_mode = true;
        app.map_cam.dist = app.vessel().body.position.length() * 3.5;
        if let Some(id) = std::env::var("VIEWER_FOCUS").ok().and_then(|n| app.sys().find(&n)) {
            app.map_cam.focus = Focus::Body(id);
            app.map_cam.dist = app.sys().body(id).radius * 8.0;
        }
        app.map_cam.dist = env_f64("VIEWER_MAP_DIST").unwrap_or(app.map_cam.dist);
        app.map_cam.yaw = env_f64("VIEWER_MAP_YAW").unwrap_or(app.map_cam.yaw);
        app.map_cam.pitch = env_f64("VIEWER_MAP_PITCH").unwrap_or(app.map_cam.pitch);
    }

    app.menu.open = std::env::var("VIEWER_MENU").is_ok();
    let mut frame = 0u32;
    let mut gfx_open = std::env::var("VIEWER_GFX_PANEL").is_ok();
    loop {
        if is_key_pressed(KeyCode::Escape) {
            app.menu.open = !app.menu.open;
        }
        if !app.menu.open {
            app.input();
        }
        app.universe.warp = WARPS[app.warp_idx];
        if !app.menu.open && (screenshot.is_none() || std::env::var("VIEWER_STEP").is_ok()) {
            app.universe.advance(get_frame_time().min(0.1) as f64);
        }
        if app.universe.crafts[SHIP].destroyed {
            app.warp_idx = 0;
        }

        let t = app.universe.time;
        let (frame_body, ship_pos) = (app.vessel().frame, app.vessel().body.position);
        if app.map_mode {
            let v = app.vessel();
            let (state, mass) = (v.orbital_state(), v.mass());
            app.predictor.poll(&app.universe.systems[0], state, mass, t, get_time());
        }

        let (cam, view) = if app.map_mode { app.map_view() } else { app.chase_view() };
        let mut sky = app.sky(cam);
        if app.map_mode {
            sky = render::Sky { zenith: Color::new(0.0, 0.0, 0.003, 1.0), horizon: Color::new(0.0, 0.0, 0.003, 1.0), up: cam.normalize(), stars: 0.8, daylight: 0.0, glow: 0.0 };
        }
        let daylight = sky.daylight;
        let info = renderer.draw_scaled(&app.universe.systems[0], frame_body, cam, t, &view, &sky, &mut atmos);

        // pass B: true scale (LOD globe of the nearest solid body + the ship)
        Renderer::clear_depth();
        globes.release_except(info.globe);
        // (globe body, its centre relative to the camera, its orientation) for the ground scatter
        let mut cloud_sun = 1.0f32;
        let mut ground_ctx = None;
        if let Some(gid) = info.globe {
            let sys = &app.universe.systems[0];
            let pos = sys.positions_relative_to(frame_body, t);
            let rel = pos[gid.0] - cam;
            let sun = (pos[0] - pos[gid.0]).normalize();
            let b = sys.body(gid);
            // only another body can eclipse the globe; its own night side is shading
            let eclipse = sys.bodies.iter().enumerate().skip(1).any(|(i, ob)| {
                i != gid.0 && {
                    let c = pos[i] - pos[gid.0];
                    let tc = c.dot(sun);
                    tc > 0.0 && (c - sun * tc).length() < ob.radius && tc < (pos[0] - pos[gid.0]).length()
                }
            });
            let vis = if eclipse { 0.15 } else { 1.0 };
            let rot = b.rotation.orientation(t);
            ground_ctx = Some((gid, rel, rot));
            let sun_ang = sys.body(StarSystem::ROOT).radius / (pos[0] - pos[gid.0]).length();
            let mut af = if app.map_mode { None } else { atmos.frame(gid, b, -rel, rot, sun, vis, sun_ang, t.as_f64(), &view) };
            if let Some(f) = af.as_mut() {
                atmos.clouds(gid, f, &view);
                // the clouds' shadow where the camera is, for the ship and the ground scatter
                // (the ground itself is shadowed per pixel by the globe shader)
                cloud_sun = atmos.probe_shadow(f);
            }
            if let Some(f) = &af {
                // sky first (rays that hit the ground are the globe's), then the ground through the air
                atmos.draw(f, &view, true, None);
            }
            // the ship's shadow on the ground: hull and engine bell as two capsules
            globes.shadow = [[0.0; 4]; 4];
            if !app.map_mode && !app.universe.crafts[SHIP].destroyed {
                let v = app.vessel();
                let o = v.body.point_to_world(DVec3::ZERO) - cam;
                let pt = |y: f64, r: f64| {
                    let p = o + v.body.orientation.rotate(DVec3::new(0.0, y, 0.0));
                    [p.x as f32, p.y as f32, p.z as f32, r as f32]
                };
                let top = ship::SM_LENGTH * 0.5;
                globes.shadow = [pt(-top + 0.3, ship::SM_RADIUS - 0.05), pt(top + ship::CM_HEIGHT * 0.45, 0.0), pt(-top - 0.6, 0.95), pt(-top - 2.6, 0.0)];
            }
            globes.draw(gid, b, rel, rot, sun, vis, &view, af.as_ref());
        }
        set_camera(&Renderer::true_scale_camera(&view));
        if !app.universe.crafts[SHIP].destroyed {
            let (sun_pos, _) = app.sys().state_relative(StarSystem::ROOT, frame_body, t);
            let sun_dir = (sun_pos - ship_pos).normalize();
            let lit = if app.sun_occluded(ship_pos) { 0.0 } else { 1.0 };
            // sunlight through the air (reddens at sunset), and blue sky light
            let fb = app.sys().body(frame_body);
            let (sun_col, sky_col) = match atmo::AtmoParams::of(fb) {
                Some(p) => {
                    let r = ship_pos.length() / 1000.0;
                    let tr = p.transmittance(r.max(p.ground as f64), ship_pos.normalize().dot(sun_dir));
                    let b = p.rayleigh[2].max(1e-9);
                    let sky = p.rayleigh.map(|c| c / b * 0.22 * daylight);
                    (tr.map(|v| v as f32 * 1.1), sky)
                }
                None => ([1.0; 3], [0.0; 3]),
            };
            let sun_light = vec3(sun_col[0], sun_col[1], sun_col[2]) * lit * cloud_sun;
            // (in the planet's shadow only starlight and airglow are left: the hull is
            // a dark silhouette in a night photo, not lit grey)
            let ambient = vec3(0.035, 0.037, 0.045) * (0.12 + 0.88 * lit) + vec3(sky_col[0], sky_col[1], sky_col[2]);
            // planet-shine: sunlight reflected by the planet below. Irradiance from a
            // Lambertian sphere ~ albedo × (1 − cos θ) for angular radius θ, times the
            // lit fraction of the disc we see (phase); coloured like the planet seen
            // from space (Earth: oceans + clouds, blue-white).
            let b = app.sys().body(frame_body);
            let down = -ship_pos.normalize();
            let sin_t = (b.radius / ship_pos.length()).min(1.0);
            let cap = 1.0 - (1.0 - sin_t * sin_t).sqrt();
            let phase = (0.5 + 0.6 * (-down).dot(sun_pos.normalize())).clamp(0.0, 1.0);
            let (albedo, tint) = if b.name == "Earth" {
                (0.30, [0.78f32, 0.87, 1.0])
            } else {
                let c = b.atmosphere.as_ref().map_or(b.color, |a| a.color);
                (0.25, [c[0], c[1], c[2]])
            };
            let k = (albedo * cap * phase * 1.1) as f32;
            let shine = vec3(tint[0] * k, tint[1] * k, tint[2] * k);
            let pressure = fb.atmosphere.as_ref().map_or(0.0, |a| {
                let alt = ship_pos.length() - fb.radius;
                if alt > a.top_altitude { 0.0 } else { a.sample(alt.max(0.0)).pressure }
            });
            // the ground under the ship (camera-relative plane), so the exhaust stops at it
            let ground = (fb.crush_altitude.is_none()).then(|| {
                let up = ship_pos.normalize();
                let h = fb.radius + app.sys().surface_height_at(frame_body, ship_pos, t);
                (up, up.dot(up * h - cam))
            });
            // grass, shrubs, trees and rocks around the camera
            if let Some((gid, rel, rot)) = ground_ctx.filter(|_| !app.map_mode) {
                let gb = app.sys().body(gid);
                let inv = rot.conjugate();
                let ship_bf = (gid == frame_body).then(|| inv.rotate(ship_pos));
                let exposure = atmo::AtmoParams::of(gb).map(|p| p.exposure * atmos.exp_scale);
                scatter.draw(gb, inv.rotate(-rel), rel, rot, ship_bf, sun_dir, sun_light, ambient, exposure);
                // (macroquad batches the scatter: flush it now, so it lands before the
                // ship, which then paints over any of its cast-shadow quads)
                unsafe { get_internal_gl() }.flush();
            }
            // the camera's exposure (night, metering) applies to the hull too
            let xk = if ground_ctx.is_some() { atmos.exp_scale } else { 1.0 };
            ship_model.draw(app.vessel(), cam, sun_dir, sun_light * xk, ambient * xk, (down, shine * xk), pressure, ground);
        }
        set_default_camera();

        if app.map_mode {
            let v = app.vessel();
            let ship_info = map::ShipInfo { frame: v.frame, position: v.body.position, velocity: v.body.velocity };
            map::draw_overlay(&app.universe.systems[0], frame_body, cam, &view, t, &orbit_lines, &ship_info, app.predictor.latest.as_ref(), app.map_cam.focus);
        }
        hud::draw_panel(&app.telemetry(), app.map_mode);
        if app.show_help {
            hud::draw_help();
        }
        if !renderer.have_real_data {
            draw_text("assets/ missing - run: python3 tools/fetch_assets.py", 14.0, screen_height() - 30.0, 18.0, ORANGE);
        }
        if info.globe.is_some_and(|g| app.sys().body(g).name == "Earth") {
            let note = match earth_quality.as_deref() {
                Some("full") => "Imagery: Sentinel-2 cloudless - s2maps.eu by EOX (modified Copernicus Sentinel data 2016/17) | Elevation: NOAA ETOPO 2022",
                Some(_) => "Imagery: Sentinel-2 cloudless - s2maps.eu by EOX (modified Copernicus Sentinel data 2016/17) | Elevation: Terrain Tiles on AWS (Mapzen)",
                None => "Low-res Earth: run  cargo run --release -p earthdata  for better imagery",
            };
            let w = measure_text(note, None, 14, 1.0).width;
            draw_text(note, screen_width() - w - 10.0, screen_height() - 8.0, 14.0, Color::new(1.0, 1.0, 1.0, 0.45));
        }

        // Esc menu
        let names: Vec<String> = app.targets.iter().map(|&id| app.sys().body(id).name.clone()).collect();
        let solid: Vec<bool> = app.targets.iter().map(|&id| app.sys().body(id).crush_altitude.is_none()).collect();
        let ids = app.targets.clone();
        let suggest: Vec<f64> = ids.iter().map(|&id| safe_orbit_altitude(app.sys(), id)).collect();
        match app.menu.draw(&names, &ids, &solid, |i| suggest[i]) {
            menu::MenuAction::Orbit { body, altitude, inclination } => {
                app.target_idx = ids.iter().position(|&b| b == body).unwrap_or(0);
                app.teleport_orbit(body, Some(altitude), inclination);
                app.menu.open = false;
            }
            menu::MenuAction::Land(body) => {
                app.target_idx = ids.iter().position(|&b| b == body).unwrap_or(0);
                app.teleport_landed(body);
                app.menu.open = false;
            }
            menu::MenuAction::Resume => app.menu.open = false,
            menu::MenuAction::Quit => break,
            menu::MenuAction::None => {}
        }
        draw_text(format!("{} fps", get_fps()), screen_width() - 70.0, 20.0, 16.0, Color::new(1.0, 1.0, 1.0, 0.35));
        // graphics settings (kept out of automated screenshots unless asked for)
        if screenshot.is_none() || gfx_open {
            menu::graphics_panel(&mut gfx_open);
        }

        frame += 1;
        if let Some(path) = &screenshot {
            let waiting = app.map_mode && app.predictor.latest.is_none() && frame < 3_000;
            // VIEWER_SHOT_SEQ=n also saves the n frames before the last (out_1.png ...) to look for flicker
            let seq = env_f64("VIEWER_SHOT_SEQ").unwrap_or(0.0) as u32;
            if seq > 0 && !waiting && frame + seq >= shot_frames && frame < shot_frames {
                opaque_screen().export_png(&path.replace(".png", &format!("_{}.png", shot_frames - frame)));
            }
            if frame >= shot_frames && !waiting {
                opaque_screen().export_png(path);
                break;
            }
            if waiting {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        next_frame().await;
    }
}
