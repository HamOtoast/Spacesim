//! Cockpit viewer for space_physics.
//!
//! Run: cargo run --release -p viewer
//!
//! Screenshot mode (for testing without a display):
//!   VIEWER_SCREENSHOT=out.png [VIEWER_FRAMES=5] [VIEWER_YAW=deg] [VIEWER_PITCH=deg]
//!   [VIEWER_ADVANCE=seconds]  [VIEWER_NO_HELP=1]

mod cockpit;
mod scene;
mod textures;

use macroquad::prelude::*;
use space_physics::math::{DQuat, DVec3};
use space_physics::orbit::OrbitalElements;
use space_physics::presets;
use space_physics::system::StarSystem;
use space_physics::universe::{Craft, Universe};
use space_physics::vessel::{Part, Vessel};
use space_physics::UniversalTime;

const WARPS: [f64; 10] = [1.0, 2.0, 3.0, 4.0, 10.0, 50.0, 100.0, 1_000.0, 10_000.0, 100_000.0];
const MAX_TORQUE: f64 = 1_200.0; // N·m from reaction wheels

fn window_conf() -> macroquad::conf::Conf {
    macroquad::conf::Conf {
        miniquad_conf: macroquad::miniquad::conf::Conf {
            window_title: "space_physics — cockpit".into(),
            window_width: 1600,
            window_height: 900,
            sample_count: 4,
            window_resizable: true,
            ..Default::default()
        },
        draw_call_vertex_capacity: 70_000,
        draw_call_index_capacity: 300_000,
        ..Default::default()
    }
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// Ship in a 420 km, 51.6° orbit, on the day side, nose prograde, roof facing away from Earth.
fn build_universe() -> Universe {
    let sys = presets::sol_system();
    let earth = sys.find("Earth").unwrap();
    let t0 = UniversalTime::EPOCH;
    let body = sys.body(earth);
    let r = body.radius + 420_000.0;
    let v = (body.mu / r).sqrt();
    let axis = body.rotation.axis;
    let (earth_pos, _) = sys.state_relative(earth, StarSystem::ROOT, t0);
    let sun_from_earth = -earth_pos.normalize();
    let s_eq = (sun_from_earth - axis * sun_from_earth.dot(axis)).normalize();
    let e1 = DQuat::from_axis_angle(axis, -0.9).rotate(s_eq);
    let h = DQuat::from_axis_angle(e1, 51.6f64.to_radians()).rotate(axis);
    let fwd = h.cross(e1).normalize();
    let pos = e1 * r;
    let vel = fwd * v;

    // orientation: nose 25° below the prograde horizon (Earth in the window), roof away from Earth
    let right = fwd.cross(e1);
    let nose = DQuat::from_axis_angle(right, -25f64.to_radians()).rotate(fwd);
    let roof = DQuat::from_axis_angle(right, -25f64.to_radians()).rotate(e1);
    let q1 = DQuat::from_rotation_arc(DVec3::Y, nose);
    let z1 = q1.rotate(DVec3::Z);
    let roll = nose.dot(z1.cross(roof)).atan2(z1.dot(roof));
    let q = DQuat::from_axis_angle(nose, roll) * q1;

    let mut pod = Part::new("Command pod", None, DVec3::ZERO, 4_000.0, 1.5, 3.0);
    pod.drag_cd = 0.5;
    let mut vessel = Vessel::new("Odyssey", vec![pod], earth, pos, vel, q);
    // start already rotating with the local horizon (matches the HORIZON SAS mode)
    vessel.body.set_angular_velocity(pos.cross(vel) / pos.length_squared());
    let mut u = Universe::new(vec![sys]);
    let id = u.add_craft(Craft::new(vessel, 0));
    u.crafts[id].loaded = true;
    u
}

#[derive(Clone, Copy, PartialEq)]
enum SasMode {
    /// Hold attitude fixed relative to the stars (kill rotation).
    Stability,
    /// Hold attitude fixed relative to the local horizon: rotate once per orbit.
    Horizon,
}

struct App {
    universe: Universe,
    ship: usize,
    warp_idx: usize,
    head_yaw: f64,
    head_pitch: f64,
    fovy_deg: f32,
    sas: bool,
    sas_mode: SasMode,
    show_cockpit: bool,
    show_help: bool,
    last_mouse: Vec2,
}

impl App {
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
            self.sas_mode = if self.sas_mode == SasMode::Horizon { SasMode::Stability } else { SasMode::Horizon };
        }
        if is_key_pressed(KeyCode::F2) {
            self.show_cockpit = !self.show_cockpit;
        }
        if is_key_pressed(KeyCode::H) {
            self.show_help = !self.show_help;
        }
        if is_key_pressed(KeyCode::C) {
            self.head_yaw = 0.0;
            self.head_pitch = 0.0;
            self.fovy_deg = 70.0;
        }
        let m = vec2(mouse_position().0, mouse_position().1);
        if is_mouse_button_down(MouseButton::Right) {
            let d = m - self.last_mouse;
            let k = 0.12 * self.fovy_deg as f64 / 70.0;
            self.head_yaw = (self.head_yaw + d.x as f64 * k).clamp(-110.0, 110.0);
            self.head_pitch = (self.head_pitch - d.y as f64 * k).clamp(-70.0, 80.0);
        }
        self.last_mouse = m;
        let wheel = mouse_wheel().1;
        if wheel != 0.0 {
            self.fovy_deg = (self.fovy_deg * if wheel > 0.0 { 0.9 } else { 1.0 / 0.9 }).clamp(15.0, 100.0);
        }

        // ---- attitude control: reaction wheels + rate-damping SAS
        let warp = WARPS[self.warp_idx];
        let v = &mut self.universe.crafts[self.ship].vessel;
        let mut cmd = DVec3::ZERO;
        if warp <= self.universe.max_physics_warp {
            let key = |k| if is_key_down(k) { 1.0 } else { 0.0 };
            cmd.x = key(KeyCode::S) - key(KeyCode::W); // pitch (nose up = +X)
            cmd.z = key(KeyCode::A) - key(KeyCode::D); // yaw
            cmd.y = key(KeyCode::E) - key(KeyCode::Q); // roll
        }
        let q = v.body.orientation;
        let omega_local = q.conjugate().rotate(v.body.angular_velocity());
        let target_world = match self.sas_mode {
            SasMode::Stability => DVec3::ZERO,
            // orbital angular rate: (r × v) / |r|²
            SasMode::Horizon => v.body.position.cross(v.body.velocity) / v.body.position.length_squared(),
        };
        let target_local = q.conjugate().rotate(target_world);
        let damp = v.body.props.inertia.mul_vec(target_local - omega_local) * 3.0;
        let pick = |c: f64, d: f64| {
            if c != 0.0 {
                c * MAX_TORQUE
            } else if self.sas {
                d.clamp(-MAX_TORQUE, MAX_TORQUE)
            } else {
                0.0
            }
        };
        v.control_torque = DVec3::new(pick(cmd.x, damp.x), pick(cmd.y, damp.y), pick(cmd.z, damp.z));
    }

    fn view(&self) -> scene::View {
        let q = self.universe.crafts[self.ship].vessel.body.orientation;
        let (y, p) = (self.head_yaw.to_radians(), self.head_pitch.to_radians());
        let f = DVec3::new(y.sin() * p.cos(), y.cos() * p.cos(), p.sin());
        let u = DVec3::new(-y.sin() * p.sin(), -y.cos() * p.sin(), p.cos());
        let forward = q.rotate(f);
        let up = q.rotate(u);
        scene::View { forward, up, right: forward.cross(up), fovy: self.fovy_deg.to_radians() }
    }

    fn readout(&self, in_shadow: bool) -> cockpit::Readout {
        let u = &self.universe;
        let c = &u.crafts[self.ship];
        let v = &c.vessel;
        let sys = &u.systems[0];
        let body = sys.body(v.frame);
        let (pos, vel) = (v.body.position, v.body.velocity);
        let el = OrbitalElements::from_state(body.mu, pos, vel);
        let h = pos.cross(vel);
        let axis = body.rotation.axis;
        let up = pos.normalize();
        let q = v.body.orientation;
        let (fwd, right, top) = (q.rotate(DVec3::Y), q.rotate(DVec3::X), q.rotate(DVec3::Z));
        let north = (axis - up * axis.dot(up)).normalize_or_zero();
        let east = north.cross(up);
        let period = el.period(body.mu);
        let time_to_ap = if el.eccentricity < 1.0 && el.eccentricity > 1e-4 {
            let e = el.eccentricity;
            let ea = 2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * (el.true_anomaly / 2.0).tan()).atan();
            let m = ea - e * ea.sin();
            let n = std::f64::consts::TAU / period;
            Some((std::f64::consts::PI - m).rem_euclid(std::f64::consts::TAU) / n)
        } else {
            None
        };
        cockpit::Readout {
            body_name: body.name.clone(),
            altitude: pos.length() - body.radius,
            orbital_speed: vel.length(),
            surface_speed: (vel - sys.surface_velocity(v.frame, pos)).length(),
            apoapsis: el.apoapsis() - body.radius,
            periapsis: el.periapsis() - body.radius,
            inclination_deg: (h.dot(axis) / h.length()).clamp(-1.0, 1.0).acos().to_degrees(),
            period,
            time_to_ap,
            pitch_deg: fwd.dot(up).clamp(-1.0, 1.0).asin().to_degrees(),
            roll_deg: (-right.dot(up)).atan2(top.dot(up)).to_degrees(),
            heading_deg: fwd.dot(east).atan2(fwd.dot(north)).to_degrees(),
            ut: u.time.as_f64(),
            warp: WARPS[self.warp_idx],
            on_rails: WARPS[self.warp_idx] > u.max_physics_warp,
            sas: if !self.sas { "OFF" } else if self.sas_mode == SasMode::Horizon { "HORIZON" } else { "STABILITY" },
            in_shadow,
            rotation_rate_dps: v.body.angular_velocity().length().to_degrees(),
            ship_clock_lag: u.time.as_f64() - c.proper_time,
        }
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let screenshot = std::env::var("VIEWER_SCREENSHOT").ok();
    let shot_frames = env_f64("VIEWER_FRAMES").unwrap_or(5.0) as u32;

    let mut universe = build_universe();
    if let Some(adv) = env_f64("VIEWER_ADVANCE") {
        universe.warp = 1_000.0;
        universe.advance(adv / 1_000.0);
        universe.warp = 1.0;
    }
    let mut scene = scene::Scene::new(&universe.systems[0]);
    let mut app = App {
        universe,
        ship: 0,
        warp_idx: 0,
        head_yaw: env_f64("VIEWER_YAW").unwrap_or(0.0),
        head_pitch: env_f64("VIEWER_PITCH").unwrap_or(0.0),
        fovy_deg: 70.0,
        sas: true,
        sas_mode: SasMode::Horizon,
        show_cockpit: true,
        show_help: std::env::var("VIEWER_NO_HELP").is_err(),
        last_mouse: vec2(mouse_position().0, mouse_position().1),
    };

    let mut frame = 0u32;
    loop {
        if is_key_pressed(KeyCode::Escape) {
            break;
        }
        app.input();
        app.universe.warp = WARPS[app.warp_idx];
        app.universe.advance(get_frame_time().min(0.1) as f64);

        let view = app.view();
        let (frame_body, ship_pos, ship_vel, ship_fwd, t) = {
            let v = &app.universe.crafts[app.ship].vessel;
            (v.frame, v.body.position, v.body.velocity, v.body.orientation.rotate(DVec3::Y), app.universe.time)
        };
        let info = scene.draw(&app.universe.systems[0], frame_body, ship_pos, t, &view);

        // HUD markers projected into the window
        let pro = Color::new(0.85, 0.95, 0.2, 0.9);
        if let Some(p) = view.project(ship_vel) {
            scene::draw_marker_prograde(p, pro, false);
        }
        if let Some(p) = view.project(-ship_vel) {
            scene::draw_marker_prograde(p, pro, true);
        }
        if let Some(p) = view.project(ship_fwd) {
            if (p - vec2(screen_width(), screen_height()) * 0.5).length() > 2.0 {
                draw_circle_lines(p.x, p.y, 6.0, 1.5, Color::new(1.0, 0.6, 0.2, 0.9)); // nose when looking around
            } else {
                cockpit::draw_crosshair(Color::new(1.0, 0.6, 0.2, 0.8));
            }
        }

        if app.show_cockpit {
            cockpit::draw_frame();
            cockpit::draw_instruments(&app.readout(!info.sun_visible), &app.universe.crafts[app.ship].vessel.name);
        }
        if app.show_help {
            cockpit::draw_help((screen_height() / 50.0).max(11.0));
        }
        draw_text(&format!("{} fps", get_fps()), 8.0, screen_height() - 8.0, 16.0, Color::new(1.0, 1.0, 1.0, 0.35));

        frame += 1;
        if let Some(path) = &screenshot {
            if frame >= shot_frames {
                get_screen_data().export_png(path);
                break;
            }
        }
        next_frame().await;
    }
}
