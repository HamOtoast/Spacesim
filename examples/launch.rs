//! Full mission: launch from Cape Canaveral, gravity turn under SAS, stage,
//! coast to apoapsis at time warp, then circularize WITH ENGINES BURNING UNDER WARP.
//!
//! Run: cargo run --release --example launch

use space_physics::math::{DQuat, DVec3};
use space_physics::orbit::OrbitalElements;
use space_physics::presets;
use space_physics::universe::{Craft, Universe};
use space_physics::vessel::{Engine, Part, Vessel};

fn rocket() -> Vec<Part> {
    let mut e1 = Part::new("Booster engine", None, DVec3::new(0.0, 1.0, 0.0), 1500.0, 1.25, 2.0);
    e1.engine = Some(Engine { thrust_vacuum: 1.25e6, isp_vacuum: 320.0, isp_sea_level: 285.0, direction: DVec3::Y, throttle: 0.0, active: true });
    let mut t1 = Part::new("Booster tank", Some(0), DVec3::new(0.0, 9.0, 0.0), 3500.0, 1.25, 14.0);
    t1.propellant = 60_000.0;
    let mut dec = Part::new("Decoupler", Some(1), DVec3::new(0.0, 16.25, 0.0), 100.0, 1.25, 0.5);
    dec.decoupler = true;
    let mut e2 = Part::new("Upper engine", Some(2), DVec3::new(0.0, 17.0, 0.0), 400.0, 0.8, 1.0);
    e2.engine = Some(Engine { thrust_vacuum: 1.8e5, isp_vacuum: 345.0, isp_sea_level: 290.0, direction: DVec3::Y, throttle: 0.0, active: true });
    e2.attach_point = DVec3::new(0.0, 16.5, 0.0);
    let mut t2 = Part::new("Upper tank", Some(3), DVec3::new(0.0, 19.5, 0.0), 600.0, 1.25, 4.0);
    t2.propellant = 8_000.0;
    let cap = Part::new("Capsule", Some(4), DVec3::new(0.0, 22.5, 0.0), 1500.0, 1.25, 2.0);
    vec![e1, t1, dec, e2, t2, cap]
}

fn main() {
    let sys = presets::sol_system();
    let earth = sys.find("Earth").unwrap();
    let mu = sys.body(earth).mu;
    let radius = sys.body(earth).radius;
    let mut u = Universe::new(vec![sys]);

    let mut v = Vessel::new("Pathfinder", rocket(), earth, DVec3::ZERO, DVec3::ZERO, DQuat::IDENTITY);
    v.place_on_surface(&u.systems[0], earth, 28.5f64.to_radians(), -80.6f64.to_radians(), u.time);
    v.max_control_torque = 4.0e5;
    // only the booster fires at launch
    v.parts[3].engine.as_mut().unwrap().active = false;
    let id = u.add_craft(Craft::new(v, 0));
    u.crafts[id].loaded = true;
    u.crafts[id].vessel.set_throttle(1.0);

    let orbit = |u: &Universe| {
        let s = u.crafts[id].vessel.orbital_state().rebased(&u.systems[0], earth, u.time);
        OrbitalElements::from_state(mu, s.position, s.velocity)
    };
    let report = |u: &Universe, label: &str| {
        let c = &u.crafts[id];
        let sys = &u.systems[0];
        let (_, _, alt) = sys.lat_lon_alt(earth, c.vessel.body.position, u.time);
        let el = orbit(u);
        println!(
            "[{label:>12}] T+{:7.1}s alt {:7.1} km  v {:6.0} m/s  Ap {:7.1} km  Pe {:8.1} km  mass {:6.0} kg",
            u.time.as_f64(),
            alt / 1000.0,
            c.vessel.body.velocity.length(),
            (el.apoapsis() - radius) / 1000.0,
            (el.periapsis() - radius) / 1000.0,
            c.vessel.mass()
        );
    };
    let drain = |u: &mut Universe| {
        for e in u.events.drain(..) {
            println!("        event: {e:?}");
        }
    };

    // ---------------------------------------------------------------- ascent
    let mut staged = false;
    let mut step = 0;
    loop {
        // gravity-turn guidance: pitch from vertical toward east as we climb
        let c = &mut u.crafts[id];
        let pos = c.vessel.body.position;
        let up = pos.normalize();
        let north_pole = u.systems[0].body(earth).rotation.axis;
        let east = north_pole.cross(up).normalize();
        let alt = pos.length() - radius;
        let pitch = (((alt - 800.0) / 60_000.0).clamp(0.0, 1.0)).powf(0.55) * 85f64.to_radians();
        c.vessel.attitude_hold = Some(up * pitch.cos() + east * pitch.sin());

        // staging when the booster is dry
        if !staged && c.vessel.parts[1].propellant < 1.0 {
            let upper = c.vessel.split_at(3, 3_000.0);
            let spent = std::mem::replace(&mut c.vessel, upper);
            c.vessel.name = "Pathfinder".into();
            c.vessel.max_control_torque = 1.0e5;
            c.vessel.parts[0].engine.as_mut().unwrap().active = true;
            c.vessel.set_throttle(1.0);
            let mut debris = Craft::new(spent, 0);
            debris.vessel.name = "Booster".into();
            debris.loaded = true;
            u.add_craft(debris);
            staged = true;
            report(&u, "STAGING");
        }

        u.advance(0.02);
        drain(&mut u);
        step += 1;
        if step % 1500 == 0 {
            report(&u, "ascent");
        }
        let el = orbit(&u);
        if staged && el.apoapsis() - radius > 200_000.0 {
            u.crafts[id].vessel.set_throttle(0.0);
            report(&u, "MECO");
            break;
        }
        if u.crafts[id].destroyed || step > 50 * 600 {
            println!("ascent failed");
            return;
        }
    }

    // ------------------------------------------- coast to apoapsis at warp
    u.crafts[1].loaded = false; // booster falls on the propagator, at any warp
    u.warp = 50.0;
    loop {
        let s = u.crafts[id].vessel.orbital_state();
        if s.position.dot(s.velocity) <= 0.0 {
            break;
        }
        u.advance(0.05);
        drain(&mut u);
    }
    report(&u, "apoapsis");

    // ---------------------- circularize: burn prograde WHILE time-warping ×10
    {
        let c = &mut u.crafts[id];
        let s = c.vessel.orbital_state();
        let horizontal = (s.velocity - s.position.normalize() * s.velocity.dot(s.position.normalize())).normalize();
        c.vessel.body.orientation = DQuat::from_rotation_arc(DVec3::Y, horizontal);
        c.vessel.body.set_angular_velocity(DVec3::ZERO);
        c.vessel.set_throttle(1.0);
    }
    u.warp = 10.0;
    while (orbit(&u).periapsis() - radius) < 180_000.0 && u.crafts[id].vessel.propellant() > 0.0 {
        u.advance(0.02);
        drain(&mut u);
    }
    u.crafts[id].vessel.set_throttle(0.0);
    report(&u, "circularized");

    // ----------------------------------- a week at 100 000x: orbit stays put
    let pe0 = orbit(&u).periapsis();
    u.warp = 100_000.0;
    for _ in 0..60 {
        u.advance(0.1);
    }
    drain(&mut u);
    report(&u, "+1 week");
    println!("        periapsis change over a week of warp: {:.1} m (lunar/solar perturbations)", orbit(&u).periapsis() - pe0);
    println!("        spent booster crashed into the ocean: {}", u.crafts[1].destroyed);
    println!("        ship clock: {:.3} s behind UT (special-relativistic time dilation)", u.time.as_f64() - u.crafts[id].proper_time);
}
