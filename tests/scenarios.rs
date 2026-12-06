//! End-to-end scenarios that demonstrate the fixes over KSP-style physics.

use space_physics::constants::{AU, C, G0, LIGHT_YEAR, SECONDS_PER_DAY, SECONDS_PER_YEAR};
use space_physics::frames::GalacticPos;
use space_physics::math::{DQuat, DVec3};
use space_physics::presets;
use space_physics::relativity::{FlipAndBurn, InterstellarState};
use space_physics::system::StarSystem;
use space_physics::trajectory::{NoThrust, OrbitalState, Propagator};
use space_physics::universe::{Craft, CraftLocation, Universe, UniverseEvent};
use space_physics::vessel::{Part, Vessel};
use space_physics::UniversalTime;

fn probe(frame: space_physics::system::BodyId, pos: DVec3, vel: DVec3) -> Vessel {
    let mut p = Part::new("Probe", None, DVec3::ZERO, 500.0, 0.5, 1.0);
    p.propellant = 0.0;
    Vessel::new("Probe", vec![p], frame, pos, vel, DQuat::IDENTITY)
}

/// Patched conics cannot represent Lagrange points. With N-body gravity a probe
/// placed at Earth–Moon L4 stays in its neighbourhood.
#[test]
fn earth_moon_l4_is_stable() {
    let sys = presets::sol_system();
    let earth = sys.find("Earth").unwrap();
    let moon = sys.find("Moon").unwrap();
    let t0 = UniversalTime::EPOCH;
    let (rm, vm) = sys.state_relative(moon, earth, t0);
    let h = rm.cross(vm).normalize();
    let rot = DQuat::from_axis_angle(h, 60f64.to_radians());
    // L4 relative to Earth (ignoring the small barycentre offset is fine for a test)
    let s = OrbitalState { frame: earth, position: rot.rotate(rm), velocity: rot.rotate(vm) };

    let prop = Propagator::default();
    let days = 60.0;
    let r = prop.propagate(&sys, s, 500.0, t0, days * SECONDS_PER_DAY, &mut NoThrust, None).unwrap();
    let t1 = r.time;
    let st = r.state.rebased(&sys, earth, t1);
    let (rm1, vm1) = sys.state_relative(moon, earth, t1);
    let l4_now = DQuat::from_axis_angle(rm1.cross(vm1).normalize(), 60f64.to_radians()).rotate(rm1);
    let drift = (st.position - l4_now).length();
    println!("L4 drift after {days} days: {:.0} km", drift / 1000.0);
    assert!(drift < 0.25 * rm.length(), "drifted {drift} m");
}

/// Going in and out of time warp must not change the orbit. Loaded rigid-body
/// physics at 50 Hz and the adaptive propagator agree to within metres.
#[test]
fn warp_switching_does_not_change_orbit() {
    let make = || {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let mu = sys.body(earth).mu;
        let r = 6.371e6 + 400_000.0;
        let v = probe(earth, DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, (mu / r).sqrt(), 0.0));
        let mut u = Universe::new(vec![sys]);
        u.add_craft(Craft::new(v, 0));
        u
    };
    let duration: f64 = 600.0;

    let mut physics = make();
    physics.crafts[0].loaded = true;
    physics.warp = 1.0;
    for _ in 0..(duration / 0.02).round() as usize {
        physics.advance(0.02);
    }

    let mut warped = make();
    warped.warp = 1000.0;
    warped.advance(duration / 1000.0);

    let a = physics.crafts[0].vessel.body.position;
    let start = DVec3::new(6.371e6 + 400_000.0, 0.0, 0.0);
    println!("moved {:.0} km; physics pos {:?}", (a - start).length() / 1000.0, a);
    let b = warped.crafts[0].vessel.body.position;
    let dt = physics.time.seconds_since(warped.time);
    println!("physics vs warp after {duration}s: {:.6} m (time diff {dt:e})", (a - b).length());
    assert!(dt.abs() < 1e-6);
    assert!((a - b).length() < 5.0, "{} m", (a - b).length());
}

/// Bit-for-bit determinism: same inputs, same outputs (needed for replays,
/// multiplayer lockstep, and save/load without drift).
#[test]
fn deterministic() {
    let run = || {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let s = OrbitalState { frame: earth, position: DVec3::new(4.2e7, 1.0e6, 0.0), velocity: DVec3::new(-100.0, 3070.0, 50.0) };
        Propagator::default()
            .propagate(&sys, s, 100.0, UniversalTime::EPOCH, 30.0 * SECONDS_PER_DAY, &mut NoThrust, None)
            .unwrap()
            .state
    };
    assert_eq!(run(), run());
}

/// Fly a 1 g torch ship from the edge of Sol to Proxima Centauri.
/// Ship clock should read ~3.5 years; galactic calendar ~6 years.
#[test]
fn relativistic_trip_to_proxima() {
    let sol = presets::sol_system();
    let proxima = presets::proxima_system();
    let mut u = Universe::new(vec![sol, proxima]);

    let mut part = Part::new("Torch ship", None, DVec3::ZERO, 10_000.0, 3.0, 20.0);
    part.propellant = 1.0e6;
    let v = Vessel::new("Torch", vec![part], StarSystem::ROOT, DVec3::ZERO, DVec3::ZERO, DQuat::IDENTITY);
    let dry = v.dry_mass();

    let target = u.system_position(1, UniversalTime::EPOCH);
    let dir = target.sub(GalacticPos::ORIGIN).normalize();
    let start = GalacticPos::ORIGIN.offset_by(dir * (2_100.0 * AU));
    let mut craft = Craft::new(v, 0);
    craft.location = CraftLocation::Interstellar(InterstellarState {
        position: start,
        proper_velocity: DVec3::ZERO,
        proper_time: 0.0,
        mass: 1.0e6 + dry,
    });
    craft.interstellar_autopilot = Some(Box::new(FlipAndBurn { target, accel: G0, exhaust_velocity: C, dry_mass: dry }));
    u.add_craft(craft);

    u.warp = 1.0e7;
    let mut arrived = false;
    for _ in 0..2000 {
        u.advance(1.0);
        if u.events.iter().any(|e| matches!(e, UniverseEvent::EnteredSystem { system: 1, .. })) {
            arrived = true;
            break;
        }
    }
    assert!(arrived, "never arrived");
    let years = u.time.as_f64() / SECONDS_PER_YEAR;
    let ship_years = u.crafts[0].proper_time / SECONDS_PER_YEAR;
    let dist_ly = target.sub(start).length() / LIGHT_YEAR;
    println!("trip of {dist_ly:.2} ly: galactic {years:.2} yr, ship clock {ship_years:.2} yr, propellant left {:.0} t", u.crafts[0].vessel.propellant() / 1000.0);
    assert!(ship_years < years);
    assert!(years > dist_ly, "faster than light?!");
    assert!((3.0..4.2).contains(&ship_years), "ship years {ship_years}");
}

/// A craft that leaves the system boundary becomes interstellar seamlessly.
#[test]
fn leaving_the_system_hands_off_to_interstellar() {
    let sol = presets::sol_system();
    let v = probe(StarSystem::ROOT, DVec3::new(1_999.9 * AU, 0.0, 0.0), DVec3::new(0.01 * C, 0.0, 0.0));
    let mut u = Universe::new(vec![sol]);
    u.add_craft(Craft::new(v, 0));
    u.warp = 1.0e6;
    u.advance(1.0);
    assert!(u.events.iter().any(|e| matches!(e, UniverseEvent::LeftSystem { .. })));
    match &u.crafts[0].location {
        CraftLocation::Interstellar(s) => {
            let d = s.position.sub(GalacticPos::ORIGIN).length() / AU;
            // 1e6 s at 0.01 c = 20 AU travelled in total
            assert!((d - 2019.94).abs() < 0.05, "{d}");
        }
        _ => panic!("should be interstellar"),
    }
}
