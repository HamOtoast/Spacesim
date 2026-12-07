//! Sanity checks against well-known real-world values. Terrain checks are
//! skipped when `assets/` hasn't been populated (`python3 tools/fetch_assets.py`).

use space_physics::presets;
use std::path::Path;

fn assets() -> Option<&'static Path> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    p.join("earth.hmap").exists().then(|| Box::leak(p.into_boxed_path()) as &Path)
}

#[test]
fn real_elevations() {
    let Some(dir) = assets() else { return };
    let sys = presets::sol_system_with_terrain(dir);
    let h = |name: &str, lat: f64, lon: f64| {
        let b = sys.body(sys.find(name).unwrap());
        b.terrain.as_ref().unwrap().base_height(lat.to_radians(), lon.to_radians())
    };
    let everest = h("Earth", 27.988, 86.925);
    let ll = |lat: f64, lon: f64| {
        let (lat, lon) = (f64::to_radians(lat), f64::to_radians(lon));
        space_physics::DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
    };
    let earth_t = sys.body(sys.find("Earth").unwrap()).terrain.clone().unwrap();
    let trench = -earth_t.water_depth(ll(11.35, 142.2));
    let olympus = h("Mars", 18.65, 226.2);
    let hellas = h("Mars", -42.4, 70.5);
    let tycho_rim = h("Moon", -43.3, -11.2);
    println!("Everest {everest:.0} m, Mariana {trench:.0} m, Olympus {olympus:.0} m, Hellas {hellas:.0} m, Tycho {tycho_rim:.0} m");
    assert!(everest > 5_000.0, "{everest}");
    // the 500 m pyramid keeps ocean depth only down to 400 m (enough for shading)
    let pyramid = earth_t.pyramid().is_some();
    assert!(trench <= if pyramid { -399.0 } else { -7_000.0 }, "{trench}");
    if pyramid {
        // the fast build's 3.7 km grid averages the summit down
        let full = std::fs::read_to_string(dir.join("earth/quality.txt")).map_or(true, |q| q.trim() == "full");
        assert!(everest > if full { 8_000.0 } else { 5_500.0 }, "{everest}");
        // lakes keep their surface level: the Dead Sea is ~430 m below sea level
        let dead_sea = h("Earth", 31.5, 35.5);
        assert!(dead_sea < -350.0, "{dead_sea}");
    }
    assert!(olympus > 18_000.0, "{olympus}");
    assert!(hellas < -6_000.0, "{hellas}");
    // the ocean is the ground on Earth
    let earth = sys.body(sys.find("Earth").unwrap());
    let lat = 11.35f64.to_radians();
    let lon = 142.2f64.to_radians();
    let dir = space_physics::DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
    assert_eq!(earth.surface_height(dir), 0.0);
}

#[test]
fn real_atmospheres() {
    let sys = presets::sol_system();
    let atmo = |name: &str| sys.body(sys.find(name).unwrap()).atmosphere.clone().unwrap();
    // Venus: ~1 bar near 50 km (the famous Earth-like layer)
    let v50 = atmo("Venus").sample(50_000.0).pressure;
    assert!(v50 > 0.6e5 && v50 < 1.6e5, "{v50}");
    // Titan surface density ≈ 5.4 kg/m³
    let t0 = atmo("Titan").sample(0.0).density;
    assert!((t0 - 5.4).abs() < 0.5, "{t0}");
    // Mars surface density ≈ 0.015 kg/m³
    let m0 = atmo("Mars").sample(0.0).density;
    assert!((m0 - 0.015).abs() < 0.003, "{m0}");
    // Galileo probe: ~22 bar at −132 km
    let j = atmo("Jupiter").sample(-132_000.0).pressure;
    assert!(j > 12e5 && j < 35e5, "{j}");
    for b in &sys.bodies {
        if let Some(a) = &b.atmosphere {
            let s = a.sample(0.0);
            println!("{:>8}: p0 {:>10.3e} Pa  rho0 {:>9.3e}  T0 {:>6.1} K  c {:>6.1} m/s  top {:>5.0} km", b.name, s.pressure, s.density, s.temperature, s.speed_of_sound, a.top_altitude / 1e3);
        }
    }
}
