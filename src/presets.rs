//! Real-world star systems.
//!
//! Frame: ecliptic J2000 (+Z = ecliptic north, +X = vernal equinox), epoch
//! UT 0 = J2000.0.
//!
//! * Planets: JPL (Standish) mean Keplerian elements at J2000.
//! * Moons: JPL SSD mean elements, referred to the parent's equator.
//! * GM, radii and J2 from JPL/NASA fact sheets.
//! * Spin axes and prime meridians: IAU WGCCRE 2015 rotation models
//!   (secular terms only).
//! * Atmospheres: hydrostatic tables from measured temperature profiles
//!   (see [`atmospheres`]).
//! * Elevation: optional real DEMs, see [`sol_system_with_terrain`].

use crate::aero::{Atmosphere, ProfilePoint as P};
use crate::constants::AU;
use crate::frames::GalacticPos;
use crate::math::DVec3;
use crate::orbit::OrbitalElements;
use crate::system::{BodyId, CelestialBody, StarSystem};
use crate::terrain::{HeightMap, Terrain};
use crate::time::UniversalTime;
use std::path::Path;
use std::sync::Arc;

fn deg(x: f64) -> f64 {
    x.to_radians()
}

const KM: f64 = 1000.0;
/// GM in km³/s² → m³/s²
const GM: f64 = 1.0e9;

/// Elements from JPL-style (a [AU], e, i, Ω, ϖ, L) in degrees.
fn planet_elements(a_au: f64, e: f64, i: f64, lan: f64, long_peri: f64, mean_long: f64) -> OrbitalElements {
    OrbitalElements::from_mean_anomaly(a_au * AU, e, deg(i), deg(lan), deg(long_peri - lan), deg(mean_long - long_peri))
}

/// Satellite elements (a [km], e, i, Ω, ω, M) in degrees, in the parent's equator frame.
fn moon_elements(a_km: f64, e: f64, i: f64, node: f64, peri: f64, m: f64) -> OrbitalElements {
    OrbitalElements::from_mean_anomaly(a_km * KM, e, deg(i), deg(node), deg(peri), deg(m))
}

pub mod atmospheres {
    use super::*;

    const AIR: f64 = 0.028_964_4;
    const CO2: f64 = 0.043_45;

    fn g(gm_km3: f64, r_km: f64) -> f64 {
        gm_km3 * GM / (r_km * KM).powi(2)
    }

    fn pts(v: &[(f64, f64, f64)]) -> Vec<P> {
        v.iter().map(|&(h_km, t, m)| P(h_km * KM, t, m)).collect()
    }

    /// U.S. Standard Atmosphere 1976 to 86 km, then the thermosphere
    /// (exospheric T ≈ 1000 K, moderate solar activity) with the mean molar
    /// mass falling as O, He and H take over.
    pub fn earth() -> Atmosphere {
        Atmosphere::from_profile(101_325.0, 9.806_65, 6_371.0 * KM, 1.4, [0.35, 0.55, 1.0], &pts(&[
            (0.0, 288.15, AIR),
            (11.0, 216.65, AIR),
            (20.0, 216.65, AIR),
            (32.0, 228.65, AIR),
            (47.0, 270.65, AIR),
            (51.0, 270.65, AIR),
            (71.0, 214.65, AIR),
            (86.0, 186.87, AIR),
            (91.0, 186.87, 0.02890),
            (100.0, 195.0, 0.02840),
            (110.0, 240.0, 0.02760),
            (120.0, 360.0, 0.02660),
            (150.0, 634.0, 0.02440),
            (200.0, 854.0, 0.02130),
            (250.0, 941.0, 0.01960),
            (300.0, 976.0, 0.01780),
            (400.0, 995.0, 0.01600),
            (500.0, 999.0, 0.01420),
            (600.0, 1000.0, 0.01150),
            (800.0, 1000.0, 0.00700),
            (1000.0, 1000.0, 0.00400),
        ]))
    }

    /// Venus International Reference Atmosphere (VIRA), equatorial.
    pub fn venus() -> Atmosphere {
        Atmosphere::from_profile(9.2e6, g(324_858.59, 6_051.8), 6_051.8 * KM, 1.20, [1.0, 0.85, 0.55], &pts(&[
            (0.0, 735.3, CO2),
            (10.0, 658.2, CO2),
            (20.0, 580.7, CO2),
            (30.0, 496.9, CO2),
            (40.0, 417.6, CO2),
            (50.0, 350.5, CO2),
            (55.0, 302.3, CO2),
            (60.0, 262.8, CO2),
            (65.0, 243.2, CO2),
            (70.0, 229.8, CO2),
            (80.0, 197.1, CO2),
            (90.0, 169.4, CO2),
            (100.0, 175.4, CO2),
            (120.0, 200.0, 0.0400),
            (150.0, 260.0, 0.0300),
            (200.0, 280.0, 0.0180),
            (250.0, 285.0, 0.0160),
        ]))
    }

    /// Mars Climate Database / Viking-Pathfinder mean profile, 610 Pa datum.
    pub fn mars() -> Atmosphere {
        Atmosphere::from_profile(610.0, g(42_828.37, 3_389.5), 3_389.5 * KM, 1.29, [0.85, 0.55, 0.40], &pts(&[
            (0.0, 214.0, 0.04334),
            (10.0, 205.0, 0.04334),
            (20.0, 190.0, 0.04334),
            (30.0, 176.0, 0.04334),
            (40.0, 163.0, 0.04334),
            (60.0, 145.0, 0.04334),
            (80.0, 135.0, 0.04334),
            (100.0, 130.0, 0.04300),
            (120.0, 150.0, 0.04000),
            (150.0, 200.0, 0.03300),
            (200.0, 250.0, 0.02600),
        ]))
    }

    /// Huygens HASI profile.
    pub fn titan() -> Atmosphere {
        Atmosphere::from_profile(146_700.0, g(8_978.14, 2_574.73), 2_574.73 * KM, 1.4, [0.95, 0.65, 0.30], &pts(&[
            (0.0, 93.6, 0.0277),
            (10.0, 84.0, 0.0277),
            (20.0, 77.0, 0.0277),
            (44.0, 70.4, 0.0277),
            (60.0, 74.0, 0.0277),
            (100.0, 130.0, 0.0277),
            (200.0, 170.0, 0.0277),
            (300.0, 175.0, 0.0277),
            (500.0, 160.0, 0.0277),
            (800.0, 150.0, 0.0270),
            (1200.0, 150.0, 0.0260),
        ]))
    }

    /// Galileo probe (ASI) profile; altitude 0 = 1 bar.
    pub fn jupiter() -> Atmosphere {
        Atmosphere::from_profile(1.0e5, g(126_686_534.0, 69_911.0), 69_911.0 * KM, 1.43, [0.85, 0.75, 0.62], &pts(&[
            (-400.0, 980.0, 0.00230),
            (-132.0, 427.0, 0.00230),
            (-50.0, 260.0, 0.00230),
            (0.0, 165.0, 0.00230),
            (25.0, 125.0, 0.00230),
            (50.0, 111.0, 0.00230),
            (150.0, 160.0, 0.00230),
            (300.0, 170.0, 0.00225),
            (500.0, 200.0, 0.00220),
            (1000.0, 900.0, 0.00200),
        ]))
    }

    /// Cassini / Voyager radio occultation; altitude 0 = 1 bar.
    pub fn saturn() -> Atmosphere {
        Atmosphere::from_profile(1.0e5, g(37_931_187.0, 58_232.0), 58_232.0 * KM, 1.43, [0.90, 0.82, 0.62], &pts(&[
            (-400.0, 480.0, 0.00210),
            (-100.0, 220.0, 0.00210),
            (0.0, 134.0, 0.00210),
            (40.0, 95.0, 0.00210),
            (70.0, 84.0, 0.00210),
            (200.0, 140.0, 0.00210),
            (400.0, 150.0, 0.00205),
            (1000.0, 400.0, 0.00200),
        ]))
    }

    /// Voyager 2 radio occultation; altitude 0 = 1 bar.
    pub fn uranus() -> Atmosphere {
        Atmosphere::from_profile(1.0e5, g(5_793_939.0, 25_362.0), 25_362.0 * KM, 1.43, [0.60, 0.85, 0.92], &pts(&[
            (-300.0, 300.0, 0.00264),
            (-100.0, 145.0, 0.00264),
            (0.0, 76.0, 0.00264),
            (50.0, 53.0, 0.00264),
            (200.0, 100.0, 0.00264),
            (500.0, 300.0, 0.00250),
            (1000.0, 600.0, 0.00240),
        ]))
    }

    /// Voyager 2 radio occultation; altitude 0 = 1 bar.
    pub fn neptune() -> Atmosphere {
        Atmosphere::from_profile(1.0e5, g(6_836_529.0, 24_622.0), 24_622.0 * KM, 1.43, [0.35, 0.50, 1.0], &pts(&[
            (-300.0, 340.0, 0.00264),
            (-100.0, 160.0, 0.00264),
            (0.0, 72.0, 0.00264),
            (40.0, 55.0, 0.00264),
            (200.0, 150.0, 0.00264),
            (500.0, 400.0, 0.00250),
            (1000.0, 700.0, 0.00240),
        ]))
    }

    /// New Horizons REX occultation (2015).
    pub fn pluto() -> Atmosphere {
        Atmosphere::from_profile(1.0, g(869.6, 1_188.3), 1_188.3 * KM, 1.4, [0.55, 0.70, 1.0], &pts(&[
            (0.0, 38.0, 0.028),
            (10.0, 90.0, 0.028),
            (30.0, 110.0, 0.028),
            (100.0, 95.0, 0.028),
            (300.0, 75.0, 0.028),
            (600.0, 70.0, 0.028),
        ]))
    }

    /// Voyager 2 (1989).
    pub fn triton() -> Atmosphere {
        Atmosphere::from_profile(1.4, g(1_427.6, 1_353.4), 1_353.4 * KM, 1.4, [0.80, 0.85, 1.0], &pts(&[
            (0.0, 38.0, 0.028),
            (10.0, 45.0, 0.028),
            (50.0, 60.0, 0.028),
            (200.0, 90.0, 0.028),
            (800.0, 100.0, 0.028),
        ]))
    }
}

/// The real solar system with smooth (sphere) surfaces.
pub fn sol_system() -> StarSystem {
    build_sol(&|_, _| None)
}

/// The real solar system with elevation from `<dir>/<body>.hmap` where present.
pub fn sol_system_with_terrain(dir: impl AsRef<Path>) -> StarSystem {
    let dir = dir.as_ref().to_path_buf();
    build_sol(&move |name: &str, radius: f64| {
        let lname = name.to_lowercase();
        // tiled high-resolution pyramid (Earth: `cargo run --release -p earthdata`)
        let pyramid = dir.join(&lname);
        if pyramid.join("pyramid.txt").exists() {
            match Terrain::open_pyramid(&pyramid, radius) {
                Ok(t) => return Some(Arc::new(t)),
                Err(e) => eprintln!("{}: {e}", pyramid.display()),
            }
        }
        let ocean = name == "Earth";
        let floor = match name {
            "Earth" => 0.006,
            "Mars" => 0.05,
            _ => 0.07,
        };
        HeightMap::load(dir.join(format!("{lname}.hmap"))).ok().map(|m| Arc::new(Terrain::from_grid(m, radius, ocean).with_detail_floor(floor)))
    })
}

type TerrainLoader<'a> = &'a dyn Fn(&str, f64) -> Option<Arc<Terrain>>;

fn build_sol(terrain: TerrainLoader) -> StarSystem {
    let epoch = UniversalTime::EPOCH;
    let with_terrain = |b: CelestialBody| match terrain(&b.name, b.radius) {
        Some(t) => b.with_terrain(t),
        None => b,
    };
    let body = |name: &str, gm_km3: f64, r_km: f64| CelestialBody::new(name, gm_km3 * GM, r_km * KM);

    let sun = body("Sun", 1.327_124_400_18e11, 695_700.0)
        .with_iau_rotation(286.13, 63.87, 84.176, 14.184_400_0)
        .with_fluid_surface(0.0)
        .with_color(1.0, 0.95, 0.85);
    let mut s = StarSystem::new("Sol", GalacticPos::ORIGIN, sun, 2_000.0 * AU);
    let root = StarSystem::ROOT;

    s.add_body(
        with_terrain(body("Mercury", 22_031.78, 2_439.7))
            .with_iau_rotation(281.0103, 61.4155, 329.5988, 6.138_510_8)
            .with_j2(50.3e-6, 2_439.7 * KM)
            .with_color(0.55, 0.52, 0.50),
        root,
        planet_elements(0.387_099_27, 0.205_635_93, 7.004_979_02, 48.330_765_93, 77.457_796_28, 252.250_323_50),
        epoch,
    );
    s.add_body(
        with_terrain(body("Venus", 324_858.59, 6_051.8))
            .with_iau_rotation(272.76, 67.16, 160.20, -1.481_368_8)
            .with_j2(4.458e-6, 6_051.8 * KM)
            .with_atmosphere(atmospheres::venus())
            .with_color(0.95, 0.85, 0.60),
        root,
        planet_elements(0.723_335_66, 0.006_776_72, 3.394_676_05, 76.679_842_55, 131.602_467_18, 181.979_099_50),
        epoch,
    );
    let earth = s.add_body(
        with_terrain(body("Earth", 398_600.4418, 6_371.0))
            .with_iau_rotation(0.0, 90.0, 190.147, 360.985_623_5)
            .with_j2(1.082_63e-3, 6_378.137 * KM)
            .with_atmosphere(atmospheres::earth())
            .with_ocean()
            .with_color(0.30, 0.45, 0.80),
        root,
        // Earth–Moon barycentre elements (rails orbits are subtree barycentres)
        planet_elements(1.000_002_61, 0.016_711_23, -0.000_015_31, 0.0, 102.937_681_93, 100.464_571_66),
        epoch,
    );
    s.add_body(
        with_terrain(body("Moon", 4_902.800, 1_737.4))
            .with_iau_rotation(269.9949, 66.5392, 38.3213, 13.176_358_15)
            .with_j2(2.034e-4, 1_738.0 * KM)
            .with_color(0.6, 0.6, 0.6),
        earth,
        // geocentric mean elements, ecliptic frame
        OrbitalElements::from_mean_anomaly(3.844_0e8, 0.0549, deg(5.145), deg(125.08), deg(318.15), deg(135.27)),
        epoch,
    );

    let mars = s.add_body(
        with_terrain(body("Mars", 42_828.37, 3_389.5))
            .with_iau_rotation(317.681_43, 52.886_50, 176.630, 350.891_982_26)
            .with_j2(1.960_45e-3, 3_396.2 * KM)
            .with_atmosphere(atmospheres::mars())
            .with_color(0.80, 0.45, 0.28),
        root,
        planet_elements(1.523_710_34, 0.093_394_10, 1.849_691_42, 49.559_538_91, -23.943_629_59, -4.553_432_05),
        epoch,
    );
    let mars_eq = s.body(mars).rotation.equator_frame();
    s.add_body_in_frame(
        body("Phobos", 7.087e-4, 11.08).with_iau_rotation(317.67, 52.90, 35.18, 1128.844_556_6).with_color(0.45, 0.40, 0.36),
        mars,
        moon_elements(9_376.0, 0.0151, 1.075, 207.784, 150.057, 91.059),
        epoch,
        mars_eq,
    );
    s.add_body_in_frame(
        body("Deimos", 9.62e-5, 6.2).with_iau_rotation(316.65, 53.52, 79.39, 285.161_897_0).with_color(0.55, 0.50, 0.44),
        mars,
        moon_elements(23_458.0, 0.0002, 1.788, 24.525, 260.729, 325.329),
        epoch,
        mars_eq,
    );

    let jupiter = s.add_body(
        body("Jupiter", 126_686_534.0, 69_911.0)
            .with_iau_rotation(268.056_595, 64.495_303, 284.95, 870.536_000_0)
            .with_j2(14.696e-3, 71_492.0 * KM)
            .with_atmosphere(atmospheres::jupiter())
            .with_fluid_surface(-150.0 * KM)
            .with_color(0.80, 0.70, 0.55),
        root,
        planet_elements(5.202_887_00, 0.048_386_24, 1.304_396_95, 100.473_909_09, 14.728_479_83, 34.396_440_51),
        epoch,
    );
    let jup_eq = s.body(jupiter).rotation.equator_frame();
    for (name, gm, r, ra, dec, w0, w, el, col) in [
        ("Io", 5_959.916, 1_821.6, 268.05, 64.50, 200.39, 203.488_953_8, (421_800.0, 0.0041, 0.036, 43.977, 84.129, 342.021), [0.90, 0.80, 0.40]),
        ("Europa", 3_202.739, 1_560.8, 268.08, 64.51, 36.022, 101.374_723_5, (671_100.0, 0.0094, 0.466, 219.106, 88.970, 171.016), [0.85, 0.80, 0.70]),
        ("Ganymede", 9_887.834, 2_631.2, 268.20, 64.57, 44.064, 50.317_608_1, (1_070_400.0, 0.0013, 0.177, 63.552, 192.417, 317.540), [0.60, 0.57, 0.52]),
        ("Callisto", 7_179.289, 2_410.3, 268.72, 64.83, 259.51, 21.571_071_5, (1_882_700.0, 0.0074, 0.192, 298.848, 52.643, 181.408), [0.45, 0.42, 0.38]),
    ] {
        s.add_body_in_frame(
            with_terrain(body(name, gm, r)).with_iau_rotation(ra, dec, w0, w).with_color(col[0], col[1], col[2]),
            jupiter,
            moon_elements(el.0, el.1, el.2, el.3, el.4, el.5),
            epoch,
            jup_eq,
        );
    }

    let saturn = s.add_body(
        body("Saturn", 37_931_187.0, 58_232.0)
            .with_iau_rotation(40.589, 83.537, 38.90, 810.793_902_4)
            .with_j2(16.298e-3, 60_268.0 * KM)
            .with_atmosphere(atmospheres::saturn())
            .with_fluid_surface(-150.0 * KM)
            .with_color(0.88, 0.80, 0.60),
        root,
        planet_elements(9.536_675_94, 0.053_861_79, 2.485_991_87, 113.662_424_48, 92.598_878_31, 49.954_244_23),
        epoch,
    );
    let sat_eq = s.body(saturn).rotation.equator_frame();
    s.add_body_in_frame(
        body("Enceladus", 7.211, 252.1).with_iau_rotation(40.66, 83.52, 6.32, 262.731_899_6).with_color(0.95, 0.95, 0.97),
        saturn,
        moon_elements(238_042.0, 0.0047, 0.009, 342.507, 211.923, 281.089),
        epoch,
        sat_eq,
    );
    s.add_body_in_frame(
        body("Rhea", 153.94, 763.8).with_iau_rotation(40.38, 83.55, 235.16, 79.690_047_8).with_color(0.75, 0.74, 0.72),
        saturn,
        moon_elements(527_068.0, 0.0010, 0.345, 311.531, 256.609, 311.551),
        epoch,
        sat_eq,
    );
    s.add_body_in_frame(
        with_terrain(body("Titan", 8_978.14, 2_574.73))
            .with_iau_rotation(39.4827, 83.4279, 186.5855, 22.576_976_8)
            .with_atmosphere(atmospheres::titan())
            .with_color(0.85, 0.62, 0.32),
        saturn,
        moon_elements(1_221_870.0, 0.0288, 0.280, 24.502, 180.532, 163.310),
        epoch,
        sat_eq,
    );

    let uranus = s.add_body(
        body("Uranus", 5_793_939.0, 25_362.0)
            .with_iau_rotation(257.311, -15.175, 203.81, -501.160_092_8)
            .with_j2(3.343_43e-3, 25_559.0 * KM)
            .with_atmosphere(atmospheres::uranus())
            .with_fluid_surface(-150.0 * KM)
            .with_color(0.62, 0.82, 0.88),
        root,
        planet_elements(19.189_164_64, 0.047_257_44, 0.772_637_83, 74.016_925_03, 170.954_276_30, 313.238_104_51),
        epoch,
    );
    let ura_eq = s.body(uranus).rotation.equator_frame();
    s.add_body_in_frame(
        body("Titania", 228.2, 788.4).with_iau_rotation(257.43, -15.10, 77.74, -41.351_431_6).with_color(0.65, 0.62, 0.60),
        uranus,
        moon_elements(435_910.0, 0.0011, 0.079, 99.771, 284.400, 24.614),
        epoch,
        ura_eq,
    );
    s.add_body_in_frame(
        body("Oberon", 192.4, 761.4).with_iau_rotation(257.43, -15.10, 6.77, -26.739_493_2).with_color(0.60, 0.56, 0.54),
        uranus,
        moon_elements(583_520.0, 0.0014, 0.068, 279.771, 104.400, 283.088),
        epoch,
        ura_eq,
    );

    let neptune = s.add_body(
        body("Neptune", 6_836_529.0, 24_622.0)
            .with_iau_rotation(299.36, 43.46, 249.978, 541.139_775_7)
            .with_j2(3.411e-3, 25_225.0 * KM)
            .with_atmosphere(atmospheres::neptune())
            .with_fluid_surface(-150.0 * KM)
            .with_color(0.35, 0.50, 0.95),
        root,
        planet_elements(30.069_922_76, 0.008_590_48, 1.770_043_47, 131.784_225_74, 44.964_762_27, -55.120_029_69),
        epoch,
    );
    let nep_eq = s.body(neptune).rotation.equator_frame();
    s.add_body_in_frame(
        body("Triton", 1_427.6, 1_353.4)
            .with_iau_rotation(299.36, 41.17, 296.53, -61.257_263_7)
            .with_atmosphere(atmospheres::triton())
            .with_color(0.80, 0.75, 0.72),
        neptune,
        moon_elements(354_759.0, 0.000_016, 156.865, 177.608, 66.142, 352.257),
        epoch,
        nep_eq,
    );

    let pluto = s.add_body(
        body("Pluto", 869.6, 1_188.3)
            .with_iau_rotation(132.993, -6.163, 302.695, 56.362_522_5)
            .with_atmosphere(atmospheres::pluto())
            .with_color(0.80, 0.70, 0.60),
        root,
        planet_elements(39.482_116_75, 0.248_827_30, 17.140_012_06, 110.303_936_84, 224.068_916_29, 238.929_038_33),
        epoch,
    );
    let plu_eq = s.body(pluto).rotation.equator_frame();
    s.add_body_in_frame(
        body("Charon", 106.1, 606.0).with_iau_rotation(132.993, -6.163, 122.695, 56.362_522_5).with_color(0.60, 0.58, 0.56),
        pluto,
        moon_elements(19_596.0, 0.0002, 0.080, 26.928, 146.106, 131.070),
        epoch,
        plu_eq,
    );
    s
}

/// Proxima Centauri with one planet, ~4.24 ly from Sol.
pub fn proxima_system() -> StarSystem {
    let epoch = UniversalTime::EPOCH;
    let star = CelestialBody::new("Proxima Centauri", 1.6204e19, 1.07e8)
        .with_rotation(DVec3::Z, 7_603_200.0)
        .with_fluid_surface(0.0)
        .with_color(1.0, 0.55, 0.35);
    let mut s = StarSystem::new("Proxima", GalacticPos::from_light_years(-1.546, -1.183, -3.769), star, 1_000.0 * AU);
    s.velocity = DVec3::new(-29_000.0, 1_500.0, 16_000.0); // relative to Sol, roughly
    // Unknown atmosphere: a guessed N₂ atmosphere at 0.6 bar.
    s.add_body(
        CelestialBody::new("Proxima b", 4.265e14, 7.16e6)
            .with_rotation(DVec3::Z, 11.186 * 86_400.0) // tidally locked
            .with_atmosphere(Atmosphere::from_profile(60_000.0, 4.265e14 / 7.16e6f64.powi(2), 7.16e6, 1.4, [0.5, 0.6, 0.9], &[
                P(0.0, 260.0, 0.029),
                P(12_000.0, 200.0, 0.029),
                P(60_000.0, 200.0, 0.029),
                P(120_000.0, 300.0, 0.025),
            ]))
            .with_color(0.6, 0.5, 0.45),
        StarSystem::ROOT,
        OrbitalElements::from_mean_anomaly(0.048_57 * AU, 0.02, 0.0, 0.0, 0.0, 0.0),
        epoch,
    );
    s
}

/// Ids of every body except the star, sorted for UI lists.
pub fn body_ids(sys: &StarSystem) -> Vec<BodyId> {
    (1..sys.bodies.len()).map(BodyId).collect()
}
