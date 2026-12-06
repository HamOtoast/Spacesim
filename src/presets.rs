//! Ready-made star systems for testing. Real-world data (J2000-ish mean
//! elements, ecliptic frame: +Z = ecliptic north, +X = vernal equinox).
//! Replace with your own fictional systems for the game.

use crate::aero::Atmosphere;
use crate::constants::AU;
use crate::frames::GalacticPos;
use crate::math::DVec3;
use crate::orbit::OrbitalElements;
use crate::system::{CelestialBody, StarSystem};
use crate::time::UniversalTime;

fn deg(x: f64) -> f64 {
    x.to_radians()
}

/// Axis tilted by `obliquity` from ecliptic north, toward -Y (so +X is the equinox).
fn tilted_axis(obliquity_deg: f64) -> DVec3 {
    let o = deg(obliquity_deg);
    DVec3::new(0.0, -o.sin(), o.cos())
}

/// Elements from JPL-style (a [AU], e, i, Ω, ϖ, L) in degrees.
fn planet_elements(a_au: f64, e: f64, i: f64, lan: f64, long_peri: f64, mean_long: f64) -> OrbitalElements {
    OrbitalElements::from_mean_anomaly(a_au * AU, e, deg(i), deg(lan), deg(long_peri - lan), deg(mean_long - long_peri))
}

pub fn sol_system() -> StarSystem {
    let epoch = UniversalTime::EPOCH;
    let sun = CelestialBody::new("Sun", 1.327_124_400_18e20, 6.957e8).with_rotation(tilted_axis(7.25), 2_192_832.0);
    let mut s = StarSystem::new("Sol", GalacticPos::ORIGIN, sun, 2_000.0 * AU);
    let root = StarSystem::ROOT;

    let venus_atmo = Atmosphere {
        surface_pressure: 9.2e6,
        scale_height: 15_900.0,
        surface_temperature: 737.0,
        lapse_rate: 0.0078,
        min_temperature: 170.0,
        top_altitude: 250_000.0,
        molar_mass: 0.043_45,
        gamma: 1.29,
    };
    s.add_body(
        CelestialBody::new("Venus", 3.248_59e14, 6.0518e6)
            .with_rotation(tilted_axis(177.36), -20_997_360.0)
            .with_atmosphere(venus_atmo),
        root,
        planet_elements(0.723_331_99, 0.006_773_23, 3.394_71, 76.680_69, 131.532_98, 181.979_73),
        epoch,
    );

    let earth = s.add_body(
        CelestialBody::new("Earth", 3.986_004_418e14, 6.371e6)
            .with_rotation(tilted_axis(23.44), 86_164.0905)
            .with_atmosphere(Atmosphere::earth_like()),
        root,
        planet_elements(1.000_000_11, 0.016_710_22, 0.000_05, -11.260_64, 102.947_19, 100.464_35),
        epoch,
    );
    s.add_body(
        CelestialBody::new("Moon", 4.904_869_5e12, 1.7374e6).with_rotation(tilted_axis(6.68), 2_360_591.5),
        earth,
        OrbitalElements::from_mean_anomaly(3.847_48e8, 0.0549, deg(5.145), deg(125.08), deg(318.15), deg(135.27)),
        epoch,
    );

    let mars_atmo = Atmosphere {
        surface_pressure: 610.0,
        scale_height: 11_100.0,
        surface_temperature: 210.0,
        lapse_rate: 0.0025,
        min_temperature: 150.0,
        top_altitude: 125_000.0,
        molar_mass: 0.043_34,
        gamma: 1.29,
    };
    s.add_body(
        CelestialBody::new("Mars", 4.282_837e13, 3.3895e6)
            .with_rotation(tilted_axis(25.19), 88_642.66)
            .with_atmosphere(mars_atmo),
        root,
        planet_elements(1.523_662_31, 0.093_412_33, 1.850_61, 49.578_54, 336.040_84, 355.453_32),
        epoch,
    );
    s.add_body(
        CelestialBody::new("Jupiter", 1.266_865_34e17, 6.9911e7).with_rotation(tilted_axis(3.13), 35_730.0),
        root,
        planet_elements(5.203_363_01, 0.048_392_66, 1.305_30, 100.556_15, 14.753_85, 34.404_38),
        epoch,
    );
    s
}

/// Proxima Centauri with one planet, ~4.24 ly from Sol.
pub fn proxima_system() -> StarSystem {
    let epoch = UniversalTime::EPOCH;
    let star = CelestialBody::new("Proxima Centauri", 1.6204e19, 1.07e8).with_rotation(DVec3::Z, 7_603_200.0);
    let mut s = StarSystem::new("Proxima", GalacticPos::from_light_years(-1.546, -1.183, -3.769), star, 1_000.0 * AU);
    s.velocity = DVec3::new(-29_000.0, 1_500.0, 16_000.0); // relative to Sol, roughly
    s.add_body(
        CelestialBody::new("Proxima b", 4.265e14, 7.16e6)
            .with_rotation(DVec3::Z, 11.186 * 86_400.0) // tidally locked
            .with_atmosphere(Atmosphere { surface_pressure: 60_000.0, ..Atmosphere::earth_like() }),
        StarSystem::ROOT,
        OrbitalElements::from_mean_anomaly(0.048_57 * AU, 0.02, 0.0, 0.0, 0.0, 0.0),
        epoch,
    );
    s
}
