//! Atmosphere and aerodynamics.
//!
//! Fixes vs KSP-style models:
//! * Pressure goes *smoothly* to zero at the top of the atmosphere (no drag
//!   discontinuity at the edge).
//! * The atmosphere co-rotates with the body, so drag is computed from the
//!   velocity relative to the *air*, not the inertial frame.
//! * Mach-dependent drag with a transonic rise, and convective re-entry heating
//!   from the Sutton–Graves relation — physically scaled, not magic numbers.

use crate::constants::R_GAS;
use crate::math::DVec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    pub surface_pressure: f64,
    /// Pressure scale height [m]
    pub scale_height: f64,
    pub surface_temperature: f64,
    /// Temperature lapse rate [K/m] (positive = cooler with altitude)
    pub lapse_rate: f64,
    pub min_temperature: f64,
    /// Altitude above which the atmosphere is treated as vacuum [m]
    pub top_altitude: f64,
    /// Mean molar mass [kg/mol]
    pub molar_mass: f64,
    /// Ratio of specific heats
    pub gamma: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AtmoSample {
    pub pressure: f64,
    pub density: f64,
    pub temperature: f64,
    pub speed_of_sound: f64,
}

impl Atmosphere {
    pub fn earth_like() -> Self {
        Self {
            surface_pressure: 101_325.0,
            scale_height: 8_500.0,
            surface_temperature: 288.15,
            lapse_rate: 0.0065,
            min_temperature: 216.65,
            top_altitude: 140_000.0,
            molar_mass: 0.028_964_4,
            gamma: 1.4,
        }
    }

    pub fn sample(&self, altitude: f64) -> AtmoSample {
        let h = altitude.max(0.0);
        let temperature = (self.surface_temperature - self.lapse_rate * h).max(self.min_temperature);
        if h >= self.top_altitude {
            return AtmoSample { pressure: 0.0, density: 0.0, temperature, speed_of_sound: 0.0 };
        }
        // exponential, shifted so it reaches exactly 0 at the top (continuous)
        let e_top = (-self.top_altitude / self.scale_height).exp();
        let p = self.surface_pressure * ((-h / self.scale_height).exp() - e_top) / (1.0 - e_top);
        let r_specific = R_GAS / self.molar_mass;
        let density = p / (r_specific * temperature);
        let speed_of_sound = (self.gamma * r_specific * temperature).sqrt();
        AtmoSample { pressure: p, density, temperature, speed_of_sound }
    }
}

/// Drag coefficient multiplier vs Mach number (smooth transonic bump).
pub fn mach_drag_multiplier(mach: f64) -> f64 {
    fn smooth(a: f64, b: f64, x: f64) -> f64 {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    let m = mach.max(0.0);
    if m < 0.8 {
        1.0
    } else if m < 1.1 {
        1.0 + 1.0 * smooth(0.8, 1.1, m) // up to 2.0x at Mach 1.1
    } else {
        2.0 - 0.7 * smooth(1.1, 3.0, m) // settles to 1.3x hypersonic
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AeroResult {
    pub drag_force: DVec3,
    pub dynamic_pressure: f64,
    pub mach: f64,
    /// Stagnation-point convective heat flux [W/m²]
    pub heat_flux: f64,
}

/// Drag on a body with reference area `area` and subsonic drag coefficient `cd0`.
/// `air_velocity` is the vessel velocity relative to the (co-rotating) air.
pub fn drag(sample: &AtmoSample, air_velocity: DVec3, cd0: f64, area: f64, nose_radius: f64) -> AeroResult {
    if sample.density <= 0.0 {
        return AeroResult::default();
    }
    let v = air_velocity.length();
    let q = 0.5 * sample.density * v * v;
    let mach = if sample.speed_of_sound > 0.0 { v / sample.speed_of_sound } else { 0.0 };
    let cd = cd0 * mach_drag_multiplier(mach);
    let drag_force = if v > 0.0 { -air_velocity / v * (q * cd * area) } else { DVec3::ZERO };
    // Sutton–Graves (k for Earth-like air ≈ 1.7415e-4 SI)
    let heat_flux = 1.7415e-4 * (sample.density / nose_radius.max(0.01)).sqrt() * v * v * v;
    AeroResult { drag_force, dynamic_pressure: q, mach, heat_flux }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atmosphere_is_continuous_at_top() {
        let a = Atmosphere::earth_like();
        let below = a.sample(a.top_altitude - 1.0);
        let above = a.sample(a.top_altitude + 1.0);
        assert!(below.pressure < 1e-3 && below.pressure >= 0.0);
        assert_eq!(above.pressure, 0.0);
        let sl = a.sample(0.0);
        assert!((sl.density - 1.225).abs() < 0.01, "{}", sl.density);
        assert!((sl.speed_of_sound - 340.3).abs() < 0.5);
    }

    #[test]
    fn drag_opposes_motion() {
        let s = Atmosphere::earth_like().sample(1000.0);
        let r = drag(&s, DVec3::new(300.0, 0.0, 0.0), 0.3, 1.0, 1.0);
        assert!(r.drag_force.x < 0.0 && r.drag_force.y == 0.0);
        assert!(r.mach > 0.8 && r.mach < 1.0);
    }
}
