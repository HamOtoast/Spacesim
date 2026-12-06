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
use std::sync::Arc;

/// One row of a precomputed atmosphere table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmoRow {
    pub altitude: f64,
    pub ln_pressure: f64,
    pub temperature: f64,
    pub molar_mass: f64,
}

/// A measured temperature profile point: altitude [m], temperature [K],
/// mean molar mass [kg/mol].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfilePoint(pub f64, pub f64, pub f64);

/// Real-world atmosphere: a hydrostatic table integrated from a measured
/// temperature (and molar-mass) profile. Altitudes are relative to the body's
/// reference radius, so gas giants (reference = 1 bar level) have tables that
/// extend to negative altitudes.
#[derive(Clone, Debug, PartialEq)]
pub struct Atmosphere {
    /// Reference pressure at altitude 0 [Pa]
    pub surface_pressure: f64,
    /// Altitude above which the atmosphere is treated as vacuum [m]
    pub top_altitude: f64,
    /// Ratio of specific heats
    pub gamma: f64,
    /// Visual tint (linear RGB) for renderers.
    pub color: [f32; 3],
    rows: Arc<[AtmoRow]>,
    p_top: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AtmoSample {
    pub pressure: f64,
    pub density: f64,
    pub temperature: f64,
    pub speed_of_sound: f64,
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

impl Atmosphere {
    /// Integrate dp/dh = -p·M·g(h)/(R·T) with inverse-square gravity, from
    /// pressure `p0` at altitude 0 both upward and downward through the profile.
    pub fn from_profile(p0: f64, surface_gravity: f64, radius: f64, gamma: f64, color: [f32; 3], profile: &[ProfilePoint]) -> Self {
        assert!(profile.len() >= 2);
        let interp = |h: f64| -> (f64, f64) {
            let i = profile.partition_point(|p| p.0 <= h).clamp(1, profile.len() - 1);
            let (a, b) = (profile[i - 1], profile[i]);
            let t = ((h - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
            (lerp(a.1, b.1, t), lerp(a.2, b.2, t))
        };
        let g = |h: f64| surface_gravity * (radius / (radius + h)).powi(2);
        let dlnp = |h: f64| {
            let (t, m) = interp(h);
            -m * g(h) / (R_GAS * t)
        };
        let lo = profile[0].0.min(0.0);
        let hi = profile[profile.len() - 1].0;
        let step = ((hi - lo) / 4000.0).max(10.0);
        let row = |h: f64, lnp: f64| {
            let (t, m) = interp(h);
            AtmoRow { altitude: h, ln_pressure: lnp, temperature: t, molar_mass: m }
        };
        // RK4 in ln p
        let rk4 = |h: f64, lnp: f64, dh: f64| {
            let k1 = dlnp(h);
            let k2 = dlnp(h + dh * 0.5);
            let k4 = dlnp(h + dh);
            lnp + dh * (k1 + 4.0 * k2 + k4) / 6.0
        };
        let mut down = Vec::new();
        let (mut h, mut lnp) = (0.0, p0.ln());
        while h > lo {
            let dh = (-step).max(lo - h);
            lnp = rk4(h, lnp, dh);
            h += dh;
            down.push(row(h, lnp));
        }
        down.reverse();
        let mut rows = down;
        let (mut h, mut lnp) = (0.0, p0.ln());
        rows.push(row(0.0, lnp));
        while h < hi {
            let dh = step.min(hi - h);
            lnp = rk4(h, lnp, dh);
            h += dh;
            rows.push(row(h, lnp));
        }
        let p_top = rows.last().unwrap().ln_pressure.exp();
        Self { surface_pressure: p0, top_altitude: hi, gamma, color, rows: rows.into(), p_top }
    }

    /// Lowest tabulated altitude (deepest point for gas giants).
    pub fn bottom_altitude(&self) -> f64 {
        self.rows[0].altitude
    }

    /// The sea-level-ish standard atmosphere (kept for tests / fictional bodies).
    pub fn earth_like() -> Self {
        crate::presets::atmospheres::earth()
    }

    pub fn sample(&self, altitude: f64) -> AtmoSample {
        if altitude >= self.top_altitude {
            let r = self.rows[self.rows.len() - 1];
            return AtmoSample { pressure: 0.0, density: 0.0, temperature: r.temperature, speed_of_sound: 0.0 };
        }
        let h = altitude.max(self.rows[0].altitude);
        let i = self.rows.partition_point(|r| r.altitude <= h).clamp(1, self.rows.len() - 1);
        let (a, b) = (self.rows[i - 1], self.rows[i]);
        let t = ((h - a.altitude) / (b.altitude - a.altitude)).clamp(0.0, 1.0);
        let temperature = lerp(a.temperature, b.temperature, t);
        let molar_mass = lerp(a.molar_mass, b.molar_mass, t);
        let p_raw = lerp(a.ln_pressure, b.ln_pressure, t).exp();
        // remove the residual pressure at the top linearly so drag goes
        // continuously to exactly zero at the boundary
        let frac = ((h - self.rows[0].altitude) / (self.top_altitude - self.rows[0].altitude)).clamp(0.0, 1.0);
        let pressure = (p_raw - self.p_top * frac).max(0.0);
        let r_specific = R_GAS / molar_mass;
        let density = pressure / (r_specific * temperature);
        let speed_of_sound = (self.gamma * r_specific * temperature).sqrt();
        AtmoSample { pressure, density, temperature, speed_of_sound }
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
        // US Standard Atmosphere 1976 checkpoints
        let p11 = a.sample(11_000.0).pressure;
        assert!((p11 / 22_632.0 - 1.0).abs() < 0.01, "{p11}");
        let r50 = a.sample(50_000.0).density;
        assert!((r50 / 1.027e-3 - 1.0).abs() < 0.05, "{r50}");
        // ISS altitude: order 1e-12 .. 1e-11 kg/m³
        let iss = a.sample(420_000.0).density;
        assert!(iss > 5e-13 && iss < 5e-11, "{iss}");
    }

    #[test]
    fn drag_opposes_motion() {
        let s = Atmosphere::earth_like().sample(1000.0);
        let r = drag(&s, DVec3::new(300.0, 0.0, 0.0), 0.3, 1.0, 1.0);
        assert!(r.drag_force.x < 0.0 && r.drag_force.y == 0.0);
        assert!(r.mach > 0.8 && r.mach < 1.0);
    }
}
