//! Interstellar flight with special relativity.
//!
//! Between star systems a ship's state is a [`GalacticPos`] plus its *proper
//! velocity* `u = γv`. Using `u` instead of `v` means the state can never exceed
//! `c` no matter how long the engines burn — a Newtonian integrator would happily
//! fly at 3c. The ship's own clock (proper time τ) is integrated alongside, so
//! crew aging / life support / engine burn time all run on ship time, while the
//! campaign calendar (UT) runs on galactic coordinate time.
//!
//! Engines produce *proper* acceleration (what an accelerometer on board reads),
//! and propellant is consumed per unit proper time, so the relativistic rocket
//! equation falls out automatically.
//!
//! Simplifications (documented so they're deliberate): thrust direction is
//! specified in galactic axes (aberration of the ship's own axes ignored),
//! star gravity is Newtonian, simultaneity is defined by the galactic rest frame.

use crate::constants::C;
use crate::frames::GalacticPos;
use crate::integrator::{Dopri5, IntegrationError};
use crate::math::DVec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterstellarState {
    pub position: GalacticPos,
    /// Proper velocity u = γ v [m/s] in the galactic rest frame.
    pub proper_velocity: DVec3,
    /// Ship clock [s] since launch (or any reference).
    pub proper_time: f64,
    pub mass: f64,
}

#[inline]
pub fn gamma_from_proper_velocity(u: DVec3) -> f64 {
    (1.0 + u.length_squared() / (C * C)).sqrt()
}

#[inline]
pub fn gamma_from_velocity(v: DVec3) -> f64 {
    1.0 / (1.0 - (v.length_squared() / (C * C)).min(1.0 - 1e-16)).sqrt()
}

pub fn proper_velocity_from_velocity(v: DVec3) -> DVec3 {
    v * gamma_from_velocity(v)
}

impl InterstellarState {
    pub fn gamma(&self) -> f64 {
        gamma_from_proper_velocity(self.proper_velocity)
    }
    /// Coordinate velocity (always < c).
    pub fn velocity(&self) -> DVec3 {
        self.proper_velocity / self.gamma()
    }
}

/// Velocity of an object, given its velocity `u_in_frame` measured in a frame
/// that itself moves at `v_frame` (relativistic velocity addition, general 3-D).
pub fn add_velocities(v_frame: DVec3, u_in_frame: DVec3) -> DVec3 {
    let vv = v_frame.length_squared();
    if vv == 0.0 {
        return u_in_frame;
    }
    let g = gamma_from_velocity(v_frame);
    let vu = v_frame.dot(u_in_frame) / (C * C);
    (u_in_frame / g + v_frame + v_frame * (g / (1.0 + g) * vu)) / (1.0 + vu)
}

/// Inverse of [`add_velocities`]: velocity as measured in a frame moving at `v_frame`.
pub fn velocity_in_frame(v_frame: DVec3, u: DVec3) -> DVec3 {
    add_velocities(-v_frame, u)
}

/// Engine model for interstellar cruise.
pub trait InterstellarThrust {
    /// Returns (proper acceleration vector [m/s²], mass flow per proper second [kg/s]).
    fn evaluate(&mut self, coordinate_time: f64, state: &InterstellarState) -> (DVec3, f64);
}

/// Classic "1 g torchship": accelerate toward the target for the first half,
/// flip, decelerate for the second half (by distance, using the analytic
/// brachistochrone relation so the flip point is exact).
pub struct FlipAndBurn {
    pub target: GalacticPos,
    pub accel: f64,
    pub exhaust_velocity: f64,
    pub dry_mass: f64,
}

impl InterstellarThrust for FlipAndBurn {
    fn evaluate(&mut self, _t: f64, s: &InterstellarState) -> (DVec3, f64) {
        if s.mass <= self.dry_mass {
            return (DVec3::ZERO, 0.0);
        }
        let to_target = self.target.sub(s.position);
        let dist = to_target.length();
        let dir = to_target.normalize_or_zero();
        // distance needed to stop at constant proper acceleration a:
        // d = c²/a (γ - 1)
        let gamma = s.gamma();
        let stop_dist = C * C / self.accel * (gamma - 1.0);
        let closing = s.proper_velocity.dot(dir) > 0.0;
        let a_dir = if closing && dist <= stop_dist {
            // decelerate against our velocity
            -s.proper_velocity.normalize_or_zero()
        } else {
            dir
        };
        let mdot = s.mass * self.accel / self.exhaust_velocity;
        (a_dir * self.accel, mdot)
    }
}

pub struct Coast;
impl InterstellarThrust for Coast {
    fn evaluate(&mut self, _: f64, _: &InterstellarState) -> (DVec3, f64) {
        (DVec3::ZERO, 0.0)
    }
}

/// Propagate by `dt` seconds of galactic coordinate time.
pub fn propagate(
    state: InterstellarState,
    dt: f64,
    thrust: &mut dyn InterstellarThrust,
    integrator: &Dopri5,
) -> Result<InterstellarState, IntegrationError> {
    let origin = state.position;
    let u = state.proper_velocity;
    // state: [dx, dy, dz, ux, uy, uz, tau, mass] — position relative to `origin` for precision
    let y0 = [0.0, 0.0, 0.0, u.x, u.y, u.z, state.proper_time, state.mass];
    let mut f = |t: f64, y: &[f64; 8]| -> [f64; 8] {
        let u = DVec3::new(y[3], y[4], y[5]);
        let g = gamma_from_proper_velocity(u);
        let s = InterstellarState { position: origin.offset_by(DVec3::new(y[0], y[1], y[2])), proper_velocity: u, proper_time: y[6], mass: y[7] };
        let (a_proper, mdot) = thrust.evaluate(t, &s);
        // Boost proper acceleration (rest frame, purely spatial) to the galactic frame:
        //   du/dτ = a' + (γ-1)(a'·n̂)n̂
        let n = u.normalize_or_zero();
        let du_dtau = a_proper + n * ((g - 1.0) * a_proper.dot(n));
        let dx = u / g;
        let du = du_dtau / g;
        [dx.x, dx.y, dx.z, du.x, du.y, du.z, 1.0 / g, -mdot / g]
    };
    let scale = [1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-6, 1e-3];
    let (y, _) = integrator.integrate(&mut f, y0, dt, 0.0, &scale)?;
    Ok(InterstellarState {
        position: origin.offset_by(DVec3::new(y[0], y[1], y[2])),
        proper_velocity: DVec3::new(y[3], y[4], y[5]),
        proper_time: y[6],
        mass: y[7],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{G0, LIGHT_YEAR, SECONDS_PER_YEAR};

    struct ConstAccel(DVec3);
    impl InterstellarThrust for ConstAccel {
        fn evaluate(&mut self, _: f64, _: &InterstellarState) -> (DVec3, f64) {
            (self.0, 0.0)
        }
    }

    #[test]
    fn hyperbolic_motion_matches_analytic() {
        // Constant 1 g proper acceleration for 1 year of coordinate time.
        let a = G0;
        let s0 = InterstellarState { position: GalacticPos::ORIGIN, proper_velocity: DVec3::ZERO, proper_time: 0.0, mass: 1.0 };
        let t = SECONDS_PER_YEAR;
        let s = propagate(s0, t, &mut ConstAccel(DVec3::X * a), &Dopri5::with_tolerance(1e-12, 1e-6)).unwrap();
        // analytic: u = a t, x = c²/a (sqrt(1 + (at/c)²) - 1), τ = c/a asinh(at/c)
        let u = a * t;
        let x = C * C / a * ((1.0 + (a * t / C).powi(2)).sqrt() - 1.0);
        let tau = C / a * (a * t / C).asinh();
        assert!((s.proper_velocity.x - u).abs() / u < 1e-9);
        assert!((s.position.sub(GalacticPos::ORIGIN).x - x).abs() / x < 1e-9);
        assert!((s.proper_time - tau).abs() < 1e-3);
        assert!(s.velocity().length() < C);
    }

    #[test]
    fn never_exceeds_light_speed() {
        let s0 = InterstellarState { position: GalacticPos::ORIGIN, proper_velocity: DVec3::ZERO, proper_time: 0.0, mass: 1.0 };
        let s = propagate(s0, 20.0 * SECONDS_PER_YEAR, &mut ConstAccel(DVec3::Y * 10.0 * G0), &Dopri5::default()).unwrap();
        let v = s.velocity().length();
        assert!(v < C && v > 0.9999 * C, "v/c = {}", v / C);
        // ship clock is far behind galactic clock
        assert!(s.proper_time < 0.1 * 20.0 * SECONDS_PER_YEAR);
        assert!(s.position.sub(GalacticPos::ORIGIN).length() < 20.0 * LIGHT_YEAR);
    }

    #[test]
    fn velocity_addition() {
        let v = DVec3::X * (0.8 * C);
        let u = DVec3::X * (0.8 * C);
        let w = add_velocities(v, u);
        assert!((w.x - 1.6 / 1.64 * C).abs() < 1e-3);
        let back = velocity_in_frame(v, w);
        assert!((back - u).length() < 1e-3);
        // perpendicular
        let w2 = add_velocities(v, DVec3::Y * (0.5 * C));
        assert!(w2.length() < C);
    }
}
