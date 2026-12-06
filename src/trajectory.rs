//! Vessel trajectory propagation ("on rails" replacement).
//!
//! Every vessel — active or not, near or far — is propagated by the same
//! adaptive integrator under the gravity of *all* bodies, with optional thrust
//! and drag. Consequences:
//!
//! * No patched conics: Lagrange points, lunar perturbations, weak-stability
//!   captures and resonances exist.
//! * Burns can happen at any warp rate (the integrator takes as many small steps
//!   as the burn needs, independent of the frame rate).
//! * Background vessels keep burning and can be in atmosphere ("persistent thrust",
//!   no "vessel deleted because it was on rails in atmosphere").
//! * Going in/out of warp never perturbs an orbit: there is only one model.
//! * Frame changes (SOI crossings) are pure coordinate transforms; they cannot
//!   kick the vessel.

use crate::aero::{self, AeroResult};
use crate::integrator::{Dopri5, IntegrationError};
use crate::math::DVec3;
use crate::system::{BodyId, StarSystem};
use crate::time::UniversalTime;
use std::f64::consts::TAU;

/// Translational state of a vessel's centre of mass in a body-centred,
/// non-rotating frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalState {
    pub frame: BodyId,
    pub position: DVec3,
    pub velocity: DVec3,
}

impl OrbitalState {
    /// Re-express in another body's frame (exact up to f64 rounding).
    pub fn rebased(&self, sys: &StarSystem, new_frame: BodyId, t: UniversalTime) -> OrbitalState {
        if new_frame == self.frame {
            return *self;
        }
        let (r, v) = sys.state_relative(self.frame, new_frame, t);
        OrbitalState { frame: new_frame, position: self.position + r, velocity: self.velocity + v }
    }
}

/// Supplies thrust during propagation (engines under warp, or background craft).
pub trait ThrustModel {
    /// Returns (force in frame axes [N], propellant mass flow [kg/s]).
    fn evaluate(&mut self, t: UniversalTime, state: &OrbitalState, mass: f64) -> (DVec3, f64);
}

pub struct NoThrust;
impl ThrustModel for NoThrust {
    fn evaluate(&mut self, _: UniversalTime, _: &OrbitalState, _: f64) -> (DVec3, f64) {
        (DVec3::ZERO, 0.0)
    }
}

/// Constant-direction (inertially held) burn — what "SAS hold + throttle" means under warp.
pub struct FixedBurn {
    pub direction: DVec3,
    pub thrust: f64,
    pub mass_flow: f64,
    pub min_mass: f64,
}
impl ThrustModel for FixedBurn {
    fn evaluate(&mut self, _: UniversalTime, _: &OrbitalState, mass: f64) -> (DVec3, f64) {
        if mass <= self.min_mass {
            (DVec3::ZERO, 0.0)
        } else {
            (self.direction.normalize() * self.thrust, self.mass_flow)
        }
    }
}

/// Burn along the instantaneous velocity relative to the frame body (prograde, or retrograde if `thrust` < 0).
pub struct ProgradeBurn {
    pub thrust: f64,
    pub mass_flow: f64,
    pub min_mass: f64,
}
impl ThrustModel for ProgradeBurn {
    fn evaluate(&mut self, _: UniversalTime, s: &OrbitalState, mass: f64) -> (DVec3, f64) {
        if mass <= self.min_mass {
            (DVec3::ZERO, 0.0)
        } else {
            (s.velocity.normalize_or_zero() * self.thrust, self.mass_flow)
        }
    }
}

/// Lumped aerodynamic properties for propagation of an unloaded vessel.
#[derive(Clone, Copy, Debug)]
pub struct AeroProfile {
    pub cd0: f64,
    pub area: f64,
    pub nose_radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PropagationEvent {
    /// Reached the requested time.
    Completed,
    /// Hit the surface of `body` at `time`.
    Impact { body: BodyId, time: UniversalTime },
    /// Left the star system boundary (hand over to interstellar propagation).
    LeftSystem { time: UniversalTime },
}

#[derive(Clone, Copy, Debug)]
pub struct PropagationResult {
    pub state: OrbitalState,
    pub mass: f64,
    pub time: UniversalTime,
    pub event: PropagationEvent,
    pub steps: u32,
    pub last_aero: AeroResult,
}

pub struct Propagator {
    pub integrator: Dopri5,
}

impl Default for Propagator {
    fn default() -> Self {
        // rel 1e-12 keeps a 1-year heliocentric orbit within ~metres
        Self { integrator: Dopri5::with_tolerance(1e-12, 1e-6) }
    }
}

struct Deriv<'a> {
    sys: &'a StarSystem,
    frame: BodyId,
    t0: UniversalTime,
    thrust: &'a mut dyn ThrustModel,
    aero: Option<AeroProfile>,
    last_aero: AeroResult,
}

impl Deriv<'_> {
    fn eval(&mut self, t: f64, y: &[f64; 7]) -> [f64; 7] {
        let ut = self.t0.add_seconds(t);
        let pos = DVec3::new(y[0], y[1], y[2]);
        let vel = DVec3::new(y[3], y[4], y[5]);
        let mass = y[6];
        let mut acc = self.sys.gravity_in_frame(self.frame, pos, ut);
        let state = OrbitalState { frame: self.frame, position: pos, velocity: vel };
        let (force, mdot) = self.thrust.evaluate(ut, &state, mass);
        acc += force / mass;
        if let (Some(profile), Some(atmo)) = (self.aero, self.sys.body(self.frame).atmosphere.as_ref()) {
            let alt = pos.length() - self.sys.body(self.frame).radius;
            if alt < atmo.top_altitude {
                let sample = atmo.sample(alt);
                let air_vel = vel - self.sys.surface_velocity(self.frame, pos);
                let r = aero::drag(&sample, air_vel, profile.cd0, profile.area, profile.nose_radius);
                acc += r.drag_force / mass;
                self.last_aero = r;
            }
        }
        [vel.x, vel.y, vel.z, acc.x, acc.y, acc.z, -mdot]
    }
}

impl Propagator {
    /// Propagate for `dt` seconds (may be negative only without thrust/drag).
    pub fn propagate(
        &self,
        sys: &StarSystem,
        state: OrbitalState,
        mass: f64,
        t0: UniversalTime,
        dt: f64,
        thrust: &mut dyn ThrustModel,
        aero: Option<AeroProfile>,
    ) -> Result<PropagationResult, IntegrationError> {
        let mut state = state;
        let mut mass = mass;
        let mut t = t0;
        let mut elapsed = 0.0;
        let mut h_hint = 0.0;
        let mut steps = 0;
        let mut last_aero = AeroResult::default();
        let dir = dt.signum();

        // Make sure we start in the most sensible frame.
        let best = sys.dominant_body(state.frame, state.position, t, Some(state.frame));
        state = state.rebased(sys, best, t);

        while (dt - elapsed) * dir > 0.0 {
            let remaining = (dt - elapsed).abs();
            let seg = self.segment_length(sys, &state).min(remaining);

            let start = (state, mass, t);
            let (new_state, new_mass, used, seg_steps, aero_r) =
                self.integrate_segment(sys, state, mass, t, seg * dir, thrust, aero, h_hint)?;
            steps += seg_steps.0;
            h_hint = seg_steps.1;

            // Impact detection with bisection refinement.
            if let Some(body) = self.below_surface(sys, &new_state, t.add_seconds(used)) {
                let (s, m, tt) = self.refine_impact(sys, start, seg * dir, thrust, aero, body)?;
                return Ok(PropagationResult {
                    state: s,
                    mass: m,
                    time: tt,
                    event: PropagationEvent::Impact { body, time: tt },
                    steps,
                    last_aero: aero_r,
                });
            }

            state = new_state;
            mass = new_mass;
            t = t.add_seconds(used);
            elapsed += used;
            last_aero = aero_r;

            // Frame bookkeeping (no physical effect).
            let best = sys.dominant_body(state.frame, state.position, t, Some(state.frame));
            state = state.rebased(sys, best, t);

            if state.frame == StarSystem::ROOT && state.position.length() > sys.boundary_radius {
                return Ok(PropagationResult { state, mass, time: t, event: PropagationEvent::LeftSystem { time: t }, steps, last_aero });
            }
        }
        Ok(PropagationResult { state, mass, time: t, event: PropagationEvent::Completed, steps, last_aero })
    }

    /// Length of a segment between frame checks: a fraction of the local
    /// orbital timescale, shortened when falling toward the surface.
    fn segment_length(&self, sys: &StarSystem, s: &OrbitalState) -> f64 {
        let body = sys.body(s.frame);
        let r = s.position.length();
        let timescale = TAU * (r * r * r / body.mu).sqrt();
        let mut seg = 0.05 * timescale;
        let alt = r - body.radius;
        let vr = s.position.dot(s.velocity) / r;
        if vr < 0.0 {
            seg = seg.min((0.5 * alt / -vr).max(0.5));
        }
        seg.max(0.5)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn integrate_segment(
        &self,
        sys: &StarSystem,
        state: OrbitalState,
        mass: f64,
        t: UniversalTime,
        dt: f64,
        thrust: &mut dyn ThrustModel,
        aero: Option<AeroProfile>,
        h_hint: f64,
    ) -> Result<(OrbitalState, f64, f64, (u32, f64), AeroResult), IntegrationError> {
        let p = state.position;
        let v = state.velocity;
        let y0 = [p.x, p.y, p.z, v.x, v.y, v.z, mass];
        let mut d = Deriv { sys, frame: state.frame, t0: t, thrust, aero, last_aero: AeroResult::default() };
        let mut f = |tt: f64, y: &[f64; 7]| d.eval(tt, y);
        let scale = [1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-3];
        let (y, st) = self.integrator.integrate(&mut f, y0, dt, h_hint, &scale)?;
        let out = OrbitalState { frame: state.frame, position: DVec3::new(y[0], y[1], y[2]), velocity: DVec3::new(y[3], y[4], y[5]) };
        Ok((out, y[6], dt, (st.accepted_steps, st.next_step), d.last_aero))
    }

    fn below_surface(&self, sys: &StarSystem, s: &OrbitalState, t: UniversalTime) -> Option<BodyId> {
        let positions = sys.positions_relative_to(s.frame, t);
        (0..sys.bodies.len()).map(BodyId).find(|&b| sys.is_below_surface(b, s.position - positions[b.0], t))
    }

    fn refine_impact(
        &self,
        sys: &StarSystem,
        start: (OrbitalState, f64, UniversalTime),
        seg: f64,
        thrust: &mut dyn ThrustModel,
        aero: Option<AeroProfile>,
        body: BodyId,
    ) -> Result<(OrbitalState, f64, UniversalTime), IntegrationError> {
        let (s0, m0, t0) = start;
        let (mut lo, mut hi) = (0.0, seg);
        let mut best = (s0, m0, t0);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            let (s, m, _, _, _) = self.integrate_segment(sys, s0, m0, t0, mid, thrust, aero, 0.0)?;
            let tm = t0.add_seconds(mid);
            let positions = sys.positions_relative_to(s.frame, tm);
            let inside = sys.is_below_surface(body, s.position - positions[body.0], tm);
            if inside {
                hi = mid;
                best = (s, m, tm);
            } else {
                lo = mid;
            }
            if (hi - lo).abs() < 1e-3 {
                break;
            }
        }
        Ok(best)
    }

    /// Sample a predicted trajectory for the map view (replaces patched-conic
    /// prediction). Positions are reported relative to `display_frame`.
    pub fn predict(
        &self,
        sys: &StarSystem,
        state: OrbitalState,
        mass: f64,
        t0: UniversalTime,
        duration: f64,
        samples: usize,
        display_frame: BodyId,
    ) -> Vec<(UniversalTime, DVec3)> {
        let mut out = Vec::with_capacity(samples + 1);
        let mut s = state;
        let mut m = mass;
        let mut t = t0;
        let step = duration / samples as f64;
        out.push((t, s.rebased(sys, display_frame, t).position));
        for _ in 0..samples {
            match self.propagate(sys, s, m, t, step, &mut NoThrust, None) {
                Ok(r) => {
                    s = r.state;
                    m = r.mass;
                    t = r.time;
                    out.push((t, s.rebased(sys, display_frame, t).position));
                    if r.event != PropagationEvent::Completed {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::{propagate_kepler, OrbitalElements};
    use crate::presets;

    #[test]
    fn matches_kepler_when_perturbations_are_small() {
        // Low Earth orbit for one hour: third-body perturbations from Moon/Sun
        // over this span are ~metres, so N-body ≈ Kepler.
        let mut sys = presets::sol_system();
        sys.disable_j2 = true; // oblateness is a ~km effect per orbit
        let earth = sys.find("Earth").unwrap();
        let mu = sys.body(earth).mu;
        let r0 = DVec3::new(7.0e6, 0.0, 0.0);
        let v0 = DVec3::new(0.0, (mu / 7.0e6).sqrt(), 0.0);
        let s = OrbitalState { frame: earth, position: r0, velocity: v0 };
        let res = Propagator::default().propagate(&sys, s, 1000.0, UniversalTime::EPOCH, 3600.0, &mut NoThrust, None).unwrap();
        let (rk, _) = propagate_kepler(mu, r0, v0, 3600.0);
        assert_eq!(res.state.frame, earth);
        let err = (res.state.position - rk).length();
        assert!(err < 50.0, "err {err} m");
    }

    #[test]
    fn j2_nodal_regression_matches_theory() {
        // ISS-like orbit: the node regresses ≈ 5°/day because of Earth's bulge.
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let b = sys.body(earth);
        let eq = b.rotation.equator_frame();
        let a = b.j2_radius + 420_000.0;
        let inc = 51.6f64.to_radians();
        let el = OrbitalElements { semi_major_axis: a, eccentricity: 0.0, inclination: inc, longitude_of_ascending_node: 0.0, argument_of_periapsis: 0.0, true_anomaly: 0.0 };
        let (r, v) = el.to_state(b.mu);
        let s = OrbitalState { frame: earth, position: eq.rotate(r), velocity: eq.rotate(v) };
        let day = 86_400.0;
        let res = Propagator::default().propagate(&sys, s, 1000.0, UniversalTime::EPOCH, day, &mut NoThrust, None).unwrap();
        let inv = eq.conjugate();
        let h = inv.rotate(res.state.position).cross(inv.rotate(res.state.velocity));
        let node = DVec3::Z.cross(h);
        let measured = node.y.atan2(node.x).to_degrees();
        let n = (b.mu / (a * a * a)).sqrt();
        let theory = (-1.5 * n * b.j2 * (b.j2_radius / a).powi(2) * inc.cos() * day).to_degrees();
        assert!((measured - theory).abs() < 0.05 * theory.abs(), "measured {measured}°/day, theory {theory}°/day");
    }

    #[test]
    fn burn_under_warp_matches_rocket_equation() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let mu = sys.body(earth).mu;
        let r0 = DVec3::new(7.0e6, 0.0, 0.0);
        let v0 = DVec3::new(0.0, (mu / 7.0e6).sqrt(), 0.0);
        let s = OrbitalState { frame: earth, position: r0, velocity: v0 };
        let isp = 350.0;
        let thrust = 50_000.0;
        let mdot = thrust / (isp * crate::constants::G0);
        let burn_time = 60.0;
        let m0 = 10_000.0;
        let mut burn = ProgradeBurn { thrust, mass_flow: mdot, min_mass: 0.0 };
        let res = Propagator::default().propagate(&sys, s, m0, UniversalTime::EPOCH, burn_time, &mut burn, None).unwrap();
        let m1 = m0 - mdot * burn_time;
        assert!((res.mass - m1).abs() < 1e-6);
        // Specific orbital energy gain should match Δv ≈ Isp g0 ln(m0/m1) applied prograde
        let dv = isp * crate::constants::G0 * (m0 / m1).ln();
        let e0 = v0.length_squared() / 2.0 - mu / r0.length();
        let e1 = res.state.velocity.length_squared() / 2.0 - mu / res.state.position.length();
        let expected = (v0.length() + dv).powi(2) / 2.0 - v0.length_squared() / 2.0; // impulsive approx
        assert!(((e1 - e0) - expected).abs() / expected < 0.01);
    }

    #[test]
    fn detects_impact() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let s = OrbitalState { frame: earth, position: DVec3::new(6.371e6 + 100_000.0, 0.0, 0.0), velocity: DVec3::ZERO };
        let res = Propagator::default().propagate(&sys, s, 1000.0, UniversalTime::EPOCH, 10_000.0, &mut NoThrust, None).unwrap();
        match res.event {
            PropagationEvent::Impact { body, .. } => assert_eq!(body, earth),
            e => panic!("expected impact, got {e:?}"),
        }
        let alt = res.state.position.length() - 6.371e6;
        assert!(alt.abs() < 5.0, "impact altitude {alt}");
    }
}
