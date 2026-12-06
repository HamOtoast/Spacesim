//! Star systems and celestial bodies.
//!
//! Planets and moons move on analytic Keplerian "rails" relative to their
//! parent. That makes them perfectly stable, deterministic and evaluable at any
//! time in O(depth) — warping a million years ahead costs the same as one tick.
//!
//! **Vessels, however, feel the gravity of every body at once** (see
//! [`crate::trajectory`]). There are no spheres of influence in the physics, so
//! Lagrange points, halo orbits, lunar perturbations, gravity-assist subtleties
//! and capture orbits all exist naturally. SOIs are still computed, but only to
//! pick a precise reference frame and for the map UI.

use crate::aero::Atmosphere;
use crate::frames::GalacticPos;
use crate::math::{DQuat, DVec3};
use crate::orbit::{laplace_soi, propagate_kepler, OrbitalElements};
use crate::time::UniversalTime;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BodyId(pub usize);

/// A body's analytic orbit around its parent.
#[derive(Clone, Copy, Debug)]
pub struct RailsOrbit {
    pub epoch: UniversalTime,
    pub r0: DVec3,
    pub v0: DVec3,
    /// mu_parent + mu_body (proper two-body motion)
    pub mu: f64,
    pub period: Option<f64>,
    pub elements: OrbitalElements,
}

impl RailsOrbit {
    pub fn new(elements: OrbitalElements, mu: f64, epoch: UniversalTime) -> Self {
        let (r0, v0) = elements.to_state(mu);
        let period = if elements.eccentricity < 1.0 { Some(elements.period(mu)) } else { None };
        Self { epoch, r0, v0, mu, period, elements }
    }

    pub fn state_at(&self, t: UniversalTime) -> (DVec3, DVec3) {
        let (whole, frac) = t.whole_seconds_since(self.epoch);
        let dt = match self.period {
            // exact modular reduction using the integer part separately
            Some(p) => ((whole as f64) % p + frac) % p,
            None => whole as f64 + frac,
        };
        propagate_kepler(self.mu, self.r0, self.v0, dt)
    }
}

/// Uniform rotation about a fixed (inertial) axis.
#[derive(Clone, Copy, Debug)]
pub struct Rotation {
    /// Unit rotation axis (north pole) in the system's inertial frame.
    pub axis: DVec3,
    /// Sidereal rotation period [s]. Negative = retrograde. 0 = not rotating.
    pub period: f64,
    /// Rotation angle at UT = 0.
    pub angle_at_epoch: f64,
}

impl Default for Rotation {
    fn default() -> Self {
        Self { axis: DVec3::Z, period: 0.0, angle_at_epoch: 0.0 }
    }
}

impl Rotation {
    pub fn angular_velocity(&self) -> DVec3 {
        if self.period == 0.0 {
            DVec3::ZERO
        } else {
            self.axis * (TAU / self.period)
        }
    }

    /// Orientation mapping body-fixed coordinates (Z = north pole, X = prime
    /// meridian) to inertial.
    pub fn orientation(&self, t: UniversalTime) -> DQuat {
        let tilt = DQuat::from_rotation_arc(DVec3::Z, self.axis);
        let angle = if self.period == 0.0 {
            self.angle_at_epoch
        } else {
            let p = self.period.abs();
            let (whole, frac) = t.whole_seconds_since(UniversalTime::EPOCH);
            let phase = ((whole as f64) % p + frac) / p;
            self.angle_at_epoch + TAU * phase * self.period.signum()
        };
        DQuat::from_axis_angle(self.axis, angle) * tilt
    }
}

#[derive(Clone, Debug)]
pub struct CelestialBody {
    pub name: String,
    /// Gravitational parameter G·M [m³/s²]
    pub mu: f64,
    pub radius: f64,
    pub parent: Option<BodyId>,
    pub orbit: Option<RailsOrbit>,
    pub rotation: Rotation,
    pub atmosphere: Option<Atmosphere>,
    /// Computed: Laplace sphere-of-influence radius (frame selection / UI only).
    pub soi_radius: f64,
}

impl CelestialBody {
    pub fn new(name: &str, mu: f64, radius: f64) -> Self {
        Self {
            name: name.to_string(),
            mu,
            radius,
            parent: None,
            orbit: None,
            rotation: Rotation::default(),
            atmosphere: None,
            soi_radius: f64::INFINITY,
        }
    }
    pub fn with_rotation(mut self, axis: DVec3, period: f64) -> Self {
        self.rotation = Rotation { axis: axis.normalize(), period, angle_at_epoch: 0.0 };
        self
    }
    pub fn with_atmosphere(mut self, a: Atmosphere) -> Self {
        self.atmosphere = Some(a);
        self
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyKinematics {
    pub position: DVec3,
    pub velocity: DVec3,
    pub acceleration: DVec3,
}

#[derive(Clone, Debug)]
pub struct StarSystem {
    pub name: String,
    /// Position of the system root in the galaxy.
    pub position: GalacticPos,
    /// Velocity of the system root in the galactic rest frame [m/s].
    pub velocity: DVec3,
    pub bodies: Vec<CelestialBody>,
    /// Beyond this distance from the root, vessels transition to interstellar space.
    pub boundary_radius: f64,
}

impl StarSystem {
    pub const ROOT: BodyId = BodyId(0);

    pub fn new(name: &str, position: GalacticPos, root: CelestialBody, boundary_radius: f64) -> Self {
        let mut root = root;
        root.parent = None;
        root.orbit = None;
        root.soi_radius = boundary_radius;
        Self { name: name.to_string(), position, velocity: DVec3::ZERO, bodies: vec![root], boundary_radius }
    }

    pub fn add_body(&mut self, mut body: CelestialBody, parent: BodyId, elements: OrbitalElements, epoch: UniversalTime) -> BodyId {
        body.parent = Some(parent);
        // placeholder orbit; `rebuild_orbits` sets the correct two-body mu
        body.orbit = Some(RailsOrbit::new(elements, self.bodies[parent.0].mu + body.mu, epoch));
        self.bodies.push(body);
        self.rebuild_orbits();
        BodyId(self.bodies.len() - 1)
    }

    /// Total gravitational parameter of a body plus everything orbiting it.
    pub fn subtree_mu(&self, id: BodyId) -> f64 {
        self.bodies[id.0].mu + self.children(id).map(|c| self.subtree_mu(c)).sum::<f64>()
    }

    /// Each rails orbit describes the *barycentre of the child's subtree*
    /// around the parent body, with mu = mu_parent + mu_child_subtree.
    fn rebuild_orbits(&mut self) {
        for i in 1..self.bodies.len() {
            let parent = self.bodies[i].parent.unwrap();
            let mu_parent = self.bodies[parent.0].mu;
            let mu_sub = self.subtree_mu(BodyId(i));
            let o = self.bodies[i].orbit.unwrap();
            self.bodies[i].orbit = Some(RailsOrbit::new(o.elements, mu_parent + mu_sub, o.epoch));
            let soi = laplace_soi(o.elements.semi_major_axis.abs(), mu_sub, mu_parent);
            self.bodies[i].soi_radius = soi.min(self.bodies[parent.0].soi_radius);
        }
    }

    pub fn body(&self, id: BodyId) -> &CelestialBody {
        &self.bodies[id.0]
    }

    pub fn find(&self, name: &str) -> Option<BodyId> {
        self.bodies.iter().position(|b| b.name == name).map(BodyId)
    }

    pub fn children(&self, id: BodyId) -> impl Iterator<Item = BodyId> + '_ {
        self.bodies.iter().enumerate().filter(move |(_, b)| b.parent == Some(id)).map(|(i, _)| BodyId(i))
    }

    /// Path from `id` up to the root, inclusive.
    pub fn ancestors(&self, id: BodyId) -> Vec<BodyId> {
        let mut v = vec![id];
        let mut cur = id;
        while let Some(p) = self.bodies[cur.0].parent {
            v.push(p);
            cur = p;
        }
        v
    }

    /// Position, velocity and acceleration of every body relative to the
    /// system barycentre (an inertial frame).
    ///
    /// Hierarchical barycentric rails: for a body `i` with subtree barycentre
    /// `B_i` and children `c` (whose subtree barycentres sit at `r_c` from `i`):
    ///     P_i = B_i − Σ_c (M_c / M_i,subtree) · r_c
    /// so a planet wobbles around the planet–moon barycentre and the star
    /// wobbles around the system barycentre. Each body's kinematic acceleration
    /// therefore includes the pull of its own satellites, which keeps the
    /// rails consistent with the N-body gravity field felt by vessels.
    pub fn kinematics(&self, t: UniversalTime) -> Vec<BodyKinematics> {
        let n = self.bodies.len();
        let mut bary = vec![BodyKinematics::default(); n];
        let mut out = vec![BodyKinematics::default(); n];
        let mut rel = vec![BodyKinematics::default(); n];
        let mut sub_mu = vec![0.0; n];
        for i in (0..n).rev() {
            sub_mu[i] += self.bodies[i].mu;
            if let Some(p) = self.bodies[i].parent {
                sub_mu[p.0] += sub_mu[i];
            }
        }
        for i in 1..n {
            let o = self.bodies[i].orbit.as_ref().unwrap();
            let (r, v) = o.state_at(t);
            let a = -r * (o.mu / r.length().powi(3));
            rel[i] = BodyKinematics { position: r, velocity: v, acceleration: a };
        }
        for i in 0..n {
            let mut k = bary[i];
            for c in self.children(BodyId(i)) {
                let w = sub_mu[c.0] / sub_mu[i];
                k.position -= rel[c.0].position * w;
                k.velocity -= rel[c.0].velocity * w;
                k.acceleration -= rel[c.0].acceleration * w;
            }
            out[i] = k;
            for c in self.children(BodyId(i)) {
                bary[c.0] = BodyKinematics {
                    position: k.position + rel[c.0].position,
                    velocity: k.velocity + rel[c.0].velocity,
                    acceleration: k.acceleration + rel[c.0].acceleration,
                };
            }
        }
        out
    }

    /// Position & velocity of body `a` relative to body `b`.
    pub fn state_relative(&self, a: BodyId, b: BodyId, t: UniversalTime) -> (DVec3, DVec3) {
        if a == b {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let k = self.kinematics(t);
        (k[a.0].position - k[b.0].position, k[a.0].velocity - k[b.0].velocity)
    }

    /// Inertial acceleration of a body (needed because a vessel stored relative
    /// to a moving body lives in a non-inertial, translating frame).
    pub fn body_acceleration(&self, id: BodyId, t: UniversalTime) -> DVec3 {
        self.kinematics(t)[id.0].acceleration
    }

    /// Positions of all bodies relative to `frame`.
    pub fn positions_relative_to(&self, frame: BodyId, t: UniversalTime) -> Vec<DVec3> {
        let k = self.kinematics(t);
        let f = k[frame.0].position;
        k.iter().map(|b| b.position - f).collect()
    }

    /// Total gravitational acceleration at `pos` (relative to `frame`) from every
    /// body, minus the frame body's own acceleration. Result is the acceleration
    /// *as seen in the frame* (non-rotating, translating with the body).
    pub fn gravity_in_frame(&self, frame: BodyId, pos: DVec3, t: UniversalTime) -> DVec3 {
        let k = self.kinematics(t);
        let f = k[frame.0].position;
        let mut a = DVec3::ZERO;
        for (b, bk) in self.bodies.iter().zip(k.iter()) {
            let d = pos - (bk.position - f);
            let r2 = d.length_squared();
            if r2 > 0.0 {
                a -= d * (b.mu / (r2 * r2.sqrt()));
            }
        }
        a - k[frame.0].acceleration
    }

    /// Choose the most convenient reference body for a point (deepest SOI that
    /// contains it). `current` gets 5% hysteresis so frames don't flicker.
    /// Changing frames does *not* change physics — this is bookkeeping only.
    pub fn dominant_body(&self, frame: BodyId, pos: DVec3, t: UniversalTime, current: Option<BodyId>) -> BodyId {
        let body_pos = self.positions_relative_to(frame, t);
        let in_soi = |id: BodyId| {
            let hysteresis = if Some(id) == current { 1.05 } else { 1.0 };
            (pos - body_pos[id.0]).length() < self.bodies[id.0].soi_radius * hysteresis
        };
        let mut best = Self::ROOT;
        loop {
            match self.children(best).find(|&c| in_soi(c)) {
                Some(c) => best = c,
                None => return best,
            }
        }
    }

    /// Velocity of the surface / air at `pos` relative to body `id` (co-rotation).
    pub fn surface_velocity(&self, id: BodyId, pos_rel_body: DVec3) -> DVec3 {
        self.bodies[id.0].rotation.angular_velocity().cross(pos_rel_body)
    }

    /// Body-relative inertial-axes position of a surface point.
    pub fn surface_position(&self, id: BodyId, lat: f64, lon: f64, altitude: f64, t: UniversalTime) -> DVec3 {
        let b = &self.bodies[id.0];
        let r = b.radius + altitude;
        let local = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()) * r;
        b.rotation.orientation(t).rotate(local)
    }

    /// Latitude, longitude, altitude of a body-relative inertial position.
    pub fn lat_lon_alt(&self, id: BodyId, pos_rel_body: DVec3, t: UniversalTime) -> (f64, f64, f64) {
        let b = &self.bodies[id.0];
        let local = b.rotation.orientation(t).conjugate().rotate(pos_rel_body);
        let r = local.length();
        ((local.z / r).asin(), local.y.atan2(local.x), r - b.radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    #[test]
    fn moon_relative_state_is_precise() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let moon = sys.find("Moon").unwrap();
        let t = UniversalTime::from_seconds(1.0e9);
        let (r, _) = sys.state_relative(moon, earth, t);
        assert!(r.length() > 3.5e8 && r.length() < 4.1e8);
        let (r2, _) = sys.state_relative(earth, moon, t);
        assert!((r + r2).length() == 0.0);
    }

    #[test]
    fn dominant_body_selection() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let moon = sys.find("Moon").unwrap();
        let t = UniversalTime::EPOCH;
        let near_earth = DVec3::new(7.0e6, 0.0, 0.0);
        assert_eq!(sys.dominant_body(earth, near_earth, t, None), earth);
        let (moon_pos, _) = sys.state_relative(moon, earth, t);
        let near_moon = moon_pos + DVec3::new(2.0e6, 0.0, 0.0);
        assert_eq!(sys.dominant_body(earth, near_moon, t, None), moon);
        let deep = DVec3::new(5.0e10, 0.0, 0.0);
        assert_eq!(sys.dominant_body(earth, deep, t, None), StarSystem::ROOT);
    }

    #[test]
    fn surface_round_trip() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let t = UniversalTime::from_seconds(12345.6);
        let p = sys.surface_position(earth, 0.5, -1.2, 100.0, t);
        let (lat, lon, alt) = sys.lat_lon_alt(earth, p, t);
        assert!((lat - 0.5).abs() < 1e-12 && (lon + 1.2).abs() < 1e-12 && (alt - 100.0).abs() < 1e-6);
    }
}
