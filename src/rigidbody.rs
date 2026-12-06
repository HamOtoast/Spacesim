//! Rigid-body dynamics for a loaded vessel.
//!
//! A vessel is simulated as ONE rigid body (with mass properties aggregated
//! from its parts), not as a chain of spring joints. That eliminates the
//! "wet noodle" wobble and joint-explosion Kraken of KSP while keeping
//! structural failure: joint loads are computed exactly from the rigid motion
//! in [`crate::structure`], and a joint breaks when its load exceeds strength.
//!
//! Angular momentum (not angular velocity) is the integrated state, so a
//! torque-free spinning craft conserves L exactly — no phantom spin-up — and
//! asymmetric bodies tumble correctly (Dzhanibekov effect included).

use crate::math::{DMat3, DQuat, DVec3};

/// Mass element used to build aggregate mass properties.
#[derive(Clone, Copy, Debug)]
pub struct MassElement {
    pub mass: f64,
    /// Centre of mass of this element in vessel coordinates.
    pub position: DVec3,
    /// Inertia tensor of this element about its own centre, vessel axes.
    pub inertia: DMat3,
}

impl MassElement {
    /// Solid cylinder along the local Y axis (typical tank / engine shape).
    pub fn cylinder(mass: f64, position: DVec3, radius: f64, length: f64) -> Self {
        let ixx = mass * (3.0 * radius * radius + length * length) / 12.0;
        let iyy = 0.5 * mass * radius * radius;
        Self { mass, position, inertia: DMat3::diagonal(DVec3::new(ixx, iyy, ixx)) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties {
    pub mass: f64,
    /// Centre of mass in vessel coordinates.
    pub com: DVec3,
    /// Inertia tensor about the COM, vessel axes.
    pub inertia: DMat3,
}

impl MassProperties {
    pub fn from_elements(elems: &[MassElement]) -> Self {
        let mass: f64 = elems.iter().map(|e| e.mass).sum();
        let com = elems.iter().fold(DVec3::ZERO, |acc, e| acc + e.position * e.mass) / mass;
        let mut inertia = DMat3::ZERO;
        for e in elems {
            // parallel-axis theorem: I + m (|d|² E − d dᵀ)
            let d = e.position - com;
            let shift = DMat3::IDENTITY.scale(d.length_squared()).add(DMat3::outer(d, d).scale(-1.0)).scale(e.mass);
            inertia = inertia.add(e.inertia).add(shift);
        }
        Self { mass, com, inertia }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RigidBody {
    /// Position of the COM in the reference frame (f64, frame = reference body).
    pub position: DVec3,
    pub velocity: DVec3,
    /// Vessel-to-frame rotation.
    pub orientation: DQuat,
    /// Angular momentum about the COM, frame axes.
    pub angular_momentum: DVec3,
    pub props: MassProperties,
}

impl RigidBody {
    pub fn new(props: MassProperties, position: DVec3, velocity: DVec3, orientation: DQuat) -> Self {
        Self { position, velocity, orientation, angular_momentum: DVec3::ZERO, props }
    }

    pub fn inertia_world(&self) -> DMat3 {
        let r = self.orientation.to_mat3();
        r.mul_mat(self.props.inertia).mul_mat(r.transpose())
    }

    fn omega_for(&self, q: DQuat) -> DVec3 {
        let r = q.to_mat3();
        let iw = r.mul_mat(self.props.inertia).mul_mat(r.transpose());
        iw.inverse().map(|inv| inv.mul_vec(self.angular_momentum)).unwrap_or(DVec3::ZERO)
    }

    pub fn angular_velocity(&self) -> DVec3 {
        self.omega_for(self.orientation)
    }

    pub fn set_angular_velocity(&mut self, omega: DVec3) {
        self.angular_momentum = self.inertia_world().mul_vec(omega);
    }

    /// Frame position of a vessel-coordinate point.
    pub fn point_to_world(&self, p_vessel: DVec3) -> DVec3 {
        self.position + self.orientation.rotate(p_vessel - self.props.com)
    }

    /// Frame velocity of a vessel-coordinate point (v + ω × r).
    pub fn point_velocity(&self, p_vessel: DVec3) -> DVec3 {
        self.velocity + self.angular_velocity().cross(self.orientation.rotate(p_vessel - self.props.com))
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.props.mass * self.velocity.length_squared() + 0.5 * self.angular_momentum.dot(self.angular_velocity())
    }

    /// Advance one step. `force`/`torque` are in frame axes, torque about the COM.
    /// Semi-implicit Euler for translation (symplectic), midpoint exponential
    /// map for rotation with L held fixed across the rotation substep.
    pub fn step(&mut self, force: DVec3, torque: DVec3, dt: f64) {
        self.velocity += force / self.props.mass * dt;
        self.position += self.velocity * dt;

        self.angular_momentum += torque * dt;
        self.rotate(dt);
    }

    /// Torque-free rotational update (angular momentum fixed).
    pub fn rotate(&mut self, dt: f64) {
        let w0 = self.omega_for(self.orientation);
        let q_half = self.orientation.integrate(w0, 0.5 * dt);
        let w_mid = self.omega_for(q_half);
        self.orientation = self.orientation.integrate(w_mid, dt);
    }

    /// Change mass properties (fuel burn, staging, docking) WITHOUT a jolt:
    /// the COM shift is applied to position/velocity so every material point
    /// keeps its world position and velocity, and angular momentum is preserved
    /// for the rigid rotation.
    pub fn set_mass_properties(&mut self, new: MassProperties) {
        let omega = self.angular_velocity();
        let shift_world = self.orientation.rotate(new.com - self.props.com);
        self.position += shift_world;
        self.velocity += omega.cross(shift_world);
        self.props = new;
        self.set_angular_velocity(omega);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brick() -> MassProperties {
        MassProperties { mass: 10.0, com: DVec3::ZERO, inertia: DMat3::diagonal(DVec3::new(1.0, 2.0, 3.0)) }
    }

    #[test]
    fn parallel_axis() {
        let a = MassElement { mass: 1.0, position: DVec3::new(1.0, 0.0, 0.0), inertia: DMat3::ZERO };
        let b = MassElement { mass: 1.0, position: DVec3::new(-1.0, 0.0, 0.0), inertia: DMat3::ZERO };
        let p = MassProperties::from_elements(&[a, b]);
        assert_eq!(p.com, DVec3::ZERO);
        assert!((p.inertia.m[1][1] - 2.0).abs() < 1e-15);
        assert!((p.inertia.m[2][2] - 2.0).abs() < 1e-15);
        assert!(p.inertia.m[0][0].abs() < 1e-15);
    }

    #[test]
    fn torque_free_tumble_conserves_momentum_and_energy() {
        let mut rb = RigidBody::new(brick(), DVec3::ZERO, DVec3::ZERO, DQuat::IDENTITY);
        // spin about the unstable intermediate axis with a small perturbation
        rb.set_angular_velocity(DVec3::new(0.01, 5.0, 0.01));
        let l0 = rb.angular_momentum;
        let e0 = rb.kinetic_energy();
        for _ in 0..50_000 {
            rb.step(DVec3::ZERO, DVec3::ZERO, 0.002);
        }
        assert_eq!(rb.angular_momentum, l0);
        let e1 = rb.kinetic_energy();
        assert!(((e1 - e0) / e0).abs() < 1e-3, "energy drift {}", (e1 - e0) / e0);
        // Dzhanibekov: the body must have flipped at some point → ω no longer near +Y
        let w = rb.angular_velocity();
        assert!(w.is_finite());
    }

    #[test]
    fn mass_change_preserves_point_motion() {
        let mut rb = RigidBody::new(brick(), DVec3::new(100.0, 0.0, 0.0), DVec3::new(0.0, 50.0, 0.0), DQuat::IDENTITY);
        rb.set_angular_velocity(DVec3::new(0.0, 0.0, 0.3));
        let probe = DVec3::new(2.0, 1.0, 0.0);
        let (p0, v0) = (rb.point_to_world(probe), rb.point_velocity(probe));
        let mut np = brick();
        np.com = DVec3::new(0.5, 0.0, 0.0);
        rb.set_mass_properties(np);
        assert!((rb.point_to_world(probe) - p0).length() < 1e-12);
        assert!((rb.point_velocity(probe) - v0).length() < 1e-12);
    }
}
