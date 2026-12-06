//! Vessels: parts, engines, propellant, staging, and the loaded-physics step.

use crate::aero;
use crate::constants::G0;
use crate::math::{DQuat, DVec3};
use crate::rigidbody::{MassElement, MassProperties, RigidBody};
use crate::structure::{joint_loads, JointLoad, StructNode};
use crate::system::{BodyId, StarSystem};
use crate::time::UniversalTime;
use crate::trajectory::{AeroProfile, OrbitalState, ThrustModel};

#[derive(Clone, Copy, Debug)]
pub struct Engine {
    pub thrust_vacuum: f64,
    pub isp_vacuum: f64,
    pub isp_sea_level: f64,
    /// Thrust direction (direction the force pushes the vessel), vessel axes.
    pub direction: DVec3,
    pub throttle: f64,
    pub active: bool,
}

impl Engine {
    /// Isp interpolated by ambient pressure (1 atm = sea level).
    pub fn isp(&self, pressure: f64) -> f64 {
        let k = (pressure / 101_325.0).clamp(0.0, 1.0);
        self.isp_vacuum + (self.isp_sea_level - self.isp_vacuum) * k
    }
    /// Propellant flow is set by the turbopumps (throttle), thrust varies with back-pressure.
    pub fn mass_flow(&self) -> f64 {
        if self.active {
            self.thrust_vacuum * self.throttle.clamp(0.0, 1.0) / (self.isp_vacuum * G0)
        } else {
            0.0
        }
    }
    pub fn thrust(&self, pressure: f64) -> f64 {
        self.mass_flow() * self.isp(pressure) * G0
    }
}

#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub parent: Option<usize>,
    /// Part centre of mass, vessel coordinates [m].
    pub position: DVec3,
    /// Joint location to parent, vessel coordinates.
    pub attach_point: DVec3,
    pub dry_mass: f64,
    pub propellant: f64,
    pub radius: f64,
    pub length: f64,
    pub drag_cd: f64,
    pub max_joint_force: f64,
    pub max_joint_torque: f64,
    pub engine: Option<Engine>,
    pub decoupler: bool,
}

impl Part {
    pub fn new(name: &str, parent: Option<usize>, position: DVec3, dry_mass: f64, radius: f64, length: f64) -> Self {
        Self {
            name: name.into(),
            parent,
            position,
            attach_point: position - DVec3::Y * (length * 0.5),
            dry_mass,
            propellant: 0.0,
            radius,
            length,
            drag_cd: 0.3,
            max_joint_force: 5.0e6,
            max_joint_torque: 2.0e6,
            engine: None,
            decoupler: false,
        }
    }
    pub fn mass(&self) -> f64 {
        self.dry_mass + self.propellant
    }
    pub fn frontal_area(&self) -> f64 {
        std::f64::consts::PI * self.radius * self.radius
    }
}

/// A vessel sitting on a surface. While landed it is locked to the rotating
/// ground — no sliding, no ground jitter, no "landed vessel explodes on load".
#[derive(Clone, Copy, Debug)]
pub struct LandedState {
    pub body: BodyId,
    /// COM position in body-fixed (rotating) coordinates.
    pub body_fixed_position: DVec3,
    /// Vessel orientation relative to the body-fixed frame.
    pub body_fixed_orientation: DQuat,
}

#[derive(Clone, Debug)]
pub struct Vessel {
    pub name: String,
    pub parts: Vec<Part>,
    /// Translational + rotational state. Position/velocity are relative to `frame`.
    pub body: RigidBody,
    pub frame: BodyId,
    pub landed: Option<LandedState>,
    /// Commanded torque from the player (reaction wheels / RCS), vessel axes [N·m].
    pub control_torque: DVec3,
    /// SAS: hold the vessel's +Y axis along this direction (frame axes).
    pub attitude_hold: Option<DVec3>,
    /// Maximum torque SAS can command (reaction wheels + engine gimbal) [N·m].
    pub max_control_torque: f64,
}

#[derive(Clone, Debug, Default)]
pub struct StepReport {
    pub joint_loads: Vec<JointLoad>,
    /// Parts whose joint to the parent failed this step.
    pub failed_joints: Vec<usize>,
    pub aero: aero::AeroResult,
    pub crashed: bool,
    pub lifted_off: bool,
    pub touched_down: bool,
    pub max_heat_flux: f64,
}

impl Vessel {
    pub fn new(name: &str, parts: Vec<Part>, frame: BodyId, position: DVec3, velocity: DVec3, orientation: DQuat) -> Self {
        for (i, p) in parts.iter().enumerate() {
            if let Some(par) = p.parent {
                assert!(par < i, "part {i} '{}' must come after its parent", p.name);
            }
        }
        assert!(parts.first().map(|p| p.parent.is_none()).unwrap_or(false), "part 0 must be the root");
        let props = Self::mass_properties_of(&parts);
        Self {
            name: name.into(),
            parts,
            body: RigidBody::new(props, position, velocity, orientation),
            frame,
            landed: None,
            control_torque: DVec3::ZERO,
            attitude_hold: None,
            max_control_torque: 0.0,
        }
    }

    pub fn mass_properties_of(parts: &[Part]) -> MassProperties {
        let elems: Vec<MassElement> = parts
            .iter()
            .map(|p| MassElement::cylinder(p.mass(), p.position, p.radius, p.length))
            .collect();
        MassProperties::from_elements(&elems)
    }

    pub fn mass(&self) -> f64 {
        self.body.props.mass
    }
    pub fn dry_mass(&self) -> f64 {
        self.parts.iter().map(|p| p.dry_mass).sum()
    }
    pub fn propellant(&self) -> f64 {
        self.parts.iter().map(|p| p.propellant).sum()
    }

    pub fn orbital_state(&self) -> OrbitalState {
        OrbitalState { frame: self.frame, position: self.body.position, velocity: self.body.velocity }
    }

    pub fn set_orbital_state(&mut self, s: OrbitalState) {
        self.frame = s.frame;
        self.body.position = s.position;
        self.body.velocity = s.velocity;
    }

    pub fn set_throttle(&mut self, throttle: f64) {
        for p in &mut self.parts {
            if let Some(e) = &mut p.engine {
                e.throttle = throttle.clamp(0.0, 1.0);
            }
        }
    }

    /// Parts that share propellant with `part`: everything connected to it
    /// without passing through a decoupler. This is what lets an upper stage
    /// keep its fuel while the booster burns.
    pub fn fuel_group(&self, part: usize) -> Vec<usize> {
        let n = self.parts.len();
        let mut seen = vec![false; n];
        let mut stack = vec![part];
        seen[part] = true;
        while let Some(i) = stack.pop() {
            let visit = |j: usize, seen: &mut Vec<bool>, stack: &mut Vec<usize>| {
                if !seen[j] && !self.parts[j].decoupler {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if let Some(p) = self.parts[i].parent {
                visit(p, &mut seen, &mut stack);
            }
            for (j, c) in self.parts.iter().enumerate() {
                if c.parent == Some(i) {
                    visit(j, &mut seen, &mut stack);
                }
            }
        }
        (0..n).filter(|&i| seen[i]).collect()
    }

    fn group_propellant(&self, part: usize) -> f64 {
        self.fuel_group(part).iter().map(|&i| self.parts[i].propellant).sum()
    }

    /// Indices of engines that are active, throttled up and have fuel.
    pub fn firing_engines(&self) -> Vec<usize> {
        (0..self.parts.len())
            .filter(|&i| {
                self.parts[i].engine.map(|e| e.active && e.throttle > 0.0).unwrap_or(false) && self.group_propellant(i) > 0.0
            })
            .collect()
    }

    /// Propellant reachable by the currently firing engines.
    pub fn available_propellant(&self) -> f64 {
        let mut in_use = vec![false; self.parts.len()];
        for e in self.firing_engines() {
            for i in self.fuel_group(e) {
                in_use[i] = true;
            }
        }
        (0..self.parts.len()).filter(|&i| in_use[i]).map(|i| self.parts[i].propellant).sum()
    }

    pub fn total_mass_flow(&self) -> f64 {
        self.firing_engines().iter().map(|&i| self.parts[i].engine.unwrap().mass_flow()).sum()
    }

    /// Thrust force (vessel axes) and torque about the COM (vessel axes).
    pub fn thrust(&self, pressure: f64) -> (DVec3, DVec3) {
        let com = self.body.props.com;
        let mut f = DVec3::ZERO;
        let mut tq = DVec3::ZERO;
        for i in self.firing_engines() {
            let p = &self.parts[i];
            let e = p.engine.unwrap();
            let fe = e.direction.normalize() * e.thrust(pressure);
            f += fe;
            tq += (p.position - com).cross(fe);
        }
        (f, tq)
    }

    /// Remove propellant that the firing engines burned. Each engine drains
    /// its own fuel group proportionally; mass properties update without a jolt.
    pub fn consume_propellant(&mut self, amount: f64) {
        if amount <= 0.0 {
            return;
        }
        let engines = self.firing_engines();
        let total_flow: f64 = engines.iter().map(|&i| self.parts[i].engine.unwrap().mass_flow()).sum();
        if total_flow <= 0.0 {
            return;
        }
        for &e in &engines {
            let share = amount * self.parts[e].engine.unwrap().mass_flow() / total_flow;
            let group = self.fuel_group(e);
            let avail: f64 = group.iter().map(|&i| self.parts[i].propellant).sum();
            let k = (1.0 - share / avail).max(0.0);
            for i in group {
                self.parts[i].propellant *= k;
            }
        }
        self.refresh_mass();
    }

    pub fn refresh_mass(&mut self) {
        let props = Self::mass_properties_of(&self.parts);
        self.body.set_mass_properties(props);
    }

    pub fn aero_profile(&self) -> AeroProfile {
        let p = self.parts.iter().max_by(|a, b| a.frontal_area().total_cmp(&b.frontal_area())).unwrap();
        AeroProfile { cd0: p.drag_cd, area: p.frontal_area(), nose_radius: p.radius }
    }

    // ---------------------------------------------------------------- landing

    pub fn land(&mut self, sys: &StarSystem, body: BodyId, t: UniversalTime) {
        let s = self.orbital_state().rebased(sys, body, t);
        let rot = sys.body(body).rotation.orientation(t);
        self.landed = Some(LandedState {
            body,
            body_fixed_position: rot.conjugate().rotate(s.position),
            body_fixed_orientation: rot.conjugate() * self.body.orientation,
        });
        self.sync_landed(sys, t);
    }

    /// Place a vessel upright on the surface at latitude/longitude.
    pub fn place_on_surface(&mut self, sys: &StarSystem, body: BodyId, lat: f64, lon: f64, t: UniversalTime) {
        // lowest point of the vessel along -Y
        let com = self.body.props.com;
        let bottom = self
            .parts
            .iter()
            .map(|p| p.position.y - p.length * 0.5)
            .fold(f64::INFINITY, f64::min);
        let height = com.y - bottom;
        let up_fixed = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
        let ground = sys.body(body).surface_height(up_fixed);
        let r = sys.body(body).radius + ground + height;
        self.landed = Some(LandedState {
            body,
            body_fixed_position: up_fixed * r,
            body_fixed_orientation: DQuat::from_rotation_arc(DVec3::Y, up_fixed),
        });
        self.frame = body;
        self.body.set_angular_velocity(DVec3::ZERO);
        self.sync_landed(sys, t);
    }

    /// SAS: critically damped PD controller toward `attitude_hold`, with
    /// feed-forward cancellation of known aero torque, saturated at
    /// `max_control_torque`. Returns frame-axes torque.
    fn attitude_control_torque(&self, disturbance: DVec3) -> DVec3 {
        let Some(target) = self.attitude_hold else { return DVec3::ZERO };
        let axis = self.body.orientation.rotate(DVec3::Y);
        let target = target.normalize_or_zero();
        let err_axis = axis.cross(target);
        let angle = err_axis.length().atan2(axis.dot(target));
        let err = err_axis.normalize_or_zero() * angle;
        let omega = self.body.angular_velocity();
        const WN: f64 = 1.5; // rad/s natural frequency
        let i_w = self.body.inertia_world();
        let wanted = i_w.mul_vec(err * (WN * WN) - omega * (2.0 * WN)) - disturbance;
        let mag = wanted.length();
        if mag > self.max_control_torque {
            wanted * (self.max_control_torque / mag)
        } else {
            wanted
        }
    }

    /// Re-attach to a known landed spot at time `t`.
    pub fn land_at_fixed(&mut self, sys: &StarSystem, l: LandedState, t: UniversalTime) {
        self.landed = Some(l);
        self.sync_landed(sys, t);
    }

    /// Keep tumbling/spinning through time warp (KSP freezes rotation on rails).
    /// Torque-free, angular momentum conserved; substeps capped for very long warps.
    pub fn spin_torque_free(&mut self, dt: f64) {
        let w = self.body.angular_velocity().length();
        if w == 0.0 || dt == 0.0 {
            return;
        }
        let n = ((w * dt.abs() / 0.05).ceil() as usize).clamp(1, 20_000);
        let h = dt / n as f64;
        for _ in 0..n {
            self.body.rotate(h);
        }
    }

    fn sync_landed(&mut self, sys: &StarSystem, t: UniversalTime) {
        if let Some(l) = self.landed {
            let b = sys.body(l.body);
            let rot = b.rotation.orientation(t);
            self.frame = l.body;
            self.body.position = rot.rotate(l.body_fixed_position);
            self.body.velocity = sys.surface_velocity(l.body, self.body.position);
            self.body.orientation = rot * l.body_fixed_orientation;
            self.body.set_angular_velocity(b.rotation.angular_velocity());
        }
    }

    // ------------------------------------------------------------ loaded step

    /// One fixed physics step for a loaded vessel (typically dt = 0.02 s).
    ///
    /// Gravity uses a kick-drift-kick leapfrog (2nd-order symplectic), so even
    /// at 50 Hz an orbit doesn't drift. All positions are f64 relative to the
    /// reference body: there is no floating-origin shifting of physics objects.
    pub fn step_loaded(&mut self, sys: &StarSystem, t: UniversalTime, dt: f64) -> StepReport {
        let mut report = StepReport::default();
        let frame_body = sys.body(self.frame);
        let alt = self.body.position.length() - frame_body.radius;
        let atmo = frame_body.atmosphere.as_ref().map(|a| a.sample(alt)).unwrap_or_default();

        let q = self.body.orientation;
        let (thrust_local, thrust_torque_local) = self.thrust(atmo.pressure);
        let thrust_world = q.rotate(thrust_local);

        // ---- landed: locked to ground until thrust beats gravity
        if self.landed.is_some() {
            let g = sys.gravity_in_frame(self.frame, self.body.position, t);
            let up = self.body.position.normalize();
            // need upward thrust larger than weight (plus centrifugal relief)
            let net_up = thrust_world.dot(up) / self.mass() + g.dot(up)
                + sys.surface_velocity(self.frame, self.body.position).length_squared() / self.body.position.length();
            self.consume_propellant(self.total_mass_flow() * dt);
            if net_up > 0.0 {
                self.landed = None;
                report.lifted_off = true;
            } else {
                self.sync_landed(sys, t.add_seconds(dt));
                return report;
            }
        }

        // ---- aerodynamics
        // Axial drag: only the exposed frontal area (the stack shields itself),
        // applied to the leading part. Crossflow drag: every part's side area,
        // applied at the part — this is what produces weathervaning/instability
        // torque depending on where the centre of pressure sits vs the COM.
        let air_omega = frame_body.rotation.angular_velocity();
        let mut aero_force = DVec3::ZERO;
        let mut aero_torque = DVec3::ZERO;
        let mut part_ext = vec![DVec3::ZERO; self.parts.len()]; // vessel axes
        if atmo.density > 0.0 {
            let axis = q.rotate(DVec3::Y);
            let air_com = self.body.velocity - air_omega.cross(self.body.position);
            let v_axial = axis * air_com.dot(axis);
            let lead = if air_com.dot(axis) >= 0.0 {
                (0..self.parts.len()).max_by(|&a, &b| self.parts[a].position.y.total_cmp(&self.parts[b].position.y))
            } else {
                (0..self.parts.len()).min_by(|&a, &b| self.parts[a].position.y.total_cmp(&self.parts[b].position.y))
            }
            .unwrap();
            let max_area = self.parts.iter().map(|p| p.frontal_area()).fold(0.0, f64::max);
            let lp = &self.parts[lead];
            let axial = aero::drag(&atmo, v_axial, lp.drag_cd, max_area, lp.radius);
            aero_force += axial.drag_force;
            part_ext[lead] += q.conjugate().rotate(axial.drag_force);
            report.aero = aero::drag(&atmo, air_com, lp.drag_cd, max_area, lp.radius);
            report.max_heat_flux = report.aero.heat_flux;

            const CD_CROSSFLOW: f64 = 1.2;
            for (i, p) in self.parts.iter().enumerate() {
                let wp = self.body.point_to_world(p.position);
                let air_vel = self.body.point_velocity(p.position) - air_omega.cross(wp);
                let v_lat = air_vel - axis * air_vel.dot(axis);
                let side_area = 2.0 * p.radius * p.length;
                let r = aero::drag(&atmo, v_lat, CD_CROSSFLOW, side_area, p.radius);
                aero_force += r.drag_force;
                aero_torque += (wp - self.body.position).cross(r.drag_force);
                part_ext[i] += q.conjugate().rotate(r.drag_force);
            }
        }
        for i in self.firing_engines() {
            let e = self.parts[i].engine.unwrap();
            part_ext[i] += e.direction.normalize() * e.thrust(atmo.pressure);
        }

        let nongrav_force = thrust_world + aero_force;
        let sas = self.attitude_control_torque(aero_torque);
        let torque = q.rotate(thrust_torque_local + self.control_torque) + aero_torque + sas;

        // ---- kick-drift-kick
        let g0 = sys.gravity_in_frame(self.frame, self.body.position, t);
        self.body.velocity += g0 * (0.5 * dt);
        let omega_before = self.body.angular_velocity();
        self.body.step(nongrav_force, torque, dt);
        let t1 = t.add_seconds(dt);
        let g1 = sys.gravity_in_frame(self.frame, self.body.position, t1);
        self.body.velocity += g1 * (0.5 * dt);

        // ---- propellant
        self.consume_propellant(self.total_mass_flow() * dt);

        // ---- structural loads from the rigid motion
        let omega = self.body.angular_velocity();
        let alpha_world = (omega - omega_before) / dt;
        let qc = self.body.orientation.conjugate();
        let accel_local = qc.rotate(nongrav_force / self.mass());
        let nodes: Vec<StructNode> = self
            .parts
            .iter()
            .enumerate()
            .map(|(i, p)| StructNode {
                parent: p.parent,
                mass: p.mass(),
                position: p.position,
                attach_point: p.attach_point,
                external_force: part_ext[i],
                max_force: p.max_joint_force,
                max_torque: p.max_joint_torque,
            })
            .collect();
        report.joint_loads = joint_loads(&nodes, self.body.props.com, accel_local, qc.rotate(omega), qc.rotate(alpha_world));
        report.failed_joints = report
            .joint_loads
            .iter()
            .enumerate()
            .filter(|(_, l)| l.utilization > 1.0)
            .map(|(i, _)| i)
            .collect();

        // ---- ground contact
        self.check_ground(sys, t1, &mut report);
        report
    }

    fn check_ground(&mut self, sys: &StarSystem, t: UniversalTime, report: &mut StepReport) {
        let body = sys.body(self.frame);
        // quick reject well above the highest terrain
        let reach = self.parts.iter().map(|p| (p.position - self.body.props.com).length() + p.length).fold(0.0, f64::max);
        if self.body.position.length() - reach > body.radius + body.max_surface_height() {
            return;
        }
        let ground = body.radius + sys.surface_height_at(self.frame, self.body.position, t);
        let lowest = self
            .parts
            .iter()
            .map(|p| {
                let bottom = p.position - DVec3::Y * (p.length * 0.5);
                self.body.point_to_world(bottom).length() - ground
            })
            .fold(f64::INFINITY, f64::min);
        let ground_vel = sys.surface_velocity(self.frame, self.body.position);
        let rel = self.body.velocity - ground_vel;
        let descending = rel.dot(self.body.position) < 0.0;
        if lowest < 0.0 && descending {
            const SAFE_SPEED: f64 = 8.0;
            if rel.length() > SAFE_SPEED || body.crush_altitude.is_some() {
                report.crashed = true;
            } else {
                // settle onto the surface
                let up = self.body.position.normalize();
                self.body.position += up * (-lowest);
                self.land(sys, self.frame, t);
                report.touched_down = true;
            }
        }
    }

    // ------------------------------------------------------------- staging

    /// All part indices in the subtree rooted at `root` (inclusive).
    pub fn subtree(&self, root: usize) -> Vec<usize> {
        let mut inside = vec![false; self.parts.len()];
        inside[root] = true;
        for i in root + 1..self.parts.len() {
            if let Some(p) = self.parts[i].parent {
                if inside[p] {
                    inside[i] = true;
                }
            }
        }
        (0..self.parts.len()).filter(|&i| inside[i]).collect()
    }

    /// Detach the subtree at `part` into a new vessel. Momentum and angular
    /// momentum are conserved exactly; `impulse` [N·s] pushes the pieces apart
    /// along the joint (e.g. decoupler springs).
    pub fn split_at(&mut self, part: usize, impulse: f64) -> Vessel {
        assert!(part != 0, "cannot detach the root part");
        let ids = self.subtree(part);
        let mut map = vec![usize::MAX; self.parts.len()];
        let mut new_parts = Vec::new();
        for (new_i, &old_i) in ids.iter().enumerate() {
            map[old_i] = new_i;
            let mut p = self.parts[old_i].clone();
            p.parent = p.parent.map(|x| map[x]).filter(|&x| x != usize::MAX);
            new_parts.push(p);
        }
        new_parts[0].parent = None;

        let omega = self.body.angular_velocity();
        let axis_local = (self.parts[part].position - self.parts[part].attach_point).normalize_or_zero();
        let axis_world = self.body.orientation.rotate(axis_local);

        let props = Self::mass_properties_of(&new_parts);
        let pos = self.body.point_to_world(props.com);
        let vel = self.body.point_velocity(props.com);
        let mut child = Vessel::new(&format!("{} debris", self.name), new_parts, self.frame, pos, vel, self.body.orientation);
        child.body.set_angular_velocity(omega);

        // remove from self (keep order, remap parents)
        let keep: Vec<usize> = (0..self.parts.len()).filter(|i| map[*i] == usize::MAX).collect();
        let mut kmap = vec![usize::MAX; self.parts.len()];
        let mut kept = Vec::new();
        for (ni, &oi) in keep.iter().enumerate() {
            kmap[oi] = ni;
            let mut p = self.parts[oi].clone();
            p.parent = p.parent.map(|x| kmap[x]);
            kept.push(p);
        }
        self.parts = kept;
        self.refresh_mass();

        if impulse != 0.0 {
            child.body.velocity += axis_world * (impulse / child.mass());
            self.body.velocity -= axis_world * (impulse / self.mass());
        }
        child
    }
}

/// Thrust model for propagating a vessel under warp with its engines running,
/// attitude held inertially (SAS "stability" hold).
pub struct VesselWarpThrust {
    pub engines: Vec<(DVec3, Engine)>, // (world direction, engine)
    pub dry_mass: f64,
}

impl VesselWarpThrust {
    pub fn from_vessel(v: &Vessel) -> Self {
        let engines = v
            .firing_engines()
            .into_iter()
            .map(|i| {
                let e = v.parts[i].engine.unwrap();
                (v.body.orientation.rotate(e.direction.normalize()), e)
            })
            .collect();
        // burn stops when the reachable propellant is gone
        Self { engines, dry_mass: v.mass() - v.available_propellant() }
    }
}

impl ThrustModel for VesselWarpThrust {
    fn evaluate(&mut self, _t: UniversalTime, _s: &OrbitalState, mass: f64) -> (DVec3, f64) {
        if mass <= self.dry_mass + 1e-9 {
            return (DVec3::ZERO, 0.0);
        }
        // pressure ignored here; propagator adds drag. Vacuum Isp is used.
        let mut f = DVec3::ZERO;
        let mut mdot = 0.0;
        for (dir, e) in &self.engines {
            f += *dir * e.thrust(0.0);
            mdot += e.mass_flow();
        }
        (f, mdot)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::presets;

    /// Two-stage test rocket, +Y is "up" in vessel axes.
    pub fn test_rocket() -> Vec<Part> {
        let mut engine1 = Part::new("Booster engine", None, DVec3::new(0.0, 1.0, 0.0), 1500.0, 1.25, 2.0);
        engine1.engine = Some(Engine {
            thrust_vacuum: 1.2e6,
            isp_vacuum: 320.0,
            isp_sea_level: 285.0,
            direction: DVec3::Y,
            throttle: 0.0,
            active: true,
        });
        let mut tank1 = Part::new("Booster tank", Some(0), DVec3::new(0.0, 7.0, 0.0), 3000.0, 1.25, 10.0);
        tank1.propellant = 40_000.0;
        let mut dec = Part::new("Decoupler", Some(1), DVec3::new(0.0, 12.25, 0.0), 100.0, 1.25, 0.5);
        dec.decoupler = true;
        let mut tank2 = Part::new("Upper tank", Some(2), DVec3::new(0.0, 14.5, 0.0), 600.0, 1.25, 4.0);
        tank2.propellant = 6_000.0;
        let capsule = Part::new("Capsule", Some(3), DVec3::new(0.0, 17.5, 0.0), 1500.0, 1.25, 2.0);
        vec![engine1, tank1, dec, tank2, capsule]
    }

    #[test]
    fn launch_from_pad_lifts_off_and_climbs() {
        let sys = presets::sol_system();
        let earth = sys.find("Earth").unwrap();
        let t0 = UniversalTime::EPOCH;
        let mut v = Vessel::new("Test", test_rocket(), earth, DVec3::ZERO, DVec3::ZERO, DQuat::IDENTITY);
        v.place_on_surface(&sys, earth, 0.3, 1.0, t0);
        assert!(v.landed.is_some());

        // sits still with engines off
        let mut t = t0;
        for _ in 0..50 {
            v.step_loaded(&sys, t, 0.02);
            t = t.add_seconds(0.02);
        }
        assert!(v.landed.is_some());

        v.set_throttle(1.0);
        let mut lifted = false;
        for _ in 0..1500 {
            let r = v.step_loaded(&sys, t, 0.02);
            t = t.add_seconds(0.02);
            lifted |= r.lifted_off;
            assert!(!r.crashed);
            assert!(r.failed_joints.is_empty(), "joint failure {:?}", r.joint_loads);
        }
        assert!(lifted);
        let (_, _, alt) = sys.lat_lon_alt(earth, v.body.position, t);
        assert!(alt > 1000.0, "altitude after 30s: {alt}");
        assert!(v.propellant() < 46_000.0);
    }

    #[test]
    fn booster_does_not_drink_upper_stage_fuel() {
        let mut v = Vessel::new("Test", test_rocket(), BodyId(0), DVec3::new(1e7, 0.0, 0.0), DVec3::ZERO, DQuat::IDENTITY);
        v.set_throttle(1.0);
        let upper_before = v.parts[3].propellant;
        assert_eq!(v.available_propellant(), v.parts[1].propellant);
        v.consume_propellant(10_000.0);
        assert_eq!(v.parts[3].propellant, upper_before);
        assert!((v.parts[1].propellant - 30_000.0).abs() < 1e-6);
        v.consume_propellant(1e9); // run the booster dry
        assert!(v.firing_engines().is_empty());
        assert_eq!(v.parts[3].propellant, upper_before);
    }

    #[test]
    fn staging_conserves_momentum() {
        let mut v = Vessel::new("Test", test_rocket(), BodyId(0), DVec3::new(1e7, 0.0, 0.0), DVec3::new(0.0, 7000.0, 0.0), DQuat::IDENTITY);
        v.body.set_angular_velocity(DVec3::new(0.1, 0.0, 0.05));
        let p0 = v.body.velocity * v.mass();
        let upper = v.split_at(3, 0.0);
        let p1 = v.body.velocity * v.mass() + upper.body.velocity * upper.mass();
        assert!((p1 - p0).length() / p0.length() < 1e-12);
        assert_eq!(v.parts.len(), 3);
        assert_eq!(upper.parts.len(), 2);
        assert_eq!(upper.parts[1].parent, Some(0));
    }
}
