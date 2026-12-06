//! The whole simulation: star systems, craft, time and time warp.
//!
//! Time warp model:
//! * `warp <= max_physics_warp`: loaded craft run the fixed-step rigid-body
//!   simulation (`physics_dt`, default 50 Hz) — joints, aero torques, landing.
//! * Higher warp: every craft goes through the adaptive N-body propagator,
//!   *engines still running*. Because both paths integrate the same gravity
//!   field, switching between them does not change the orbit.
//! * Unloaded craft always use the propagator, at any warp, with thrust and drag.

use crate::frames::GalacticPos;
use crate::integrator::Dopri5;
use crate::math::DVec3;
use crate::relativity::{self, InterstellarState, InterstellarThrust};
use crate::system::{BodyId, StarSystem};
use crate::time::UniversalTime;
use crate::trajectory::{PropagationEvent, Propagator};
use crate::vessel::{Vessel, VesselWarpThrust};

#[derive(Clone, Debug)]
pub enum CraftLocation {
    /// State lives in `vessel.body` / `vessel.frame` relative to this system.
    InSystem(usize),
    /// State lives here; `vessel.body` position is not meaningful.
    Interstellar(InterstellarState),
}

pub struct Craft {
    pub vessel: Vessel,
    pub location: CraftLocation,
    /// Ship clock [s] — diverges from UT at relativistic speeds.
    pub proper_time: f64,
    /// Simulated with full rigid-body physics at low warp.
    pub loaded: bool,
    pub destroyed: bool,
    /// Optional interstellar autopilot.
    pub interstellar_autopilot: Option<Box<dyn InterstellarThrust>>,
}

impl Craft {
    pub fn new(vessel: Vessel, system: usize) -> Self {
        Self { vessel, location: CraftLocation::InSystem(system), proper_time: 0.0, loaded: false, destroyed: false, interstellar_autopilot: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum UniverseEvent {
    LiftedOff { craft: usize },
    TouchedDown { craft: usize },
    Crashed { craft: usize, body: Option<BodyId> },
    JointFailed { craft: usize, part: String, new_craft: usize },
    LeftSystem { craft: usize, system: usize },
    EnteredSystem { craft: usize, system: usize },
}

pub struct Universe {
    pub systems: Vec<StarSystem>,
    pub crafts: Vec<Craft>,
    pub time: UniversalTime,
    pub warp: f64,
    pub physics_dt: f64,
    pub max_physics_warp: f64,
    pub propagator: Propagator,
    pub interstellar_integrator: Dopri5,
    pub events: Vec<UniverseEvent>,
    accumulator: f64,
}

/// Vessel engines as an interstellar thrust source (attitude held inertially).
struct EngineInterstellar {
    dir: DVec3,
    thrust: f64,
    mdot: f64,
    dry_mass: f64,
}
impl InterstellarThrust for EngineInterstellar {
    fn evaluate(&mut self, _: f64, s: &InterstellarState) -> (DVec3, f64) {
        if s.mass <= self.dry_mass + 1e-9 || self.thrust == 0.0 {
            (DVec3::ZERO, 0.0)
        } else {
            (self.dir * (self.thrust / s.mass), self.mdot)
        }
    }
}

impl Universe {
    pub fn new(systems: Vec<StarSystem>) -> Self {
        Self {
            systems,
            crafts: Vec::new(),
            time: UniversalTime::EPOCH,
            warp: 1.0,
            physics_dt: 0.02,
            max_physics_warp: 4.0,
            propagator: Propagator::default(),
            interstellar_integrator: Dopri5::with_tolerance(1e-12, 1e-3),
            events: Vec::new(),
            accumulator: 0.0,
        }
    }

    pub fn add_craft(&mut self, c: Craft) -> usize {
        self.crafts.push(c);
        self.crafts.len() - 1
    }

    /// Galactic position of a system's root at time `t` (systems drift slowly).
    pub fn system_position(&self, sys: usize, t: UniversalTime) -> GalacticPos {
        let s = &self.systems[sys];
        s.position.offset_by(s.velocity * t.as_f64())
    }

    /// Galactic position of a craft — feed this to the renderer's floating origin.
    pub fn craft_galactic_position(&self, i: usize) -> GalacticPos {
        let c = &self.crafts[i];
        match &c.location {
            CraftLocation::Interstellar(s) => s.position,
            CraftLocation::InSystem(si) => {
                let sys = &self.systems[*si];
                let s = c.vessel.orbital_state().rebased(sys, StarSystem::ROOT, self.time);
                self.system_position(*si, self.time).offset_by(s.position)
            }
        }
    }

    /// Mark craft within `radius` of `active` (same system) as loaded.
    pub fn update_loaded(&mut self, active: usize, radius: f64) {
        let pa = self.craft_galactic_position(active);
        for i in 0..self.crafts.len() {
            let same_system = matches!((&self.crafts[i].location, &self.crafts[active].location),
                (CraftLocation::InSystem(a), CraftLocation::InSystem(b)) if a == b);
            let near = same_system && self.craft_galactic_position(i).distance(pa) < radius;
            self.crafts[i].loaded = !self.crafts[i].destroyed && (i == active || near);
        }
    }

    /// Advance by `real_dt` seconds of wall-clock time at the current warp.
    pub fn advance(&mut self, real_dt: f64) {
        let sim_dt = real_dt * self.warp;
        if self.warp <= self.max_physics_warp && self.crafts.iter().any(|c| c.loaded && !c.destroyed) {
            self.accumulator += sim_dt;
            let mut stepped = 0.0;
            while self.accumulator >= self.physics_dt {
                self.accumulator -= self.physics_dt;
                self.physics_step(self.time.add_seconds(stepped), self.physics_dt);
                stepped += self.physics_dt;
            }
            // unloaded craft: one propagator call for the whole span
            self.propagate_crafts(stepped, false);
            self.time = self.time.add_seconds(stepped);
        } else {
            self.accumulator = 0.0;
            self.propagate_crafts(sim_dt, true);
            self.time = self.time.add_seconds(sim_dt);
        }
    }

    fn physics_step(&mut self, t: UniversalTime, dt: f64) {
        let mut new_crafts = Vec::new();
        for i in 0..self.crafts.len() {
            let c = &mut self.crafts[i];
            if !c.loaded || c.destroyed {
                continue;
            }
            let CraftLocation::InSystem(si) = c.location else { continue };
            let sys = &self.systems[si];
            let report = c.vessel.step_loaded(sys, t, dt);
            c.proper_time += dt;
            if report.lifted_off {
                self.events.push(UniverseEvent::LiftedOff { craft: i });
            }
            if report.touched_down {
                self.events.push(UniverseEvent::TouchedDown { craft: i });
            }
            if report.crashed {
                c.destroyed = true;
                self.events.push(UniverseEvent::Crashed { craft: i, body: Some(c.vessel.frame) });
                continue;
            }
            // break the highest-utilization failed joint this step
            if let Some(&part) = report
                .failed_joints
                .iter()
                .max_by(|a, b| report.joint_loads[**a].utilization.total_cmp(&report.joint_loads[**b].utilization))
            {
                let name = c.vessel.parts[part].name.clone();
                let debris = c.vessel.split_at(part, 0.0);
                let mut nc = Craft::new(debris, si);
                nc.loaded = true;
                nc.proper_time = c.proper_time;
                new_crafts.push((i, name, nc));
            }
        }
        for (i, name, nc) in new_crafts {
            self.crafts.push(nc);
            let new_craft = self.crafts.len() - 1;
            self.events.push(UniverseEvent::JointFailed { craft: i, part: name, new_craft });
        }
    }

    fn propagate_crafts(&mut self, dt: f64, include_loaded: bool) {
        if dt <= 0.0 {
            return;
        }
        let t0 = self.time;
        for i in 0..self.crafts.len() {
            if self.crafts[i].destroyed || (self.crafts[i].loaded && !include_loaded) {
                continue;
            }
            match self.crafts[i].location.clone() {
                CraftLocation::InSystem(si) => self.propagate_in_system(i, si, t0, dt),
                CraftLocation::Interstellar(s) => self.propagate_interstellar(i, s, t0, dt),
            }
        }
    }

    fn propagate_in_system(&mut self, i: usize, si: usize, t0: UniversalTime, dt: f64) {
        let sys = &self.systems[si];
        let c = &mut self.crafts[i];
        if c.vessel.landed.is_some() && c.vessel.total_mass_flow() == 0.0 {
            // stays put on the rotating surface — re-sync at the new time
            let l = c.vessel.landed.unwrap();
            c.vessel.land_at_fixed(sys, l, t0.add_seconds(dt));
            c.proper_time += dt;
            return;
        }
        c.vessel.landed = None;
        let mut thrust = VesselWarpThrust::from_vessel(&c.vessel);
        let aero = Some(c.vessel.aero_profile());
        let m0 = c.vessel.mass();
        match self.propagator.propagate(sys, c.vessel.orbital_state(), m0, t0, dt, &mut thrust, aero) {
            Ok(r) => {
                c.vessel.set_orbital_state(r.state);
                c.vessel.consume_propellant(m0 - r.mass);
                c.vessel.spin_torque_free(r.time.seconds_since(t0));
                let v = r.state.rebased(sys, StarSystem::ROOT, r.time).velocity;
                c.proper_time += r.time.seconds_since(t0) / relativity::gamma_from_velocity(v);
                match r.event {
                    PropagationEvent::Completed => {}
                    PropagationEvent::Impact { body, .. } => {
                        c.destroyed = true;
                        self.events.push(UniverseEvent::Crashed { craft: i, body: Some(body) });
                    }
                    PropagationEvent::LeftSystem { time } => {
                        self.leave_system(i, si, time);
                        let left = dt - time.seconds_since(t0);
                        if let CraftLocation::Interstellar(s) = self.crafts[i].location.clone() {
                            self.propagate_interstellar(i, s, time, left);
                        }
                    }
                }
            }
            Err(_) => {
                c.destroyed = true;
                self.events.push(UniverseEvent::Crashed { craft: i, body: None });
            }
        }
    }

    fn leave_system(&mut self, i: usize, si: usize, t: UniversalTime) {
        let sys_pos = self.system_position(si, t);
        let sys = &self.systems[si];
        let c = &mut self.crafts[i];
        let s = c.vessel.orbital_state().rebased(sys, StarSystem::ROOT, t);
        let v_gal = relativity::add_velocities(sys.velocity, s.velocity);
        c.location = CraftLocation::Interstellar(InterstellarState {
            position: sys_pos.offset_by(s.position),
            proper_velocity: relativity::proper_velocity_from_velocity(v_gal),
            proper_time: c.proper_time,
            mass: c.vessel.mass(),
        });
        self.events.push(UniverseEvent::LeftSystem { craft: i, system: si });
    }

    fn propagate_interstellar(&mut self, i: usize, mut s: InterstellarState, t0: UniversalTime, dt: f64) {
        let mut elapsed = 0.0;
        let min_boundary = self.systems.iter().map(|s| s.boundary_radius).fold(f64::INFINITY, f64::min);
        while elapsed < dt {
            let speed = s.velocity().length().max(1.0);
            let chunk = (0.25 * min_boundary / speed).max(60.0).min(dt - elapsed);
            let c = &mut self.crafts[i];
            let mut engines = {
                let (f, _) = c.vessel.thrust(0.0);
                EngineInterstellar {
                    dir: c.vessel.body.orientation.rotate(f.normalize_or_zero()),
                    thrust: f.length(),
                    mdot: c.vessel.total_mass_flow(),
                    dry_mass: c.vessel.mass() - c.vessel.available_propellant(),
                }
            };
            let thrust: &mut dyn InterstellarThrust = match c.interstellar_autopilot.as_deref_mut() {
                Some(ap) => ap,
                None => &mut engines,
            };
            let ns = match relativity::propagate(s, chunk, thrust, &self.interstellar_integrator) {
                Ok(ns) => ns,
                Err(_) => {
                    c.destroyed = true;
                    self.events.push(UniverseEvent::Crashed { craft: i, body: None });
                    return;
                }
            };
            c.vessel.consume_propellant(c.vessel.mass() - ns.mass);
            c.proper_time = ns.proper_time;
            s = ns;
            elapsed += chunk;
            let t = t0.add_seconds(elapsed);
            c.location = CraftLocation::Interstellar(s);

            // arrival?
            for si in 0..self.systems.len() {
                let rel = s.position.sub(self.system_position(si, t));
                if rel.length() < 0.99 * self.systems[si].boundary_radius {
                    self.enter_system(i, si, s, rel, t);
                    let left = dt - elapsed;
                    if left > 0.0 {
                        self.propagate_in_system(i, si, t, left);
                    }
                    return;
                }
            }
        }
    }

    fn enter_system(&mut self, i: usize, si: usize, s: InterstellarState, rel: DVec3, t: UniversalTime) {
        let sys = &self.systems[si];
        let v_rel = relativity::velocity_in_frame(sys.velocity, s.velocity());
        let c = &mut self.crafts[i];
        let state = crate::trajectory::OrbitalState { frame: StarSystem::ROOT, position: rel, velocity: v_rel };
        let frame = sys.dominant_body(StarSystem::ROOT, rel, t, None);
        c.vessel.set_orbital_state(state.rebased(sys, frame, t));
        c.location = CraftLocation::InSystem(si);
        self.events.push(UniverseEvent::EnteredSystem { craft: i, system: si });
    }
}
