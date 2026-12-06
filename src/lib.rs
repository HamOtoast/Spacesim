//! # space_physics
//!
//! Engine-agnostic physics core for a spaceflight game with interplanetary and
//! interstellar travel. Everything is `f64`; nothing here depends on a renderer.
//!
//! Module map:
//! * [`math`], [`time`], [`constants`] — f64 vectors/quaternions, lossless universal time
//! * [`frames`] — galactic sector coordinates and the render-only floating origin
//! * [`orbit`] — Kepler / universal-variable propagation, orbital elements
//! * [`integrator`] — adaptive Dormand–Prince 5(4)
//! * [`system`] — star systems, bodies on analytic rails, N-body gravity field
//! * [`trajectory`] — vessel propagation: N-body + thrust + drag at any warp
//! * [`aero`] — atmospheres, Mach-dependent drag, re-entry heating
//! * [`rigidbody`], [`structure`] — single rigid body vessels with exact joint loads
//! * [`vessel`] — parts, engines, propellant, landing, staging
//! * [`relativity`] — special-relativistic interstellar flight
//! * [`universe`] — top level: time warp, loaded/unloaded craft, system hand-offs
//!
//! See `README.md` for the list of KSP problems and how each is addressed.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::should_implement_trait, clippy::collapsible_if)]

pub mod aero;
pub mod constants;
pub mod frames;
pub mod integrator;
pub mod math;
pub mod orbit;
pub mod presets;
pub mod relativity;
pub mod rigidbody;
pub mod structure;
pub mod system;
pub mod terrain;
pub mod time;
pub mod trajectory;
pub mod universe;
pub mod vessel;

pub use math::{DMat3, DQuat, DVec3};
pub use time::UniversalTime;
