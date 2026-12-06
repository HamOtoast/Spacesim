# space_physics

The physics core for a spaceflight game with interplanetary and interstellar travel.
It is written in pure Rust, uses `f64` everywhere, has no dependencies and works with any engine.

```bash
cargo test --release                       # 33 unit + 5 end-to-end scenario tests
cargo run --release --example launch       # launch → orbit, with a burn under time warp
```

## Cockpit viewer

```bash
cargo run --release -p viewer
```

![day](docs/cockpit-day.png)

You start in a 420 km, 51.6° orbit (ISS-like) with Earth in the window.

| Key | Action |
|---|---|
| W/S, A/D, Q/E | pitch, yaw, roll (reaction wheels) |
| T | SAS on/off |
| G | SAS mode: **HORIZON** (keeps the view of Earth steady through the orbit) / **STABILITY** (holds attitude against the stars) |
| `,` / `.` | time warp down / up (×1 … ×100 000; full physics up to ×4, on rails beyond that) |
| Right-drag, wheel, C | look around, zoom, re-centre |
| F2, H, Esc | hide cockpit, hide help, quit |

The viewer only reads physics state. Positions are made camera-relative in `f64` before anything
becomes `f32`. Planets are drawn in *scaled space*: their direction and apparent size are exact,
while their depth is compressed with a log curve so a 1 m cockpit and a planet 150 million km away
share one depth buffer. Textures are procedural. Night-side city lights add detail in the shader,
so they stay sharp at any distance.

![night](docs/cockpit-night.png)

## KSP problems and how this core fixes them

| KSP problem | Root cause | Fix here | Where |
|---|---|---|---|
| **Floating-point jitter / Kraken far from origin** | Unity physics is `f32` | All physics uses `f64`. `f32` appears only at the end, for positions relative to the camera | `math`, `frames::FloatingOrigin` |
| **Krakensbane phantom forces** | The physics world gets shifted and velocities rewritten to stay near the origin | Physics positions are `f64` relative to the reference body, so nothing ever needs shifting. The floating origin exists only in rendering | `frames` |
| **No precision for interstellar distances** | Even `f64` is only accurate to about 8 m at 4 ly and 100 km at 50,000 ly | Galactic positions use an `i64` sector (2⁴⁰ m) plus an `f64` offset, giving about 0.1 mm precision anywhere | `frames::GalacticPos` |
| **Clock loses precision in long campaigns** | Time is a single `f64` of seconds | Time is stored as `i64` seconds plus an `f64` fraction, so it doesn't lose precision even after a million years | `time::UniversalTime` |
| **Patched conics: no Lagrange points, abrupt SOI handoffs** | Only one body pulls on a craft at a time | Every vessel feels the gravity of **all** bodies. SOIs only choose the coordinate frame. The tests show a craft staying near Earth–Moon L4 for 60 days | `system`, `trajectory`, `tests/scenarios.rs` |
| **SOI transitions kick the orbit or glitch** | The physics model changes at the SOI boundary | Changing frames is a pure coordinate transform, with 5% hysteresis so it doesn't flicker | `trajectory::OrbitalState::rebased` |
| **No thrust during time warp** | On-rails orbits are fixed Kepler ellipses | An adaptive Dormand–Prince integrator picks its own step size, so engines can run at any warp | `integrator`, `trajectory`, `vessel::VesselWarpThrust` |
| **Orbit changes when entering or leaving warp** | Physics and on-rails use two different models | Both paths use the same gravity field. In tests, 600 s of 50 Hz rigid-body physics and 1000× warp agree to **0.4 mm** | `universe`, scenario test |
| **Background vessels frozen, or deleted in atmosphere** | Vessels outside the physics bubble stay on rails | Every craft is propagated at all times, with thrust, drag and impact detection | `universe`, `trajectory` |
| **Planets on rails don't match the gravity vessels feel** | — (I hit this one while building this) | Hierarchical *barycentric* rails: Earth wobbles around the Earth–Moon barycenter and the Sun around the system barycenter, so each body's motion matches its own moons' pull | `system::StarSystem::kinematics` |
| **Wobbly "wet noodle" rockets, autostrut hacks** | Parts are joined by spring joints | Each vessel is **one rigid body**. Joint loads are computed exactly from the rigid motion, and a joint breaks when overloaded | `rigidbody`, `structure` |
| **Phantom spin-up, rotation frozen on rails** | Angular velocity is integrated and rotation is killed during warp | Angular *momentum* is the state, so it is conserved exactly. Craft keep spinning through warp, and tumbling about the intermediate axis is simulated | `rigidbody`, `vessel::spin_torque_free` |
| **Staging/fuel-burn jolts** | The center of mass jumps when mass changes | Mass changes keep every part's position and velocity, so staging conserves momentum exactly | `RigidBody::set_mass_properties`, `Vessel::split_at` |
| **Landed craft jitter, slide, or explode on load** | Contact physics against terrain colliders | Landed craft lock to the rotating surface and release when thrust exceeds weight. A gentle touchdown re-locks them; a fast one is a crash | `vessel::LandedState` |
| **Discontinuity at the edge of the atmosphere** | Pressure curve stops abruptly | Pressure falls smoothly to exactly 0 at the top of the atmosphere | `aero::Atmosphere` |
| **Drag ignores planet rotation** | Drag uses inertial velocity | The atmosphere co-rotates with the planet. Drag uses Mach-dependent coefficients and is split into axial (shielded stack) and crossflow parts, and heating uses Sutton–Graves | `aero`, `Vessel::step_loaded` |
| **Unstable Kepler solver near e = 1** | Separate elliptic and hyperbolic code paths | Universal-variable propagation with a bracketed Newton solver that always converges, and exact reduction modulo the period | `orbit` |
| **Faster-than-light travel possible in Newtonian mods** | — | Interstellar state is *proper velocity* (γv), so speed stays below c. Engines give proper acceleration, the ship clock (τ) diverges from the galactic calendar, and the relativistic rocket equation follows | `relativity` |

## Architecture

```
Universe ─┬─ StarSystem[]   (GalacticPos, velocity, bodies on barycentric Kepler rails)
          ├─ Craft[] ─┬─ Vessel (parts, engines, fuel groups, RigidBody, SAS, landed state)
          │           └─ CraftLocation: InSystem(sys) | Interstellar(GalacticPos, γv, τ)
          ├─ warp ≤ 4×  → loaded craft: 50 Hz rigid body (KDK leapfrog), joint loads, aero
          └─ warp > 4×  → all craft: adaptive N-body propagator (thrust + drag + impacts)
                          interstellar craft: relativistic integrator
```

Coordinate layers:
1. **Galactic**: `GalacticPos` (an `i64` sector plus an `f64` offset). Used for stars and interstellar craft.
2. **Body-relative**: `f64` relative to the current reference body. Used for all in-system physics.
3. **Render**: a camera-relative `f32`, produced by `FloatingOrigin::to_render`. Only the renderer uses it.

## Hooking up a renderer

**Bevy:** put `Universe` in a `Resource`. Each frame, call `universe.advance(time.delta_secs_f64())` inside `FixedUpdate`.
Then set each entity's `Transform.translation` from
`origin.to_render(universe.craft_galactic_position(i))` and its rotation from `vessel.body.orientation`.

**Godot (gdext):** use the same pattern inside a `Node` with `_physics_process`.

The core never reads `f32` back, so the renderer can be swapped at any time.

## Deliberate simplifications (next steps)

- Ground contact is "landed lock" rather than a full contact solver. Rovers and legs need a contact
  layer, for example Rapier running in a body-fixed local frame.
- Planets stay on rails. Swapping in a full N-body ephemeris for the planets (as Principia does) would
  only require changing `StarSystem::kinematics`.
- Interstellar thrust is given in galactic axes (ship-frame aberration is ignored), and simultaneity is
  defined by the galactic rest frame.
- Under warp, burns hold attitude inertially. Prograde tracking (`ProgradeBurn`) and maneuver-node guidance
  are easy to add as `ThrustModel` implementations.
- Rotation during very long warps is capped at 20,000 substeps per advance.
- Terrain is a sphere. Height maps would plug into `check_ground` and `lat_lon_alt`.
- `presets.rs` uses real Sol and Proxima Centauri data for testing. Replace it with your own systems.
