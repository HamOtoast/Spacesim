# space_physics

The physics core for a spaceflight game with interplanetary and interstellar travel.
It is written in pure Rust, uses `f64` everywhere, has no dependencies and works with any engine.

```bash
cargo test --release                       # 36 unit + 7 end-to-end / real-data tests
cargo run --release --example launch       # launch → orbit, with a burn under time warp
```

## Test viewer: Apollo CSM, map view, the real solar system

```bash
cargo run --release -p viewer          # run from the repository root so it finds assets/
```

![burn](docs/burn.jpg)

You start in Apollo 11's 185 km, 32.5° Earth parking orbit, flying an Apollo Command/Service Module
built at real size (3.9 m wide, 11 m long, 30 t, SPS engine 91 kN / Isp 314 s). The chase camera
orbits the ship.

| Key | Action |
|---|---|
| W/S, A/D, Q/E | pitch, yaw, roll (RCS) |
| Shift / Ctrl, Z, X | throttle up / down, full, cut |
| T | SAS on/off |
| G | SAS mode: stability / prograde / retrograde / normal / anti-normal / radial out / radial in |
| `,` / `.` | time warp (full physics up to ×4; N-body "rails" with engines still running beyond that, up to ×10⁷) |
| M | map view |
| Tab | map focus: ship → each planet and moon → Sun |
| Right-drag, wheel | orbit the camera, zoom |
| `[` / `]` | choose a body |
| Enter | teleport into a low orbit around that body (for testing) |
| L | teleport to a sunlit landing site on it (Kennedy, Tranquility Base and Gale crater when in daylight) |
| H, Esc | help, quit |

| | |
|---|---|
| ![map](docs/map.jpg) Map view: the orange line is the ship's predicted **N-body** trajectory, computed in a background thread | ![system](docs/system.jpg) The inner solar system at J2000 |
| ![mars](docs/mars.jpg) Mars from 195 km: MOLA elevation with the thin CO₂ atmosphere | ![moon](docs/moon_landed.jpg) Landed on LOLA terrain |
| ![saturn](docs/saturn.jpg) Saturn's rings, with the planet's shadow | ![jupiter](docs/jupiter.jpg) Jupiter and the Galilean moons |

### Real-world data

Everything in `presets::sol_system()` is real data at the J2000 epoch:

- **Orbits:** JPL mean elements for the 8 planets and Pluto, and JPL mean elements for 15 major moons
  (referred to each parent's equator).
- **Gravity:** GM, radius and **J2** (oblateness) for every body. Vessels feel J2, so orbits around Earth
  precess at the real ≈5°/day (tested).
- **Rotation:** IAU WGCCRE pole and prime-meridian models, so the map grid, day and night, and landing sites
  line up with reality.
- **Atmospheres:** each one is a hydrostatic table integrated from measured temperature and molar-mass profiles:
  - Earth: US Standard 1976 plus the thermosphere
  - Venus: VIRA
  - Mars: Viking / Pathfinder profile
  - Titan: Huygens
  - Jupiter: Galileo probe
  - Saturn, Uranus and Neptune: Voyager and Cassini profiles
  - Pluto: New Horizons
  - Triton: Voyager 2

  Gas giants have no surface: their altitude is measured from the 1-bar level, and the probe is crushed
  150 km below it. Tests check the tables against published values, such as Venus at 1 bar near 50 km and Titan's 5.4 kg/m³ surface density.
- **Elevation** (used by both the physics and the renderer):
  - Earth: NOAA ETOPO1, with the ocean as the surface
  - Moon: LRO LOLA
  - Mars: MGS MOLA

  Landing, crashing and impact prediction all use the real terrain height.
- **Imagery:** Solar System Scope textures (CC BY 4.0, based on NASA data). On Earth these include the
  day map, clouds and night lights, plus the Milky Way sky in galactic coordinates.

`assets/` already holds the converted data, about 26 MB at 2048×1024 elevation.
To rebuild it from the original sources:

```bash
python3 tools/fetch_assets.py
```

The Venus (Magellan) and Mercury (MESSENGER) elevation maps are on the USGS server, which refused
automated downloads when this was built. The script will add them if it can reach that server.

### How it renders

Positions are made camera-relative in `f64` before anything becomes `f32`. Each frame has two passes:

1. **Scaled space:** every planet has an exact direction and apparent size, but its depth is compressed
   logarithmically. This lets one depth buffer hold a ship 30 m away and a planet 1.4 billion km away.
2. The depth buffer is cleared, then the **true-scale** pass draws the ship and, when you are low, a
   polar-grid patch of real terrain under the camera with distance-based haze.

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
- Terrain is a height map on a sphere: there is no ellipsoid, and ground contact uses one height sample under
  the vessel instead of a slope-aware contact patch.
- Moon orbits are fixed Keplerian ellipses. Real moons precess, so their positions drift away from the
  true ephemeris over years.
- `presets.rs` uses real Sol and Proxima Centauri data. Add your own systems alongside it.
