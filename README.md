# space_physics

The physics core for a spaceflight game with interplanetary and interstellar travel.
It is written in pure Rust, uses `f64` everywhere, has no dependencies and works with any engine.

```bash
cargo test --release                       # 39 unit + 7 end-to-end / real-data tests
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
| Esc | menu: pick any body from a dropdown, type an orbit height and inclination, *Go to orbit*, *Land*, or quit |
| H | help |
| F2 or the *Graphics* button (top right) | graphics quality: Low / Medium / High / Ultra (cloud resolution and step count, ground scatter reach, terrain detail); remembered in `graphics.cfg`, or set with `VIEWER_GFX=low…ultra` |

| | |
|---|---|
| ![map](docs/map.jpg) Map view: the orange line is the ship's predicted **N-body** trajectory, computed in a background thread | ![system](docs/system.jpg) The inner solar system at J2000 |
| ![earth](docs/earth_500m.jpg) Madagascar from 400 km with the 500 m Earth dataset | ![moon](docs/moon_landed.jpg) Landed on LOLA terrain |
| ![mars](docs/mars.jpg) Mars from 195 km: MOLA elevation with the thin CO₂ atmosphere | ![jupiter](docs/jupiter.jpg) Jupiter and the Galilean moons |
| ![clouds](docs/clouds_orbit.jpg) Procedural volumetric clouds from 4000 km | ![clouds low](docs/clouds_low.jpg) Trade-wind cumulus and the scattering limb from 200 km |
| ![sunset](docs/sunset.jpg) Sunset on the ground: the reddened sun lights the ship | ![saturn](docs/saturn.jpg) Saturn's rings, with the planet's shadow |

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
  - Earth: the local Earth dataset once you have built it (below), otherwise ETOPO1 at 2048×1024. The ocean is the surface; lakes and dry basins keep their real heights
  - Moon: LRO LOLA
  - Mars: MGS MOLA

  Landing, crashing and impact prediction all use the real terrain height.
- **Imagery:** Solar System Scope textures (CC BY 4.0, based on NASA data) for every body, plus Earth's
  night lights and the Milky Way sky in galactic coordinates. There are no clouds. With the local Earth
  dataset, Earth uses cloud-free Sentinel-2 imagery (3.7 km, or 463 m with `--full`).

`assets/` already holds the converted data, about 26 MB at 2048×1024 elevation.
To rebuild it from the original sources:

```bash
python3 tools/fetch_assets.py
```

The Venus (Magellan) and Mercury (MESSENGER) elevation maps are on the USGS server, which refused
automated downloads when this was built. The script will add them if it can reach that server.

#### Better Earth data (built once, no streaming)

```bash
cargo run --release -p earthdata            # ~30 s: 3.7 km imagery and elevation, ~75 MB download
cargo run --release -p earthdata -- --full  # ~1 hour: 463 m imagery, 0.9 km elevation, ~1.2 GB download
```

Either one builds a tile pyramid in `assets/earth/` (git-ignored) that the viewer and the physics read
from local disk; nothing is streamed while you play. Running the other mode replaces the dataset.

- **Imagery:** *Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified
  Copernicus Sentinel data 2016 & 2017)*, CC BY 4.0, as 675 px JPEG tiles. Open-ocean tiles are left
  out and drawn by the shader.
- **Elevation:** the default build uses Terrain Tiles on AWS (Mapzen/Tilezen: ETOPO1, SRTM, GMTED2010
  and others) reprojected to a 2′ grid; `--full` uses NOAA ETOPO 2022 at 30″ (public domain). Lakes,
  inland seas and the ocean are found by flood fill, so the Caspian and the Dead Sea keep their real
  levels. Ocean depth is stored only down to 400 m, which is all the shading needs.

Downloads are cached in `target/earth_cache/`, so an interrupted build picks up where it stopped.
The viewer shows the attribution while the dataset is in use.

### Ship lighting and engine plume

The ship is lit by the sun through the air (orange at sunset), blue sky light inside an atmosphere,
and **planetshine**: sunlight reflected by the planet below, from its real albedo (about 0.3 for
Earth, blue-white from oceans and clouds), the part of the sky it covers and how much of the disc we
see is lit. The SPS exhaust is a layered, animated plume in the style of the Waterfall mod: a hot core,
the plume and a faint halo, with scrolling turbulence. Its shape follows the ambient pressure. In
vacuum the hypergolic exhaust balloons out wide and translucent; low in the atmosphere it stays a
tight column with shock diamonds.

### How it renders

Positions are made camera-relative in `f64` before anything becomes `f32`. Each frame has two passes:

1. **Scaled space:** every planet has an exact direction and apparent size, but its depth is compressed
   logarithmically. This lets one depth buffer hold a ship 30 m away and a planet 1.4 billion km away.
2. The depth buffer is cleared, then the **true-scale** pass draws the ship and the nearest solid body
   as a **level-of-detail globe** with a logarithmic depth buffer, so the ship 10 m away and the horizon
   3000 km away share one depth buffer without z-fighting.

The globe is a quadtree on a cube sphere, from a few patches for the whole planet down to about 1 m
vertex spacing (21 levels). A patch splits when its vertices would be more than 7 px apart on screen, so
the detail is the same at every distance. Patches are built on worker threads with `f64` positions
stored relative to the patch centre, and have skirts so no cracks show between levels. Below the data
resolution, terrain gets fractal detail that scales with the real slope, and the same height function
is used by the physics, so what you see is what you land on. The fragment shader adds a tiling detail
texture, sun glint and depth colour on water, and city lights at night.

**Atmospheres** are physically based single scattering (Rayleigh, Mie and, on Earth, ozone) with the
real scale heights of each body, plus an approximation of multiple scattering. Sunlight is attenuated
through a per-body transmittance table, so sunsets turn orange and the ship is lit by the reddened
sun. The same code draws the sky from the ground, the glowing limb from orbit, haze over distant
terrain, and the halo around other planets (Mars is butterscotch, Titan orange, Neptune blue). The lit
ground and the light scattered by the air go through the same tone curve, so bright desert under blue
haze rolls off naturally instead of clipping to pink, and the mosaic's land colours are nudged slightly
toward the less saturated tones of real photos taken through the whole atmosphere.

**Clouds** are procedural and volumetric, in the style of Blackrack's *Volumetric Clouds* for KSP. They
do not use real weather data. A generated weather map gives coverage and cloud type from a latitude
climate model (equatorial convergence zone, dry subtropics, mid-latitude storm tracks, polar cloud) plus
spiral storm systems. A 3-D Perlin–Worley noise texture shapes cumulus, stratus and towering
cumulonimbus inside a 1.4–10 km shell, with a cirrus sheet above. Each pixel ray-marches the shell and
light-marches toward the sun, using a dual-lobe phase function, multiple-scattering octaves and a
"powder" term for dark bases and bright silver edges. Clouds cast shadows on the ground and drift with
latitude-dependent winds. Detail fades with pixel size, so clouds stay smooth from high orbit and
billowy up close. Cloud types include cumulus fields, stratocumulus decks, towering cumulus,
cumulonimbus with anvils, frontal bands and cirrus. Like Blackrack's mod, clouds are rendered in their
own pass and temporally upscaled: each frame marches one pixel of every 2 × 2 block (a different one
each frame, with a different march jitter), and a full-resolution resolve blends it into the history,
reprojected for camera motion and clamped to the spread of the fresh samples nearby so moving clouds
do not ghost. After four frames every pixel has its own full-resolution sample, so edges stay crisp,
and the grain of a single 64-step march averages away. Upsampling and history never mix pixels on
opposite sides of the horizon, which keeps the limb clean.

The weather **follows the terrain**: a climate map built at start-up from the elevation data gives
each place its ground height, how hard the prevailing wind (trades, westerlies, polar easterlies) is
pushed up or down its slopes, a rain shadow from high ground upwind, and aridity (subtropical
continental interiors and rain shadows). Deserts like the Sahara, Arabia, the Kalahari, the Atacama and
inland Australia stay mostly clear; windward slopes of the Andes, Himalaya and coastal ranges build
heaped cloud while their lee sides clear; and over high ground (the Tibetan and Andean plateaus,
the ice sheets) the cloud layer rides up instead of sitting inside the hills.

Up close, cumulus are carved into rounded cauliflower lobes: the cloud body ramps in gently from rim
to core, and Worley-noise spheres are eroded out of it with a narrow ramp, so each lobe has a crisp
surface that the sun shades and the light march (starting 60 m out, jittered) shadows.

Ground scatter (grass tufts, shrubs, acacias and rocks on Earth's land; rocks of several sizes on
airless bodies) is placed on a globe-stable grid around the camera, on the same terrain the physics
uses, lit with the ground's tone curve and casting sun-projected shadows. Set `VIEWER_CLOUDS=0`
to turn clouds off, or for example `1.5` for more cloud. `VIEWER_CLOUD_RES` sets the fraction
of pixels marched per frame along each axis (default `0.5`: one in four; `1` marches every pixel).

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
