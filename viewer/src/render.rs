//! Planet rendering: real textures, elevation, atmospheres, rings, sky.
//!
//! Precision: everything is computed in f64 relative to the camera and only
//! then converted to f32.
//!
//! Depth range: real distances span 1 m … 1e13 m, far more than a depth buffer
//! can hold, so drawing happens in two passes:
//! * Pass A, "scaled space": every body's distance d is mapped to
//!   S(d) = K·ln(1 + d/D0) and its size multiplied by S(d)/d. Direction and
//!   apparent size are exact; only depth is compressed (monotonically, so
//!   occlusion order is preserved).
//! * depth clear
//! * Pass B, true scale: the vessel and (when low) a high-resolution local
//!   terrain patch of the body below, built from the real elevation data.

use crate::assets;
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation, PassAction};
use macroquad::prelude::*;
use space_physics::math::{DQuat, DVec3};
use space_physics::system::{BodyId, CelestialBody, StarSystem};
use space_physics::UniversalTime;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

const SCALE_K: f64 = 60.0;
const SCALE_D0: f64 = 1.0e4;
const SKY_RADIUS: f32 = 4000.0;

fn scaled(d: f64) -> f64 {
    SCALE_K * (1.0 + d / SCALE_D0).ln()
}

pub fn to_vec3(v: DVec3) -> Vec3 {
    vec3(v.x as f32, v.y as f32, v.z as f32)
}

/// Rotation matrix taking world (system) axes to the frame described by `q`.
fn world_to_local(q: DQuat) -> Mat4 {
    let (bx, by, bz) = (q.rotate(DVec3::X), q.rotate(DVec3::Y), q.rotate(DVec3::Z));
    Mat4::from_cols(
        vec4(bx.x as f32, by.x as f32, bz.x as f32, 0.0),
        vec4(bx.y as f32, by.y as f32, bz.y as f32, 0.0),
        vec4(bx.z as f32, by.z as f32, bz.z as f32, 0.0),
        vec4(0.0, 0.0, 0.0, 1.0),
    )
}

/// Ecliptic J2000 → galactic coordinates (for the Milky Way sky map).
fn ecliptic_to_galactic() -> Mat4 {
    let e = 23.439_291_1f64.to_radians();
    let (s, c) = e.sin_cos();
    // ecliptic → equatorial
    let eq = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    // equatorial (ICRS) → galactic
    let g = [
        [-0.054_875_560_4, -0.873_437_090_2, -0.483_835_015_5],
        [0.494_109_427_9, -0.444_829_630_0, 0.746_982_244_5],
        [-0.867_666_149_0, -0.198_076_373_4, 0.455_983_776_2],
    ];
    let mut m = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| g[i][k] * eq[k][j]).sum();
        }
    }
    Mat4::from_cols(
        vec4(m[0][0] as f32, m[1][0] as f32, m[2][0] as f32, 0.0),
        vec4(m[0][1] as f32, m[1][1] as f32, m[2][1] as f32, 0.0),
        vec4(m[0][2] as f32, m[1][2] as f32, m[2][2] as f32, 0.0),
        vec4(0.0, 0.0, 0.0, 1.0),
    )
}

/// Camera basis in world (frame) axes.
#[derive(Clone, Copy)]
pub struct View {
    pub forward: DVec3,
    pub up: DVec3,
    pub right: DVec3,
    pub fovy: f32,
}

impl View {
    pub fn looking(forward: DVec3, up_hint: DVec3, fovy: f32) -> Self {
        let forward = forward.normalize();
        let right = forward.cross(up_hint).normalize_or_zero();
        let right = if right.length() < 0.5 { forward.any_orthonormal() } else { right };
        let up = right.cross(forward);
        Self { forward, up, right, fovy }
    }
    pub fn focal_px(&self) -> f32 {
        (screen_height() * 0.5) / (self.fovy * 0.5).tan()
    }
    /// Project a world direction / camera-relative point to screen pixels.
    pub fn project(&self, dir: DVec3) -> Option<Vec2> {
        let z = dir.dot(self.forward);
        if z <= 1e-9 * dir.length() {
            return None;
        }
        let f = self.focal_px() as f64;
        Some(vec2(
            (screen_width() as f64 * 0.5 + dir.dot(self.right) / z * f) as f32,
            (screen_height() as f64 * 0.5 - dir.dot(self.up) / z * f) as f32,
        ))
    }
    fn camera(&self, near: f32, far: f32) -> Camera3D {
        Camera3D {
            position: Vec3::ZERO,
            target: to_vec3(self.forward),
            up: to_vec3(self.up),
            fovy: self.fovy,
            z_near: near,
            z_far: far,
            ..Default::default()
        }
    }
}

const VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    uv = texcoord;
    color = color0 / 255.0;
    vnormal = normal.xyz;
    vpos = position;
}"#;

/// Planet surface. `vnormal` is the body-fixed direction (Z north, X prime
/// meridian); texture coordinates are derived per pixel, so there is no seam.
const PLANET_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform sampler2D Texture;
uniform sampler2D normal_map;
uniform sampler2D night_map;
uniform sampler2D cloud_map;
uniform vec3 sun_dir;
uniform mat4 world_to_body;
uniform vec3 atmo_color;
uniform vec4 flags; // x: emissive, y: night lights, z: clouds, w: atmosphere strength
uniform vec3 haze;  // x: 1 = distance-based haze (true-scale pass), y: extinction per metre, z: cloud visibility
void main() {
    vec3 n = normalize(vnormal);
    float lon = atan(n.y, n.x);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    vec2 tuv = vec2(fract(lon / 6.2831853 + 1.0), 0.5 - lat / 3.1415927);
    vec3 albedo = texture2D(Texture, tuv).rgb;
    if (flags.x > 0.5) {
        float limb = dot(n, normalize((world_to_body * vec4(-vpos, 0.0)).xyz));
        gl_FragColor = vec4(albedo * (0.55 + 0.65 * sqrt(max(limb, 0.0))) * 1.35, 1.0);
        return;
    }
    vec2 slope = (texture2D(normal_map, tuv).rg - 0.5) * 4.0;
    vec3 east = vec3(-n.y, n.x, 0.0);
    float el = length(east);
    east = el > 1e-5 ? east / el : vec3(1.0, 0.0, 0.0);
    vec3 north = cross(n, east);
    vec3 sn = normalize(n - east * slope.x - north * slope.y);
    vec3 v = normalize((world_to_body * vec4(-vpos, 0.0)).xyz);
    float geo = dot(n, sun_dir);
    float lambert = max(dot(sn, sun_dir), 0.0);
    float soft = flags.w > 0.0 ? smoothstep(-0.08, 0.12, geo) : smoothstep(-0.02, 0.02, geo);
    vec3 c = albedo * (0.006 + lambert * soft * 1.12);

    // ocean glint (vertex alpha flags bodies with oceans)
    float water = step(0.5, color.a) * smoothstep(0.04, 0.12, albedo.b - albedo.r) * (1.0 - smoothstep(0.25, 0.4, albedo.g));
    vec3 h = normalize(sun_dir + v);
    c += vec3(1.0, 0.9, 0.75) * water * pow(max(dot(n, h), 0.0), 160.0) * 0.5 * step(0.0, geo);

    float cloud = 0.0;
    if (flags.z > 0.5) {
        cloud = texture2D(cloud_map, tuv).r * (haze.x > 0.5 ? haze.z : 1.0);
        float cl = max(geo, 0.0) * soft;
        c = mix(c, vec3(0.006 + 1.05 * cl), cloud * 0.92);
    }
    if (flags.y > 0.5) {
        float night = 1.0 - smoothstep(-0.12, 0.04, geo);
        vec3 lights = texture2D(night_map, tuv).rgb;
        c += vec3(1.0, 0.78, 0.5) * lights * lights * 1.6 * night * (1.0 - cloud * 0.85);
    }
    // aerial perspective toward the limb on the day side
    float rim = pow(1.0 - max(dot(n, v), 0.0), 4.0);
    float amount = rim * flags.w * 0.65;
    if (haze.x > 0.5) amount = 1.0 - exp(-length(vpos) * haze.y);
    vec3 haze_col = atmo_color * smoothstep(-0.15, 0.4, geo) * 0.85;
    c = mix(c, haze_col, clamp(amount, 0.0, 1.0));
    gl_FragColor = vec4(c, 1.0);
}"#;

/// Additive atmosphere shell (world-space normals).
const ATMO_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform vec3 sun_dir;
uniform vec3 atmo_color;
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    float ndv = abs(dot(n, v));
    float s = dot(n, sun_dir);
    float lit = smoothstep(-0.3, 0.3, s);
    float rim = pow(1.0 - ndv, 8.0);
    float sunset = smoothstep(-0.3, 0.0, s) * smoothstep(0.35, 0.0, s);
    vec3 col = mix(atmo_color, vec3(1.0, 0.45, 0.2), sunset * 0.6);
    gl_FragColor = vec4(col * lit, clamp(rim * lit, 0.0, 1.0) * color.a);
}"#;

const SKY_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform sampler2D Texture;
uniform mat4 ecl_to_gal;
uniform float brightness;
uniform vec3 tint;
void main() {
    vec3 g = normalize((ecl_to_gal * vec4(normalize(vpos), 0.0)).xyz);
    float l = atan(g.y, g.x);
    float b = asin(clamp(g.z, -1.0, 1.0));
    vec2 tuv = vec2(fract(0.5 - l / 6.2831853), 0.5 - b / 3.1415927);
    vec3 c = texture2D(Texture, tuv).rgb;
    gl_FragColor = vec4(tint + c * c * brightness, 1.0);
}"#;

/// Saturn's rings: u = radial position, lit by the sun, shadowed by the planet.
const RING_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform sampler2D Texture;
uniform vec3 sun_dir;
uniform vec3 planet_center;
uniform float planet_radius;
void main() {
    vec4 t = texture2D(Texture, vec2(uv.x, 0.5));
    // planet shadow: does the ray toward the sun hit the planet sphere?
    vec3 p = vpos - planet_center;
    float tc = -dot(p, sun_dir);
    float d = length(p + sun_dir * tc);
    float shadow = (tc > 0.0 && d < planet_radius) ? 0.08 : 1.0;
    float lit = 0.25 + 0.75 * abs(dot(normalize(vnormal), sun_dir));
    gl_FragColor = vec4(t.rgb * lit * shadow, t.a * 0.95);
}"#;

/// Sphere grid; vertex directions are body-fixed unit vectors.
pub struct SphereMesh {
    dirs: Vec<DVec3>,
    heights: Vec<f64>,
    pub mesh: Mesh,
}

impl SphereMesh {
    pub fn new(nlat: usize, nlon: usize, body: Option<&CelestialBody>, texture: Option<Texture2D>) -> Self {
        let mut dirs = Vec::new();
        let mut heights = Vec::new();
        let mut vertices = Vec::new();
        for j in 0..=nlat {
            let v = j as f64 / nlat as f64;
            let lat = FRAC_PI_2 - v * PI;
            for i in 0..=nlon {
                let u = i as f64 / nlon as f64;
                let lon = u * TAU;
                let d = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
                // real elevation; the sea surface is the visible surface on Earth
                let h = body.map_or(0.0, |b| if b.crush_altitude.is_some() { 0.0 } else { b.surface_height(d) });
                dirs.push(d);
                heights.push(h);
                vertices.push(Vertex { position: Vec3::ZERO, uv: vec2(u as f32, v as f32), color: [255; 4], normal: Vec4::ZERO });
            }
        }
        let mut indices = Vec::new();
        let row = nlon + 1;
        for j in 0..nlat {
            for i in 0..nlon {
                let a = (j * row + i) as u16;
                let b = a + 1;
                let c = a + row as u16;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        Self { dirs, heights, mesh: Mesh { vertices, indices, texture } }
    }

    /// `body_fixed_normals`: write body-fixed directions (planet shader) or world normals (shells, sky).
    fn update(&mut self, center: DVec3, radius: f64, k: f64, rot: DQuat, alpha: u8, body_fixed_normals: bool) {
        for ((vtx, d), h) in self.mesh.vertices.iter_mut().zip(&self.dirs).zip(&self.heights) {
            let w = rot.rotate(*d);
            vtx.position = to_vec3(center + w * ((radius + h) * k));
            let n = if body_fixed_normals { *d } else { w };
            vtx.normal = vec4(n.x as f32, n.y as f32, n.z as f32, 0.0);
            vtx.color = [255, 255, 255, alpha];
        }
    }
}

struct PlanetVis {
    id: BodyId,
    sphere: SphereMesh,
    material: Material,
    shell: Option<SphereMesh>,
    /// Visible thickness of the atmosphere glow [m].
    shell_height: f64,
    rings: Option<Mesh>,
    flags: Vec4,
    atmo_color: Vec3,
    ocean: bool,
    /// macroquad frees a texture when its last handle drops, and materials
    /// only keep raw ids: hold the handles here.
    _textures: Vec<Texture2D>,
}

/// High-resolution polar grid of real terrain centred under the camera.
struct Patch {
    rings: usize,
    segs: usize,
    mesh: Mesh,
}

pub struct FrameInfo {
    /// Camera is low enough that pass B draws the local terrain.
    pub patch_far: Option<f32>,
}

pub struct Renderer {
    planets: Vec<PlanetVis>,
    atmo_mat: Material,
    sky_mat: Material,
    ring_mat: Material,
    sky: SphereMesh,
    patch: Patch,
    patch_body: Option<BodyId>,
    pub have_real_data: bool,
    _shared_textures: Vec<Texture2D>,
}

fn planet_material(normal: &Texture2D, night: &Texture2D, clouds: &Texture2D) -> Material {
    let m = load_material(
        ShaderSource::Glsl { vertex: VERTEX, fragment: PLANET_FRAG },
        MaterialParams {
            pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() },
            uniforms: vec![
                UniformDesc::new("sun_dir", UniformType::Float3),
                UniformDesc::new("world_to_body", UniformType::Mat4),
                UniformDesc::new("atmo_color", UniformType::Float3),
                UniformDesc::new("flags", UniformType::Float4),
                UniformDesc::new("haze", UniformType::Float3),
            ],
            textures: vec!["normal_map".into(), "night_map".into(), "cloud_map".into()],
        },
    )
    .expect("planet shader");
    m.set_texture("normal_map", normal.clone());
    m.set_texture("night_map", night.clone());
    m.set_texture("cloud_map", clouds.clone());
    m
}

/// Altitude at which pressure falls to 1e-4 of the reference: the visible glow.
fn glow_height(b: &CelestialBody) -> f64 {
    let Some(a) = &b.atmosphere else { return 0.0 };
    let target = a.surface_pressure.min(1.0e5) * 1e-4;
    let (mut lo, mut hi) = (0.0, a.top_altitude);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if a.sample(mid).pressure > target { lo = mid } else { hi = mid }
    }
    lo.max(b.radius * 0.004)
}

impl Renderer {
    pub fn new(sys: &StarSystem, dir: Option<&Path>) -> Self {
        let blend_add = BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::One);
        let atmo_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: ATMO_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: false, color_blend: Some(blend_add), ..Default::default() },
                uniforms: vec![UniformDesc::new("sun_dir", UniformType::Float3), UniformDesc::new("atmo_color", UniformType::Float3)],
                ..Default::default()
            },
        )
        .expect("atmosphere shader");
        let sky_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: SKY_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::Always, depth_write: false, ..Default::default() },
                uniforms: vec![
                    UniformDesc::new("ecl_to_gal", UniformType::Mat4),
                    UniformDesc::new("brightness", UniformType::Float1),
                    UniformDesc::new("tint", UniformType::Float3),
                ],
                ..Default::default()
            },
        )
        .expect("sky shader");
        let ring_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: RING_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: false,
                    color_blend: Some(BlendState::new(
                        Equation::Add,
                        BlendFactor::Value(BlendValue::SourceAlpha),
                        BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
                    )),
                    ..Default::default()
                },
                uniforms: vec![
                    UniformDesc::new("sun_dir", UniformType::Float3),
                    UniformDesc::new("planet_center", UniformType::Float3),
                    UniformDesc::new("planet_radius", UniformType::Float1),
                ],
                ..Default::default()
            },
        )
        .expect("ring shader");

        let load = |name: &str| dir.and_then(|d| assets::load_image_texture(&d.join(name)));
        let black = assets::solid(0.0, 0.0, 0.0);
        let flat_normal = assets::solid(0.5, 0.5, 0.5);
        let mut have_real_data = false;

        let mut planets = Vec::new();
        let mut shared: Option<Material> = None;
        for (i, b) in sys.bodies.iter().enumerate() {
            let lname = b.name.to_lowercase().replace(' ', "_");
            let color = load(&format!("{lname}_color.jpg"));
            have_real_data |= color.is_some();
            let texture = color.unwrap_or_else(|| assets::procedural(b, i as u32 + 7));
            let normal = b.terrain.as_ref().map(|m| assets::normal_map(m, b.radius)).unwrap_or_else(|| flat_normal.clone());
            let night = if lname == "earth" { load("earth_night.jpg") } else { None };
            let clouds = if lname == "earth" { load("earth_clouds.jpg") } else { None };
            let flags = vec4(
                if i == 0 { 1.0 } else { 0.0 },
                if night.is_some() { 1.0 } else { 0.0 },
                if clouds.is_some() { 1.0 } else { 0.0 },
                match &b.atmosphere {
                    // thin atmospheres barely haze the limb
                    Some(a) => (a.surface_pressure / 5_000.0).clamp(0.15, 1.0) as f32,
                    None => 0.0,
                },
            );
            // macroquad allows only 32 pipelines: bodies without their own
            // extra textures share one material (uniforms are per draw call)
            let unique = b.terrain.is_some() || night.is_some() || clouds.is_some();
            let material = if unique {
                planet_material(&normal, night.as_ref().unwrap_or(&black), clouds.as_ref().unwrap_or(&black))
            } else {
                shared.get_or_insert_with(|| planet_material(&flat_normal, &black, &black)).clone()
            };
            let (nlat, nlon) = if b.terrain.is_some() || b.radius > 2.0e7 { (160, 320) } else { (64, 128) };
            let sphere = SphereMesh::new(nlat, nlon, Some(b), Some(texture));
            let shell = b.atmosphere.as_ref().filter(|_| i != 0).map(|_| SphereMesh::new(48, 96, None, None));
            let rings = if lname == "saturn" { load("saturn_rings.png").map(ring_mesh) } else { None };
            let atmo_color = b.atmosphere.as_ref().map_or(Vec3::ZERO, |a| vec3(a.color[0], a.color[1], a.color[2]));
            planets.push(PlanetVis {
                id: BodyId(i),
                sphere,
                material,
                shell,
                shell_height: glow_height(b),
                rings,
                flags,
                atmo_color,
                ocean: b.ocean,
                _textures: [Some(normal), night, clouds].into_iter().flatten().collect(),
            });
        }
        let sky_tex = load("stars.jpg").unwrap_or_else(|| assets::solid(0.0, 0.0, 0.0));
        let sky = SphereMesh::new(32, 64, None, Some(sky_tex));
        let patch = Patch::new(70, 128);
        Self { planets, atmo_mat, sky_mat, ring_mat, sky, patch, patch_body: None, have_real_data, _shared_textures: vec![black, flat_normal] }
    }

    /// Pass A: sky and all bodies in scaled space, then unresolved dots and the
    /// sun. `cam` is the camera position relative to `frame`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_scaled(&mut self, sys: &StarSystem, frame: BodyId, cam: DVec3, t: UniversalTime, view: &View, sky_tint: Color, star_brightness: f32) -> FrameInfo {
        clear_background(sky_tint);
        let body_pos = sys.positions_relative_to(frame, t);
        let rel = |id: BodyId| body_pos[id.0] - cam;
        let sun_rel = rel(StarSystem::ROOT);

        // a body is "under" the camera when the camera is low over it
        let mut patch_body = None;
        for (i, b) in sys.bodies.iter().enumerate().skip(1) {
            let d = rel(BodyId(i)).length();
            if b.crush_altitude.is_none() && d - b.radius < (0.02 * b.radius).max(30_000.0) {
                patch_body = Some(BodyId(i));
            }
        }

        set_camera(&view.camera(0.2, 5000.0));
        if star_brightness > 0.01 {
            self.sky.update(DVec3::ZERO, SKY_RADIUS as f64, 1.0, DQuat::IDENTITY, 255, false);
            self.sky_mat.set_uniform("ecl_to_gal", ecliptic_to_galactic());
            self.sky_mat.set_uniform("brightness", star_brightness);
            self.sky_mat.set_uniform("tint", vec3(sky_tint.r, sky_tint.g, sky_tint.b));
            gl_use_material(&self.sky_mat);
            draw_mesh(&self.sky.mesh);
        }

        let mut order: Vec<usize> = (0..self.planets.len()).collect();
        order.sort_by(|&a, &b| rel(self.planets[b].id).length().total_cmp(&rel(self.planets[a].id).length()));
        let mut dots = Vec::new();
        for &pi in &order {
            let p = &mut self.planets[pi];
            let cb = sys.body(p.id);
            let d_vec = rel(p.id);
            let d = d_vec.length();
            let angular_px = (cb.radius / d) as f32 * view.focal_px();
            if Some(p.id) == patch_body || d < cb.radius * 0.999 {
                continue;
            }
            if angular_px < 1.2 {
                if p.id != StarSystem::ROOT {
                    dots.push((p.id, d_vec));
                }
                continue;
            }
            let k = scaled(d) / d;
            let center = d_vec * k;
            let rot = cb.rotation.orientation(t);
            let to_sun = (body_pos[0] - body_pos[p.id.0]).normalize_or_zero();
            let sun_body = rot.conjugate().rotate(to_sun);
            p.sphere.update(center, cb.radius, k, rot, if p.ocean { 255 } else { 0 }, true);
            p.material.set_uniform("sun_dir", to_vec3(sun_body));
            p.material.set_uniform("world_to_body", world_to_local(rot));
            p.material.set_uniform("atmo_color", p.atmo_color);
            p.material.set_uniform("flags", p.flags);
            p.material.set_uniform("haze", vec3(0.0, 0.0, 1.0));
            gl_use_material(&p.material);
            draw_mesh(&p.sphere.mesh);

            if let Some(rings) = &mut p.rings {
                let ring_rot = rot;
                for v in rings.vertices.iter_mut() {
                    let ang = v.normal.w as f64;
                    let r = v.uv.y as f64;
                    let w = ring_rot.rotate(DVec3::new(ang.cos(), ang.sin(), 0.0)) * (r * k);
                    v.position = to_vec3(center + w);
                    let n = ring_rot.rotate(DVec3::Z);
                    v.normal = vec4(n.x as f32, n.y as f32, n.z as f32, ang as f32);
                }
                self.ring_mat.set_uniform("sun_dir", to_vec3(to_sun));
                self.ring_mat.set_uniform("planet_center", to_vec3(center));
                self.ring_mat.set_uniform("planet_radius", (cb.radius * k) as f32);
                gl_use_material(&self.ring_mat);
                draw_mesh(rings);
            }
            if let Some(shell) = &mut p.shell {
                let inside = d < cb.radius + p.shell_height;
                if !inside {
                    shell.update(center, cb.radius + p.shell_height, k, rot, 255, false);
                    self.atmo_mat.set_uniform("sun_dir", to_vec3(to_sun));
                    self.atmo_mat.set_uniform("atmo_color", p.atmo_color);
                    gl_use_material(&self.atmo_mat);
                    draw_mesh(&shell.mesh);
                }
            }
            gl_use_default_material();
        }
        gl_use_default_material();
        set_default_camera();

        // Is the line of sight to `dir` blocked by a body?
        let occluded = |dir: DVec3, max_dist: f64| {
            sys.bodies.iter().enumerate().skip(1).any(|(i, b)| {
                let c = body_pos[i] - cam;
                let tc = c.dot(dir);
                tc > 0.0 && tc < max_dist && (c - dir * tc).length() < b.radius
            })
        };
        for (id, d_vec) in dots {
            let dir = d_vec.normalize();
            if occluded(dir, d_vec.length() * 0.999) {
                continue;
            }
            if let Some(p) = view.project(dir) {
                let to_sun = (body_pos[0] - body_pos[id.0]).normalize();
                let phase = 0.5 * (1.0 - dir.dot(to_sun)) as f32;
                let a = 0.35 + 0.65 * phase;
                let c = sys.body(id).color;
                draw_circle(p.x, p.y, 1.6, Color::new(c[0] * a + 0.2, c[1] * a + 0.2, c[2] * a + 0.2, 1.0));
            }
        }

        // sun glare
        let sun_dir = sun_rel.normalize();
        let sun_visible = !occluded(sun_dir, sun_rel.length());
        if let (true, Some(p)) = (sun_visible, view.project(sun_dir)) {
            let disc = (sys.body(StarSystem::ROOT).radius / sun_rel.length()) as f32 * view.focal_px();
            let core = disc.max(3.0);
            let glow = screen_height() * 0.12 * (1.0 + 0.5 * (1.0 - star_brightness));
            for i in (1..=24).rev() {
                let f = i as f32 / 24.0;
                draw_circle(p.x, p.y, core + glow * f * f, Color::new(1.0, 0.92, 0.78, 0.022 * (1.0 - f) + 0.004));
            }
            if disc < 6.0 {
                draw_circle(p.x, p.y, core * 1.5, Color::new(1.0, 0.98, 0.9, 0.6));
                draw_circle(p.x, p.y, core, WHITE);
            }
            draw_rectangle(p.x - glow * 1.8, p.y - 0.75, glow * 3.6, 1.5, Color::new(1.0, 0.95, 0.85, 0.25));
        }

        let patch_far = patch_body.map(|id| {
            let b = sys.body(id);
            let alt = (rel(id).length() - b.radius - b.max_surface_height().min(0.0)).max(10.0);
            let horizon = (2.0 * b.radius * alt + alt * alt).sqrt();
            (horizon * 1.6 + 20_000.0) as f32
        });
        self.patch_body = patch_body;
        FrameInfo { patch_far }
    }

    /// Clear only the depth buffer (between the scaled and true-scale passes).
    pub fn clear_depth() {
        unsafe {
            let mut gl = get_internal_gl();
            gl.flush();
            gl.quad_context.begin_default_pass(PassAction::Clear { color: None, depth: Some(1.0), stencil: None });
            gl.quad_context.end_render_pass();
        }
    }

    /// Pass B camera (true scale, camera at origin).
    pub fn true_scale_camera(view: &View, far: f32) -> Camera3D {
        view.camera(0.25, far.max(2_000.0))
    }

    /// Draw the local terrain patch (pass B) under the camera.
    pub fn draw_patch(&mut self, sys: &StarSystem, frame: BodyId, cam: DVec3, t: UniversalTime) {
        let Some(id) = self.patch_body else { return };
        let b = sys.body(id);
        let body_pos = sys.positions_relative_to(frame, t);
        let cam_rel_body = cam - body_pos[id.0];
        let rot = b.rotation.orientation(t);
        let to_sun = (body_pos[0] - body_pos[id.0]).normalize_or_zero();
        let vis = &mut self.planets[id.0];
        self.patch.update(b, rot, cam_rel_body, vis.ocean);
        self.patch.mesh.texture = vis.sphere.mesh.texture.clone();
        vis.material.set_uniform("sun_dir", to_vec3(rot.conjugate().rotate(to_sun)));
        vis.material.set_uniform("world_to_body", world_to_local(rot));
        vis.material.set_uniform("atmo_color", vis.atmo_color);
        vis.material.set_uniform("flags", vis.flags);
        // aerial perspective: ~60 km visual range at sea-level density on Earth
        let alt = cam_rel_body.length() - b.radius;
        let haze = b.atmosphere.as_ref().map_or(0.0, |a| {
            let rho = a.sample(alt.max(a.bottom_altitude())).density;
            (rho / 1.225) as f32 / 60_000.0
        });
        // the cloud map is a texture on the ground: only show it from high up
        let clouds = ((alt - 8_000.0) / 30_000.0).clamp(0.0, 1.0) as f32;
        vis.material.set_uniform("haze", vec3(1.0, haze, clouds));
        gl_use_material(&vis.material);
        draw_mesh(&self.patch.mesh);
        gl_use_default_material();
    }
}

fn ring_mesh(tex: Texture2D) -> Mesh {
    // Saturn's main rings (C ring inner edge → A ring outer edge), metres
    let (r0, r1) = (74_658_000.0f32, 136_775_000.0f32);
    let n = 180;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..=n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU;
        for (k, r) in [(0.0, r0), (1.0, r1)] {
            // uv.x: texture radial coordinate, uv.y: radius; normal.w: angle
            vertices.push(Vertex { position: Vec3::ZERO, uv: vec2(k, r), color: [255; 4], normal: vec4(0.0, 0.0, 1.0, a) });
        }
        if i < n {
            let b = (i * 2) as u16;
            indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
    }
    Mesh { vertices, indices, texture: Some(tex) }
}

impl Patch {
    fn new(rings: usize, segs: usize) -> Self {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        vertices.push(Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: [255; 4], normal: Vec4::ZERO });
        for _ in 0..rings {
            for _ in 0..segs {
                vertices.push(Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: [255; 4], normal: Vec4::ZERO });
            }
        }
        let idx = |r: usize, s: usize| (1 + r * segs + s % segs) as u16;
        for s in 0..segs {
            indices.extend_from_slice(&[0, idx(0, s), idx(0, s + 1)]);
        }
        for r in 0..rings - 1 {
            for s in 0..segs {
                let (a, b, c, d) = (idx(r, s), idx(r, s + 1), idx(r + 1, s), idx(r + 1, s + 1));
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        Self { rings, segs, mesh: Mesh { vertices, indices, texture: None } }
    }

    fn update(&mut self, b: &CelestialBody, rot: DQuat, cam_rel_body: DVec3, ocean: bool) {
        let c = rot.conjugate().rotate(cam_rel_body).normalize();
        let alt = (cam_rel_body.length() - b.radius - b.surface_height(c)).max(2.0);
        let horizon = (b.radius / (b.radius + alt)).acos().max(1e-6);
        let theta_max = (horizon * 1.5 + 2_000.0 / b.radius).min(1.3);
        let theta_min = (alt * 0.02).clamp(1.0, 200.0) / b.radius;
        let e1 = c.any_orthonormal();
        let e2 = c.cross(e1);
        let alpha = if ocean { 255 } else { 0 };
        let mut put = |i: usize, d: DVec3| {
            let h = b.surface_height(d);
            let p = rot.rotate(d * (b.radius + h)) - cam_rel_body;
            let v = &mut self.mesh.vertices[i];
            v.position = to_vec3(p);
            v.normal = vec4(d.x as f32, d.y as f32, d.z as f32, 0.0);
            v.color = [255, 255, 255, alpha];
        };
        put(0, c);
        let ratio = (theta_max / theta_min).powf(1.0 / (self.rings - 1) as f64);
        let mut theta = theta_min;
        for r in 0..self.rings {
            let (st, ct) = theta.sin_cos();
            for s in 0..self.segs {
                let phi = s as f64 / self.segs as f64 * TAU;
                let d = c * ct + (e1 * phi.cos() + e2 * phi.sin()) * st;
                put(1 + r * self.segs + s, d);
            }
            theta *= ratio;
        }
    }
}
