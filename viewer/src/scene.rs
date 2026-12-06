//! 3D scene: stars, planets, atmosphere, sun.
//!
//! Precision: everything is computed in f64 relative to the ship (the camera
//! sits at the origin), and only then converted to f32.
//!
//! Depth range: real distances span 1 m … 1e12 m, far more than a depth buffer
//! can hold. Each body is drawn in "scaled space": its distance d is mapped to
//! S(d) = K·ln(1 + d/D0) and its radius multiplied by S(d)/d. Direction and
//! apparent size are exact; only depth is compressed (monotonically, so
//! occlusion order is preserved).

use crate::textures;
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use space_physics::math::{DQuat, DVec3};
use space_physics::system::{BodyId, StarSystem};
use space_physics::UniversalTime;

const SCALE_K: f64 = 60.0;
const SCALE_D0: f64 = 1.0e4;

fn scaled(d: f64) -> f64 {
    SCALE_K * (1.0 + d / SCALE_D0).ln()
}

pub fn to_vec3(v: DVec3) -> Vec3 {
    vec3(v.x as f32, v.y as f32, v.z as f32)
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
    pub fn focal_px(&self) -> f32 {
        (screen_height() * 0.5) / (self.fovy * 0.5).tan()
    }
    /// Project a world direction to screen pixels (None if behind the camera).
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
}

struct SphereMesh {
    /// unit normals in body-fixed coordinates
    normals: Vec<DVec3>,
    mesh: Mesh,
}

impl SphereMesh {
    fn new(nlat: usize, nlon: usize, texture: Option<Texture2D>) -> Self {
        let mut normals = Vec::new();
        let mut vertices = Vec::new();
        for j in 0..=nlat {
            let v = j as f64 / nlat as f64;
            let lat = std::f64::consts::FRAC_PI_2 - v * std::f64::consts::PI;
            for i in 0..=nlon {
                let u = i as f64 / nlon as f64;
                let lon = u * std::f64::consts::TAU;
                normals.push(DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()));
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
        Self { normals, mesh: Mesh { vertices, indices, texture } }
    }

    /// Place the sphere: centre & radius in scaled space, body orientation,
    /// tint and per-vertex "atmosphere strength" (alpha channel).
    fn update(&mut self, center: DVec3, radius: f64, orientation: DQuat, tint: [u8; 3], atmo: u8) {
        for (vtx, n) in self.mesh.vertices.iter_mut().zip(&self.normals) {
            let nw = orientation.rotate(*n);
            vtx.position = to_vec3(center + nw * radius);
            vtx.normal = vec4(nw.x as f32, nw.y as f32, nw.z as f32, 0.0);
            vtx.color = [tint[0], tint[1], tint[2], atmo];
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

const PLANET_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform sampler2D Texture;
uniform vec3 sun_dir;
float hash3(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(mix(hash3(i), hash3(i + vec3(1.0, 0.0, 0.0)), f.x),
                  mix(hash3(i + vec3(0.0, 1.0, 0.0)), hash3(i + vec3(1.0, 1.0, 0.0)), f.x), f.y);
    float b = mix(mix(hash3(i + vec3(0.0, 0.0, 1.0)), hash3(i + vec3(1.0, 0.0, 1.0)), f.x),
                  mix(hash3(i + vec3(0.0, 1.0, 1.0)), hash3(i + vec3(1.0, 1.0, 1.0)), f.x), f.y);
    return mix(a, b, f.z);
}
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    float ndl = dot(n, sun_dir);
    vec4 tex = texture2D(Texture, uv);
    vec3 albedo = tex.rgb * color.rgb;
    // soft terminator
    float diffuse = smoothstep(-0.06, 0.25, ndl) * clamp(ndl * 0.8 + 0.35, 0.0, 1.0);
    vec3 c = albedo * (0.012 + diffuse * 1.15);
    // ocean glint (dark blue pixels are water)
    float water = smoothstep(0.25, 0.1, albedo.r + albedo.g) * step(0.001, color.a);
    vec3 h = normalize(sun_dir + v);
    c += vec3(1.0, 0.92, 0.8) * water * pow(max(dot(n, h), 0.0), 180.0) * 0.45 * step(0.0, ndl);
    // aerial perspective near the limb on the day side
    float atmo = color.a;
    float rim = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    vec3 haze = vec3(0.30, 0.50, 0.90) * smoothstep(-0.15, 0.4, ndl);
    c = mix(c, haze, rim * atmo * 0.55);
    // city lights on the night side (texture alpha)
    float night = 1.0 - smoothstep(-0.12, 0.03, ndl);
    if (tex.a > 0.002 && night > 0.0) {
        // texture alpha = city density; fine detail generated per pixel in body-fixed coords
        float lon = uv.x * 6.2831853;
        float lat = 1.5707963 - uv.y * 3.1415927;
        vec3 nf = vec3(cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat));
        float sp = vnoise(nf * 700.0) * 0.6 + vnoise(nf * 2300.0) * 0.4;
        float city = smoothstep(0.50, 0.76, sp) * tex.a * 4.0 + tex.a * 0.22;
        c += vec3(1.0, 0.70, 0.35) * city * night;
    }
    gl_FragColor = vec4(c, 1.0);
}"#;

const ATMO_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform vec3 sun_dir;
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    float ndv = abs(dot(n, v));
    float lit = smoothstep(-0.3, 0.3, dot(n, sun_dir));
    float rim = pow(1.0 - ndv, 9.0);
    // sunset tint along the terminator
    float sunset = smoothstep(-0.3, 0.0, dot(n, sun_dir)) * smoothstep(0.35, 0.0, dot(n, sun_dir));
    vec3 col = mix(vec3(0.22, 0.45, 1.0), vec3(1.0, 0.45, 0.2), sunset * 0.7);
    gl_FragColor = vec4(col * lit, clamp(rim * lit * 0.9, 0.0, 1.0) * color.a);
}"#;

struct Star {
    dir: DVec3,
    brightness: f32,
    tint: Color,
}

struct Body {
    id: BodyId,
    sphere: Option<SphereMesh>,
    atmosphere: Option<SphereMesh>,
    tint: [u8; 3],
    /// point colour when too small to resolve
    dot: Color,
}

pub struct Scene {
    planet_mat: Material,
    atmo_mat: Material,
    stars: Vec<Star>,
    bodies: Vec<Body>,
}

pub struct FrameInfo {
    pub sun_visible: bool,
}

impl Scene {
    pub fn new(sys: &StarSystem) -> Self {
        let planet_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: PLANET_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() },
                uniforms: vec![UniformDesc::new("sun_dir", UniformType::Float3)],
                ..Default::default()
            },
        )
        .expect("planet shader");
        let atmo_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: ATMO_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: false,
                    color_blend: Some(BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::One)),
                    ..Default::default()
                },
                uniforms: vec![UniformDesc::new("sun_dir", UniformType::Float3)],
                ..Default::default()
            },
        )
        .expect("atmosphere shader");

        // deterministic star field
        let mut stars = Vec::new();
        let mut s: u64 = 0x2545_f491_4f6c_dd1d;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..6000 {
            let z = rnd() * 2.0 - 1.0;
            let a = rnd() * std::f64::consts::TAU;
            let r = (1.0 - z * z).sqrt();
            let mut dir = DVec3::new(r * a.cos(), r * a.sin(), z);
            // concentrate some stars toward a galactic band
            if rnd() < 0.35 {
                dir.z *= 0.18;
                dir = dir.normalize();
            }
            let b = 0.15 + 0.85 * rnd().powi(7) as f32;
            let t = rnd() as f32;
            let tint = Color::new(0.8 + 0.2 * t, 0.85, 1.0 - 0.25 * t, 1.0);
            stars.push(Star { dir, brightness: b, tint });
        }

        let mut bodies = Vec::new();
        for (i, b) in sys.bodies.iter().enumerate() {
            let id = BodyId(i);
            let (sphere, atmosphere, tint, dot) = match b.name.as_str() {
                "Earth" => (
                    Some(SphereMesh::new(128, 256, Some(textures::earth()))),
                    Some(SphereMesh::new(64, 128, None)),
                    [255, 255, 255],
                    Color::new(0.6, 0.75, 1.0, 1.0),
                ),
                "Moon" => (Some(SphereMesh::new(64, 128, Some(textures::moon()))), None, [255, 255, 255], Color::new(0.9, 0.9, 0.88, 1.0)),
                "Mars" => (Some(SphereMesh::new(32, 64, Some(textures::plain(0.75, 0.38, 0.22, 60)))), None, [255; 3], Color::new(1.0, 0.6, 0.45, 1.0)),
                "Venus" => (Some(SphereMesh::new(32, 64, Some(textures::plain(0.92, 0.86, 0.70, 61)))), None, [255; 3], Color::new(1.0, 0.97, 0.88, 1.0)),
                "Jupiter" => (Some(SphereMesh::new(32, 64, Some(textures::plain(0.80, 0.70, 0.55, 62)))), None, [255; 3], Color::new(1.0, 0.92, 0.8, 1.0)),
                _ => (None, None, [255; 3], WHITE), // the Sun is drawn as a glare sprite
            };
            bodies.push(Body { id, sphere, atmosphere, tint, dot });
        }
        Self { planet_mat, atmo_mat, stars, bodies }
    }

    /// Draw everything 3D/2D that belongs "outside the window".
    /// `ship` is the ship position relative to `frame`.
    pub fn draw(&mut self, sys: &StarSystem, frame: BodyId, ship: DVec3, t: UniversalTime, view: &View) -> FrameInfo {
        clear_background(Color::new(0.0, 0.0, 0.004, 1.0));
        let body_pos = sys.positions_relative_to(frame, t);
        let rel = |id: BodyId| body_pos[id.0] - ship;
        let sun_rel = rel(StarSystem::ROOT);
        let sun_dir = sun_rel.normalize();

        // Is the line of sight to `dir` blocked by a body?
        let occluded = |dir: DVec3, max_dist: f64| {
            sys.bodies.iter().enumerate().skip(1).any(|(i, b)| {
                let c = body_pos[i] - ship;
                let tc = c.dot(dir);
                tc > 0.0 && tc < max_dist && (c - dir * tc).length() < b.radius
            })
        };

        // ---- stars (2D, before the planets so planets cover them)
        set_default_camera();
        let pixel = (view.fovy / 70f32.to_radians()).clamp(0.4, 1.5);
        for s in &self.stars {
            if let Some(p) = view.project(s.dir) {
                let a = s.brightness;
                let sz = if a > 0.7 { 2.0 } else { 1.0 } / pixel.max(0.6);
                draw_rectangle(p.x - sz * 0.5, p.y - sz * 0.5, sz, sz, Color::new(s.tint.r * a, s.tint.g * a, s.tint.b * a, 1.0));
            }
        }

        // ---- planets in scaled space
        let cam = Camera3D {
            position: Vec3::ZERO,
            target: to_vec3(view.forward),
            up: to_vec3(view.up),
            fovy: view.fovy,
            z_near: 0.2,
            z_far: 5000.0,
            ..Default::default()
        };
        set_camera(&cam);
        let sd = to_vec3(sun_dir);
        self.planet_mat.set_uniform("sun_dir", sd);
        self.atmo_mat.set_uniform("sun_dir", sd);

        let mut order: Vec<usize> = (0..self.bodies.len()).collect();
        order.sort_by(|&a, &b| rel(self.bodies[b].id).length().total_cmp(&rel(self.bodies[a].id).length()));
        let mut dots = Vec::new();
        for &bi in &order {
            let body = &mut self.bodies[bi];
            let cb = sys.body(body.id);
            let d_vec = rel(body.id);
            let d = d_vec.length();
            let angular_px = (cb.radius / d) as f32 * view.focal_px();
            if body.sphere.is_none() || angular_px < 1.5 {
                if body.id != StarSystem::ROOT {
                    dots.push((body.id, d_vec, body.dot, angular_px));
                }
                continue;
            }
            let s = scaled(d);
            let k = s / d;
            let center = d_vec * k;
            let rot = cb.rotation.orientation(t);
            let atmo_strength = if cb.atmosphere.is_some() { 255 } else { 0 };
            let sphere = body.sphere.as_mut().unwrap();
            sphere.update(center, cb.radius * k, rot, body.tint, atmo_strength);
            gl_use_material(&self.planet_mat);
            draw_mesh(&sphere.mesh);
            if let (Some(shell), Some(atmo)) = (body.atmosphere.as_mut(), cb.atmosphere) {
                let r = (cb.radius + atmo.top_altitude * 0.4) * k;
                shell.update(center, r, rot, [255; 3], 255);
                gl_use_material(&self.atmo_mat);
                draw_mesh(&shell.mesh);
            }
            gl_use_default_material();
        }
        set_default_camera();

        // unresolved planets: bright dots (phase-dimmed), hidden if occluded
        for (id, d_vec, col, _) in dots {
            let dir = d_vec.normalize();
            if occluded(dir, d_vec.length() * 0.999) {
                continue;
            }
            if let Some(p) = view.project(dir) {
                let to_sun = (body_pos[0] - body_pos[id.0]).normalize();
                let phase = 0.5 * (1.0 - dir.dot(to_sun)) as f32; // fraction lit as seen from us
                let a = 0.35 + 0.65 * phase;
                draw_circle(p.x, p.y, 1.6, Color::new(col.r * a, col.g * a, col.b * a, 1.0));
            }
        }

        // ---- sun glare
        let sun_visible = !occluded(sun_dir, sun_rel.length());
        let sun_screen = view.project(sun_dir);
        if let (true, Some(p)) = (sun_visible, sun_screen) {
            let disc = (sys.body(StarSystem::ROOT).radius / sun_rel.length()) as f32 * view.focal_px();
            let core = disc.max(3.0);
            let glow = screen_height() * 0.12;
            for i in (1..=24).rev() {
                let f = i as f32 / 24.0;
                draw_circle(p.x, p.y, core + glow * f * f, Color::new(1.0, 0.92, 0.78, 0.022 * (1.0 - f) + 0.004));
            }
            draw_circle(p.x, p.y, core * 1.5, Color::new(1.0, 0.98, 0.9, 0.6));
            draw_circle(p.x, p.y, core, WHITE);
            // anamorphic streak
            draw_rectangle(p.x - glow * 1.8, p.y - 0.75, glow * 3.6, 1.5, Color::new(1.0, 0.95, 0.85, 0.25));
        }
        FrameInfo { sun_visible }
    }
}

pub fn draw_marker_prograde(p: Vec2, color: Color, retro: bool) {
    let r = 11.0;
    draw_circle_lines(p.x, p.y, r, 2.0, color);
    if retro {
        let d = r * 0.7;
        draw_line(p.x - d, p.y - d, p.x + d, p.y + d, 2.0, color);
        draw_line(p.x - d, p.y + d, p.x + d, p.y - d, 2.0, color);
    } else {
        draw_circle(p.x, p.y, 2.5, color);
        draw_line(p.x - r, p.y, p.x - r - 8.0, p.y, 2.0, color);
        draw_line(p.x + r, p.y, p.x + r + 8.0, p.y, 2.0, color);
        draw_line(p.x, p.y - r, p.x, p.y - r - 8.0, 2.0, color);
    }
}
