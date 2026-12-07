//! Apollo Command/Service Module, built procedurally at real dimensions.
//! Vessel axes: +Y is the nose (CM apex), the SPS engine fires toward −Y.

use crate::render::to_vec3;
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use space_physics::math::DVec3;
use space_physics::vessel::{Engine, Part, Vessel};

pub const SM_RADIUS: f64 = 1.956;
pub const SM_LENGTH: f64 = 7.49;
pub const CM_HEIGHT: f64 = 3.48;
const SM_TOP: f64 = SM_LENGTH * 0.5;
const NOZZLE_EXIT_Y: f64 = -SM_TOP - 2.85;

/// Physics parts: Service Module (root, with SPS) and the Command Module.
pub fn apollo_parts() -> Vec<Part> {
    let mut sm = Part::new("Service Module", None, DVec3::ZERO, 6_110.0, SM_RADIUS, SM_LENGTH);
    sm.propellant = 18_410.0;
    sm.drag_cd = 0.9;
    sm.engine = Some(Engine {
        thrust_vacuum: 91_190.0,
        isp_vacuum: 314.0,
        isp_sea_level: 150.0,
        direction: DVec3::Y,
        throttle: 0.0,
        active: true,
    });
    let mut cm = Part::new("Command Module", Some(0), DVec3::new(0.0, SM_TOP + CM_HEIGHT * 0.35, 0.0), 5_560.0, SM_RADIUS, CM_HEIGHT);
    cm.drag_cd = 0.5;
    // the bell is part of the SM's mass budget; as a part it gives the landing
    // code the true lowest point of the vehicle
    let mut bell = Part::new("SPS nozzle", Some(0), DVec3::new(0.0, -SM_TOP - 1.425, 0.0), 300.0, 1.25, 2.85);
    bell.drag_cd = 0.0;
    sm.dry_mass -= bell.dry_mass;
    vec![sm, cm, bell]
}

struct Builder {
    pos: Vec<DVec3>,
    nrm: Vec<DVec3>,
    col: Vec<[u8; 4]>,
    idx: Vec<u16>,
}

impl Builder {
    fn vert(&mut self, p: DVec3, n: DVec3, c: [u8; 4]) -> u16 {
        self.pos.push(p);
        self.nrm.push(n);
        self.col.push(c);
        (self.pos.len() - 1) as u16
    }

    /// Surface of revolution about +Y through `profile` = [(y, r)].
    fn lathe(&mut self, profile: &[(f64, f64)], segs: usize, color: [u8; 4]) {
        for w in profile.windows(2) {
            let ((y0, r0), (y1, r1)) = (w[0], w[1]);
            // outward normal of the profile segment
            let (dy, dr) = (y1 - y0, r1 - r0);
            let len = (dy * dy + dr * dr).sqrt().max(1e-9);
            let (ny, nr) = (-dr / len, dy / len);
            let base = self.pos.len() as u16;
            for s in 0..=segs {
                let a = s as f64 / segs as f64 * std::f64::consts::TAU;
                let (sa, ca) = a.sin_cos();
                let radial = DVec3::new(ca, 0.0, sa);
                let n = (radial * nr + DVec3::Y * ny).normalize_or_zero();
                // panel lines: slightly darker every 60°
                let c = if s % (segs / 6).max(1) == 0 { shade(color, 0.85) } else { color };
                self.vert(DVec3::new(ca * r0, y0, sa * r0), n, c);
                self.vert(DVec3::new(ca * r1, y1, sa * r1), n, c);
            }
            for s in 0..segs as u16 {
                let a = base + s * 2;
                self.idx.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
            }
        }
    }

    fn disc(&mut self, y: f64, r: f64, up: bool, segs: usize, color: [u8; 4]) {
        let n = if up { DVec3::Y } else { -DVec3::Y };
        let c = self.vert(DVec3::new(0.0, y, 0.0), n, color);
        for s in 0..=segs {
            let a = s as f64 / segs as f64 * std::f64::consts::TAU;
            self.vert(DVec3::new(a.cos() * r, y, a.sin() * r), n, color);
        }
        for s in 0..segs as u16 {
            self.idx.extend_from_slice(&[c, c + 1 + s, c + 2 + s]);
        }
    }

    /// Axis-aligned box in a local frame (centre, half extents, basis).
    fn cuboid(&mut self, center: DVec3, half: DVec3, basis: [DVec3; 3], color: [u8; 4]) {
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let n = basis[axis] * sign;
                let (u, v) = (basis[(axis + 1) % 3], basis[(axis + 2) % 3]);
                let (hu, hv) = ([half.x, half.y, half.z][(axis + 1) % 3], [half.x, half.y, half.z][(axis + 2) % 3]);
                let c = center + n * [half.x, half.y, half.z][axis];
                let base = self.pos.len() as u16;
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    self.vert(c + u * (a * hu) + v * (b * hv), n, color);
                }
                self.idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
}

fn shade(c: [u8; 4], k: f32) -> [u8; 4] {
    [(c[0] as f32 * k) as u8, (c[1] as f32 * k) as u8, (c[2] as f32 * k) as u8, c[3]]
}

const SHIP_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform vec3 sun_dir;
uniform vec3 sun_light;
uniform vec3 ambient;
uniform vec3 fill_dir;
uniform vec3 fill_color;
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    if (dot(n, v) < 0.0) n = -n; // two-sided (nozzle interior)
    vec3 d = max(dot(n, sun_dir), 0.0) * sun_light;
    vec3 h = normalize(sun_dir + v);
    vec3 spec = pow(max(dot(n, h), 0.0), 40.0) * sun_light * color.a;
    // planet-shine: a source covering much of the sky, so the light wraps round
    float w = clamp(dot(n, fill_dir) * 0.6 + 0.4, 0.0, 1.0);
    vec3 fill = fill_color * w * w * 1.3;
    vec3 c = color.rgb * (ambient + fill + d * 1.1) + spec * 0.6;
    gl_FragColor = vec4(c, 1.0);
}"#;

/// Plume length [m] for a vacuum factor (1 = vacuum, 0 = sea level).
fn plume_length(vac: f64) -> f64 {
    12.0 + 26.0 * vac
}

/// Layered exhaust plume (Waterfall-style): a hot core, the inner plume and a
/// wide faint halo; each layer's alpha comes from the colour, the shape from
/// the ambient pressure.
fn plume_builder(vac: f64) -> Builder {
    let mut p = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
    let y0 = NOZZLE_EXIT_Y + 0.02;
    let len = plume_length(vac);
    let ring = |r0: f64, r1: f64, l: f64, k: f64| -> Vec<(f64, f64)> {
        (0..=14)
            .map(|i| {
                let t = i as f64 / 14.0;
                (y0 - l * t, r0 + (r1 - r0) * t.powf(k))
            })
            .collect()
    };
    // halo (vacuum only), inner plume, core (all at the nozzle)
    let lerp = |a: f64, b: f64| a + (b - a) * vac;
    // hypergolic exhaust in vacuum is faint and translucent (pale orange to violet)
    let a = |sea: f64, vacuum: f64| lerp(sea, vacuum).round() as u8;
    p.lathe(&ring(1.2, lerp(1.6, 16.0), len, lerp(1.0, 0.45)), 40, [200, 150, 235, a(40.0, 7.0)]);
    p.lathe(&ring(1.1, lerp(1.0, 6.5), len, lerp(1.0, 0.55)), 40, [255, 175, 150, a(120.0, 40.0)]);
    p.lathe(&ring(0.95, lerp(0.35, 1.4), lerp(5.0, 2.5), 1.0), 32, [255, 235, 210, a(200.0, 185.0)]);
    p
}

const PLUME_VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 q;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    color = color0 / 255.0;
    vnormal = normal.xyz;
    vpos = position;
    q = vec3(texcoord.x, texcoord.y, normal.w);
}"#;

const PLUME_FRAG: &str = r#"#version 100
precision highp float;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 q;       // axial distance [m], cos, sin of the angle round the axis
uniform vec4 pl;            // x: time, y: throttle, z: vacuum factor, w: plume length [m]

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

void main() {
    vec3 n = normalize(vnormal);
    float facing = abs(dot(n, normalize(-vpos)));
    // soft edges: thin where we look through the plume's rim
    float soft = facing * facing * (3.0 - 2.0 * facing);
    float ax = q.x / pl.w;
    // the core starts at the throat; the outer layers fade in as they spread
    float fin = color.a > 0.7 ? 0.03 : 0.04 + 0.16 * pl.z;
    float along = smoothstep(0.0, fin, ax) * (1.0 - smoothstep(0.2, 0.85, ax));
    along *= 1.0 / (1.0 + ax * 6.0 * pl.z);
    // turbulence scrolling away from the nozzle
    vec3 np = vec3(q.x * 0.45 - pl.x * 18.0, q.y * 1.6, q.z * 1.6);
    float turb = vnoise(np) * 0.6 + vnoise(np * 2.7 + 11.0) * 0.4;
    turb = mix(1.0, 0.45 + turb * 1.1, smoothstep(0.02, 0.2, ax));
    // shock diamonds when the exhaust is held together by the air
    float shock = mix(0.7 + 1.2 * pow(0.5 + 0.5 * cos(q.x * 2.6), 6.0), 1.0, pl.z);
    float a = color.a * pl.y * soft * along * turb * shock;
    // hot (white-yellow) near the throat, cooling to the layer's colour
    vec3 c = mix(color.rgb, vec3(1.0, 0.96, 0.9), exp(-q.x * 0.6));
    // the core is brightest on its axis, not at its rim
    if (color.a > 0.7) {
        // the core is its own short cone: fade it out over its length (no end cap)
        float cl = q.x / mix(5.0, 2.5, pl.z);
        a *= mix(1.0, 0.45, pl.z) * facing * (1.0 - smoothstep(0.25, 0.95, cl));
    }
    gl_FragColor = vec4(c, clamp(a, 0.0, 1.0));
}"#;

pub struct ShipModel {
    local: Builder,
    mesh: Mesh,
    plume_local: Builder,
    plume: Mesh,
    material: Material,
    plume_mat: Material,
}

impl ShipModel {
    pub fn new() -> Self {
        let mut b = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
        // alpha channel = specular strength
        let sm_silver = [196, 198, 204, 120];
        let sm_dark = [120, 122, 128, 80];
        let cm_foil = [230, 230, 236, 255];
        let heat = [96, 70, 50, 20];
        let nozzle = [70, 70, 75, 160];
        let quad = [205, 205, 210, 90];
        let segs = 48;
        // Service Module: silver with darker radiator band
        b.lathe(&[(-SM_TOP, SM_RADIUS), (-1.2, SM_RADIUS)], segs, sm_silver);
        b.lathe(&[(-1.2, SM_RADIUS), (1.0, SM_RADIUS)], segs, sm_dark);
        b.lathe(&[(1.0, SM_RADIUS), (SM_TOP, SM_RADIUS)], segs, sm_silver);
        b.disc(-SM_TOP, SM_RADIUS, false, segs, sm_dark);
        b.disc(SM_TOP, SM_RADIUS, true, segs, heat);
        // Command Module: aft heat-shield rim, 57° cone, docking tunnel
        let apex = SM_TOP + CM_HEIGHT;
        b.lathe(&[(SM_TOP, SM_RADIUS), (SM_TOP + 0.08, SM_RADIUS)], segs, heat);
        b.lathe(&[(SM_TOP + 0.08, SM_RADIUS), (apex - 0.62, 0.62)], segs, cm_foil);
        b.lathe(&[(apex - 0.62, 0.62), (apex - 0.45, 0.42)], segs, cm_foil);
        b.lathe(&[(apex - 0.45, 0.42), (apex, 0.42)], segs, [150, 150, 155, 120]);
        b.disc(apex, 0.42, true, segs, [90, 90, 95, 40]);
        // SPS engine bell (throat → 1.25 m exit radius)
        b.lathe(&[(-SM_TOP + 0.05, 0.50), (-SM_TOP - 0.35, 0.45), (-SM_TOP - 1.0, 0.70), (-SM_TOP - 1.9, 0.98), (NOZZLE_EXIT_Y, 1.25)], segs, nozzle);
        // four RCS quads, rotated 7.25° from the Y-Z axes
        for k in 0..4 {
            let a = (k as f64 * 90.0 + 7.25).to_radians();
            let out = DVec3::new(a.cos(), 0.0, a.sin());
            let tan = DVec3::Y.cross(out);
            let c = out * (SM_RADIUS + 0.18) + DVec3::Y * 2.65;
            b.cuboid(c, DVec3::new(0.18, 0.32, 0.22), [out, DVec3::Y, tan], quad);
            // thruster nozzles: up, down, and both sides
            for dir in [DVec3::Y, -DVec3::Y, tan, -tan] {
                let nc = c + dir * (if dir.y.abs() > 0.5 { 0.38 } else { 0.28 });
                b.cuboid(nc, DVec3::new(0.06, 0.06, 0.06), [out, DVec3::Y, tan], [60, 60, 64, 60]);
            }
        }
        // high-gain antenna: boom + four small dishes on the aft end
        let boom_dir = DVec3::new(-0.6, -0.35, 0.72).normalize();
        let boom_base = DVec3::new(-1.2, -SM_TOP + 0.1, 1.45);
        b.cuboid(boom_base + boom_dir * 1.0, DVec3::new(0.05, 1.0, 0.05), [boom_dir.cross(DVec3::Z).normalize_or_zero(), boom_dir, DVec3::Z.cross(boom_dir).cross(boom_dir).normalize_or_zero()], [180, 180, 185, 60]);
        let tip = boom_base + boom_dir * 2.0;
        for (dx, dz) in [(-0.4, -0.4), (0.4, -0.4), (-0.4, 0.4), (0.4, 0.4)] {
            let c = tip + DVec3::new(dx, 0.0, dz);
            b.cuboid(c, DVec3::new(0.38, 0.05, 0.38), [DVec3::X, DVec3::Y, DVec3::Z], [225, 225, 230, 60]);
        }

        let p = plume_builder(1.0);

        let make_mesh = |b: &Builder| Mesh {
            vertices: b
                .pos
                .iter()
                .zip(&b.col)
                .map(|(_, c)| Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: *c, normal: Vec4::ZERO })
                .collect(),
            indices: b.idx.clone(),
            texture: None,
        };
        let mesh = make_mesh(&b);
        let plume = make_mesh(&p);
        let material = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: SHIP_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() },
                uniforms: vec![
                    UniformDesc::new("sun_dir", UniformType::Float3),
                    UniformDesc::new("sun_light", UniformType::Float3),
                    UniformDesc::new("ambient", UniformType::Float3),
                    UniformDesc::new("fill_dir", UniformType::Float3),
                    UniformDesc::new("fill_color", UniformType::Float3),
                ],
                ..Default::default()
            },
        )
        .expect("ship shader");
        let plume_mat = load_material(
            ShaderSource::Glsl { vertex: PLUME_VERTEX, fragment: PLUME_FRAG },
            MaterialParams {
                uniforms: vec![UniformDesc::new("pl", UniformType::Float4)],
                pipeline_params: PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: false,
                    color_blend: Some(BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::One)),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("plume shader");
        Self { local: b, mesh, plume_local: p, plume, material, plume_mat }
    }

    /// Draw at true scale; `cam` is the camera position in the vessel's frame.
    /// `fill`: light reflected from the planet below (direction toward it, colour).
    /// `pressure`: ambient air pressure [Pa] (shapes the exhaust plume).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, v: &Vessel, cam: DVec3, sun_dir: DVec3, sun_light: Vec3, ambient: Vec3, fill: (DVec3, Vec3), pressure: f64) {
        let q = v.body.orientation;
        let origin = v.body.point_to_world(DVec3::ZERO) - cam;
        let place = |b: &Builder, mesh: &mut Mesh| {
            for (i, vtx) in mesh.vertices.iter_mut().enumerate() {
                vtx.position = to_vec3(origin + q.rotate(b.pos[i]));
                let n = q.rotate(b.nrm[i]);
                vtx.normal = vec4(n.x as f32, n.y as f32, n.z as f32, 0.0);
            }
        };
        place(&self.local, &mut self.mesh);
        self.material.set_uniform("sun_dir", to_vec3(sun_dir));
        self.material.set_uniform("sun_light", sun_light);
        self.material.set_uniform("ambient", ambient);
        self.material.set_uniform("fill_dir", to_vec3(fill.0));
        self.material.set_uniform("fill_color", fill.1);
        gl_use_material(&self.material);
        draw_mesh(&self.mesh);

        let throttle = v.parts[0].engine.map_or(0.0, |e| if v.propellant() > 0.0 { e.throttle } else { 0.0 });
        if throttle > 0.0 {
            // vacuum: the exhaust balloons out; at sea level it stays a column
            let vac = (-pressure / 12_000.0).exp();
            self.plume_local = plume_builder(vac);
            if self.plume.vertices.len() != self.plume_local.pos.len() {
                self.plume = Mesh { vertices: vec![Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: [0; 4], normal: Vec4::ZERO }; self.plume_local.pos.len()], indices: self.plume_local.idx.clone(), texture: None };
            }
            place(&self.plume_local, &mut self.plume);
            for (i, vtx) in self.plume.vertices.iter_mut().enumerate() {
                let p = self.plume_local.pos[i];
                let a = p.z.atan2(p.x);
                // axial distance from the nozzle exit [m], and the angle round the axis
                vtx.uv = Vec2::new((NOZZLE_EXIT_Y - p.y) as f32, a.cos() as f32);
                vtx.normal.w = a.sin() as f32;
                vtx.color = self.plume_local.col[i];
            }
            let flicker = 0.92 + 0.08 * (get_time() * 61.0).sin() as f32;
            self.plume_mat.set_uniform("pl", vec4(get_time() as f32 % 1000.0, throttle as f32 * flicker, vac as f32, plume_length(vac) as f32));
            gl_use_material(&self.plume_mat);
            draw_mesh(&self.plume);
        }
        gl_use_default_material();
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
    // logarithmic depth, shared with the terrain (globe.rs LOG_DEPTH_K)
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    uv = texcoord;
    color = color0 / 255.0;
    vnormal = normal.xyz;
    vpos = position;
}"#;
