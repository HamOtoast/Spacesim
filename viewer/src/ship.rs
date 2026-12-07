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
uniform float sun_light;
uniform vec3 ambient;
uniform vec3 fill_dir;
uniform vec3 fill_color;
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    if (dot(n, v) < 0.0) n = -n; // two-sided (nozzle interior)
    float d = max(dot(n, sun_dir), 0.0) * sun_light;
    vec3 h = normalize(sun_dir + v);
    float spec = pow(max(dot(n, h), 0.0), 40.0) * sun_light * color.a;
    vec3 fill = fill_color * max(dot(n, fill_dir), 0.0);
    vec3 c = color.rgb * (ambient + fill + d * 1.1) + vec3(spec * 0.6);
    gl_FragColor = vec4(c, 1.0);
}"#;

const PLUME_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
void main() {
    vec3 n = normalize(vnormal);
    float edge = abs(dot(n, normalize(-vpos)));
    gl_FragColor = vec4(color.rgb, color.a * edge * edge);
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

        let mut p = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
        p.lathe(&[(NOZZLE_EXIT_Y + 0.05, 1.15), (NOZZLE_EXIT_Y - 3.0, 1.9), (NOZZLE_EXIT_Y - 9.0, 2.6)], 32, [255, 200, 140, 150]);
        p.lathe(&[(NOZZLE_EXIT_Y + 0.05, 0.7), (NOZZLE_EXIT_Y - 2.0, 0.9), (NOZZLE_EXIT_Y - 5.0, 0.3)], 32, [255, 245, 230, 220]);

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
                    UniformDesc::new("sun_light", UniformType::Float1),
                    UniformDesc::new("ambient", UniformType::Float3),
                    UniformDesc::new("fill_dir", UniformType::Float3),
                    UniformDesc::new("fill_color", UniformType::Float3),
                ],
                ..Default::default()
            },
        )
        .expect("ship shader");
        let plume_mat = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: PLUME_FRAG },
            MaterialParams {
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
    pub fn draw(&mut self, v: &Vessel, cam: DVec3, sun_dir: DVec3, sun_light: f32, ambient: Vec3, fill: (DVec3, Vec3)) {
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
            place(&self.plume_local, &mut self.plume);
            let flicker = 0.85 + 0.15 * (get_time() * 37.0).sin().abs() as f32;
            for (vtx, c) in self.plume.vertices.iter_mut().zip(&self.plume_local.col) {
                vtx.color[3] = (c[3] as f32 * throttle as f32 * flicker) as u8;
            }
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
