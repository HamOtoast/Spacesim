//! Apollo Command/Service Module, built procedurally at real dimensions.
//! Vessel axes: +Y is the nose (CM apex), the SPS engine fires toward −Y.

use crate::render::to_vec3;
use macroquad::miniquad::{BlendFactor, BlendState, Equation};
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
    16.0 + 24.0 * vac
}

/// SPS nozzle exit radius [m].
const EXIT_R: f64 = 1.25;

/// Half width [m] of the box the plume is ray-marched in (wide enough for the
/// faint vacuum fan, which spreads at ~40°).
fn plume_half_width(vac: f64) -> f64 {
    let len = plume_length(vac);
    let kh = 0.09 + (0.9 - 0.09) * vac;
    EXIT_R * (1.0 + len * kh) * 1.7 + 0.5
}

/// The volume the plume is drawn in: a box from the nozzle exit downstream.
fn plume_box(vac: f64) -> Builder {
    let mut p = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
    let len = plume_length(vac);
    let w = plume_half_width(vac);
    p.cuboid(DVec3::new(0.0, NOZZLE_EXIT_Y - len * 0.5, 0.0), DVec3::new(w, len * 0.5, w), [DVec3::X, DVec3::Y, DVec3::Z], [255; 4]);
    p
}

const PLUME_VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    vnormal = normal.xyz;
    vpos = position;
}"#;

/// Volumetric exhaust: each pixel integrates the glow of the gas along its ray
/// through the plume (optically thin, so light just adds up). The gas leaves
/// the nozzle hot (white-yellow), cools and spreads downstream. In air the
/// over-expanded jet is pinched into a column with shock diamonds and orange
/// edges; in vacuum it fans out into a faint, nearly invisible plume. Turbulent
/// eddies scroll downstream at the exhaust speed.
const PLUME_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform vec4 pl;      // x: time, y: throttle, z: vacuum factor, w: plume length [m]
uniform vec4 p_org;   // nozzle exit centre (camera-relative), w: box half width
uniform vec4 p_ax;    // downstream axis
uniform vec4 p_u;     // two axes across the plume
uniform vec4 p_v;
uniform vec4 p_gnd;   // ground plane (camera-relative): dot(p_gnd.xyz, x) = p_gnd.w

const float RE = 1.25;      // exit radius [m]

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

float core_r(float x, float V) {
    float lam = 2.6;
    float r = RE * (1.0 + x * mix(0.035, 0.42, V));
    // the jet necks in and bulges out between shock diamonds
    return r * (1.0 + 0.13 * (1.0 - V) * sin(6.2832 * x / lam));
}

// ground plane in the plume's frame: dot(g.xyz, p) = g.w
vec4 g;

vec3 emission(vec3 p) {
    float V = pl.z;
    float above = dot(g.xyz, p) - g.w;
    if (above < 0.0) return vec3(0.0);
    float len = pl.w;
    float x = p.x;
    if (x < 0.0 || x > len) return vec3(0.0);
    float r2 = dot(p.yz, p.yz);
    float Rc = core_r(x, V);
    float Rh = RE * (1.0 + x * mix(0.09, 0.9, V));
    float Lc = mix(9.0, 11.0, V);
    // turbulence: eddies scale with the plume's width and stream away at ~1 km/s
    vec3 np = vec3(x * 0.45 - pl.x * 40.0, p.y / (0.35 * Rc + 0.4), p.z / (0.35 * Rc + 0.4));
    float n = vnoise(np) * 0.6 + vnoise(np * 2.3 + 7.0) * 0.4;
    float turb = mix(1.0, 0.3 + 1.4 * n, smoothstep(0.3, 5.0, x));
    float fade = 1.0 - smoothstep(0.45 * len, len, x);
    float a2 = RE * RE;
    float core = exp(-2.6 * r2 / (Rc * Rc)) * exp(-x / Lc) * a2 / (Rc * Rc) * turb;
    float halo = exp(-2.0 * r2 / (Rh * Rh)) * exp(-x / (Lc * 1.6)) * a2 / (Rh * Rh) * turb;
    float hot = exp(-x / 1.3) * exp(-3.0 * r2 / a2);
    float lam = 2.6;
    float dia = (1.0 - V) * pow(0.5 + 0.5 * cos(6.2832 * (x - 0.4) / lam), 12.0) * exp(-x / (3.2 * lam))
        * exp(-r2 / (0.18 * a2)) * smoothstep(0.2, 1.2, x);
    // colours: air - orange flame with yellow diamonds; vacuum - pale peach core, faint violet fan
    vec3 cc = mix(vec3(1.0, 0.5, 0.18), vec3(1.0, 0.72, 0.5), V);
    vec3 ch = mix(vec3(0.95, 0.3, 0.08), vec3(0.55, 0.42, 0.85), V);
    vec3 e = cc * core * mix(0.5, 0.16, V)
           + ch * halo * mix(0.3, 0.12, V)
           + vec3(1.0, 0.9, 0.75) * hot * mix(0.55, 0.4, V)
           + vec3(1.0, 0.85, 0.55) * dia * 1.3;
    // where the jet reaches the ground it is turned and spreads out along it:
    // a low glowing sheet around the impact point
    float gx = g.w / min(g.x, -1e-3);   // axial distance from the exit to the ground
    if (gx > 0.0 && gx < len) {
        vec3 hit = vec3(gx, 0.0, 0.0);
        float rho = length((p - hit) - g.xyz * dot(p - hit, g.xyz));
        float Rg = core_r(gx, V) * 1.4;
        float impact = exp(-gx / Lc) * a2 / (Rg * Rg);
        float sheet = exp(-above / (0.5 + 0.25 * rho)) * exp(-rho / (1.6 * Rg)) * smoothstep(0.0, 0.6 * Rg, rho + 0.3);
        e += mix(vec3(1.0, 0.55, 0.2), vec3(1.0, 0.75, 0.5), V) * sheet * impact * turb * 1.1;
    }
    // nothing may reach the walls of the box it is marched in
    float wall = 1.0 - smoothstep(0.55 * p_org.w, 0.95 * p_org.w, max(abs(p.y), abs(p.z)));
    return e * fade * wall;
}

void main() {
    vec3 rd = normalize(vpos);
    // ray in the plume's frame: x downstream from the exit, y, z across
    vec3 o = -vec3(dot(p_org.xyz, p_ax.xyz), dot(p_org.xyz, p_u.xyz), dot(p_org.xyz, p_v.xyz));
    vec3 d = vec3(dot(rd, p_ax.xyz), dot(rd, p_u.xyz), dot(rd, p_v.xyz));
    d = sign(d) * max(abs(d), vec3(1e-6)) + vec3(1e-7);
    float w = p_org.w;
    vec3 t0 = (vec3(0.0, -w, -w) - o) / d;
    vec3 t1 = (vec3(pl.w, w, w) - o) / d;
    vec3 tmn = min(t0, t1), tmx = max(t0, t1);
    float tn = max(max(tmn.x, tmn.y), tmn.z);
    float tf = min(min(tmx.x, tmx.y), tmx.z);
    if (tf <= max(tn, 0.0)) discard;
    g = vec4(dot(p_gnd.xyz, p_ax.xyz), dot(p_gnd.xyz, p_u.xyz), dot(p_gnd.xyz, p_v.xyz),
             p_gnd.w - dot(p_gnd.xyz, p_org.xyz));
    // stop at the ground
    float dg = dot(g.xyz, d);
    float tg = (g.w - dot(g.xyz, o)) / dg;
    bool hits_ground = dg < 0.0 && tg < tf;
    if (hits_ground) tf = max(tg, 0.0);
    // one fragment per pixel: the entry face from outside, the exit face from inside
    bool inside = tn <= 0.0;
    bool front = dot(vnormal, rd) < 0.0;
    if (inside == front) discard;
    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + fract(pl.x * 7.31));
    vec3 acc = vec3(0.0);
    float t = max(tn, 0.0);
    for (int i = 0; i < 80; i++) {
        if (t >= tf) break;
        vec3 p = o + d * t;
        // steps a fraction of the local plume width: fine near the hot core
        float rr = length(p.yz);
        float dt = clamp(0.28 * max(core_r(max(p.x, 0.0), pl.z), 0.6 * rr), 0.04, 8.0);
        dt = min(dt, tf - t);
        acc += emission(o + d * (t + dt * jit)) * dt;
        t += dt;
    }
    // looking into the bell: the hot throat glows through the exit
    vec3 pe = o + d * tf;
    if (pe.x < 0.02 && !hits_ground) {
        float re = length(pe.yz) / RE;
        acc += vec3(1.0, 0.88, 0.7) * smoothstep(1.0, 0.3, re) * mix(1.4, 1.0, pl.z);
    }
    acc *= pl.y;
    // bright gas saturates toward white, like film or an eye
    gl_FragColor = vec4(1.0 - exp(-acc * 1.3), 1.0);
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

        let p = plume_box(1.0);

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
                uniforms: ["pl", "p_org", "p_ax", "p_u", "p_v", "p_gnd"].iter().map(|n| UniformDesc::new(n, UniformType::Float4)).collect(),
                pipeline_params: PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: false,
                    color_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::One)),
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
    /// `ground`: the ground plane under the ship (camera-relative: up, offset), if any.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, v: &Vessel, cam: DVec3, sun_dir: DVec3, sun_light: Vec3, ambient: Vec3, fill: (DVec3, Vec3), pressure: f64, ground: Option<(DVec3, f64)>) {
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
            self.plume_local = plume_box(vac);
            if self.plume.vertices.len() != self.plume_local.pos.len() {
                self.plume = Mesh { vertices: vec![Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: [0; 4], normal: Vec4::ZERO }; self.plume_local.pos.len()], indices: self.plume_local.idx.clone(), texture: None };
            }
            place(&self.plume_local, &mut self.plume);
            let flicker = 0.95 + 0.05 * (get_time() * 61.0).sin() as f32;
            let v4 = |d: DVec3, w: f64| vec4(d.x as f32, d.y as f32, d.z as f32, w as f32);
            let org = origin + q.rotate(DVec3::new(0.0, NOZZLE_EXIT_Y, 0.0));
            self.plume_mat.set_uniform("pl", vec4(get_time() as f32 % 1000.0, throttle as f32 * flicker, vac as f32, plume_length(vac) as f32));
            self.plume_mat.set_uniform("p_org", v4(org, plume_half_width(vac)));
            self.plume_mat.set_uniform("p_ax", v4(q.rotate(-DVec3::Y), 0.0));
            self.plume_mat.set_uniform("p_u", v4(q.rotate(DVec3::X), 0.0));
            self.plume_mat.set_uniform("p_v", v4(q.rotate(DVec3::Z), 0.0));
            // far below when there is no ground
            let (gup, gh) = ground.unwrap_or((DVec3::Y, -1e9));
            // (a little below the true surface: the drawn terrain differs by a fraction of a metre)
            self.plume_mat.set_uniform("p_gnd", v4(gup, gh - 0.8));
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
