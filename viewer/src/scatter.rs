//! Ground scatter: grass tufts, shrubs, trees and rocks placed on the terrain
//! around the camera, so the ground has real 3D clutter up close instead of a
//! flat texture. Instances come from a hash on a globe-fixed grid (the same
//! spot always gets the same rock), sit on the terrain height, and are drawn
//! with the ground's own tone curve plus sun-projected cast shadows.

use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use space_physics::math::{DQuat, DVec3};
use space_physics::system::CelestialBody;

/// What grows / lies on a body's surface.
#[derive(Clone, Copy, PartialEq)]
enum Biome {
    /// Earth land: dry savanna grass, shrubs, scattered trees, a few rocks
    Savanna,
    /// airless grey regolith: a power-law field of rocks
    Regolith,
    /// Mars: dusty red-brown rocks
    Desert,
}

/// One kind of scatter: grid spacing [m], radius it extends to [m], chance per cell.
struct Layer {
    cell: f64,
    radius: f64,
    chance: f64,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    Grass,
    Shrub,
    Tree,
    Rock { min: f64, max: f64 },
}

fn layers(b: Biome) -> Vec<Layer> {
    // the graphics setting scales how far out the scatter reaches
    let reach = crate::gfx::get().scatter as f64;
    let mut l = layers_base(b);
    for x in &mut l {
        x.radius *= reach;
    }
    l
}

fn layers_base(b: Biome) -> Vec<Layer> {
    match b {
        Biome::Savanna => vec![
            Layer { cell: 0.8, radius: 32.0, chance: 0.75, kind: Kind::Grass },
            Layer { cell: 4.5, radius: 160.0, chance: 0.22, kind: Kind::Shrub },
            Layer { cell: 22.0, radius: 450.0, chance: 0.10, kind: Kind::Tree },
            Layer { cell: 3.5, radius: 70.0, chance: 0.10, kind: Kind::Rock { min: 0.08, max: 0.4 } },
        ],
        Biome::Regolith => vec![
            Layer { cell: 1.1, radius: 45.0, chance: 0.32, kind: Kind::Rock { min: 0.03, max: 0.14 } },
            Layer { cell: 4.0, radius: 140.0, chance: 0.16, kind: Kind::Rock { min: 0.12, max: 0.6 } },
            Layer { cell: 28.0, radius: 600.0, chance: 0.05, kind: Kind::Rock { min: 0.6, max: 2.5 } },
        ],
        Biome::Desert => vec![
            Layer { cell: 1.0, radius: 45.0, chance: 0.4, kind: Kind::Rock { min: 0.03, max: 0.16 } },
            Layer { cell: 4.0, radius: 140.0, chance: 0.18, kind: Kind::Rock { min: 0.12, max: 0.7 } },
            Layer { cell: 30.0, radius: 600.0, chance: 0.04, kind: Kind::Rock { min: 0.7, max: 2.2 } },
        ],
    }
}

fn biome(b: &CelestialBody) -> Option<Biome> {
    if b.terrain.is_none() || b.crush_altitude.is_some() {
        return None;
    }
    Some(match b.name.as_str() {
        "Earth" => Biome::Savanna,
        "Mars" => Biome::Desert,
        _ if b.atmosphere.is_none() => Biome::Regolith,
        _ => return None,
    })
}

fn hash(a: i64, b: i64, c: i64, seed: u32) -> u32 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (c as u64).wrapping_mul(0x1656_67B1_9E37_79F9) ^ (seed as u64).wrapping_mul(0x27D4_EB2F_1656_67C5);
    h ^= h >> 31;
    h = h.wrapping_mul(0x7FB5_D329_728E_A185);
    h ^= h >> 27;
    (h >> 16) as u32
}

/// Deterministic stream of uniform numbers 0..1 for one instance.
struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 as f64) / (u32::MAX as f64)
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
}

/// Mesh under construction, in the anchor's frame (body-fixed axes, origin at
/// the anchor). Vertex normal.w = height of the vertex above its own ground
/// (the shadow pass projects along the sun by it); colour alpha = translucency.
struct Build {
    v: Vec<Vertex>,
    i: Vec<u16>,
    done: Vec<Mesh>,
}

impl Build {
    fn flush_if(&mut self, need: usize) {
        if self.v.len() + need > 60_000 {
            let v = std::mem::take(&mut self.v);
            let i = std::mem::take(&mut self.i);
            self.done.push(Mesh { vertices: v, indices: i, texture: None });
        }
    }
    fn vert(&mut self, p: DVec3, n: DVec3, h: f64, c: [u8; 4]) -> u16 {
        self.v.push(Vertex {
            position: vec3(p.x as f32, p.y as f32, p.z as f32),
            uv: Vec2::ZERO,
            color: c,
            normal: vec4(n.x as f32, n.y as f32, n.z as f32, h.max(0.0) as f32),
        });
        (self.v.len() - 1) as u16
    }

    /// A lumpy ellipsoid: horizontal radius r, vertical radius rv, sunk by `sink`.
    #[allow(clippy::too_many_arguments)]
    fn blob(&mut self, base: DVec3, up: DVec3, e1: DVec3, e2: DVec3, r: f64, rv: f64, sink: f64, lat: usize, lon: usize, rng: &mut Rng, rough: f64, c: [u8; 4]) {
        self.flush_if((lat + 1) * (lon + 1));
        let first = self.v.len() as u16;
        let centre = base + up * (rv - sink);
        // random lumps: a few bumps in fixed directions
        // foliage (translucent) gets more, smaller lumps and dappled leaf tones
        let leafy = c[3] > 100;
        let bumps: Vec<(DVec3, f64)> = (0..if leafy { 10 } else { 5 })
            .map(|_| {
                let d = DVec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)).normalize_or_zero();
                (d, rng.range(-rough, rough))
            })
            .collect();
        let rot = rng.range(0.0, std::f64::consts::TAU);
        for a in 0..=lat {
            let th = a as f64 / lat as f64 * std::f64::consts::PI;
            for o in 0..=lon {
                let ph = o as f64 / lon as f64 * std::f64::consts::TAU + rot;
                let d = DVec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
                let mut k = 1.0;
                for (bd, amt) in &bumps {
                    k += amt * d.dot(*bd).max(0.0).powi(2);
                }
                // flat-ish underside
                let dy = if d.y < -0.2 { d.y * 0.5 } else { d.y };
                let local = e1 * (d.x * r * k) + up * (dy * rv * k) + e2 * (d.z * r * k);
                let p = centre + local;
                let n = (e1 * (d.x / r) + up * (dy / rv) + e2 * (d.z / r)).normalize_or_zero();
                let h = (p - base).dot(up);
                let c = if leafy {
                    // sunlit leaf clusters and dark gaps between them
                    let t = rng.range(0.72, 1.18);
                    [(c[0] as f64 * t).min(255.0) as u8, (c[1] as f64 * t).min(255.0) as u8, (c[2] as f64 * t).min(255.0) as u8, c[3]]
                } else {
                    c
                };
                self.vert(p, n, h, c);
            }
        }
        for a in 0..lat as u16 {
            for o in 0..lon as u16 {
                let i0 = first + a * (lon as u16 + 1) + o;
                let i1 = i0 + lon as u16 + 1;
                self.i.extend_from_slice(&[i0, i1, i0 + 1, i0 + 1, i1, i1 + 1]);
            }
        }
    }

    /// A tuft of grass blades.
    fn tuft(&mut self, base: DVec3, up: DVec3, e1: DVec3, e2: DVec3, size: f64, rng: &mut Rng, palette: &[[u8; 3]]) {
        let blades = 5 + (rng.f() * 5.0) as usize;
        self.flush_if(blades * 5);
        for _ in 0..blades {
            let a = rng.range(0.0, std::f64::consts::TAU);
            let off = (e1 * a.cos() + e2 * a.sin()) * rng.range(0.0, 0.12 * size);
            let lean_dir = (e1 * (a + rng.range(-0.6, 0.6)).cos() + e2 * (a + rng.range(-0.6, 0.6)).sin()).normalize_or_zero();
            let lean = rng.range(0.15, 0.6);
            let hgt = size * rng.range(0.55, 1.0);
            let w = rng.range(0.012, 0.025) * (0.6 + size);
            let side = up.cross(lean_dir).normalize_or_zero();
            let pc = palette[(rng.f() * palette.len() as f64) as usize % palette.len()];
            let tone = rng.range(0.85, 1.12);
            let col = |k: f64| -> [u8; 4] {
                let t = tone * (0.7 + 0.3 * k); // darker at the base (self-shading in the tuft)
                [(pc[0] as f64 * t).min(255.0) as u8, (pc[1] as f64 * t).min(255.0) as u8, (pc[2] as f64 * t).min(255.0) as u8, 200]
            };
            let p0 = base + off;
            let mid = p0 + up * (hgt * 0.5) + lean_dir * (hgt * lean * 0.25);
            let tip = p0 + up * (hgt * (1.0 - 0.25 * lean)) + lean_dir * (hgt * lean);
            // blades lit mostly like the ground they stand in
            let n = (up * 0.75 + lean_dir.cross(side).normalize_or_zero() * 0.25).normalize_or_zero();
            let b0 = self.vert(p0 - side * w, n, 0.0, col(0.0));
            let b1 = self.vert(p0 + side * w, n, 0.0, col(0.0));
            let m0 = self.vert(mid - side * w * 0.7, n, hgt * 0.5, col(0.5));
            let m1 = self.vert(mid + side * w * 0.7, n, hgt * 0.5, col(0.5));
            let t = self.vert(tip, n, (tip - base).dot(up), col(1.0));
            self.i.extend_from_slice(&[b0, b1, m0, b1, m1, m0, m0, m1, t]);
        }
    }

    /// Vertical cylinder (tree trunk).
    fn trunk(&mut self, base: DVec3, up: DVec3, e1: DVec3, e2: DVec3, r: f64, h: f64, c: [u8; 4]) {
        let segs = 6;
        self.flush_if((segs + 1) * 2);
        let first = self.v.len() as u16;
        for s in 0..=segs {
            let a = s as f64 / segs as f64 * std::f64::consts::TAU;
            let d = e1 * a.cos() + e2 * a.sin();
            self.vert(base + d * r - up * 0.2, d, 0.0, c);
            self.vert(base + d * (r * 0.6) + up * h, d, h, c);
        }
        for s in 0..segs as u16 {
            let a = first + s * 2;
            self.i.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }
}

pub struct Scatter {
    meshes: Vec<Mesh>,
    /// body name, anchor (body-fixed, m)
    anchor: Option<(String, DVec3)>,
    /// the scatter setting the meshes were built for
    reach: f32,
    material: Material,
    /// cast shadows: blended (darkens what is under), no depth write
    shadow: Material,
}

const VS: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 vlp;
uniform mat4 Model;
uniform mat4 Projection;
uniform vec4 up;    // xyz: local vertical (world), w: 1 = shadow pass
uniform vec4 sun;   // xyz: direction to the sun (world)
void main() {
    vec3 wp = (Model * vec4(position, 1.0)).xyz;
    vnormal = (Model * vec4(normal.xyz, 0.0)).xyz;
    if (up.w > 0.5) {
        // cast shadow: slide the vertex along the sunbeam down to its ground
        float su = max(dot(sun.xyz, up.xyz), 0.06);
        wp = wp - sun.xyz * (normal.w / su) + up.xyz * 0.12;
    }
    gl_Position = Projection * vec4(wp, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    color = color0 / 255.0;
    vpos = wp;
    vlp = position;
}"#;

const FS: &str = r#"#version 100
precision highp float;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 vlp;
uniform vec4 up;
uniform vec4 sun;        // w: sunlight (0 in shadow / at night)
uniform vec3 sun_light;
uniform vec3 ambient;
uniform vec4 tone;       // x: 1 = filmic (bodies with air), y: exposure scale, z: cast-shadow darkness, w: fade distance
float h3(vec3 p) { return fract(sin(dot(floor(p), vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float vn(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h3(i), h3(i + vec3(1, 0, 0)), f.x), mix(h3(i + vec3(0, 1, 0)), h3(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(h3(i + vec3(0, 0, 1)), h3(i + vec3(1, 0, 1)), f.x), mix(h3(i + vec3(0, 1, 1)), h3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
void main() {
    float fade = 1.0 - smoothstep(tone.w * 0.85, tone.w, length(vpos));
    if (up.w > 0.5) {
        gl_FragColor = vec4(tone.z * fade * vec3(1.0, 0.94, 0.8), 1.0);
        return;
    }
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    if (dot(n, v) < 0.0) n = -n;
    vec3 l = sun.xyz;
    // foliage: leaf clusters (~25 cm) with dark gaps between them and single
    // leaves (~6 cm) catching the sun, fading out where a leaf is sub-pixel
    float dist = length(vpos);
    float leafk = (1.0 - smoothstep(25.0, 90.0, dist)) * step(0.5, color.a);
    float cl = vn(vlp * 4.0) * 0.6 + vn(vlp * 9.0 + 3.1) * 0.4;
    float lf = vn(vlp * 17.0 + 7.3);
    float gap = mix(1.0, smoothstep(0.25, 0.7, cl) * 0.75 + 0.25, leafk);
    vec3 g = vec3(vn(vlp * 17.0 + vec3(7.4, 7.3, 7.3)), vn(vlp * 17.0 + vec3(7.3, 7.4, 7.3)), vn(vlp * 17.0 + vec3(7.3, 7.3, 7.4))) - lf;
    // ragged foliage outline: near the silhouette, leaf gaps are holes
    float edge = 1.0 - abs(dot(n, v));
    if (leafk > 0.5 && cl < smoothstep(0.3, 0.85, edge) * 0.85) discard;
    n = normalize(n + g * 6.0 * leafk);
    float lam = max(dot(n, l), 0.0) * gap;
    // leaves and blades pass light through (translucency in colour alpha)
    float trans = color.a;
    float wrap = clamp((dot(n, l) + 0.5) / 1.5, 0.0, 1.0);
    float k = mix(lam, wrap * 0.85, trans * 0.6);
    vec3 base = pow(color.rgb, vec3(2.2)) * mix(1.0, 0.75 + 0.5 * lf, leafk) * mix(1.0, gap, 0.6);
    float sky = 0.55 + 0.45 * max(dot(n, up.xyz), 0.0);
    vec3 c = base * (sun_light * 1.14 * k + ambient * sky);
    vec3 outc;
    if (tone.x > 0.5) {
        vec3 x = c * tone.y;
        outc = pow(clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0), vec3(1.0 / 2.2));
    } else {
        outc = pow(max(c * tone.y, vec3(0.0)), vec3(1.0 / 2.2));
    }
    gl_FragColor = vec4(outc, 1.0);
    if (fade <= 0.0) discard;
}"#;

impl Scatter {
    pub fn new() -> Self {
        let uniforms = vec![
            UniformDesc::new("up", UniformType::Float4),
            UniformDesc::new("sun", UniformType::Float4),
            UniformDesc::new("sun_light", UniformType::Float3),
            UniformDesc::new("ambient", UniformType::Float3),
            UniformDesc::new("tone", UniformType::Float4),
        ];
        let material = load_material(
            ShaderSource::Glsl { vertex: VS, fragment: FS },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() },
                uniforms: uniforms.clone(),
                ..Default::default()
            },
        )
        .expect("scatter shader");
        let shadow = load_material(
            ShaderSource::Glsl { vertex: VS, fragment: FS },
            MaterialParams {
                pipeline_params: PipelineParams {
                    // the flattened meshes overlap (two faces of each blob, several
                    // blobs per bush) and multiplied each other to black: write depth
                    // and test strictly so a pixel is darkened once
                    depth_test: Comparison::Less,
                    depth_write: true,
                    // per channel: shadowed ground keeps the blue sky light, loses the warm sun
                    color_blend: Some(BlendState::new(Equation::Add, BlendFactor::Zero, BlendFactor::OneMinusValue(BlendValue::SourceColor))),
                    ..Default::default()
                },
                uniforms,
                ..Default::default()
            },
        )
        .expect("scatter shadow shader");
        Scatter { meshes: vec![], anchor: None, reach: -1.0, material, shadow }
    }

    fn rebuild(&mut self, b: &CelestialBody, biome: Biome, anchor: DVec3, keep_out: Option<DVec3>) {
        let up = anchor.normalize();
        let e1 = up.cross(if up.z.abs() < 0.9 { DVec3::Z } else { DVec3::X }).normalize();
        let e2 = up.cross(e1);
        // grid on the cube face the anchor lies on: stable as the anchor moves
        let ax = if up.x.abs() >= up.y.abs() && up.x.abs() >= up.z.abs() { 0 } else if up.y.abs() >= up.z.abs() { 1 } else { 2 };
        let (ua, va) = ((ax + 1) % 3, (ax + 2) % 3);
        let comp = |v: DVec3, i: usize| [v.x, v.y, v.z][i];
        let sign = comp(up, ax).signum();
        let r0 = b.radius;
        let mut out = Build { v: vec![], i: vec![], done: vec![] };
        let water = |dir: DVec3| b.ocean && b.terrain.as_ref().is_some_and(|t| t.water_depth(dir) > 0.0);
        for (li, layer) in layers(biome).iter().enumerate() {
            let s = layer.cell;
            let cu = (comp(anchor, ua) / s).floor() as i64;
            let cv = (comp(anchor, va) / s).floor() as i64;
            let n = (layer.radius / s).ceil() as i64 + 1;
            for i in -n..=n {
                for j in -n..=n {
                    let (gi, gj) = (cu + i, cv + j);
                    let mut rng = Rng(hash(gi, gj, li as i64, ax as u32 * 2 + (sign > 0.0) as u32) | 1);
                    // (a weak seed's first outputs are small: along a grid row whose hash
                    // had little entropy every cell passed the chance test, drawing a
                    // straight dashed line of rocks and shadows across the ground)
                    for _ in 0..4 {
                        rng.f();
                    }
                    if rng.f() > layer.chance {
                        continue;
                    }
                    let u = (gi as f64 + rng.f()) * s;
                    let v = (gj as f64 + rng.f()) * s;
                    let w2 = r0 * r0 - u * u - v * v;
                    if w2 <= 0.0 {
                        continue;
                    }
                    let mut p = [0.0; 3];
                    p[ax] = sign * w2.sqrt();
                    p[ua] = u;
                    p[va] = v;
                    let dir = DVec3::new(p[0], p[1], p[2]).normalize();
                    let ground = dir * (r0 + b.surface_height(dir));
                    let local = ground - anchor;
                    let dist = (local - up * local.dot(up)).length();
                    if dist > layer.radius {
                        continue;
                    }
                    if keep_out.is_some_and(|k| (ground - k).length() < 5.0) {
                        continue;
                    }
                    if biome == Biome::Savanna && water(dir) {
                        continue;
                    }
                    // shrink toward the edge of the layer so nothing pops in at full size
                    let k = 1.0 - smoothstep(layer.radius * 0.75, layer.radius, dist);
                    if k <= 0.02 {
                        continue;
                    }
                    let base = local;
                    match layer.kind {
                        Kind::Grass => {
                            let size = rng.range(0.25, 0.7) * k;
                            out.tuft(base, up, e1, e2, size, &mut rng, &[[168, 150, 96], [150, 136, 84], [128, 122, 72], [112, 112, 64], [178, 162, 112]]);
                        }
                        Kind::Shrub => {
                            // a bush is a clump of several leafy masses, not one smooth dome
                            let r = rng.range(0.4, 1.4) * k;
                            let c = [[62, 72, 38], [74, 78, 44], [56, 64, 36], [84, 82, 52]][(rng.f() * 4.0) as usize % 4];
                            let parts = 2 + (rng.f() * 4.0) as usize;
                            for q in 0..parts {
                                let a = rng.range(0.0, std::f64::consts::TAU);
                                let off = if q == 0 { DVec3::ZERO } else { (e1 * a.cos() + e2 * a.sin()) * r * rng.range(0.35, 0.75) };
                                let rr = r * if q == 0 { 0.75 } else { rng.range(0.4, 0.65) };
                                out.blob(base + off, up, e1, e2, rr, rr * rng.range(0.6, 0.95), rr * 0.2, 5, 9, &mut rng, 0.45, [c[0], c[1], c[2], 160]);
                            }
                        }
                        Kind::Tree => {
                            let h = rng.range(3.0, 7.0) * k;
                            out.trunk(base, up, e1, e2, 0.08 + h * 0.02, h, [82, 70, 58, 0]);
                            // savanna crown: wide and flat, a couple of clumps
                            let cr = h * rng.range(0.45, 0.7);
                            let c = [[64, 78, 40], [72, 84, 46], [58, 70, 38]][(rng.f() * 3.0) as usize % 3];
                            for _ in 0..(3 + (rng.f() * 3.0) as usize) {
                                let off = (e1 * rng.range(-0.45, 0.45) + e2 * rng.range(-0.45, 0.45)) * cr;
                                let top = base + up * (h * rng.range(0.85, 1.0)) + off;
                                out.blob(top, up, e1, e2, cr * rng.range(0.45, 0.75), cr * 0.28, 0.0, 4, 9, &mut rng, 0.4, [c[0], c[1], c[2], 170]);
                            }
                        }
                        Kind::Rock { min, max } => {
                            // power law: many small, few large
                            let x = rng.f();
                            let r = (min * (max / min).powf(x * x * x)) * k;
                            let c = match biome {
                                Biome::Regolith => {
                                    let g = rng.range(95.0, 135.0);
                                    [g as u8, (g * 0.99) as u8, (g * 0.96) as u8, 0]
                                }
                                Biome::Desert => {
                                    let g = rng.range(0.7, 1.05);
                                    [(150.0 * g) as u8, (104.0 * g) as u8, (74.0 * g) as u8, 0]
                                }
                                Biome::Savanna => {
                                    let g = rng.range(0.75, 1.1);
                                    [(128.0 * g) as u8, (118.0 * g) as u8, (104.0 * g) as u8, 0]
                                }
                            };
                            out.blob(base, up, e1, e2, r, r * rng.range(0.45, 0.8), r * 0.3, 4, 7, &mut rng, 0.45, c);
                        }
                    }
                }
            }
        }
        if !out.v.is_empty() {
            out.done.push(Mesh { vertices: out.v, indices: out.i, texture: None });
        }
        self.meshes = out.done;
    }

    /// Draw around the camera. `cam_bf`: camera in body-fixed coordinates [m];
    /// `body_rel`: body centre relative to the camera (world); `rot`: body-fixed → world;
    /// `ship_bf`: the ship (body-fixed), kept clear of scatter. Call with a true-scale camera set.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, b: &CelestialBody, cam_bf: DVec3, body_rel: DVec3, rot: DQuat, ship_bf: Option<DVec3>, sun_dir: DVec3, sun_light: Vec3, ambient: Vec3, exposure: Option<f32>) {
        let reach = crate::gfx::get().scatter;
        let Some(biome) = biome(b).filter(|_| reach > 0.0) else {
            self.anchor = None;
            return;
        };
        let dir = cam_bf.normalize();
        let ground = dir * (b.radius + b.surface_height(dir));
        let alt = cam_bf.length() - ground.length();
        if alt > 800.0 {
            return;
        }
        let rebuild = match &self.anchor {
            Some((name, a)) => name != &b.name || (*a - ground).length() > 6.0 || reach != self.reach,
            None => true,
        };
        if rebuild {
            self.rebuild(b, biome, ground, ship_bf);
            self.anchor = Some((b.name.clone(), ground));
            self.reach = reach;
        }
        let Some((_, anchor)) = &self.anchor else { return };
        // body-fixed (anchor-relative) → world (camera-relative)
        let t = body_rel + rot.rotate(*anchor);
        let (bx, by, bz) = (rot.rotate(DVec3::X), rot.rotate(DVec3::Y), rot.rotate(DVec3::Z));
        let m = Mat4::from_cols(
            vec4(bx.x as f32, bx.y as f32, bx.z as f32, 0.0),
            vec4(by.x as f32, by.y as f32, by.z as f32, 0.0),
            vec4(bz.x as f32, bz.y as f32, bz.z as f32, 0.0),
            vec4(t.x as f32, t.y as f32, t.z as f32, 1.0),
        );
        let up = rot.rotate(anchor.normalize());
        let lit = ((sun_light.x + sun_light.y + sun_light.z) / 3.0).min(1.0);
        // shadow darkness as a photo shows it: sunlit vs sky-lit only
        let sun_lum = (sun_light.x + sun_light.y + sun_light.z) as f64 * 1.14 * up.dot(sun_dir).max(0.0);
        let amb_lum = (ambient.x + ambient.y + ambient.z) as f64;
        let dark = (sun_lum / (sun_lum + amb_lum + 1e-6)) as f32 * 0.85;
        let (filmic, scale) = match exposure {
            Some(e) => (1.0, e * 6.4),
            None => (0.0, 1.0),
        };
        let gl = unsafe { get_internal_gl() };
        gl.quad_gl.push_model_matrix(m);
        let v4 = |d: DVec3, w: f32| vec4(d.x as f32, d.y as f32, d.z as f32, w);
        let far = layers(biome).iter().map(|l| l.radius).fold(0.0, f64::max) as f32;
        for (mat, pass) in [(&self.material, 0.0), (&self.shadow, 1.0)] {
            mat.set_uniform("sun", v4(sun_dir, lit));
            mat.set_uniform("sun_light", sun_light);
            mat.set_uniform("ambient", ambient);
            mat.set_uniform("tone", vec4(filmic, scale, dark, far));
            mat.set_uniform("up", v4(up, pass));
        }
        // objects, then their cast shadows: the same meshes flattened along the
        // sun onto the ground, darkening it
        gl_use_material(&self.material);
        for mesh in &self.meshes {
            draw_mesh(mesh);
        }
        if lit > 0.0 && up.dot(sun_dir) > 0.03 {
            gl_use_material(&self.shadow);
            for mesh in &self.meshes {
                draw_mesh(mesh);
            }
        }
        gl_use_default_material();
        gl.quad_gl.pop_model_matrix();
    }
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
