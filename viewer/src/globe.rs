//! Level-of-detail globe for the solid body nearest the camera.
//!
//! The surface is a quadtree of lat/lon patches that matches the imagery /
//! elevation pyramid layout (level L: 2·2^L × 2^L patches, column 0 at 180° W).
//! Each frame the tree is refined until a patch's vertex spacing is a few
//! pixels on screen, so detail follows the camera from orbit down to metres.
//! Patch meshes are built on worker threads from `Terrain::sample_lod` (the
//! same height function the physics uses) and textured with the best imagery
//! tile that's loaded (its ancestor's, cropped, until the sharper one arrives).
//! Cracks between levels are hidden by skirts.
//!
//! Precision: vertices are stored relative to their patch centre (f32); the
//! patch-to-camera offset is computed in f64 each frame. Depth is logarithmic
//! (written in the vertex shader), so one pass covers 0.3 m … 1e10 m.

use crate::render::View;
use macroquad::miniquad::*;
use macroquad::prelude::{get_internal_gl, Mat4, Texture2D, Vec4};
use space_physics::math::{DQuat, DVec3};
use space_physics::system::{BodyId, CelestialBody};
use space_physics::terrain::{color_tile_path, Terrain, TILE};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, PI};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

/// Grid cells per patch edge.
const N: usize = 32;
const GRID: usize = N + 1;
const FLOATS: usize = 13; // pos 3, normal 3, uv 2, (water depth, height) 2, detail coords 3
/// Detail-texture coordinates repeat every DETAIL_PERIOD metres (a multiple of every detail scale).
const DETAIL_PERIOD: f64 = 4096.0;
/// Refine until vertex spacing is below this many pixels.
const MAX_LEVEL: u32 = 21;
const MAX_MESH_UPLOADS: usize = 48;
const MAX_TEX_UPLOADS: usize = 6;
const MESH_BUDGET: usize = 2500;
const TEX_BUDGET: usize = 160;
/// Log depth: z = log2(1 + w)·K − 1 with K = 2 / log2(1e10 + 1) = 0.060206 (also in ship.rs).


type Key = (u32, u32, u32); // level, x, y

/// Patch bounds: (lon west, lat north, size in radians).
fn bounds(k: Key) -> (f64, f64, f64) {
    let size = PI / (1u64 << k.0) as f64;
    (-PI + k.1 as f64 * size, FRAC_PI_2 - k.2 as f64 * size, size)
}

/// uv rectangle of patch `k` in a single equirectangular map (column 0 = 0° E).
fn single_uv(k: Key) -> [f32; 4] {
    let (lon0, lat0, size) = bounds(k);
    let u0 = lon0.rem_euclid(2.0 * PI) / (2.0 * PI);
    [u0 as f32, ((FRAC_PI_2 - lat0) / PI) as f32, (size / (2.0 * PI)) as f32, (size / PI) as f32]
}

fn dir(lat: f64, lon: f64) -> DVec3 {
    DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
}

// -------------------------------------------------------------- workers

enum Job {
    Mesh { body: BodyId, key: Key, terrain: Option<Arc<Terrain>>, radius: f64 },
    Image { body: BodyId, key: Key, root: PathBuf },
}

enum Done {
    Mesh { body: BodyId, key: Key, data: MeshData },
    Image { body: BodyId, key: Key, rgb: Option<(u32, u32, Vec<u8>)> },
}

struct MeshData {
    verts: Vec<f32>,
    center: DVec3,
    radius: f64,
}

type JobKey = (usize, bool, Key); // body, is_image, key

impl Job {
    fn key(&self) -> JobKey {
        match self {
            Job::Mesh { body, key, .. } => (body.0, false, *key),
            Job::Image { body, key, .. } => (body.0, true, *key),
        }
    }
}

/// Decoded imagery tiles, shared by the workers so that a tile's neighbours
/// (needed for its border) are decoded once.
type TileCache = Mutex<(HashMap<PathBuf, Option<Arc<Vec<u8>>>>, Vec<PathBuf>)>;
const TILE_CACHE: usize = 96;
const BORDERED: usize = TILE + 2;

fn decoded(cache: &TileCache, path: PathBuf) -> Option<Arc<Vec<u8>>> {
    if let Some(v) = cache.lock().unwrap().0.get(&path) {
        return v.clone();
    }
    let img = std::fs::read(&path).ok().and_then(|b| image::load_from_memory(&b).ok()).map(|i| i.to_rgb8());
    let v = img.filter(|i| i.width() as usize == TILE && i.height() as usize == TILE).map(|i| Arc::new(i.into_raw()));
    let mut c = cache.lock().unwrap();
    if c.0.insert(path.clone(), v.clone()).is_none() {
        c.1.push(path);
    }
    while c.1.len() > TILE_CACHE {
        let old = c.1.remove(0);
        c.0.remove(&old);
    }
    v
}

/// Tile `key` with a one-pixel border copied from its neighbours (its own edge
/// where there is none), so filtering is continuous across tiles.
fn bordered_tile(cache: &TileCache, root: &Path, key: Key) -> Option<Vec<u8>> {
    let (l, x, y) = key;
    let (nx, ny) = (2i64 << l, 1i64 << l);
    let own = decoded(cache, color_tile_path(root, l, x, y))?;
    let mut nb: [[Option<Arc<Vec<u8>>>; 3]; 3] = Default::default();
    for (dy, row) in nb.iter_mut().enumerate() {
        for (dx, slot) in row.iter_mut().enumerate() {
            let ty = y as i64 + dy as i64 - 1;
            if (dx, dy) == (1, 1) {
                *slot = Some(own.clone());
            } else if (0..ny).contains(&ty) {
                let tx = (x as i64 + dx as i64 - 1).rem_euclid(nx);
                *slot = decoded(cache, color_tile_path(root, l, tx as u32, ty as u32));
            }
        }
    }
    let t = TILE as i64;
    let mut out = vec![0u8; BORDERED * BORDERED * 3];
    for oy in 0..BORDERED as i64 {
        for ox in 0..BORDERED as i64 {
            let (px, py) = (ox - 1, oy - 1);
            let (gx, gy) = (px.div_euclid(t) + 1, py.div_euclid(t) + 1);
            let src = match &nb[gy as usize][gx as usize] {
                Some(img) => &img[((py.rem_euclid(t) * t + px.rem_euclid(t)) * 3) as usize..][..3],
                None => &own[((py.clamp(0, t - 1) * t + px.clamp(0, t - 1)) * 3) as usize..][..3],
            };
            out[((oy * BORDERED as i64 + ox) * 3) as usize..][..3].copy_from_slice(src);
        }
    }
    Some(out)
}

struct Pool {
    queue: Arc<(Mutex<Vec<Job>>, Condvar)>,
    /// Jobs a worker has taken whose result the main thread hasn't processed yet.
    busy: Arc<Mutex<HashSet<JobKey>>>,
    rx: Receiver<Done>,
}

impl Pool {
    fn new(threads: usize) -> Self {
        let queue: Arc<(Mutex<Vec<Job>>, Condvar)> = Arc::new((Mutex::new(Vec::new()), Condvar::new()));
        let (tx, rx) = channel();
        let busy: Arc<Mutex<HashSet<JobKey>>> = Arc::new(Mutex::new(HashSet::new()));
        let cache: Arc<TileCache> = Arc::default();
        for _ in 0..threads {
            let (q, tx, busy, cache): (_, Sender<Done>, _, _) = (queue.clone(), tx.clone(), busy.clone(), cache.clone());
            std::thread::spawn(move || {
                loop {
                    let job = {
                        let mut g = q.0.lock().unwrap();
                        loop {
                            if !g.is_empty() {
                                let j = g.remove(0);
                                busy.lock().unwrap().insert(j.key());
                                break j;
                            }
                            g = q.1.wait(g).unwrap();
                        }
                    };
                    let done = match job {
                        Job::Mesh { body, key, terrain, radius } => Done::Mesh { body, key, data: build_mesh(key, terrain.as_deref(), radius) },
                        Job::Image { body, key, root } => {
                            let rgb = bordered_tile(&cache, &root, key).map(|px| (BORDERED as u32, BORDERED as u32, px));
                            Done::Image { body, key, rgb }
                        }
                    };
                    if tx.send(done).is_err() {
                        return;
                    }
                }
            });
        }
        Self { queue, busy, rx }
    }

    fn is_busy(&self, k: &JobKey) -> bool {
        self.busy.lock().unwrap().contains(k)
    }

    /// Replace the queue with this frame's wishes (most important first).
    fn set_jobs(&self, jobs: Vec<Job>) {
        let mut g = self.queue.0.lock().unwrap();
        *g = jobs;
        self.queue.1.notify_all();
    }
}

fn build_mesh(key: Key, terrain: Option<&Terrain>, radius: f64) -> MeshData {
    let (lon0, lat0, size) = bounds(key);
    let step = size / N as f64;
    let spacing = radius * step;
    // (N+3)² samples: one extra ring for normals
    let g = GRID + 2;
    let mut pos = vec![DVec3::ZERO; g * g];
    let mut extra = vec![(0.0f64, 0.0f64); g * g];
    for j in 0..g {
        let lat = (lat0 - (j as f64 - 1.0) * step).clamp(-FRAC_PI_2, FRAC_PI_2);
        for i in 0..g {
            let lon = lon0 + (i as f64 - 1.0) * step;
            let d = dir(lat, lon);
            let (h, wd) = match terrain {
                Some(t) => {
                    let s = t.sample_lod(d, spacing);
                    (s.height, s.water_depth)
                }
                None => (0.0, -1.0e4),
            };
            pos[j * g + i] = d * (radius + h);
            extra[j * g + i] = (wd, h);
        }
    }
    let center = pos[(N / 2 + 1) * g + N / 2 + 1];
    // detail coordinates: position relative to a grid-snapped origin, so they
    // are small (f32-exact) and agree between neighbouring patches modulo the period
    let f = |v: f64| (v / DETAIL_PERIOD).floor() * DETAIL_PERIOD;
    let snap = DVec3::new(f(center.x), f(center.y), f(center.z));
    let mut verts = Vec::with_capacity((GRID * GRID + 4 * GRID) * FLOATS);
    let mut max_r = 0.0f64;
    let push = |p: DVec3, n: DVec3, u: f64, v: f64, e: (f64, f64), out: &mut Vec<f32>| {
        let r = p - center;
        let dc = p - snap;
        out.extend_from_slice(&[
            r.x as f32, r.y as f32, r.z as f32, n.x as f32, n.y as f32, n.z as f32, u as f32, v as f32, e.0 as f32, e.1 as f32, dc.x as f32, dc.y as f32,
            dc.z as f32,
        ]);
    };
    let mut normals = vec![DVec3::ZERO; GRID * GRID];
    for j in 0..GRID {
        for i in 0..GRID {
            let c = (j + 1) * g + i + 1;
            let up = pos[c].normalize();
            let ex = pos[c + 1] - pos[c - 1];
            let ey = pos[c - g] - pos[c + g]; // northward
            let n = ex.cross(ey);
            let n = if n.length() > 1e-9 * pos[c].length_squared() { n.normalize() } else { up };
            normals[j * GRID + i] = if n.dot(up) < 0.0 { -n } else { n };
        }
    }
    for j in 0..GRID {
        for i in 0..GRID {
            let c = (j + 1) * g + i + 1;
            max_r = max_r.max((pos[c] - center).length());
            push(pos[c], normals[j * GRID + i], i as f64 / N as f64, j as f64 / N as f64, extra[c], &mut verts);
        }
    }
    // skirts: edge vertices pushed down
    let skirt = spacing * 3.0 + 60.0;
    let edges: [Vec<(usize, usize)>; 4] = [
        (0..GRID).map(|i| (i, 0)).collect(),
        (0..GRID).map(|i| (i, N)).collect(),
        (0..GRID).map(|j| (0, j)).collect(),
        (0..GRID).map(|j| (N, j)).collect(),
    ];
    for e in &edges {
        for &(i, j) in e {
            let c = (j + 1) * g + i + 1;
            let p = pos[c] - pos[c].normalize() * skirt;
            // keep the surface's detail coordinates so the skirt matches its edge
            let r = p - center;
            let dc = pos[c] - snap;
            let n = normals[j * GRID + i];
            let e = extra[c];
            verts.extend_from_slice(&[
                r.x as f32, r.y as f32, r.z as f32, n.x as f32, n.y as f32, n.z as f32, (i as f64 / N as f64) as f32, (j as f64 / N as f64) as f32,
                e.0 as f32, e.1 as f32, dc.x as f32, dc.y as f32, dc.z as f32,
            ]);
        }
    }
    MeshData { verts, center, radius: max_r + skirt }
}

fn indices() -> Vec<u16> {
    let mut idx = Vec::new();
    let v = |i: usize, j: usize| (j * GRID + i) as u16;
    for j in 0..N {
        for i in 0..N {
            idx.extend_from_slice(&[v(i, j), v(i, j + 1), v(i + 1, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)]);
        }
    }
    let base = (GRID * GRID) as u16;
    for e in 0..4u16 {
        // edge e: grid vertices along the edge and their skirt copies
        for k in 0..N as u16 {
            let (a, b) = match e {
                0 => (v(k as usize, 0), v(k as usize + 1, 0)),
                1 => (v(k as usize, N), v(k as usize + 1, N)),
                2 => (v(0, k as usize), v(0, k as usize + 1)),
                _ => (v(N, k as usize), v(N, k as usize + 1)),
            };
            let (sa, sb) = (base + e * GRID as u16 + k, base + e * GRID as u16 + k + 1);
            idx.extend_from_slice(&[a, sa, b, b, sa, sb]);
        }
    }
    idx
}

// -------------------------------------------------------------- GPU state

struct Patch {
    vb: BufferId,
    center: DVec3,
    radius: f64,
    last_used: u64,
}

enum Tex {
    Missing,
    Ready(TextureId, u64),
}

enum Imagery {
    /// Tiled pyramid directory with `levels` levels, plus the single global map
    /// (if there is one) for places where no tile exists at any level.
    Pyramid(PathBuf, u32, Option<TextureId>),
    /// One equirectangular map (column 0 = 0° E).
    Single(TextureId),
}

struct BodyGlobe {
    imagery: Imagery,
    patches: HashMap<Key, Patch>,
    tiles: HashMap<Key, Tex>,
    night: Option<TextureId>,
    params: Shading,
}

#[derive(Clone, Copy)]
struct Shading {
    ocean: bool,
}

#[repr(C)]
struct Uniforms {
    viewproj: Mat4,
    model: Mat4,
    uv_xform: [f32; 4],
    node_center: [f32; 4],
    sun_dir: [f32; 4],
    flags: [f32; 4],
    /// the ship as two capsules for its shadow: endpoints (camera-relative m), w: radius
    shadow: [[f32; 4]; 4],
    atm: crate::atmo::AtmoU,
}

pub struct Globes {
    pipeline: Pipeline,
    ib: BufferId,
    pool: Pool,
    bodies: HashMap<BodyId, BodyGlobe>,
    frame: u64,
    black: TextureId,
    detail: TextureId,
    asset_dir: Option<PathBuf>,
    _keep: Vec<Texture2D>,
    /// set each frame: the ship's shadow-casting capsules (see `Uniforms::shadow`); radius 0 = none
    pub shadow: [[f32; 4]; 4],
}

fn shading(b: &CelestialBody) -> Shading {
    Shading { ocean: b.ocean }
}

const VS: &str = r#"#version 100
attribute vec3 in_pos;
attribute vec3 in_normal;
attribute vec2 in_uv;
attribute vec2 in_extra;
attribute vec3 in_detail;
uniform mat4 viewproj;
uniform mat4 model;
uniform vec4 uv_xform;
uniform vec4 node_center;
varying highp vec3 v_world;
varying highp vec3 v_normal;
varying highp vec3 v_up;
varying highp vec3 v_bf;
varying highp vec2 v_uv;
varying highp vec2 v_extra;
varying highp vec3 v_detail;
varying highp vec3 v_nbf;
void main() {
    vec4 wp = model * vec4(in_pos, 1.0);
    gl_Position = viewproj * wp;
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    v_world = wp.xyz;
    v_normal = (model * vec4(in_normal, 0.0)).xyz;
    v_bf = node_center.xyz + in_pos;
    v_up = (model * vec4(normalize(v_bf), 0.0)).xyz;
    v_uv = uv_xform.xy + in_uv * uv_xform.zw;
    v_extra = in_extra;
    v_detail = in_detail;
    v_nbf = in_normal;
}"#;

const FS: &str = r#"
varying highp vec3 v_world;
varying highp vec3 v_normal;
varying highp vec3 v_up;
varying highp vec3 v_bf;
varying highp vec2 v_uv;
varying highp vec2 v_extra;
varying highp vec3 v_detail;
varying highp vec3 v_nbf;
uniform sampler2D tex;
uniform sampler2D night;
uniform sampler2D detail;
uniform vec4 sun_dir;   // xyz world, w: sun visible (eclipse) 0..1
uniform vec4 flags;     // x: night lights, y: ocean, z: has atmosphere, w: metres per pixel per metre of distance
uniform mat4 model;     // body-fixed → world (rotation part)
uniform vec4 sh_a0;     // ship shadow capsules: endpoints (camera-relative m), a.w: radius
uniform vec4 sh_b0;
uniform vec4 sh_a1;
uniform vec4 sh_b1;

// light reaching p past a capsule a–b of radius r, with the penumbra of the sun's disc
float capsule_shadow(vec3 p, vec3 l, vec3 a, vec3 b, float r) {
    vec3 ba = b - a;
    float bb = max(dot(ba, ba), 1e-6);
    float bl = dot(ba, l);
    vec3 pa = p - a;
    float den = bb - bl * bl;
    float u = den > 1e-6 ? clamp((dot(ba, pa) - bl * dot(l, pa)) / den, 0.0, 1.0) : 0.0;
    float s = max(dot(a + ba * u - p, l), 0.0);
    u = clamp(dot(p + l * s - a, ba) / bb, 0.0, 1.0);
    float dd = length(p + l * s - (a + ba * u));
    float pen = 0.0047 * s + 0.04;
    return smoothstep(r - pen, r + pen, dd);
}
float ship_shadow(vec3 p, vec3 l) {
    if (sh_a0.w <= 0.0 || length(p - sh_a0.xyz) > 400.0) return 1.0;
    return capsule_shadow(p, l, sh_a0.xyz, sh_b0.xyz, sh_a0.w) * capsule_shadow(p, l, sh_a1.xyz, sh_b1.xyz, sh_a1.w);
}

// tiling noise, triplanar in body-fixed axes; one repeat per `scale` metres
float tri(vec3 p, vec3 w, float scale) {
    vec3 q = p / scale;
    return texture2D(detail, q.yz).r * w.x + texture2D(detail, q.xz).r * w.y + texture2D(detail, q.xy).r * w.z;
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 up = normalize(v_up);
    vec3 l = sun_dir.xyz;
    vec3 v = normalize(-v_world);
    float dist = length(v_world);
    float depth = v_extra.x;
    float h = max(v_extra.y, 0.0);

    vec3 albedo = texture2D(tex, v_uv).rgb;
    // fine detail below the imagery's resolution, faded out once sub-pixel
    float foot = dist * flags.w;
    vec3 tw = abs(normalize(v_nbf));
    tw = tw / (tw.x + tw.y + tw.z);
    float land = flags.y > 0.5 ? 1.0 - smoothstep(-2.0, 1.0, depth) : 1.0;
    float k1 = 1.0 - smoothstep(6.0, 40.0, foot);
    float k2 = 1.0 - smoothstep(0.8, 5.0, foot);
    float k3 = 1.0 - smoothstep(0.1, 0.6, foot);
    float k4 = 1.0 - smoothstep(0.015, 0.09, foot);
    float d1 = (tri(v_detail, tw, 256.0) - 0.5) * k1;
    float d2 = (tri(v_detail, tw, 32.0) - 0.5) * k2;
    float d3 = (tri(v_detail, tw, 4.0) - 0.5) * k3;
    float d4 = k4 > 0.0 ? (tri(v_detail, tw, 0.5) - 0.5) * k4 : 0.0;
    float dsum = max((d1 * 0.5 + d2 * 0.6 + d3 * 0.55 + d4 * 0.5) * land, -0.3);
    albedo *= 1.0 + dsum;
    // Up close the imagery (hundreds of metres per pixel) is one flat colour, so
    // the ground's look comes from procedural cover: darker, greener patches of
    // scrub and lighter bare soil on 10–100 m scales, and bumps lit by the sun.
    vec3 bump = vec3(0.0);
    float k0 = (1.0 - smoothstep(3.0, 30.0, foot)) * land;
    if (k0 > 0.0) {
        float green = clamp((albedo.g - albedo.r) * 6.0 + 0.5, 0.0, 1.0);
        float p1 = tri(v_detail * 1.0 + 300.0, tw, 128.0);
        float p2 = tri(v_detail + 700.0, tw, 16.0);
        float scrub = smoothstep(0.42, 0.62, p1 * 0.65 + p2 * 0.45 - 0.1 + 0.25 * green);
        // dry scrub is grey-brown, green only where the imagery says it is green
        vec3 plant = albedo * mix(vec3(0.95, 0.9, 0.78), vec3(0.75, 0.92, 0.62), green);
        // bare soil and dry grass: straw to reddish tan
        vec3 soil = albedo * vec3(1.35, 1.18, 0.92);
        albedo = mix(albedo, mix(soil, plant, scrub), k0 * 0.85);
        // dry savanna up close reads grey-brown in photos, not olive-yellow
        float gl = dot(albedo, vec3(0.3, 0.55, 0.15));
        albedo = mix(albedo, vec3(gl) * vec3(1.08, 1.0, 0.86), k0 * 0.55);
        // micro relief: height from the same noise, its slope bends the normal
        vec3 nb = normalize(v_nbf);
        vec3 t1 = normalize(cross(nb, abs(nb.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
        vec3 t2 = cross(nb, t1);
        float h2 = tri(v_detail, tw, 32.0);
        bump += ((tri(v_detail + t1 * 1.5, tw, 32.0) - h2) * t1 + (tri(v_detail + t2 * 1.5, tw, 32.0) - h2) * t2) * (4.0 / 1.5) * k2;
        if (k3 > 0.0) {
            float h3 = tri(v_detail, tw, 4.0);
            bump += ((tri(v_detail + t1 * 0.2, tw, 4.0) - h3) * t1 + (tri(v_detail + t2 * 0.2, tw, 4.0) - h3) * t2) * (0.5 / 0.2) * k3;
        }
        if (k4 > 0.0) {
            float h4 = tri(v_detail, tw, 0.5);
            bump += ((tri(v_detail + t1 * 0.03, tw, 0.5) - h4) * t1 + (tri(v_detail + t2 * 0.03, tw, 0.5) - h4) * t2) * (0.06 / 0.03) * k4;
        }
        // shrubs stand up from the soil
        bump *= 1.0 + scrub;
        n = normalize(n - mat3(model) * bump * land);
    }
    // the mosaic's land is a touch over-saturated and magenta next to photos
    // taken through the whole atmosphere: pull it towards a neutral tan
    float lum = dot(albedo, vec3(0.3, 0.55, 0.15));
    // pink-red (high R, low G) is pulled hardest; bright desert is toned down a little
    float pink = clamp((albedo.r - albedo.g) * 4.0 - (albedo.g - albedo.b) * 2.0, 0.0, 1.0);
    // bright desert in the mosaic reads ochre and ~1.8x too bright next to photos:
    // compress high albedo and its saturation
    float bright = smoothstep(0.28, 0.6, lum);
    // (towards a warm grey a little short of blue: the haze in front adds the blue,
    // and red land plus blue haze otherwise reads magenta)
    albedo = mix(albedo, vec3(lum) * vec3(1.08, 0.98, 0.82), (0.08 + 0.38 * pink + 0.15 * bright) * land);
    albedo *= 1.0 - (0.36 * bright + 0.15 * smoothstep(0.16, 0.4, lum)) * land;
    // ...but darker land (forest, savanna, laterite) came out cold and lost under
    // the haze next to photos (Madagascar read blue-grey, R < B): lift and warm it
    // red soils (Australia, Sahel, Namib) under blue haze came out mauve: shift them
    // towards the orange-brown of the photos (less blue, a touch more green)
    float redsoil = clamp((albedo.r - albedo.b) * 3.0 - 0.15, 0.0, 1.0) * land;
    albedo *= vec3(1.0, 1.0 + 0.06 * redsoil, 1.0 - 0.28 * redsoil);
    float dark = 1.0 - smoothstep(0.12, 0.3, lum);
    albedo *= mix(vec3(1.0), vec3(1.18, 1.1, 0.9), dark * land);
    float water = 0.0;
    if (flags.y > 0.5) {
        // open sea: deep water drawn here (the imagery only has the shallows)
        vec3 deep = vec3(0.036, 0.08, 0.125);
        albedo = mix(albedo, deep, smoothstep(40.0, 160.0, depth));
        water = smoothstep(-1.0, 3.0, depth);
    }
    // the imagery is sRGB-encoded: light it in linear units (tonemap() re-encodes)
    albedo = pow(max(albedo, vec3(0.0)), vec3(2.2));
    float geo = dot(up, l);
    vec3 hv = normalize(l + v);
    float nh = max(dot(up, hv), 0.0);
    // sun glint off a wind-roughened sea (Beckmann facets): the roughness varies
    // over tens to hundreds of km with the wind, so the glint is a mottled,
    // stretched patch with calm slicks shining brightest, not a smooth disc
    float glint = 0.0;
    if (water > 0.0) {
        // (only broad wind regions: finer roughness noise drew a cloud-like
        // fractal texture inside the glint, which reads as fake)
        float rn = tri(v_bf, tw, 260000.0) * 0.7 + tri(v_bf, tw, 900000.0) * 0.3;
        float m = mix(0.09, 0.16, clamp((rn - 0.5) * 1.4 + 0.5, 0.0, 1.0));
        float c2 = max(nh * nh, 1e-4);
        float beck = exp(-(1.0 - c2) / (c2 * m * m)) / (3.14159 * m * m * c2 * c2);
        float fr = 0.02 + 0.98 * pow(1.0 - max(dot(v, hv), 0.0), 5.0);
        glint = water * beck * fr / (4.0 * max(dot(up, v), 0.08)) * 2.6 * max(geo, 0.0);
    }
    vec3 c;
    vec3 L = vec3(0.0), T = vec3(1.0);
    if (flags.z > 0.5) {
        // sunlight through the air (and the clouds), sky light, then the air between us and the ground
        vec3 ro = atm_cam.xyz;
        vec3 rd = normalize(v_world);
        float dk = length(v_world) * 0.001;
        // the last few km before the horizon are drawn by the sky pass, which
        // follows the true sphere (the mesh's flat edges fall short of it)
        if (length(cross(ro, rd)) > atm_a.x - atm_mext.w) discard;
        vec3 p = ro + rd * dk;
        vec3 sunc = sun_trans(p) * 1.25;
        float cs = atm_oz.w > 0.5 ? cloud_shadow(p, dk * atm_cl.y) : 1.0;
        sunc *= cs;
        sunc *= ship_shadow(v_world, l);
        float lambert = max(dot(n, l), 0.0) * (1.0 + dsum * 0.8);
        float day = smoothstep(-0.15, 0.35, geo) * sun_dir.w;
        // skylight: ~15-20 % of the light on a sunlit surface (shadows ~0.45x in a photo);
        // under a cloud, the cloud's own bright underside lights the ground grey-white
        vec3 sky = mix(vec3(0.75, 0.85, 1.0), atm_ray.rgb / max(atm_ray.b, 1e-6), 0.35) * 0.2 * day + vec3(0.24, 0.25, 0.28) * (1.0 - cs) * day + 0.002;
        c = albedo * (sunc * lambert + sky * (0.6 + 0.4 * max(dot(n, up), 0.0))) + sunc * glint;
        render_ray(ro, rd, dk, hash12(gl_FragCoord.xy), L, T);
        // looking steeply down from orbit, a camera (white-balanced, often with a haze
        // filter) records far less of the blue path radiance than the bare physics
        // gives: at full strength the land drowned in a blue-grey wash. Not near
        // grazing, where the sky pass draws the same air at full strength.
        float alt = length(ro) - atm_a.x;
        float steep = smoothstep(0.3, 0.7, dot(-rd, normalize(p)));
        L *= 1.0 - 0.35 * smoothstep(20.0, 150.0, alt) * steep;
    } else {
        float term = smoothstep(-0.01, 0.01, geo);
        float lambert = max(dot(n, l), 0.0) * term * sun_dir.w * (1.0 + dsum * 0.8) * ship_shadow(v_world, l);
        c = albedo * (0.004 + 1.12 * lambert) + vec3(1.0, 0.92, 0.8) * glint * term * sun_dir.w;
    }
    // city lights
    if (flags.x > 0.5) {
        vec3 bf = normalize(v_bf);
        vec2 nuv = vec2(fract(atan(bf.y, bf.x) / 6.2831853 + 1.0), 0.5 - asin(clamp(bf.z, -1.0, 1.0)) / 3.1415927);
        vec3 lights = texture2D(night, nuv).rgb;
        // (the night exposure boost would blow them out: real ones stay points of colour)
        c += vec3(1.0, 0.78, 0.5) * lights * lights * 1.4 * (1.0 - smoothstep(-0.10, 0.03, geo)) * inversesqrt(max(atm_q.z, 1.0));
    }
    // ground and air through the same tone curve, so bright desert under blue
    // haze rolls off together instead of clipping red and turning pink
    if (flags.z > 0.5) c = tonemap(c * T * GROUND_K + L) + (hash12(gl_FragCoord.yx + 17.0) - 0.5) / 255.0;
    else c = pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
    gl_FragColor = vec4(c, 1.0);
}"#;

impl Globes {
    pub fn new(asset_dir: Option<&Path>) -> Self {
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let shader = ctx
            .new_shader(
                ShaderSource::Glsl { vertex: VS, fragment: &format!("{}{FS}", crate::atmo::fs_header()) },
                ShaderMeta {
                    images: ["tex", "night", "detail"].iter().chain(crate::atmo::IMAGES.iter()).map(|s| s.to_string()).collect(),
                    uniforms: UniformBlockLayout {
                        uniforms: vec![
                            UniformDesc::new("viewproj", UniformType::Mat4),
                            UniformDesc::new("model", UniformType::Mat4),
                            UniformDesc::new("uv_xform", UniformType::Float4),
                            UniformDesc::new("node_center", UniformType::Float4),
                            UniformDesc::new("sun_dir", UniformType::Float4),
                            UniformDesc::new("flags", UniformType::Float4),
                            UniformDesc::new("sh_a0", UniformType::Float4),
                            UniformDesc::new("sh_b0", UniformType::Float4),
                            UniformDesc::new("sh_a1", UniformType::Float4),
                            UniformDesc::new("sh_b1", UniformType::Float4),
                        ]
                        .into_iter()
                        .chain(crate::atmo::uniform_descs())
                        .collect(),
                    },
                },
            )
            .expect("globe shader");
        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[
                VertexAttribute::new("in_pos", VertexFormat::Float3),
                VertexAttribute::new("in_normal", VertexFormat::Float3),
                VertexAttribute::new("in_uv", VertexFormat::Float2),
                VertexAttribute::new("in_extra", VertexFormat::Float2),
                VertexAttribute::new("in_detail", VertexFormat::Float3),
            ],
            shader,
            PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, cull_face: CullFace::Nothing, ..Default::default() },
        );
        let idx = indices();
        let ib = ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&idx));
        let black = ctx.new_texture_from_rgba8(1, 1, &[0, 0, 0, 255]);
        let detail = detail_texture(ctx);
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).clamp(1, 4));
        Self { pipeline, ib, pool: Pool::new(threads), bodies: HashMap::new(), frame: 0, black, detail, asset_dir: asset_dir.map(Path::to_path_buf), _keep: vec![], shadow: [[0.0; 4]; 4] }
    }

    fn body_globe(&mut self, id: BodyId, b: &CelestialBody) -> &mut BodyGlobe {
        if !self.bodies.contains_key(&id) {
            let lname = b.name.to_lowercase().replace(' ', "_");
            let ctx = unsafe { get_internal_gl() }.quad_context;
            let load_single = |path: &Path, ctx: &mut dyn RenderingBackend| -> Option<TextureId> {
                let img = image::open(path).ok()?.to_rgb8();
                let t = ctx.new_texture_from_data_and_format(
                    img.as_raw(),
                    TextureParams {
                        width: img.width(),
                        height: img.height(),
                        format: TextureFormat::RGB8,
                        wrap: TextureWrap::Clamp,
                        min_filter: FilterMode::Linear,
                        mag_filter: FilterMode::Linear,
                        mipmap_filter: MipmapFilterMode::Linear,
                        allocate_mipmaps: true,
                        ..Default::default()
                    },
                );
                ctx.texture_generate_mipmaps(t);
                anisotropic(ctx, t);
                Some(t)
            };
            let dir = self.asset_dir.clone();
            let pyramid = dir.as_ref().map(|d| d.join(&lname)).filter(|p| p.join("pyramid.txt").exists());
            let imagery = match pyramid.as_ref().and_then(|p| space_physics::terrain::PyramidInfo::read(p).ok().map(|i| (p.clone(), i))) {
                Some((p, info)) => {
                    let base = dir.as_ref().and_then(|d| load_single(&d.join(format!("{lname}_color.jpg")), ctx));
                    Imagery::Pyramid(p, info.color_levels, base)
                }
                None => {
                    let single = dir.as_ref().and_then(|d| load_single(&d.join(format!("{lname}_color.jpg")), ctx));
                    Imagery::Single(single.unwrap_or_else(|| {
                        let c = b.color.map(|v| (v * 255.0) as u8);
                        ctx.new_texture_from_rgba8(1, 1, &[c[0], c[1], c[2], 255])
                    }))
                }
            };
            let night = if lname == "earth" {
                dir.as_ref().and_then(|d| crate::assets::load_image_texture(&d.join("earth_night.jpg"))).map(|t| {
                    let id = t.raw_miniquad_id();
                    self._keep.push(t);
                    id
                })
            } else {
                None
            };
            self.bodies.insert(id, BodyGlobe { imagery, patches: HashMap::new(), tiles: HashMap::new(), night, params: shading(b) });
        }
        self.bodies.get_mut(&id).unwrap()
    }

    /// Draw the body's surface in the true-scale pass. `rel` = body centre − camera
    /// (world axes), `rot` = body orientation, `sun_dir` = world direction to the sun.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, id: BodyId, b: &CelestialBody, rel: DVec3, rot: DQuat, sun_dir: DVec3, sun_visible: f32, view: &View, atmo: Option<&crate::atmo::AtmoFrame>) {
        self.frame += 1;
        let frame = self.frame;
        // results from the workers
        let mut mesh_up = 0;
        let mut tex_up = 0;
        unsafe { get_internal_gl() }.flush();
        while mesh_up < MAX_MESH_UPLOADS && tex_up < MAX_TEX_UPLOADS {
            let Ok(done) = self.pool.rx.try_recv() else { break };
            let ctx = unsafe { get_internal_gl() }.quad_context;
            match done {
                Done::Mesh { body, key, data } => {
                    self.pool.busy.lock().unwrap().remove(&(body.0, false, key));
                    let Some(g) = self.bodies.get_mut(&body) else { continue };
                    if g.patches.contains_key(&key) {
                        continue;
                    }
                    let vb = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&data.verts));
                    g.patches.insert(key, Patch { vb, center: data.center, radius: data.radius, last_used: frame });
                    mesh_up += 1;
                }
                Done::Image { body, key, rgb } => {
                    self.pool.busy.lock().unwrap().remove(&(body.0, true, key));
                    let Some(g) = self.bodies.get_mut(&body) else { continue };
                    if g.tiles.contains_key(&key) {
                        continue;
                    }
                    let t = match rgb {
                        Some((w, h, px)) => {
                            let t = ctx.new_texture_from_data_and_format(
                                &px,
                                TextureParams {
                                    width: w,
                                    height: h,
                                    format: TextureFormat::RGB8,
                                    wrap: TextureWrap::Clamp,
                                    min_filter: FilterMode::Linear,
                                    mag_filter: FilterMode::Linear,
                                    mipmap_filter: MipmapFilterMode::Linear,
                                    allocate_mipmaps: true,
                                    ..Default::default()
                                },
                            );
                            ctx.texture_generate_mipmaps(t);
                anisotropic(ctx, t);
                            tex_up += 1;
                            Tex::Ready(t, frame)
                        }
                        None => Tex::Missing,
                    };
                    g.tiles.insert(key, t);
                }
            }
        }

        let terrain = b.terrain.clone();
        let radius = b.radius;
        let black = self.black;
        self.body_globe(id, b);
        let pool = &self.pool;
        let g = self.bodies.get_mut(&id).unwrap();
        let cam_bf = rot.conjugate().rotate(-rel);
        let focal = view.focal_px() as f64;
        let aspect = (macroquad::prelude::screen_width() / macroquad::prelude::screen_height()) as f64;
        let hy = view.fovy as f64 * 0.5;
        let hx = (hy.tan() * aspect).atan();
        let planes = [
            view.forward,
            view.forward * hx.sin() - view.right * hx.cos(),
            view.forward * hx.sin() + view.right * hx.cos(),
            view.forward * hy.sin() - view.up * hy.cos(),
            view.forward * hy.sin() + view.up * hy.cos(),
        ];
        let (hmin, hmax) = terrain.as_ref().map_or((0.0, 0.0), |t| (t.min_height.max(-12_000.0), t.max_height));
        let r_low = radius + hmin.min(0.0);
        let cam_r = cam_bf.length();
        let horizon_cam = (r_low / cam_r.max(r_low)).acos();

        // ---- select patches (split threshold from the graphics setting)
        let split_px = crate::gfx::get().terrain_px;
        let mut draw: Vec<Key> = Vec::new();
        let mut want_mesh: Vec<(f64, Key)> = Vec::new();
        let mut stack: Vec<Key> = vec![(0, 0, 0), (0, 1, 0)];
        for k in &stack {
            if !g.patches.contains_key(k) {
                let data = build_mesh(*k, terrain.as_deref(), radius);
                let ctx = unsafe { get_internal_gl() }.quad_context;
                let vb = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&data.verts));
                g.patches.insert(*k, Patch { vb, center: data.center, radius: data.radius, last_used: frame });
            }
        }
        while let Some(k) = stack.pop() {
            let (lon0, lat0, size) = bounds(k);
            let latc = lat0 - size * 0.5;
            let cdir = dir(latc, lon0 + size * 0.5);
            // analytic bounds (good before the mesh exists)
            let ang = size * 0.75_f64.max(0.5 * 2f64.sqrt());
            let half_ang = if k.0 == 0 { FRAC_PI_2 * 1.42 } else { ang };
            let sphere_r = 2.0 * (radius + hmax) * (half_ang * 0.5).sin().min(1.0) + (hmax - hmin);
            let center_bf = cdir * (radius + 0.5 * (hmin + hmax).max(0.0));
            // horizon culling
            let cam_ang = cam_bf.normalize().dot(cdir).clamp(-1.0, 1.0).acos();
            let horizon_top = (r_low / (radius + hmax)).acos();
            if k.0 > 0 && cam_ang - half_ang > horizon_cam + horizon_top + 0.01 {
                continue;
            }
            // real bounds of the built mesh (we only get here for built patches)
            let (center_w, sphere_r) = match g.patches.get_mut(&k) {
                Some(p) => {
                    p.last_used = frame; // ancestors of drawn patches stay cached
                    (rot.rotate(p.center) + rel, p.radius)
                }
                None => (rot.rotate(center_bf) + rel, sphere_r),
            };
            if k.0 > 0 && planes.iter().any(|p| center_w.dot(*p) < -sphere_r) {
                continue;
            }
            // screen-space vertex spacing
            let spacing = radius * size / N as f64;
            let d = (center_w.length() - sphere_r).max((cam_r - radius - hmax).max(1.0));
            let px = spacing / d * focal;
            let children = [(k.0 + 1, 2 * k.1, 2 * k.2), (k.0 + 1, 2 * k.1 + 1, 2 * k.2), (k.0 + 1, 2 * k.1, 2 * k.2 + 1), (k.0 + 1, 2 * k.1 + 1, 2 * k.2 + 1)];
            if px > split_px && k.0 < MAX_LEVEL {
                let ready = children.iter().all(|c| g.patches.contains_key(c));
                if ready {
                    stack.extend_from_slice(&children);
                    continue;
                }
                for c in children {
                    match g.patches.get_mut(&c) {
                        Some(p) => p.last_used = frame, // keep finished siblings while the rest builds
                        None => want_mesh.push((px, c)),
                    }
                }
            }
            if g.patches.contains_key(&k) {
                draw.push(k);
            }
        }

        // ---- requests
        let mut jobs = Vec::new();
        want_mesh.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, k) in want_mesh.iter().take(96) {
            if !pool.is_busy(&(id.0, false, *k)) {
                jobs.push(Job::Mesh { body: id, key: *k, terrain: terrain.clone(), radius });
            }
        }
        let mut image_jobs: Vec<Job> = Vec::new();

        // ---- draw
        let ctx = unsafe { get_internal_gl() }.quad_context;
        ctx.begin_default_pass(PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);
        let viewproj = {
            let f = crate::render::to_vec3(view.forward);
            let u = crate::render::to_vec3(view.up);
            Mat4::perspective_rh_gl(view.fovy, aspect as f32, 0.3, 1.0e10) * Mat4::look_at_rh(macroquad::prelude::Vec3::ZERO, f, u)
        };
        let rm = {
            let (bx, by, bz) = (rot.rotate(DVec3::X), rot.rotate(DVec3::Y), rot.rotate(DVec3::Z));
            [bx, by, bz]
        };
        let (atm, atm_images) = match atmo {
            Some(f) => (f.u, f.images),
            None => (crate::atmo::AtmoU::zeroed(), [self.black; 5]),
        };
        let p = g.params;
        let flags = [
            if g.night.is_some() { 1.0 } else { 0.0 },
            if p.ocean { 1.0 } else { 0.0 },
            if atmo.is_some() { 1.0 } else { 0.0 },
            (1.0 / focal) as f32,
        ];
        let night = g.night.unwrap_or(black);
        let detail = self.detail;
        let color_levels = match &g.imagery {
            Imagery::Pyramid(_, l, _) => *l,
            Imagery::Single(_) => 0,
        };
        for k in &draw {
            let patch = g.patches.get_mut(k).unwrap();
            patch.last_used = frame;
            let off = rot.rotate(patch.center) + rel;
            let model = Mat4::from_cols(
                Vec4::new(rm[0].x as f32, rm[0].y as f32, rm[0].z as f32, 0.0),
                Vec4::new(rm[1].x as f32, rm[1].y as f32, rm[1].z as f32, 0.0),
                Vec4::new(rm[2].x as f32, rm[2].y as f32, rm[2].z as f32, 0.0),
                Vec4::new(off.x as f32, off.y as f32, off.z as f32, 1.0),
            );
            // imagery: the best loaded tile at or above this patch
            let (tex, uv) = match &g.imagery {
                Imagery::Single(t) => (*t, single_uv(*k)),
                Imagery::Pyramid(root, _, base) => {
                    let want = k.0.min(color_levels - 1);
                    let mut lvl = want;
                    let mut found = None;
                    loop {
                        let sh = k.0 - lvl;
                        let tk = (lvl, k.1 >> sh, k.2 >> sh);
                        match g.tiles.get_mut(&tk) {
                            Some(Tex::Ready(t, used)) => {
                                *used = frame;
                                found = Some((*t, tk));
                                break;
                            }
                            Some(Tex::Missing) => {}
                            None => {
                                let jk = (id.0, true, tk);
                                if !pool.is_busy(&jk) && !image_jobs.iter().any(|j| j.key() == jk) {
                                    image_jobs.push(Job::Image { body: id, key: tk, root: root.clone() });
                                }
                            }
                        }
                        if lvl == 0 {
                            break;
                        }
                        lvl -= 1;
                    }
                    match found {
                        Some((t, tk)) => {
                            let sh = k.0 - tk.0;
                            let n = (1u32 << sh) as f32;
                            let (fx, fy) = ((k.1 - (tk.1 << sh)) as f32, (k.2 - (tk.2 << sh)) as f32);
                            // skip the one-pixel border
                            let (b, c) = (1.0 / BORDERED as f32, TILE as f32 / BORDERED as f32);
                            (t, [b + c * fx / n, b + c * fy / n, c / n, c / n])
                        }
                        None => match base {
                            Some(t) => (*t, single_uv(*k)),
                            None => (black, [0.0, 0.0, 1.0, 1.0]),
                        },
                    }
                }
            };
            let u = Uniforms {
                viewproj,
                model,
                uv_xform: uv,
                node_center: [patch.center.x as f32, patch.center.y as f32, patch.center.z as f32, 0.0],
                sun_dir: [sun_dir.x as f32, sun_dir.y as f32, sun_dir.z as f32, sun_visible],
                flags,
                shadow: self.shadow,
                atm,
            };
            ctx.apply_bindings(&Bindings { vertex_buffers: vec![patch.vb], index_buffer: self.ib, images: vec![tex, night, detail, atm_images[0], atm_images[1], atm_images[2], atm_images[3], atm_images[4]] });
            ctx.apply_uniforms(UniformsSource::table(&u));
            ctx.draw(0, (N * N * 6 + 4 * N * 6) as i32, 1);
        }
        ctx.end_render_pass();
        if std::env::var("VIEWER_GLOBE_DEBUG").is_ok() && frame % 30 == 0 {
            let mut hist = [0usize; 22];
            for k in &draw {
                hist[k.0 as usize] += 1;
            }
            eprintln!(
                "globe f{frame}: drawn {} patches {} tiles {} busy {} wanted {} levels {:?}",
                draw.len(),
                g.patches.len(),
                g.tiles.len(),
                pool.busy.lock().unwrap().len(),
                want_mesh.len(),
                hist
            );
        }
        // coarse tiles first: they unblock the most patches
        image_jobs.sort_by_key(|j| match j {
            Job::Image { key, .. } => key.0,
            _ => 0,
        });
        image_jobs.truncate(48);
        image_jobs.extend(jobs);
        pool.set_jobs(image_jobs);

        // ---- eviction
        if g.patches.len() > MESH_BUDGET {
            let mut old: Vec<(u64, Key)> = g.patches.iter().filter(|(k, _)| k.0 > 0).map(|(k, p)| (p.last_used, *k)).collect();
            old.sort_unstable();
            for (used, k) in old.into_iter().take(g.patches.len() - MESH_BUDGET * 3 / 4) {
                if used + 60 >= frame {
                    break;
                }
                if let Some(p) = g.patches.remove(&k) {
                    ctx.delete_buffer(p.vb);
                }
            }
        }
        let ready = g.tiles.values().filter(|t| matches!(t, Tex::Ready(..))).count();
        if ready > TEX_BUDGET {
            let mut old: Vec<(u64, Key)> = g
                .tiles
                .iter()
                .filter_map(|(k, t)| match t {
                    Tex::Ready(_, used) if k.0 > 1 => Some((*used, *k)),
                    _ => None,
                })
                .collect();
            old.sort_unstable();
            for (used, k) in old.into_iter().take(ready - TEX_BUDGET * 3 / 4) {
                if used + 30 >= frame {
                    break;
                }
                if let Some(Tex::Ready(t, _)) = g.tiles.remove(&k) {
                    ctx.delete_texture(t);
                }
            }
        }
    }

    /// Drop the GPU data of bodies we're far from.
    pub fn release_except(&mut self, keep: Option<BodyId>) {
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let ids: Vec<BodyId> = self.bodies.keys().copied().filter(|&b| Some(b) != keep).collect();
        for id in ids {
            if let Some(g) = self.bodies.remove(&id) {
                for p in g.patches.values() {
                    ctx.delete_buffer(p.vb);
                }
                for t in g.tiles.values() {
                    if let Tex::Ready(t, _) = t {
                        ctx.delete_texture(*t);
                    }
                }
                match g.imagery {
                    Imagery::Single(t) | Imagery::Pyramid(_, _, Some(t)) => ctx.delete_texture(t),
                    _ => {}
                }
            }
        }
    }
}


/// Sharp textures at grazing angles (ground seen from a few metres up): turn on
/// anisotropic filtering where the driver has it, restoring the binding miniquad expects.
#[allow(irrefutable_let_patterns)] // only one variant on some platforms
pub fn anisotropic(ctx: &mut dyn RenderingBackend, t: TextureId) {
    use macroquad::miniquad::gl::*;
    const MAX_ANISOTROPY: u32 = 0x84FE;
    const MAX_MAX_ANISOTROPY: u32 = 0x84FF;
    if let RawId::OpenGl(id) = unsafe { ctx.texture_raw_id(t) } {
        unsafe {
            let mut prev: i32 = 0;
            glGetIntegerv(0x8069, &mut prev); // TEXTURE_BINDING_2D
            let mut maxi: i32 = 0;
            glGetIntegerv(MAX_MAX_ANISOTROPY, &mut maxi);
            let max = maxi as f32;
            if max >= 2.0 {
                glBindTexture(GL_TEXTURE_2D, id);
                glTexParameterf(GL_TEXTURE_2D, MAX_ANISOTROPY, max.min(16.0));
                glBindTexture(GL_TEXTURE_2D, prev as u32);
            }
            while glGetError() != 0 {}
        }
    }
}

/// 256² tiling fractal noise (R), mipmapped, repeat-wrapped.
fn detail_texture(ctx: &mut dyn RenderingBackend) -> TextureId {
    const S: usize = 256;
    let hash = |x: i64, y: i64, o: u32| {
        let mut h = (x.rem_euclid(1 << 20) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y.rem_euclid(1 << 20) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o as u64;
        h ^= h >> 31;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        (h & 0xffff) as f64 / 65535.0
    };
    // periodic value noise of `cells` cells across the tile
    let noise = |x: f64, y: f64, cells: i64, o: u32| {
        let (fx, fy) = (x * cells as f64, y * cells as f64);
        let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
        let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let v = |i: i64, j: i64| hash(i.rem_euclid(cells), j.rem_euclid(cells), o);
        let a = v(x0, y0) + (v(x0 + 1, y0) - v(x0, y0)) * s(tx);
        let b = v(x0, y0 + 1) + (v(x0 + 1, y0 + 1) - v(x0, y0 + 1)) * s(tx);
        a + (b - a) * s(ty)
    };
    let mut px = Vec::with_capacity(S * S * 4);
    for j in 0..S {
        for i in 0..S {
            let (x, y) = (i as f64 / S as f64, j as f64 / S as f64);
            let mut v = 0.0;
            let mut amp = 0.5;
            let mut cells = 4;
            for o in 0..6 {
                v += noise(x, y, cells, o) * amp;
                amp *= 0.55;
                cells *= 2;
            }
            let b = ((v - 0.5) * 1.6 + 0.5).clamp(0.0, 1.0);
            let c = (b * 255.0) as u8;
            px.extend_from_slice(&[c, c, c, 255]);
        }
    }
    let t = ctx.new_texture_from_data_and_format(
        &px,
        TextureParams {
            width: S as u32,
            height: S as u32,
            format: TextureFormat::RGBA8,
            wrap: TextureWrap::Repeat,
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            allocate_mipmaps: true,
            ..Default::default()
        },
    );
    ctx.texture_generate_mipmaps(t);
                anisotropic(ctx, t);
    t
}
