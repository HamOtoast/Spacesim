//! Real elevation data and the shared terrain height function.
//!
//! Two data sources:
//! * [`HeightMap`]: one equirectangular grid in memory (`.hmap`, written by
//!   `tools/fetch_assets.py`): `b"HMAP1"`, u32 width, u32 height, f32 scale,
//!   f32 offset, then width·height little-endian i16. Height [m] = i16·scale +
//!   offset. Row 0 touches the north pole, column 0 starts at 0° E.
//! * [`Pyramid`]: a tiled multi-resolution pyramid on disk (Earth, built by
//!   `cargo run --release -p earthdata`). Tiles are loaded on demand and kept
//!   in an LRU cache. Level L has `2·2^L × 2^L` tiles of [`TILE`]² samples,
//!   column 0 starts at 180° W. Samples are metres; values ≤ [`OCEAN_CODE`]
//!   mark open ocean with depth `OCEAN_CODE − v` (the ground there is the sea
//!   surface at 0 m), so lakes and dry land below sea level stay distinct.
//!
//! [`Terrain`] wraps either source and adds the same procedural fine detail
//! everywhere (fractal noise scaled by the local slope), interpolated with
//! Catmull-Rom splines so the surface is smooth at any zoom. Physics and the
//! renderer call the same function, so what you see is what you land on; the
//! renderer simply asks for a coarser version far away ([`Terrain::sample_lod`]).

use crate::math::DVec3;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Samples per tile edge in a [`Pyramid`] (21600 = 32·675, so the tiles line
/// up with 0.25°/0.5°… grids).
pub const TILE: usize = 675;
/// Stored values at or below this are open ocean (see module docs).
pub const OCEAN_CODE: i16 = -1000;

#[derive(Clone, Debug)]
pub struct HeightMap {
    pub width: usize,
    pub height: usize,
    pub scale: f64,
    pub offset: f64,
    data: Vec<i16>,
    pub min_height: f64,
    pub max_height: f64,
}

impl HeightMap {
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if bytes.len() < 21 || &bytes[..5] != b"HMAP1" {
            return Err(bad("not an HMAP1 file"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let (width, height) = (u32_at(5) as usize, u32_at(9) as usize);
        let (scale, offset) = (f32_at(13) as f64, f32_at(17) as f64);
        let body = &bytes[21..];
        if body.len() != width * height * 2 || width < 2 || height < 2 {
            return Err(bad("HMAP size mismatch"));
        }
        let data: Vec<i16> = body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let (lo, hi) = data.iter().fold((i16::MAX, i16::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        Ok(Self {
            width,
            height,
            scale,
            offset,
            data,
            min_height: lo as f64 * scale + offset,
            max_height: hi as f64 * scale + offset,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Build from a function (tests, procedural bodies).
    pub fn from_fn(width: usize, height: usize, f: impl Fn(f64, f64) -> f64) -> Self {
        let mut v = Vec::with_capacity(width * height);
        for j in 0..height {
            let lat = FRAC_PI_2 - (j as f64 + 0.5) / height as f64 * PI;
            for i in 0..width {
                let lon = (i as f64 + 0.5) / width as f64 * TAU;
                v.push(f(lat, lon));
            }
        }
        let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let offset = 0.5 * (lo + hi);
        let scale = ((hi - lo) / 65_000.0).max(1e-3);
        let data = v.iter().map(|h| ((h - offset) / scale).round().clamp(-32767.0, 32767.0) as i16).collect();
        Self { width, height, scale, offset, data, min_height: lo, max_height: hi }
    }

    #[inline]
    pub fn texel(&self, i: usize, j: usize) -> f64 {
        self.data[j * self.width + i] as f64 * self.scale + self.offset
    }

    /// Bilinearly interpolated height at planetocentric latitude / east longitude [rad].
    pub fn sample(&self, lat: f64, lon: f64) -> f64 {
        let x = lon.rem_euclid(TAU) / TAU * self.width as f64 - 0.5;
        let y = ((FRAC_PI_2 - lat) / PI * self.height as f64 - 0.5).clamp(0.0, (self.height - 1) as f64);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let i0 = (x0 as i64).rem_euclid(self.width as i64) as usize;
        let i1 = (i0 + 1) % self.width;
        let j0 = y0 as usize;
        let j1 = (j0 + 1).min(self.height - 1);
        let a = self.texel(i0, j0) + (self.texel(i1, j0) - self.texel(i0, j0)) * fx;
        let b = self.texel(i0, j1) + (self.texel(i1, j1) - self.texel(i0, j1)) * fx;
        a + (b - a) * fy
    }

    /// Height at a body-fixed direction (Z = north, X = prime meridian).
    pub fn sample_dir(&self, dir: DVec3) -> f64 {
        let (lat, lon) = lat_lon(dir);
        self.sample(lat, lon)
    }
}

pub fn lat_lon(dir: DVec3) -> (f64, f64) {
    let r = dir.length();
    ((dir.z / r).clamp(-1.0, 1.0).asin(), dir.y.atan2(dir.x))
}

// ------------------------------------------------------------------ pyramid

/// Height tile file: zlib-compressed rows of i16 deltas (little endian).
pub fn encode_height_tile(samples: &[i16]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(samples.len() * 2);
    for row in samples.chunks(TILE) {
        let mut prev = 0i16;
        for &v in row {
            raw.extend_from_slice(&v.wrapping_sub(prev).to_le_bytes());
            prev = v;
        }
    }
    miniz_oxide::deflate::compress_to_vec_zlib(&raw, 7)
}

pub fn decode_height_tile(bytes: &[u8]) -> Option<Vec<i16>> {
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(bytes).ok()?;
    if raw.len() != TILE * TILE * 2 {
        return None;
    }
    let mut out = Vec::with_capacity(TILE * TILE);
    for row in raw.chunks_exact(TILE * 2) {
        let mut prev = 0i16;
        for c in row.chunks_exact(2) {
            prev = prev.wrapping_add(i16::from_le_bytes([c[0], c[1]]));
            out.push(prev);
        }
    }
    Some(out)
}

pub fn height_tile_path(root: &Path, level: u32, x: u32, y: u32) -> PathBuf {
    root.join("height").join(level.to_string()).join(format!("{y}_{x}.bin"))
}

pub fn color_tile_path(root: &Path, level: u32, x: u32, y: u32) -> PathBuf {
    root.join("color").join(level.to_string()).join(format!("{y}_{x}.jpg"))
}

/// Contents of `pyramid.txt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyramidInfo {
    pub height_levels: u32,
    pub color_levels: u32,
    pub min_height: f64,
    pub max_height: f64,
}

impl PyramidInfo {
    pub fn write(&self, root: &Path) -> io::Result<()> {
        std::fs::write(
            root.join("pyramid.txt"),
            format!(
                "tile {TILE}\nheight_levels {}\ncolor_levels {}\nmin_height {}\nmax_height {}\n",
                self.height_levels, self.color_levels, self.min_height, self.max_height
            ),
        )
    }
    pub fn read(root: &Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(root.join("pyramid.txt"))?;
        let get = |k: &str| -> io::Result<f64> {
            text.lines()
                .find_map(|l| l.strip_prefix(k).and_then(|v| v.trim().parse().ok()))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("pyramid.txt: missing {k}")))
        };
        if get("tile ")? as usize != TILE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "pyramid.txt: unsupported tile size"));
        }
        Ok(Self {
            height_levels: get("height_levels ")? as u32,
            color_levels: get("color_levels ")? as u32,
            min_height: get("min_height ")?,
            max_height: get("max_height ")?,
        })
    }
}

type TileKey = (u32, u32, u32);

struct TileCache {
    tiles: HashMap<TileKey, (Option<Arc<[i16]>>, u64)>,
    clock: u64,
}

/// Tiled elevation pyramid on disk with an in-memory LRU cache.
pub struct Pyramid {
    pub root: PathBuf,
    pub info: PyramidInfo,
    cache: Mutex<TileCache>,
    capacity: usize,
}

impl std::fmt::Debug for Pyramid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pyramid({:?}, {:?})", self.root, self.info)
    }
}

impl Pyramid {
    pub fn open(root: impl AsRef<Path>) -> io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let info = PyramidInfo::read(&root)?;
        Ok(Self { root, info, cache: Mutex::new(TileCache { tiles: HashMap::new(), clock: 0 }), capacity: 160 })
    }

    pub fn tiles_x(level: u32) -> u32 {
        2 << level
    }
    pub fn tiles_y(level: u32) -> u32 {
        1 << level
    }

    /// A tile (None if that tile isn't stored: callers fall back to a coarser level).
    pub fn tile(&self, level: u32, x: u32, y: u32) -> Option<Arc<[i16]>> {
        let key = (level, x, y);
        {
            let mut c = self.cache.lock().unwrap();
            c.clock += 1;
            let now = c.clock;
            if let Some(e) = c.tiles.get_mut(&key) {
                e.1 = now;
                return e.0.clone();
            }
        }
        // load outside the lock (other threads keep sampling meanwhile)
        let data: Option<Arc<[i16]>> = std::fs::read(height_tile_path(&self.root, level, x, y))
            .ok()
            .and_then(|b| decode_height_tile(&b))
            .map(Arc::from);
        let mut c = self.cache.lock().unwrap();
        c.clock += 1;
        let now = c.clock;
        if c.tiles.len() >= self.capacity {
            // evict the least recently used quarter
            let mut ages: Vec<(u64, TileKey)> = c.tiles.iter().map(|(k, v)| (v.1, *k)).collect();
            ages.sort_unstable();
            for (_, k) in ages.iter().take(self.capacity / 4) {
                c.tiles.remove(k);
            }
        }
        c.tiles.insert(key, (data.clone(), now));
        data
    }
}

// ------------------------------------------------------------------ terrain

enum Source {
    Grid(HeightMap),
    Tiled(Pyramid),
}

/// One terrain sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainSample {
    /// Ground (or sea surface) height above the reference radius [m].
    pub height: f64,
    /// Open-ocean depth [m]: positive over the sea, negative on land
    /// (−(height above sea level + 1)), so it crosses 0 at the coast.
    pub water_depth: f64,
}

/// A body's surface: data + procedural detail. See the module docs.
pub struct Terrain {
    source: Source,
    /// Bounds of [`Terrain::sample`] (detail included) [m].
    pub min_height: f64,
    pub max_height: f64,
    /// Sea at 0 m: the data marks open ocean.
    pub ocean: bool,
    /// Finest data spacing at the equator [m].
    pub data_spacing: f64,
    radius: f64,
    /// Minimum roughness of the procedural detail (flat ground still has bumps).
    pub detail_floor: f64,
}

impl std::fmt::Debug for Terrain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match &self.source {
            Source::Grid(m) => format!("grid {}x{}", m.width, m.height),
            Source::Tiled(p) => format!("{p:?}"),
        };
        write!(f, "Terrain({kind}, {:.0}..{:.0} m)", self.min_height, self.max_height)
    }
}

/// Smallest detail wavelength [m] (physics resolution).
const FINEST_WAVELENGTH: f64 = 1.0;
/// Detail octave amplitude = roughness · wavelength · DETAIL_GAIN.
const DETAIL_GAIN: f64 = 0.11;
const MAX_ROUGHNESS: f64 = 0.55;

impl Terrain {
    /// One in-memory grid. `ocean`: heights below 0 are sea (the ground there is 0 m).
    pub fn from_grid(map: HeightMap, radius: f64, ocean: bool) -> Self {
        let spacing = TAU * radius / map.width as f64;
        let (lo, hi) = (map.min_height, map.max_height);
        Self::finish(Source::Grid(map), radius, ocean, spacing, lo, hi)
    }

    /// A tiled pyramid (directory containing `pyramid.txt`). Open ocean is coded in the data.
    pub fn open_pyramid(root: impl AsRef<Path>, radius: f64) -> io::Result<Self> {
        let p = Pyramid::open(root)?;
        let w = TILE as f64 * Pyramid::tiles_x(p.info.height_levels - 1) as f64;
        let (lo, hi) = (p.info.min_height, p.info.max_height);
        Ok(Self::finish(Source::Tiled(p), radius, true, TAU * radius / w, lo, hi))
    }

    fn finish(source: Source, radius: f64, ocean: bool, data_spacing: f64, lo: f64, hi: f64) -> Self {
        // rough, cratered airless worlds vs. eroded Earth
        let detail_floor = if ocean { 0.006 } else { 0.07 };
        let mut t = Self { source, min_height: lo, max_height: hi, ocean, data_spacing, radius, detail_floor };
        let bound = t.detail_bound();
        t.min_height = if ocean { lo.max(-500.0) - bound } else { lo - bound };
        t.max_height = hi + bound;
        t
    }

    /// Override the minimum roughness (call before sharing the terrain).
    pub fn with_detail_floor(mut self, floor: f64) -> Self {
        self.detail_floor = floor;
        self
    }

    pub fn pyramid(&self) -> Option<&Pyramid> {
        match &self.source {
            Source::Tiled(p) => Some(p),
            Source::Grid(_) => None,
        }
    }

    pub fn grid(&self) -> Option<&HeightMap> {
        match &self.source {
            Source::Grid(m) => Some(m),
            Source::Tiled(_) => None,
        }
    }

    fn top_wavelength(&self) -> f64 {
        2.0 * self.data_spacing
    }

    fn detail_bound(&self) -> f64 {
        let mut s = 0.0;
        let mut l = self.top_wavelength();
        while l >= FINEST_WAVELENGTH {
            s += MAX_ROUGHNESS * l * DETAIL_GAIN * 0.8;
            l *= 0.5;
        }
        s
    }

    /// Full-resolution surface height (what the physics collides with).
    pub fn sample_dir(&self, dir: DVec3) -> f64 {
        self.sample(dir, 0.0).height
    }

    /// Height of the data alone (no procedural detail) at lat / east lon [rad].
    pub fn base_height(&self, lat: f64, lon: f64) -> f64 {
        self.base(lat, lon, f64::INFINITY).0.height
    }

    /// Ocean depth of the data (>0 over the open sea).
    pub fn water_depth(&self, dir: DVec3) -> f64 {
        let (lat, lon) = lat_lon(dir);
        self.base(lat, lon, f64::INFINITY).0.water_depth
    }

    /// Surface sample resolving features of size ≥ `spacing` [m] (0 = full
    /// resolution). Used by the renderer for level of detail.
    pub fn sample_lod(&self, dir: DVec3, spacing: f64) -> TerrainSample {
        self.sample(dir, spacing)
    }

    fn sample(&self, dir: DVec3, spacing: f64) -> TerrainSample {
        let (lat, lon) = lat_lon(dir);
        let detail_res = if spacing > 0.0 { spacing } else { 0.0 };
        // data level: texels about as large as the requested spacing
        let level_res = if spacing > 0.0 { spacing } else { f64::INFINITY };
        let (mut s, slope) = self.base(lat, lon, level_res);
        // fractal detail, scaled by the local slope, faded out at the coast
        let land = if self.ocean { ((-s.water_depth - 1.0) / 25.0).clamp(0.0, 1.0) } else { 1.0 };
        if land > 0.0 {
            let rough = (slope * 0.9 + self.detail_floor).min(MAX_ROUGHNESS) * land;
            let p = dir.normalize() * self.radius;
            let mut l = self.top_wavelength();
            let mut octave = 0u32;
            let mut sum = 0.0;
            while l >= FINEST_WAVELENGTH.max(detail_res * 2.0) {
                // fade each octave in between 4 and 2 sample spacings
                let w = if detail_res > 0.0 { ((l - 2.0 * detail_res) / (2.0 * detail_res)).clamp(0.0, 1.0) } else { 1.0 };
                // ridged-ish mix: plain noise plus a little |noise| for crisper crests
                let n = gradient_noise(p / l, octave);
                sum += (n + 0.35 * (0.35 - n.abs())) * l * w;
                l *= 0.5;
                octave += 1;
            }
            s.height += sum * rough * DETAIL_GAIN;
        }
        s
    }

    /// Catmull-Rom interpolated data sample and its slope (rise / run) at the
    /// data level whose texels are ~`res` metres (∞ = finest).
    fn base(&self, lat: f64, lon: f64, res: f64) -> (TerrainSample, f64) {
        match &self.source {
            Source::Grid(m) => {
                let x = lon.rem_euclid(TAU) / TAU * m.width as f64 - 0.5;
                let y = (FRAC_PI_2 - lat) / PI * m.height as f64 - 0.5;
                let (w, h) = (m.width as i64, m.height as i64);
                let ocean = self.ocean;
                let r = cubic_patch(x, y, |i, j| {
                    let v = m.texel(i.rem_euclid(w) as usize, j.clamp(0, h - 1) as usize);
                    decode(v, ocean)
                });
                let texel = PI * self.radius / m.height as f64;
                (r.0, slope(r.1, r.2, texel, lat))
            }
            Source::Tiled(p) => {
                let finest = p.info.height_levels - 1;
                let mut level = if res.is_finite() {
                    let l0 = PI * self.radius / (TILE as f64);
                    (l0 / res.max(1.0)).log2().ceil().clamp(0.0, finest as f64) as u32
                } else {
                    finest
                };
                loop {
                    if let Some(r) = self.tiled_sample(p, level, lat, lon) {
                        return r;
                    }
                    if level == 0 {
                        return (TerrainSample { height: 0.0, water_depth: 1.0 }, 0.0);
                    }
                    level -= 1;
                }
            }
        }
    }

    fn tiled_sample(&self, p: &Pyramid, level: u32, lat: f64, lon: f64) -> Option<(TerrainSample, f64)> {
        let (tx, ty) = (Pyramid::tiles_x(level) as i64, Pyramid::tiles_y(level) as i64);
        let (w, h) = (tx * TILE as i64, ty * TILE as i64);
        let x = (lon + PI).rem_euclid(TAU) / TAU * w as f64 - 0.5;
        let y = (FRAC_PI_2 - lat) / PI * h as f64 - 0.5;
        let (x0, y0) = (x.floor() as i64, y.floor() as i64);
        let t = TILE as i64;
        // fast path: all 4×4 texels in one tile
        let (ax, bx) = ((x0 - 1).rem_euclid(w), (x0 + 2).rem_euclid(w));
        let (ay, by) = ((y0 - 1).clamp(0, h - 1), (y0 + 2).clamp(0, h - 1));
        let mut missing = false;
        let r = if ax / t == bx / t && ax <= bx && ay / t == by / t {
            let tile = p.tile(level, (ax / t) as u32, (ay / t) as u32)?;
            let (ox, oy) = ((ax / t) * t, (ay / t) * t);
            cubic_patch(x, y, |i, j| {
                let (i, j) = (i.rem_euclid(w) - ox, j.clamp(0, h - 1) - oy);
                decode_code(tile[(j * t + i) as usize])
            })
        } else {
            let mut local: Vec<((i64, i64), Option<Arc<[i16]>>)> = Vec::with_capacity(4);
            let r = cubic_patch(x, y, |i, j| {
                let (i, j) = (i.rem_euclid(w), j.clamp(0, h - 1));
                let key = (i / t, j / t);
                let tile = match local.iter().find(|e| e.0 == key) {
                    Some(e) => e.1.clone(),
                    None => {
                        let tl = p.tile(level, key.0 as u32, key.1 as u32);
                        local.push((key, tl.clone()));
                        tl
                    }
                };
                match tile {
                    Some(tl) => decode_code(tl[((j % t) * t + i % t) as usize]),
                    None => {
                        missing = true;
                        (0.0, 0.0)
                    }
                }
            });
            if missing {
                return None;
            }
            r
        };
        let texel = PI * self.radius / h as f64;
        Some((r.0, slope(r.1, r.2, texel, lat)))
    }
}

/// (surface height, water depth) of a stored pyramid value.
#[inline]
fn decode_code(v: i16) -> (f64, f64) {
    if v <= OCEAN_CODE { (0.0, (OCEAN_CODE as f64 - v as f64).max(0.0)) } else { (v as f64, -(v as f64).max(0.0) - 1.0) }
}

/// (surface height, water depth) of a plain height value.
#[inline]
fn decode(v: f64, ocean: bool) -> (f64, f64) {
    if ocean && v < 0.0 { (0.0, -v) } else { (v, if ocean { -v.max(0.0) - 1.0 } else { -1.0e4 }) }
}

fn slope(dx: f64, dy: f64, texel_ns: f64, lat: f64) -> f64 {
    let ew = texel_ns * 2.0 * lat.cos().max(0.02);
    ((dx / ew).powi(2) + (dy / texel_ns).powi(2)).sqrt()
}

#[inline]
fn catmull_rom(t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    (
        [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2],
        [-1.5 * t2 + 2.0 * t - 0.5, 4.5 * t2 - 5.0 * t, -4.5 * t2 + 4.0 * t + 0.5, 1.5 * t2 - t],
    )
}

/// Bicubic interpolation of (height, depth) at texel coordinates (x, y);
/// returns the sample and the height derivatives per texel along x and y.
fn cubic_patch(x: f64, y: f64, mut texel: impl FnMut(i64, i64) -> (f64, f64)) -> (TerrainSample, f64, f64) {
    let (x0, y0) = (x.floor(), y.floor());
    let (wx, dwx) = catmull_rom(x - x0);
    let (wy, dwy) = catmull_rom(y - y0);
    let (xi, yi) = (x0 as i64, y0 as i64);
    let (mut h, mut d, mut hx, mut hy) = (0.0, 0.0, 0.0, 0.0);
    for (b, (&wyb, &dwyb)) in wy.iter().zip(&dwy).enumerate() {
        for (a, (&wxa, &dwxa)) in wx.iter().zip(&dwx).enumerate() {
            let (th, td) = texel(xi - 1 + a as i64, yi - 1 + b as i64);
            h += th * wxa * wyb;
            d += td * wxa * wyb;
            hx += th * dwxa * wyb;
            hy += th * wxa * dwyb;
        }
    }
    (TerrainSample { height: h, water_depth: d }, hx, hy)
}

#[inline]
fn hash3(x: i64, y: i64, z: i64, seed: u32) -> u64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ (seed as u64).wrapping_mul(0x27D4_EB2F_1656_67C5);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    h
}

/// 3-D gradient (Perlin-style) noise in about [-1, 1]; each `octave` uses a
/// different lattice offset so octaves don't line up.
pub fn gradient_noise(p: DVec3, octave: u32) -> f64 {
    let off = octave as f64 * 17.31;
    let (x, y, z) = (p.x + off, p.y - off * 0.7, p.z + off * 0.37);
    let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = (xf as i64, yf as i64, zf as i64);
    let (fx, fy, fz) = (x - xf, y - yf, z - zf);
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(fx), fade(fy), fade(fz));
    let grad = |i: i64, j: i64, k: i64, dx: f64, dy: f64, dz: f64| {
        let h = hash3(i, j, k, octave);
        // 12 edge directions of a cube
        match h % 12 {
            0 => dx + dy,
            1 => -dx + dy,
            2 => dx - dy,
            3 => -dx - dy,
            4 => dx + dz,
            5 => -dx + dz,
            6 => dx - dz,
            7 => -dx - dz,
            8 => dy + dz,
            9 => -dy + dz,
            10 => dy - dz,
            _ => -dy - dz,
        }
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let c000 = grad(xi, yi, zi, fx, fy, fz);
    let c100 = grad(xi + 1, yi, zi, fx - 1.0, fy, fz);
    let c010 = grad(xi, yi + 1, zi, fx, fy - 1.0, fz);
    let c110 = grad(xi + 1, yi + 1, zi, fx - 1.0, fy - 1.0, fz);
    let c001 = grad(xi, yi, zi + 1, fx, fy, fz - 1.0);
    let c101 = grad(xi + 1, yi, zi + 1, fx - 1.0, fy, fz - 1.0);
    let c011 = grad(xi, yi + 1, zi + 1, fx, fy - 1.0, fz - 1.0);
    let c111 = grad(xi + 1, yi + 1, zi + 1, fx - 1.0, fy - 1.0, fz - 1.0);
    let a = lerp(lerp(c000, c100, u), lerp(c010, c110, u), v);
    let b = lerp(lerp(c001, c101, u), lerp(c011, c111, u), v);
    lerp(a, b, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_interpolation() {
        let m = HeightMap::from_fn(360, 180, |lat, lon| 1000.0 * lat.sin() + 100.0 * lon.cos());
        let h = m.sample(0.3, 1.0);
        let exact = 1000.0 * 0.3f64.sin() + 100.0 * 1.0f64.cos();
        assert!((h - exact).abs() < 1.0, "{h} vs {exact}");
        // wraps across the antimeridian / 0° seam
        let a = m.sample(0.0, -1e-4);
        let b = m.sample(0.0, TAU - 1e-4);
        assert!((a - b).abs() < 1e-9);

        let mut bytes = b"HMAP1".to_vec();
        bytes.extend((m.width as u32).to_le_bytes());
        bytes.extend((m.height as u32).to_le_bytes());
        bytes.extend((m.scale as f32).to_le_bytes());
        bytes.extend((m.offset as f32).to_le_bytes());
        for v in &m.data {
            bytes.extend(v.to_le_bytes());
        }
        let m2 = HeightMap::from_bytes(&bytes).unwrap();
        assert!((m2.sample(0.3, 1.0) - h).abs() < 0.01);
    }

    #[test]
    fn height_tiles_round_trip() {
        let v: Vec<i16> = (0..TILE * TILE).map(|i| ((i * 7919) % 20000) as i16 - 9000).collect();
        assert_eq!(decode_height_tile(&encode_height_tile(&v)).unwrap(), v);
    }

    #[test]
    fn terrain_is_continuous_and_bounded() {
        let m = HeightMap::from_fn(512, 256, |lat, lon| 3000.0 * (3.0 * lat).sin() * (2.0 * lon).cos());
        let t = Terrain::from_grid(m, 1.0e6, false);
        let d = |lat: f64, lon: f64| DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
        let mut prev = t.sample_dir(d(0.2, 0.5));
        for k in 1..2000 {
            let lon = 0.5 + k as f64 * 2e-7; // 0.2 m steps
            let h = t.sample_dir(d(0.2, lon));
            assert!((h - prev).abs() < 0.5, "jump {} at step {k}", h - prev);
            assert!(h < t.max_height && h > t.min_height);
            prev = h;
        }
        // coarse LOD stays close to the full-resolution surface
        let full = t.sample_dir(d(0.3, 1.0));
        let coarse = t.sample_lod(d(0.3, 1.0), 5_000.0).height;
        assert!((full - coarse).abs() < 400.0, "{full} vs {coarse}");
    }

    #[test]
    fn ocean_codes() {
        assert_eq!(decode_code(OCEAN_CODE - 50), (0.0, 50.0));
        let (h, d) = decode_code(-28); // Caspian surface: land, below sea level
        assert_eq!(h, -28.0);
        assert!(d < 0.0);
    }
}
