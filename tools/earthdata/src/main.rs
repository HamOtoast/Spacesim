//! One-time builder for the Earth data pyramid in `assets/earth/`.
//!
//! Default (fast, ~10 s): elevation from AWS Terrain Tiles (zoom 5, resampled to
//! a 2' ≈ 3.7 km grid) and imagery from Sentinel-2 cloudless at 3.7 km per pixel.
//!
//! `--full` (~1 hour, ~1 GB):
//! * elevation: NOAA ETOPO 2022 (30 arc-seconds ≈ 0.93 km), via NOAA CoastWatch
//!   ERDDAP. Open ocean is found by flood fill from the deep sea, the big lakes
//!   whose beds are in the data get flat water surfaces, and dry land below
//!   sea level (Dead Sea shore, Caspian depression, Death Valley) stays land.
//! * imagery: Sentinel-2 cloudless 2016 by EOX (CC BY 4.0), 463 m per pixel
//!   (86400 × 43200 for the whole globe). Tiles over deep ocean are skipped:
//!   the renderer draws open water itself.
//!
//! Usage (from the repository root):
//!     cargo run --release -p earthdata
//! Options: --full  --out DIR (default assets/earth)  --cache DIR (default
//! target/earth_cache)  --jobs N (default 8). Re-running resumes: finished
//! downloads are cached. --full needs ~3 GB of RAM, ~2 GB of cache disk, and
//! writes ~0.8 GB of tiles.

use image::{imageops, ImageBuffer, Rgb, RgbImage};
use space_physics::terrain::{
    color_tile_path, encode_height_tile, height_tile_path, decode_height_tile, Pyramid, PyramidInfo, OCEAN_CODE, TILE,
};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ETOPO: &str = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.dods";
const S2: &str = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless/default/WGS84";
const USER_AGENT: &str = "spacesim-earthdata/0.1 (one-time asset build)";

const TERRARIUM: &str = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";

/// Resolution of a build. Pyramid level L is 2·2^L × 2^L tiles of 675 px.
/// Imagery level `c_level` comes from WMTS zoom `c_level + 2`
/// (4 × 4 source tiles of 256 px per pyramid tile).
struct Res {
    quality: &'static str,
    /// Elevation grid = pyramid level `h_level` (h_w × h_h).
    h_level: u32,
    h_w: usize,
    h_h: usize,
    c_level: u32,
    z: u32,
    /// Elevation source: None = ETOPO 2022 30" via ERDDAP (only for h_level 5),
    /// Some(z) = AWS Terrain Tiles (Terrarium, Web Mercator) at zoom z.
    terrarium: Option<u32>,
}

impl Res {
    fn new(quality: &'static str) -> Self {
        let (h_level, c_level, terrarium) = match quality {
            // 0.93 km elevation, 463 m imagery: ~1 hour, ~1 GB
            "full" => (5, 6, None),
            // 3.7 km elevation and imagery: ~10 s, ~75 MB download
            _ => (3, 3, Some(5)),
        };
        let h_w = (2 * TILE) << h_level;
        Res { quality, h_level, h_w, h_h: h_w / 2, c_level, z: c_level + 2, terrarium }
    }
}

static RES: std::sync::OnceLock<Res> = std::sync::OnceLock::new();
fn res() -> &'static Res {
    RES.get().expect("resolution chosen")
}
/// Fill for skipped deep-ocean imagery (s2cloudless open-ocean colour).
const DEEP: [u8; 3] = [17, 31, 57];
/// Imagery is only needed where the sea is shallower than this [m].
const DEEP_SKIP: i32 = 160;

/// Lakes whose beds are in ETOPO: (name, seed lat, seed lon, water surface [m],
/// bounding box lat min, lat max, lon min, lon max). The fill stays inside the
/// box: outflow rivers run below the lake surface and would leak to the sea.
const LAKES: &[(&str, f64, f64, f64, [f64; 4])] = &[
    ("Caspian Sea", 42.0, 50.5, -28.0, [36.5, 47.2, 46.5, 55.2]),
    ("Dead Sea", 31.55, 35.48, -430.0, [31.0, 31.8, 35.3, 35.65]),
    ("Baikal", 53.5, 108.0, 456.0, [51.4, 55.9, 103.6, 110.0]),
    ("Superior", 47.7, -87.5, 183.0, [46.4, 49.1, -92.3, -84.45]),
    ("Michigan", 44.0, -87.0, 176.0, [41.6, 46.2, -88.1, -84.75]),
    ("Huron", 44.8, -82.4, 176.0, [43.0, 46.4, -84.75, -79.6]),
    ("Erie", 42.2, -81.2, 174.0, [41.3, 42.95, -83.5, -78.8]),
    ("Ontario", 43.65, -77.8, 75.0, [43.15, 44.3, -79.9, -76.0]),
    ("Tanganyika", -6.5, 29.8, 773.0, [-8.9, -3.3, 29.0, 31.3]),
    ("Malawi", -12.0, 34.6, 468.0, [-14.5, -9.4, 33.8, 35.4]),
    ("Victoria", -1.0, 33.0, 1134.0, [-3.1, 0.6, 31.5, 34.9]),
    ("Ladoga", 60.8, 31.5, 5.0, [59.9, 61.8, 29.4, 33.0]),
    ("Onega", 61.7, 35.4, 33.0, [60.8, 62.9, 34.2, 36.5]),
    ("Titicaca", -15.8, -69.4, 3812.0, [-16.6, -15.2, -70.1, -68.6]),
    ("Issyk-Kul", 42.45, 77.3, 1607.0, [42.1, 42.9, 76.1, 78.5]),
    ("Great Bear", 66.0, -121.0, 156.0, [64.8, 67.1, -126.0, -117.5]),
    ("Great Slave", 61.6, -114.0, 156.0, [60.8, 62.9, -117.5, -108.8]),
    ("Winnipeg", 52.5, -97.8, 217.0, [50.3, 53.9, -99.3, -96.2]),
    ("Vanern", 58.9, 13.2, 44.0, [58.3, 59.5, 12.3, 14.2]),
    ("Balkhash", 46.5, 75.0, 341.0, [44.9, 47.2, 73.4, 79.3]),
    ("Van", 38.6, 42.9, 1640.0, [38.2, 39.0, 42.2, 43.7]),
    ("Tahoe", 39.1, -120.04, 1897.0, [38.9, 39.3, -120.2, -119.9]),
    ("Crater Lake", 42.94, -122.1, 1883.0, [42.9, 43.0, -122.2, -122.0]),
    ("Geneva", 46.45, 6.55, 372.0, [46.2, 46.55, 6.1, 6.95]),
    ("Garda", 45.65, 10.68, 65.0, [45.4, 46.0, 10.5, 10.9]),
    ("Nicaragua", 11.6, -85.4, 32.0, [10.9, 12.3, -86.0, -84.6]),
];

/// Seas that must count as ocean even if a narrow strait doesn't resolve at 1 km.
const SEAS: &[(&str, f64, f64)] = &[
    ("Black Sea", 43.0, 34.0),
    ("Sea of Azov", 46.0, 36.5),
    ("Baltic Sea", 58.0, 20.0),
    ("Gulf of Bothnia", 62.5, 20.0),
    ("Red Sea", 20.0, 38.5),
    ("Persian Gulf", 27.0, 51.0),
    ("Mediterranean", 35.0, 18.0),
    ("Sea of Marmara", 40.75, 28.0),
    ("Hudson Bay", 60.0, -85.0),
    ("White Sea", 65.5, 37.0),
    ("Gulf of California", 28.0, -112.0),
];

struct Args {
    out: PathBuf,
    cache: PathBuf,
    jobs: usize,
    elevation_only: bool,
    full: bool,
}

fn args() -> Args {
    let mut a = Args { out: PathBuf::from("assets/earth"), cache: PathBuf::from("target/earth_cache"), jobs: 8, elevation_only: false, full: false };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let val = v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--out" => a.out = val.into(),
            "--cache" => a.cache = val.into(),
            "--jobs" => a.jobs = val.parse().unwrap_or(8).clamp(1, 32),
            "--full" => {
                a.full = true;
                i += 1;
                continue;
            }
            "--elevation-only" => {
                a.elevation_only = true;
                i += 1;
                continue;
            }
            "-h" | "--help" => {
                println!("cargo run --release -p earthdata [-- --full --out assets/earth --cache target/earth_cache --jobs 8 --elevation-only]");
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    a
}

/// One HTTP client for the whole run: connections are reused, and HTTP/2
/// servers get all requests multiplexed over one connection.
fn agent() -> Agent {
    static AGENT: std::sync::OnceLock<Agent> = std::sync::OnceLock::new();
    AGENT
        .get_or_init(|| {
            Agent::builder()
                .user_agent(USER_AGENT)
                .connect_timeout(Duration::from_secs(30))
                .timeout(Duration::from_secs(300))
                .pool_max_idle_per_host(NET_JOBS)
                .build()
                .expect("HTTP client")
        })
        .clone()
}
type Agent = reqwest::blocking::Client;

/// Parallel downloads: AWS (a CDN) takes many; EOX refuses (HTTP 403) more
/// when too many requests are in flight (32 is safe).
const NET_JOBS: usize = 64;
const EOX_JOBS: usize = 32;

/// GET with retries. Ok(None) = 404 (no such tile).
fn get(agent: &Agent, url: &str) -> Result<Option<Vec<u8>>, String> {
    let mut last = String::new();
    for attempt in 0..5 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(250 << attempt));
        }
        match agent.get(url).send() {
            Ok(r) if r.status() == reqwest::StatusCode::NOT_FOUND => return Ok(None),
            Ok(r) if r.status().is_success() => match r.bytes() {
                Ok(b) => return Ok(Some(b.to_vec())),
                Err(e) => last = e.to_string(),
            },
            Ok(r) => last = format!("HTTP {}", r.status()),
            Err(e) => last = e.to_string(),
        }
    }
    Err(format!("{url}: {last}"))
}

/// Run `f` over `items` on `jobs` threads, printing progress.
fn parallel<T: Send + 'static>(label: &str, items: Vec<T>, jobs: usize, f: impl Fn(T) -> Result<(), String> + Send + Sync + 'static) {
    let total = items.len();
    let queue = Arc::new(Mutex::new(VecDeque::from(items)));
    let done = Arc::new(AtomicUsize::new(0));
    let failed = Arc::new(Mutex::new(Vec::<String>::new()));
    let f = Arc::new(f);
    let start = Instant::now();
    let handles: Vec<_> = (0..jobs)
        .map(|_| {
            let (queue, done, failed, f) = (queue.clone(), done.clone(), failed.clone(), f.clone());
            std::thread::spawn(move || {
                loop {
                    let item = queue.lock().unwrap().pop_front();
                    let Some(item) = item else { break };
                    if let Err(e) = f(item) {
                        failed.lock().unwrap().push(e);
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();
    let (mut last, mut shown) = (0, Instant::now());
    while handles.iter().any(|h| !h.is_finished()) {
        std::thread::sleep(Duration::from_millis(20));
        let d = done.load(Ordering::Relaxed);
        if d != last && (shown.elapsed() > Duration::from_millis(1000) || d == total) {
            shown = Instant::now();
            let el = start.elapsed().as_secs_f64();
            let eta = if d > 0 { el / d as f64 * (total - d) as f64 } else { 0.0 };
            println!("  {label}: {d}/{total}  ({:.0} s elapsed, ~{:.0} s left)", el, eta);
            last = d;
        }
    }
    for h in handles {
        h.join().unwrap();
    }
    let failed = failed.lock().unwrap();
    if !failed.is_empty() {
        for e in failed.iter().take(10) {
            eprintln!("  !! {e}");
        }
        eprintln!("{} {label} items failed; run again to retry (finished items are cached)", failed.len());
        std::process::exit(1);
    }
}

// ----------------------------------------------------------------- elevation

/// Parse an ERDDAP `.dods` response holding one Float32 grid.
fn parse_dods(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let marker = b"\nData:\n";
    let at = bytes.windows(marker.len()).position(|w| w == marker).ok_or("no Data: section")? + marker.len();
    let n = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let body = &bytes[at + 8..];
    if body.len() < n * 4 {
        return Err("short DODS response".into());
    }
    Ok(body[..n * 4].chunks_exact(4).map(|c| f32::from_be_bytes(c.try_into().unwrap())).collect())
}

/// One level-5 elevation tile, pixel-centred, uncoded metres (cached).
fn etopo_tile(agent: &Agent, cache: &Path, tx: usize, ty: usize) -> Result<Vec<i16>, String> {
    let path = cache.join("etopo").join(format!("{ty}_{tx}.bin"));
    if let Some(v) = std::fs::read(&path).ok().and_then(|b| decode_height_tile(&b)) {
        return Ok(v);
    }
    // The 15" grid has samples at lat −90 + (k + ½)/240, lon −180 + (m + ½)/240
    // (k counts from the south). Taking every 2nd one (k = 43198 − 2J,
    // m = 2I) puts sample (I, J) of the 30" grid at pixel position
    // (I + ¼, J + ¾); we resample it to pixel centres below. Rows J0−1 … J0+674.
    let j_lo = (ty * TILE).saturating_sub(1);
    let j_hi = ty * TILE + TILE - 1;
    let i_lo = tx * TILE;
    let i_hi = (tx * TILE + TILE).min(res().h_w - 1);
    let (k_lo, k_hi) = (43_198 - 2 * j_hi, 43_198 - 2 * j_lo);
    let (m_lo, m_hi) = (2 * i_lo, 2 * i_hi);
    let url = format!("{ETOPO}?z%5B{k_lo}:2:{k_hi}%5D%5B{m_lo}:2:{m_hi}%5D");
    let bytes = get(agent, &url)?.ok_or_else(|| format!("{url}: 404"))?;
    let vals = parse_dods(&bytes).map_err(|e| format!("{url}: {e}"))?;
    let (rows, cols) = (j_hi - j_lo + 1, i_hi - i_lo + 1);
    if vals.len() != rows * cols {
        return Err(format!("{url}: got {} values, expected {}", vals.len(), rows * cols));
    }
    // vals rows run south → north; g(J, I) with J, I global
    let g = |j: usize, i: usize| -> f64 {
        let j = j.clamp(j_lo, j_hi);
        let i = i.clamp(i_lo, i_hi);
        vals[(j_hi - j) * cols + (i - i_lo)] as f64
    };
    let mut out = vec![0i16; TILE * TILE];
    for y in 0..TILE {
        let jg = ty * TILE + y;
        for x in 0..TILE {
            let ig = tx * TILE + x;
            let top = g(jg.saturating_sub(1), ig) * 0.75 + g(jg.saturating_sub(1), ig + 1) * 0.25;
            let bot = g(jg, ig) * 0.75 + g(jg, ig + 1) * 0.25;
            let v = if jg == 0 { bot } else { top * 0.25 + bot * 0.75 };
            out[y * TILE + x] = v.round().clamp(-32000.0, 32000.0) as i16;
        }
    }
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&path, encode_height_tile(&out)).map_err(|e| e.to_string())?;
    Ok(out)
}

fn pixel_of(lat: f64, lon: f64) -> (usize, usize) {
    let x = ((lon + 180.0) / 360.0 * res().h_w as f64).floor() as i64;
    let y = ((90.0 - lat) / 180.0 * res().h_h as f64).floor() as i64;
    (x.rem_euclid(res().h_w as i64) as usize, y.clamp(0, res().h_h as i64 - 1) as usize)
}

struct Bits(Vec<u64>);
impl Bits {
    fn new(n: usize) -> Self {
        Self(vec![0; n.div_ceil(64)])
    }
    #[inline]
    fn get(&self, i: usize) -> bool {
        self.0[i >> 6] >> (i & 63) & 1 == 1
    }
    #[inline]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }
}

/// 4-connected scanline flood fill (wrapping east–west) over cells where
/// `inside(index)` holds and that aren't marked yet. Returns cells filled.
fn flood(seed: (usize, usize), mark: &mut Bits, inside: &dyn Fn(usize) -> bool, on_fill: &mut dyn FnMut(usize)) -> usize {
    let idx = |x: usize, y: usize| y * res().h_w + x;
    if mark.get(idx(seed.0, seed.1)) || !inside(idx(seed.0, seed.1)) {
        return 0;
    }
    let mut count = 0;
    let mut stack = vec![seed];
    while let Some((x, y)) = stack.pop() {
        let row = y * res().h_w;
        if mark.get(row + x) || !inside(row + x) {
            continue;
        }
        // extend west and east (with wrap, bounded to one full row)
        let mut west = x;
        let mut n = 1;
        loop {
            let w = (west + res().h_w - 1) % res().h_w;
            if n >= res().h_w || mark.get(row + w) || !inside(row + w) {
                break;
            }
            west = w;
            n += 1;
        }
        let mut len = 0;
        let mut cx = west;
        while len < res().h_w && !mark.get(row + cx) && inside(row + cx) {
            mark.set(row + cx);
            on_fill(row + cx);
            count += 1;
            len += 1;
            cx = (cx + 1) % res().h_w;
        }
        // queue the start of each run in the rows above and below
        for ny in [y.wrapping_sub(1), y + 1] {
            if ny >= res().h_h {
                continue;
            }
            let nrow = ny * res().h_w;
            let mut in_run = false;
            for k in 0..len {
                let xx = (west + k) % res().h_w;
                let ok = !mark.get(nrow + xx) && inside(nrow + xx);
                if ok && !in_run {
                    stack.push((xx, ny));
                }
                in_run = ok;
            }
        }
    }
    count
}

/// The global elevation grid (h_w × h_h, metres, row 0 = north) from ETOPO.
fn etopo_grid(a: &Args) -> Vec<i16> {
    println!("1/3 Elevation: ETOPO 2022, 30\" (64 x 32 tiles of {TILE}^2)");
    let tiles: Vec<(usize, usize)> = (0..32).flat_map(|ty| (0..64).map(move |tx| (tx, ty))).collect();
    let cache = a.cache.clone();
    parallel("ETOPO tiles", tiles, a.jobs.min(4), move |(tx, ty)| etopo_tile(&agent(), &cache, tx, ty).map(|_| ()));

    println!("  assembling the global grid ({} x {})", res().h_w, res().h_h);
    let mut grid = vec![0i16; res().h_w * res().h_h];
    let ag = agent();
    for ty in 0..32 {
        for tx in 0..64 {
            let t = etopo_tile(&ag, &a.cache, tx, ty).expect("cached tile");
            for y in 0..TILE {
                let dst = (ty * TILE + y) * res().h_w + tx * TILE;
                grid[dst..dst + TILE].copy_from_slice(&t[y * TILE..(y + 1) * TILE]);
            }
        }
    }
    grid
}

/// One Terrarium tile (256 × 256, metres), cached.
fn terrarium_tile(cache: &Path, z: u32, x: u32, y: u32) -> Result<Vec<i16>, String> {
    let path = cache.join("terrarium").join(format!("{z}")).join(format!("{x}_{y}.png"));
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(_) => {
            let url = format!("{TERRARIUM}/{z}/{x}/{y}.png");
            let b = get(&agent(), &url)?.ok_or_else(|| format!("{url}: 404"))?;
            std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, &b).map_err(|e| e.to_string())?;
            std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
            b
        }
    };
    let img = image::load_from_memory(&bytes).map_err(|e| format!("{}: {e}", path.display()))?.to_rgb8();
    if img.dimensions() != (256, 256) {
        return Err(format!("{}: unexpected size", path.display()));
    }
    // terrarium: height = R·256 + G + B/256 − 32768
    Ok(img.pixels().map(|p| (p[0] as f64 * 256.0 + p[1] as f64 + p[2] as f64 / 256.0 - 32768.0).round() as i16).collect())
}

/// The global elevation grid from AWS Terrain Tiles (Web Mercator) at zoom `z`,
/// resampled bilinearly onto the equirectangular grid. Beyond ±85.05° the
/// nearest Mercator row is used.
fn terrarium_grid(a: &Args, z: u32) -> Vec<i16> {
    let n = 1u32 << z;
    println!("1/3 Elevation: AWS Terrain Tiles, zoom {z} ({} tiles) -> {} x {} grid", n * n, res().h_w, res().h_h);
    let items: Vec<(u32, u32)> = (0..n).flat_map(|y| (0..n).map(move |x| (x, y))).collect();
    let merc = Arc::new(Mutex::new(vec![0i16; (n as usize * 256).pow(2)]));
    let (m, cache) = (merc.clone(), a.cache.clone());
    let side = n as usize * 256;
    parallel("terrain tiles", items, NET_JOBS, move |(x, y)| {
        let t = terrarium_tile(&cache, z, x, y)?;
        let mut m = m.lock().unwrap();
        for r in 0..256 {
            let dst = (y as usize * 256 + r) * side + x as usize * 256;
            m[dst..dst + 256].copy_from_slice(&t[r * 256..(r + 1) * 256]);
        }
        Ok(())
    });
    let merc = Arc::try_unwrap(merc).unwrap().into_inner().unwrap();
    let (w, h) = (res().h_w, res().h_h);
    let mut grid = vec![0i16; w * h];
    let max_lat = (std::f64::consts::PI).sinh().atan();
    for (y, row) in grid.chunks_mut(w).enumerate() {
        let lat = (90.0 - (y as f64 + 0.5) * 180.0 / h as f64).to_radians().clamp(-max_lat, max_lat);
        let my = ((1.0 - (lat.tan() + 1.0 / lat.cos()).ln() / std::f64::consts::PI) * 0.5 * side as f64 - 0.5).clamp(0.0, side as f64 - 1.0);
        let (y0, fy) = (my.floor() as usize, my.fract());
        let y1 = (y0 + 1).min(side - 1);
        for (x, v) in row.iter_mut().enumerate() {
            let mx = (x as f64 + 0.5) / w as f64 * side as f64 - 0.5;
            let x0 = mx.floor().rem_euclid(side as f64) as usize;
            let x1 = (x0 + 1) % side;
            let fx = mx - mx.floor();
            let s = |xx: usize, yy: usize| merc[yy * side + xx] as f64;
            let top = s(x0, y0) * (1.0 - fx) + s(x1, y0) * fx;
            let bot = s(x0, y1) * (1.0 - fx) + s(x1, y1) * fx;
            *v = (top * (1.0 - fy) + bot * fy).round() as i16;
        }
    }
    grid
}

fn build_elevation(a: &Args) -> PyramidInfo {
    let mut grid = match res().terrarium {
        Some(z) => terrarium_grid(a, z),
        None => etopo_grid(a),
    };

    // lakes: flat water surfaces over their beds
    let mut lake = Bits::new(res().h_w * res().h_h);
    for &(name, lat, lon, level, bb) in LAKES {
        let seed = pixel_of(lat, lon);
        let (x0, y1) = pixel_of(bb[0], bb[2]);
        let (x1, y0) = pixel_of(bb[1], bb[3]);
        let mut cells = Vec::new();
        let g = &grid;
        let inside = |i: usize| {
            let (x, y) = (i % res().h_w, i / res().h_w);
            x >= x0 && x <= x1 && y >= y0 && y <= y1 && (g[i] as f64) < level
        };
        flood(seed, &mut lake, &inside, &mut |i| cells.push(i));
        println!("  lake {name:<12} surface {level:>6.0} m: {} cells", cells.len());
        for i in cells {
            grid[i] = level as i16;
        }
    }

    // open ocean: everything below sea level connected to the deep sea
    let mut ocean = Bits::new(res().h_w * res().h_h);
    {
        let g = &grid;
        let lk = &lake;
        let inside = |i: usize| g[i] < 0 && !lk.get(i);
        let mut total = 0usize;
        for &(name, lat, lon) in SEAS {
            let n = flood(pixel_of(lat, lon), &mut ocean, &inside, &mut |_| {});
            if n > 0 {
                println!("  sea  {name:<16} filled from its own seed: {n} cells");
            }
            total += n;
        }
        for i in 0..g.len() {
            if g[i] < -1500 && !ocean.get(i) {
                total += flood((i % res().h_w, i / res().h_w), &mut ocean, &inside, &mut |_| {});
            }
        }
        println!("  open ocean: {:.1}% of cells", 100.0 * total as f64 / g.len() as f64);
    }

    // encode: ocean → OCEAN_CODE − depth; land ≥ −999 m
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, v) in grid.iter_mut().enumerate() {
        if ocean.get(i) {
            // only the shallows matter (water colour, coastline): capping the
            // depth makes open-ocean tiles compress to almost nothing
            let depth = (-(*v as i32)).clamp(0, 400);
            *v = (OCEAN_CODE as i32 - depth).max(i16::MIN as i32) as i16;
            lo = lo.min(0.0);
        } else {
            *v = (*v).max(OCEAN_CODE + 1);
            lo = lo.min(*v as f64);
            hi = hi.max(*v as f64);
        }
    }
    drop(ocean);
    drop(lake);

    println!("  writing elevation levels {} .. 0", res().h_level);
    let mut level_grid = grid;
    let (mut w, mut h) = (res().h_w, res().h_h);
    for level in (0..=res().h_level).rev() {
        let (tx_n, ty_n) = (Pyramid::tiles_x(level) as usize, Pyramid::tiles_y(level) as usize);
        assert_eq!((tx_n * TILE, ty_n * TILE), (w, h));
        // compress the tiles on all cores
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..a.jobs {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= tx_n * ty_n {
                        break;
                    }
                    let (tx, ty) = (i % tx_n, i / tx_n);
                    let mut t = vec![0i16; TILE * TILE];
                    for y in 0..TILE {
                        let src = (ty * TILE + y) * w + tx * TILE;
                        t[y * TILE..(y + 1) * TILE].copy_from_slice(&level_grid[src..src + TILE]);
                    }
                    let p = height_tile_path(&a.out, level, tx as u32, ty as u32);
                    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                    std::fs::write(p, encode_height_tile(&t)).unwrap();
                });
            }
        });
        if level == 0 {
            break;
        }
        // 2×2 reduce: majority ocean → ocean (mean depth), else mean land height
        let (nw, nh) = (w / 2, h / 2);
        let mut next = vec![0i16; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                let c = [
                    level_grid[(2 * y) * w + 2 * x],
                    level_grid[(2 * y) * w + 2 * x + 1],
                    level_grid[(2 * y + 1) * w + 2 * x],
                    level_grid[(2 * y + 1) * w + 2 * x + 1],
                ];
                let sea: Vec<i32> = c.iter().filter(|&&v| v <= OCEAN_CODE).map(|&v| v as i32).collect();
                let land: Vec<i32> = c.iter().filter(|&&v| v > OCEAN_CODE).map(|&v| v as i32).collect();
                let pick = if sea.len() >= 2 { &sea } else { &land };
                next[y * nw + x] = (pick.iter().sum::<i32>() as f64 / pick.len() as f64).round() as i16;
            }
        }
        level_grid = next;
        w = nw;
        h = nh;
    }
    PyramidInfo { height_levels: res().h_level + 1, color_levels: res().c_level + 1, min_height: lo, max_height: hi }
}

// ------------------------------------------------------------------- imagery

/// Is imagery needed for the region [x0, x1) × [y0, y1) of the elevation grid?
fn needs_imagery(l5: &[Arc<[i16]>], x0: f64, x1: f64, y0: f64, y1: f64) -> bool {
    let (xa, xb) = ((x0.floor() as i64 - 2).max(0), (x1.ceil() as i64 + 2).min(res().h_w as i64));
    let (ya, yb) = ((y0.floor() as i64 - 2).max(0), (y1.ceil() as i64 + 2).min(res().h_h as i64));
    for y in ya..yb {
        for x in xa..xb {
            let (tx, ty) = (x as usize / TILE, y as usize / TILE);
            let v = l5[ty * Pyramid::tiles_x(res().h_level) as usize + tx][(y as usize % TILE) * TILE + x as usize % TILE] as i32;
            if v > OCEAN_CODE as i32 - DEEP_SKIP {
                return true;
            }
        }
    }
    false
}

fn s2_path(cache: &Path, col: u32, row: u32) -> PathBuf {
    cache.join("s2").join(format!("{}", res().z)).join(format!("{row}_{col}.jpg"))
}

/// Download a source tile into the cache (an empty file marks "no such tile").
fn s2_fetch(cache: &Path, col: u32, row: u32) -> Result<(), String> {
    let path = s2_path(cache, col, row);
    if path.exists() {
        return Ok(());
    }
    let url = format!("{S2}/{}/{row}/{col}.jpg", res().z);
    let b = get(&agent(), &url)?.unwrap_or_default();
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &b).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

fn s2_tile(cache: &Path, col: u32, row: u32) -> Result<RgbImage, String> {
    let path = s2_path(cache, col, row);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Ok(ImageBuffer::from_pixel(256, 256, Rgb(DEEP)));
    }
    image::load_from_memory(&bytes).map(|i| i.to_rgb8()).map_err(|e| format!("{}: {e}", path.display()))
}

fn save_jpeg(img: &RgbImage, path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| e.to_string())?);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, 88).encode_image(img).map_err(|e| e.to_string())?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn build_imagery(a: &Args) {
    println!("2/3 Imagery: Sentinel-2 cloudless (EOX), {:.0} m/px, level {} = {} x {} tiles",
        40_075_000.0 / (TILE << (res().c_level + 1)) as f64,
        res().c_level,
        Pyramid::tiles_x(res().c_level),
        Pyramid::tiles_y(res().c_level)
    );
    let (hx, hy) = (Pyramid::tiles_x(res().h_level), Pyramid::tiles_y(res().h_level));
    let l5: Vec<Arc<[i16]>> = (0..hy)
        .flat_map(|ty| (0..hx).map(move |tx| (tx, ty)))
        .map(|(tx, ty)| Arc::from(decode_height_tile(&std::fs::read(height_tile_path(&a.out, res().h_level, tx, ty)).unwrap()).unwrap()))
        .collect();
    let l5 = Arc::new(l5);
    // width of one source tile in elevation-grid pixels
    let src_px = res().h_w as f64 / (2u32 << res().z) as f64;
    let mut work = Vec::new();
    let mut needed_src = 0;
    for cy in 0..Pyramid::tiles_y(res().c_level) {
        for cx in 0..Pyramid::tiles_x(res().c_level) {
            if color_tile_path(&a.out, res().c_level, cx, cy).exists() {
                continue;
            }
            let mut need = [[false; 4]; 4];
            let mut any = false;
            for (b, row) in need.iter_mut().enumerate() {
                for (k, n) in row.iter_mut().enumerate() {
                    let (col, r) = (cx * 4 + k as u32, cy * 4 + b as u32);
                    *n = needs_imagery(&l5, col as f64 * src_px, (col + 1) as f64 * src_px, r as f64 * src_px, (r + 1) as f64 * src_px);
                    any |= *n;
                    needed_src += *n as usize;
                }
            }
            if any {
                work.push((cx, cy, need));
            }
        }
    }
    println!("  {} pyramid tiles to build from {} source tiles (deep ocean skipped)", work.len(), needed_src);
    let sources: Vec<(u32, u32)> = work
        .iter()
        .flat_map(|&(cx, cy, need)| {
            (0..16u32).filter(move |i| need[*i as usize / 4][*i as usize % 4]).map(move |i| (cx * 4 + i % 4, cy * 4 + i / 4))
        })
        .collect();
    let cache = a.cache.clone();
    parallel("imagery downloads", sources, EOX_JOBS, move |(col, row)| s2_fetch(&cache, col, row));
    let (out, cache) = (a.out.clone(), a.cache.clone());
    parallel("imagery tiles", work, a.jobs, move |(cx, cy, need)| {
        let mut big: RgbImage = ImageBuffer::from_pixel(1024, 1024, Rgb(DEEP));
        for (b, row) in need.iter().enumerate() {
            for (k, &n) in row.iter().enumerate() {
                if n {
                    let t = s2_tile(&cache, cx * 4 + k as u32, cy * 4 + b as u32)?;
                    imageops::replace(&mut big, &t, k as i64 * 256, b as i64 * 256);
                }
            }
        }
        let small = imageops::resize(&big, TILE as u32, TILE as u32, imageops::FilterType::Lanczos3);
        save_jpeg(&small, &color_tile_path(&out, res().c_level, cx, cy))
    });

    println!("3/3 Imagery levels {} .. 0", res().c_level - 1);
    for level in (0..res().c_level).rev() {
        let (nx, ny) = (Pyramid::tiles_x(level), Pyramid::tiles_y(level));
        let items: Vec<(u32, u32)> = (0..ny).flat_map(|y| (0..nx).map(move |x| (x, y))).collect();
        let out = a.out.clone();
        parallel(&format!("level {level}"), items, a.jobs, move |(x, y)| {
            let mut big: RgbImage = ImageBuffer::from_pixel(2 * TILE as u32, 2 * TILE as u32, Rgb(DEEP));
            let mut any = false;
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let p = color_tile_path(&out, level + 1, 2 * x + dx, 2 * y + dy);
                if let Ok(img) = image::open(&p) {
                    imageops::replace(&mut big, &img.to_rgb8(), (dx * TILE as u32) as i64, (dy * TILE as u32) as i64);
                    any = true;
                }
            }
            if !any && level > 2 {
                return Ok(()); // all deep ocean: the renderer uses a coarser tile
            }
            let small = imageops::resize(&big, TILE as u32, TILE as u32, imageops::FilterType::Triangle);
            save_jpeg(&small, &color_tile_path(&out, level, x, y))
        });
    }
}

fn main() {
    let a = args();
    let _ = RES.set(Res::new(if a.full { "full" } else { "fast" }));
    std::fs::create_dir_all(&a.out).unwrap();
    std::fs::create_dir_all(&a.cache).unwrap();
    let t0 = Instant::now();
    // a build of another quality is replaced (a pyramid without a marker is a --full one)
    let marker = a.out.join("quality.txt");
    let had = std::fs::read_to_string(&marker).ok().map(|s| s.trim().to_string());
    let had = had.or_else(|| a.out.join("pyramid.txt").exists().then(|| "full".to_string()));
    if had.as_deref().is_some_and(|q| q != res().quality) {
        println!("replacing the {} build in {} with a {} one", had.unwrap(), a.out.display(), res().quality);
        for d in ["height", "color"] {
            let _ = std::fs::remove_dir_all(a.out.join(d));
        }
        let _ = std::fs::remove_file(a.out.join("pyramid.txt"));
    }
    std::fs::write(&marker, res().quality).unwrap();
    let info = match PyramidInfo::read(&a.out) {
        // elevation already built (pyramid.txt is written last for it)
        Ok(info) if height_tile_path(&a.out, 0, 0, 0).exists() => {
            println!("1/3 Elevation: already built");
            info
        }
        _ => {
            let info = build_elevation(&a);
            info.write(&a.out).unwrap();
            info
        }
    };
    if a.elevation_only {
        println!("elevation done in {:.0} min -> {}", t0.elapsed().as_secs_f64() / 60.0, a.out.display());
        return;
    }
    build_imagery(&a);
    info.write(&a.out).unwrap();
    let elevation = if res().terrarium.is_some() {
        "Elevation: Terrain Tiles on AWS (Mapzen/Tilezen terrarium: ETOPO1, SRTM, GMTED2010 and others,\n\
         see https://github.com/tilezen/joerd/blob/master/docs/attribution.md).\n"
    } else {
        "Elevation: NOAA NCEI ETOPO 2022 (15 arc-second, sampled to 30 arc-second), public domain.\n"
    };
    std::fs::write(
        a.out.join("SOURCES.txt"),
        format!(
            "{elevation}Imagery: Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH\n\
             (Contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0.\n"
        ),
    )
    .unwrap();
    let secs = t0.elapsed().as_secs_f64();
    println!("done in {} -> {}", if secs < 120.0 { format!("{secs:.0} s") } else { format!("{:.0} min", secs / 60.0) }, a.out.display());
}
