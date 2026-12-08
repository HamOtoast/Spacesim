//! Graphics quality settings: presets picked from the settings panel (gear
//! button / G key) or `VIEWER_GFX=low|medium|high|ultra`, saved next to the
//! working directory in `graphics.cfg`.

use std::sync::RwLock;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gfx {
    /// Preset index into [`PRESETS`] (or the last one picked).
    pub preset: usize,
    /// Clouds are marched every `cloud_k`-th pixel in x and y (1 = full res).
    pub cloud_k: u32,
    /// Multiplier on the cloud march's step count.
    pub cloud_steps: f32,
    /// Ground scatter (grass, shrubs, trees, rocks): 0 = off, 1 = normal, >1 farther.
    pub scatter: f32,
    /// Terrain mesh: a patch splits when its vertices are this many pixels apart.
    pub terrain_px: f64,
}

pub const NAMES: [&str; 4] = ["Low", "Medium", "High", "Ultra"];

pub const PRESETS: [Gfx; 4] = [
    Gfx { preset: 0, cloud_k: 4, cloud_steps: 0.5, scatter: 0.0, terrain_px: 14.0 },
    Gfx { preset: 1, cloud_k: 2, cloud_steps: 0.75, scatter: 0.6, terrain_px: 10.0 },
    Gfx { preset: 2, cloud_k: 2, cloud_steps: 1.0, scatter: 1.0, terrain_px: 7.0 },
    Gfx { preset: 3, cloud_k: 1, cloud_steps: 1.5, scatter: 1.5, terrain_px: 5.0 },
];

static CURRENT: RwLock<Gfx> = RwLock::new(PRESETS[2]);

const FILE: &str = "graphics.cfg";

/// The settings in force.
pub fn get() -> Gfx {
    *CURRENT.read().unwrap()
}

pub fn set_preset(i: usize) {
    let g = PRESETS[i.min(PRESETS.len() - 1)];
    *CURRENT.write().unwrap() = g;
    let _ = std::fs::write(FILE, NAMES[g.preset].to_lowercase());
}

fn parse(s: &str) -> Option<usize> {
    NAMES.iter().position(|n| n.eq_ignore_ascii_case(s.trim()))
}

/// Startup: `VIEWER_GFX`, else the saved choice, else High. `VIEWER_CLOUD_RES`
/// still overrides the cloud resolution.
pub fn init() {
    let i = std::env::var("VIEWER_GFX").ok().and_then(|v| parse(&v)).or_else(|| std::fs::read_to_string(FILE).ok().and_then(|v| parse(&v))).unwrap_or(2);
    let mut g = PRESETS[i];
    if let Some(res) = std::env::var("VIEWER_CLOUD_RES").ok().and_then(|v| v.parse::<f32>().ok()) {
        g.cloud_k = (1.0 / res.clamp(0.25, 1.0)).round().clamp(1.0, 4.0) as u32;
    }
    *CURRENT.write().unwrap() = g;
}
