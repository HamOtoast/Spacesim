//! Loading real planetary textures and turning elevation data into normal maps.

use macroquad::prelude::*;
use space_physics::system::CelestialBody;
use space_physics::terrain::Terrain;
use std::path::{Path, PathBuf};

/// Visual exaggeration of slopes for lighting only (geometry stays real).
pub const RELIEF_SHADING: f64 = 3.0;

/// Find the `assets/` folder: $SPACESIM_ASSETS, or walk up from the working
/// directory and from the executable.
pub fn asset_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SPACESIM_ASSETS") {
        return Some(PathBuf::from(p));
    }
    let mut starts = vec![std::env::current_dir().ok()];
    starts.push(std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)));
    for start in starts.into_iter().flatten() {
        let mut d: Option<&Path> = Some(&start);
        while let Some(dir) = d {
            let cand = dir.join("assets");
            if cand.join("earth.hmap").exists() || cand.join("earth_color.jpg").exists() || cand.join("earth/pyramid.txt").exists() {
                return Some(cand);
            }
            d = dir.parent();
        }
    }
    None
}

pub fn load_image_texture(path: &Path) -> Option<Texture2D> {
    let bytes = std::fs::read(path).ok()?;
    let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    let tex = Texture2D::from_rgba8(w as u16, h as u16, &img.into_raw());
    tex.set_filter(FilterMode::Linear);
    Some(tex)
}

pub fn solid(r: f32, g: f32, b: f32) -> Texture2D {
    let tex = Texture2D::from_rgba8(1, 1, &[(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]);
    tex.set_filter(FilterMode::Nearest);
    tex
}

/// Simple banded / mottled texture for bodies without imagery.
pub fn procedural(body: &CelestialBody, seed: u32) -> Texture2D {
    let (w, h) = (256u16, 128u16);
    let mut px = Vec::with_capacity(w as usize * h as usize * 4);
    let hash = |x: u32, y: u32| {
        let mut v = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0x9e37_79b9);
        v ^= v >> 13;
        v = v.wrapping_mul(0x5bd1_e995);
        v ^= v >> 15;
        (v & 0xffff) as f32 / 65535.0
    };
    for j in 0..h as u32 {
        for i in 0..w as u32 {
            let coarse = hash(i / 16, j / 16) * 0.5 + hash(i / 4, j / 4) * 0.3 + hash(i, j) * 0.2;
            let k = 0.78 + 0.35 * coarse;
            for c in body.color {
                px.push(((c * k).clamp(0.0, 1.0) * 255.0) as u8);
            }
            px.push(255);
        }
    }
    let tex = Texture2D::from_rgba8(w, h, &px);
    tex.set_filter(FilterMode::Linear);
    tex
}

/// Normal map for the far-away (scaled-space) sphere: R = east slope,
/// G = north slope, mapped from [-2, 2] to [0, 255]. 1024 × 512.
pub fn normal_map(t: &Terrain, radius: f64) -> Option<Texture2D> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let (w, h) = (1024usize, 512usize);
    let d_north = radius * PI / h as f64;
    let mut heights = vec![0.0f64; w * h];
    for j in 0..h {
        let lat = FRAC_PI_2 - (j as f64 + 0.5) / h as f64 * PI;
        for i in 0..w {
            let lon = (i as f64 + 0.5) / w as f64 * TAU;
            let d = space_physics::DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
            heights[j * w + i] = t.sample_lod(d, d_north).height;
        }
    }
    let texel = |i: usize, j: usize| heights[j * w + i];
    let mut px = vec![0u8; w * h * 4];
    for j in 0..h {
        let lat = FRAC_PI_2 - (j as f64 + 0.5) / h as f64 * PI;
        let d_east = (radius * lat.cos() * TAU / w as f64).max(d_north * 0.05);
        let (jn, js) = (j.saturating_sub(1), (j + 1).min(h - 1));
        for i in 0..w {
            let (ie, iw) = ((i + 1) % w, (i + w - 1) % w);
            let se = (texel(ie, j) - texel(iw, j)) / (2.0 * d_east);
            let sn = (texel(i, jn) - texel(i, js)) / ((js - jn).max(1) as f64 * d_north);
            let enc = |s: f64| ((s * RELIEF_SHADING / 4.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let o = (j * w + i) * 4;
            px[o] = enc(se);
            px[o + 1] = enc(sn);
            px[o + 2] = 128;
            px[o + 3] = 255;
        }
    }
    let tex = Texture2D::from_rgba8(w as u16, h as u16, &px);
    tex.set_filter(FilterMode::Linear);
    Some(tex)
}
