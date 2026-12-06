//! Real elevation data on an equirectangular grid.
//!
//! File format (`.hmap`, written by `tools/fetch_assets.py`):
//! `b"HMAP1"`, u32 width, u32 height, f32 scale, f32 offset, then
//! width·height little-endian i16. Height [m] = i16·scale + offset, relative
//! to the body's reference radius. Row 0 touches the north pole, column 0
//! starts at 0° E; samples are pixel-centred.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::io;
use std::path::Path;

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
    pub fn sample_dir(&self, dir: crate::math::DVec3) -> f64 {
        let r = dir.length();
        let lat = (dir.z / r).clamp(-1.0, 1.0).asin();
        let lon = dir.y.atan2(dir.x);
        self.sample(lat, lon)
    }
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
}
