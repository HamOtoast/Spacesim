//! Physically based atmospheres and volumetric clouds.
//!
//! * Scattering: Rayleigh + Mie + ozone absorption, single scattering along the
//!   view ray with a cheap multiple-scattering term. Sun light reaching any
//!   point comes from a transmittance table (altitude × sun angle) computed per
//!   body at startup, so sunsets redden the light, the sky and the sun itself.
//! * Clouds (Earth): a raymarched layer between 1.4 and 10 km. A procedural
//!   weather map sets coverage and cloud type (ITCZ thunderstorms, clear
//!   subtropics, spiral storms in the mid-latitudes, polar stratus); a tiling 3D
//!   Perlin–Worley texture shapes and erodes the clouds. Lighting: sun
//!   transmittance through the cloud (6-step light march), multiple-scattering
//!   octaves, two-lobe phase (silver lining) and sky ambient. A thin cirrus sheet
//!   sits at 10.5 km, and clouds shadow the ground.
//!
//! The same GLSL (`GLSL`) is used by the full-screen sky pass (here), the LOD
//! globe's fragment shader and, for distant planets, the sky pass drawn over
//! the scaled-space sphere. Everything is in kilometres relative to the planet
//! centre, in world axes.

use crate::render::View;
use macroquad::miniquad::*;
use macroquad::prelude::{get_internal_gl, Mat4, Vec4};
use space_physics::math::{DQuat, DVec3};
use space_physics::system::{BodyId, CelestialBody};
use std::collections::HashMap;

/// Physical description of one atmosphere [km, per km].
#[derive(Clone, Copy)]
pub struct AtmoParams {
    pub ground: f32,
    pub top: f32,
    pub h_r: f32,
    pub h_m: f32,
    pub rayleigh: [f32; 3],
    pub mie_scat: [f32; 3],
    pub mie_ext: [f32; 3],
    pub mie_g: f32,
    pub ozone: [f32; 3],
    pub clouds: bool,
    /// cloud layer: base and top above the ground [km], scale (1 = Earth's cloud
    /// sizes; larger = everything wider and thicker), kind (0 Earth weather,
    /// 1 gas-giant belts and zones, 2 Venus's sulphuric-acid deck)
    pub cloud: [f32; 4],
    pub exposure: f32,
}

impl AtmoParams {
    pub fn of(b: &CelestialBody) -> Option<Self> {
        let a = b.atmosphere.as_ref()?;
        let ground = (b.radius / 1000.0) as f32;
        let top_phys = (a.top_altitude / 1000.0) as f32;
        let p = |h_r: f32, h_m: f32, top: f32, rayleigh: [f32; 3], mie_scat: [f32; 3], mie_ext: [f32; 3], mie_g: f32| AtmoParams {
            ground,
            top: ground + top.min(top_phys.max(10.0 * h_r)),
            h_r,
            h_m,
            rayleigh,
            mie_scat,
            mie_ext,
            mie_g,
            ozone: [0.0; 3],
            clouds: false,
            cloud: [1.2, 11.0, 1.0, 0.0],
            // camera exposure for the filmic curve in `tonemap` (Earth's is set below)
            exposure: 0.6,
        };
        Some(match b.name.as_str() {
            // The three channels are the sRGB primaries (~615, 550, 465 nm), not the
            // usual 680/550/440 nm: Rayleigh ∝ λ⁻⁴ from the 550 nm value, and ozone's
            // Chappuis band (peak ~600 nm) absorbs red most and blue hardly at all.
            // With the 680/440 set the haze and limb come out lavender next to photos.
            "Earth" => AtmoParams {
                ozone: [2.73e-3, 1.881e-3, 0.28e-3],
                clouds: true,
                exposure: 0.25,
                ..p(8.0, 0.8, 100.0, [6.9e-3, 13.558e-3, 26.5e-3], [40.0e-3; 3], [44.0e-3; 3], 0.8)
            },
            // Venus: an unbroken deck of sulphuric-acid droplets 48-70 km up, under
            // a thin haze; pale cream and nearly featureless in visible light
            "Venus" => AtmoParams {
                clouds: true,
                cloud: [47.0, 70.0, 22.0, 2.0],
                exposure: 0.22,
                ..p(15.9, 15.9, 250.0, [20e-3, 40e-3, 85e-3], [260e-3, 230e-3, 150e-3], [270e-3, 250e-3, 200e-3], 0.7)
            },
            // gas giants: ammonia-ice zones riding high, warmer belts deeper down,
            // storms and eddies sheared along the bands (cloud tops near the 1-bar level)
            "Jupiter" => AtmoParams {
                clouds: true,
                cloud: [-25.0, 40.0, 18.0, 1.0],
                exposure: 0.17,
                ..p(27.0, 27.0, 320.0, [2.5e-3, 5.0e-3, 10e-3], [2.0e-3, 1.9e-3, 1.6e-3], [2.2e-3, 2.1e-3, 2.0e-3], 0.7)
            },
            "Saturn" => AtmoParams {
                clouds: true,
                cloud: [-40.0, 60.0, 26.0, 1.0],
                exposure: 0.2,
                ..p(59.5, 59.5, 700.0, [1.2e-3, 2.2e-3, 4.0e-3], [1.4e-3, 1.3e-3, 1.0e-3], [1.5e-3, 1.4e-3, 1.3e-3], 0.7)
            },
            // suspended dust: butterscotch sky
            "Mars" => p(11.1, 11.1, 120.0, [0.25e-3, 0.6e-3, 1.4e-3], [36e-3, 26e-3, 17e-3], [40e-3, 34e-3, 30e-3], 0.76),
            // tholin haze
            "Titan" => p(40.0, 40.0, 600.0, [1e-3, 2e-3, 5e-3], [20e-3, 12e-3, 4e-3], [26e-3, 21e-3, 17e-3], 0.6),
            "Uranus" => p(27.7, 27.7, 330.0, [1.5e-3, 5.0e-3, 8.0e-3], [0.5e-3; 3], [0.6e-3; 3], 0.7),
            "Neptune" => p(19.7, 19.7, 240.0, [1.5e-3, 4.5e-3, 11e-3], [0.5e-3; 3], [0.6e-3; 3], 0.7),
            _ => {
                // generic: tint from the body's atmosphere colour, strength from its surface pressure
                let k = ((a.surface_pressure / 101_325.0) as f32).clamp(0.0005, 3.0);
                let c = a.color;
                let h = 20.0;
                p(h, h, 12.0 * h, [c[0] * 6e-3 * k, c[1] * 10e-3 * k, c[2] * 18e-3 * k], [1e-3 * k; 3], [1.2e-3 * k; 3], 0.7)
            }
        })
    }

    fn density(&self, h: f64) -> [f64; 3] {
        let h = h.max(0.0);
        [(-h / self.h_r as f64).exp(), (-h / self.h_m as f64).exp(), (1.0 - (h - 25.0).abs() / 15.0).max(0.0)]
    }

    fn extinction(&self, h: f64) -> [f64; 3] {
        let d = self.density(h);
        [0, 1, 2].map(|i| self.rayleigh[i] as f64 * d[0] + self.mie_ext[i] as f64 * d[1] + self.ozone[i] as f64 * d[2])
    }

    /// Transmittance from radius `r` [km] toward a direction at cosine `mu` from the zenith.
    pub fn transmittance(&self, r: f64, mu: f64) -> [f64; 3] {
        let (g, top) = (self.ground as f64, self.top as f64);
        // hits the ground?
        if mu < 0.0 && r * r * (mu * mu - 1.0) + g * g >= 0.0 {
            return [0.0; 3];
        }
        let disc = r * r * (mu * mu - 1.0) + top * top;
        let len = (-r * mu + disc.max(0.0).sqrt()).max(0.0);
        let n = 64;
        let mut od = [0.0; 3];
        for i in 0..n {
            let t = (i as f64 + 0.5) / n as f64 * len;
            let rr = (r * r + t * t + 2.0 * r * mu * t).sqrt();
            let e = self.extinction(rr - g);
            for c in 0..3 {
                od[c] += e[c] * len / n as f64;
            }
        }
        od.map(|o| (-o).exp())
    }
}

const LUT_W: usize = 256; // sun cosine, −1 … 1
const LUT_H: usize = 64; // sqrt(altitude / thickness)

fn transmittance_lut(p: &AtmoParams) -> Vec<u8> {
    let mut out = vec![0u8; LUT_W * LUT_H * 4];
    for j in 0..LUT_H {
        let x = j as f64 / (LUT_H - 1) as f64;
        let r = p.ground as f64 + x * x * (p.top - p.ground) as f64;
        for i in 0..LUT_W {
            let mu = i as f64 / (LUT_W - 1) as f64 * 2.0 - 1.0;
            let t = p.transmittance(r, mu);
            let o = (j * LUT_W + i) * 4;
            for c in 0..3 {
                out[o + c] = (t[c].sqrt() * 255.0).round() as u8; // sqrt: more precision for sunsets
            }
            out[o + 3] = 255;
        }
    }
    out
}

// ------------------------------------------------------------------ noise

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f) ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

fn unit(h: u32) -> f64 {
    (h & 0xff_ffff) as f64 / 16_777_216.0
}

/// Tiling gradient noise (period `per` cells), about −1 … 1.
fn perlin(p: [f64; 3], per: i32, seed: u32) -> f64 {
    let i = p.map(|v| v.floor() as i32);
    let f = [p[0] - i[0] as f64, p[1] - i[1] as f64, p[2] - i[2] as f64];
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let u = f.map(fade);
    let grad = |dx: i32, dy: i32, dz: i32| {
        let h = hash3((i[0] + dx).rem_euclid(per), (i[1] + dy).rem_euclid(per), (i[2] + dz).rem_euclid(per), seed);
        let g = [unit(h) * 2.0 - 1.0, unit(h >> 8 | h << 24) * 2.0 - 1.0, unit(h >> 16 | h << 16) * 2.0 - 1.0];
        g[0] * (f[0] - dx as f64) + g[1] * (f[1] - dy as f64) + g[2] * (f[2] - dz as f64)
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(grad(0, 0, 0), grad(1, 0, 0), u[0]);
    let x10 = lerp(grad(0, 1, 0), grad(1, 1, 0), u[0]);
    let x01 = lerp(grad(0, 0, 1), grad(1, 0, 1), u[0]);
    let x11 = lerp(grad(0, 1, 1), grad(1, 1, 1), u[0]);
    lerp(lerp(x00, x10, u[1]), lerp(x01, x11, u[1]), u[2]) * 1.6
}

/// Tiling inverted Worley noise (1 at feature points, 0 far away), `cells` per period.
fn worley(p: [f64; 3], cells: i32, seed: u32) -> f64 {
    let q = p.map(|v| v * cells as f64);
    let i = q.map(|v| v.floor() as i32);
    let mut best = 9.0f64;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = [i[0] + dx, i[1] + dy, i[2] + dz];
                let h = hash3(c[0].rem_euclid(cells), c[1].rem_euclid(cells), c[2].rem_euclid(cells), seed);
                let fp = [c[0] as f64 + unit(h), c[1] as f64 + unit(h.rotate_left(11)), c[2] as f64 + unit(h.rotate_left(22))];
                let d = (fp[0] - q[0]).powi(2) + (fp[1] - q[1]).powi(2) + (fp[2] - q[2]).powi(2);
                best = best.min(d);
            }
        }
    }
    1.0 - best.sqrt().min(1.0)
}

const NOISE: usize = 64; // 64³ voxels, packed as 8 × 8 slices of 64² in a 512² texture

/// R: Perlin–Worley (cloud shapes), G/B/A: Worley fBm at increasing frequency.
fn cloud_noise() -> Vec<u8> {
    let mut out = vec![0u8; 512 * 512 * 4];
    let slices: Vec<(usize, Vec<u8>)> = std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let mut v = Vec::new();
                    for z in (t..NOISE).step_by(threads) {
                        let mut sl = vec![0u8; NOISE * NOISE * 4];
                        for y in 0..NOISE {
                            for x in 0..NOISE {
                                // x, y: 63 periods + a copy of the first texel, so the shader's
                                // bilinear lookup wraps without a seam at the tile edge (that
                                // seam drew a faint grid through the cloud field)
                                let p = [x as f64 / (NOISE - 1) as f64, y as f64 / (NOISE - 1) as f64, z as f64 / NOISE as f64];
                                let mut pf = 0.0;
                                let (mut amp, mut sum) = (1.0, 0.0);
                                for o in 0..4 {
                                    let per = 4 << o;
                                    pf += perlin(p.map(|c| c * per as f64), per, 11 + o as u32) * amp;
                                    sum += amp;
                                    amp *= 0.5;
                                }
                                let pf = (pf / sum * 0.5 + 0.5).clamp(0.0, 1.0);
                                let w = |c: i32, s: u32| worley(p, c, s);
                                let w1 = w(4, 1) * 0.625 + w(8, 2) * 0.25 + w(16, 3) * 0.125;
                                // Perlin–Worley: billowy Perlin, carved by Worley cells
                                let pw = (pf - (1.0 - w1)).max(0.0) / w1.max(1e-3);
                                let pw = (pw * 0.5 + w1 * 0.5).clamp(0.0, 1.0);
                                let g = w(8, 4) * 0.625 + w(16, 5) * 0.25 + w(32, 6) * 0.125;
                                let b = w(16, 7) * 0.625 + w(32, 8) * 0.25 + w(64, 9) * 0.125;
                                let a = w(32, 10) * 0.625 + w(64, 11) * 0.25 + w(64, 12) * 0.125;
                                let o = (y * NOISE + x) * 4;
                                sl[o] = (pw * 255.0) as u8;
                                sl[o + 1] = (g * 255.0) as u8;
                                sl[o + 2] = (b * 255.0) as u8;
                                sl[o + 3] = (a * 255.0) as u8;
                            }
                        }
                        v.push((z, sl));
                    }
                    v
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    if std::env::var("NOISE_STATS").is_ok() {
        let mut m = [0f64; 4];
        for sl in &slices { for px in sl.1.chunks(4) { for c in 0..4 { m[c] += px[c] as f64; } } }
        let n = (NOISE * NOISE * NOISE) as f64 * 255.0;
        eprintln!("noise means {:?}", m.map(|v| v / n));
    }
    for (z, sl) in slices {
        let (ox, oy) = ((z % 8) * NOISE, (z / 8) * NOISE);
        for y in 0..NOISE {
            let dst = ((oy + y) * 512 + ox) * 4;
            out[dst..dst + NOISE * 4].copy_from_slice(&sl[y * NOISE * 4..(y + 1) * NOISE * 4]);
        }
    }
    out
}

/// Smooth 3D noise on the sphere (not tiling), about −1 … 1.
fn fbm(p: [f64; 3], octaves: u32, seed: u32) -> f64 {
    let (mut s, mut amp, mut f, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        s += perlin(p.map(|c| c * f + 37.0 * o as f64), 1 << 30, seed + o) * amp;
        norm += amp;
        amp *= 0.5;
        f *= 2.03;
    }
    s / norm
}

const WEATHER_W: usize = 1024;
const WEATHER_H: usize = 512;

/// Procedural weather (equirectangular, column 0 = 180° W):
/// R: convective cloud coverage, G: cloud type (0 stratocumulus, 0.35 cumulus,
/// 0.65 towering cumulus, 1 cumulonimbus), B: cirrus, A: frontal (altostratus) layer.
const CLIMATE_W: usize = 2048;
const CLIMATE_H: usize = 1024;

/// Box blur of an equirectangular field, `r_km` wide on the ground (wider in
/// longitude toward the poles), applied twice (≈ Gaussian).
fn blur_eq(src: &[f32], r_km: f64) -> Vec<f32> {
    let (w, h) = (CLIMATE_W, CLIMATE_H);
    let dy = 20_015.0 / h as f64;
    let mut a = src.to_vec();
    let mut b = vec![0f32; w * h];
    for _ in 0..2 {
        // rows (wrapping in longitude)
        for y in 0..h {
            let lat = (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
            let dx = 40_075.0 / w as f64 * lat.cos().max(0.02);
            let r = ((r_km / dx).round() as usize).min(w / 2 - 1);
            let row = &a[y * w..(y + 1) * w];
            let mut acc: f64 = (0..=2 * r).map(|i| row[(i + w - r) % w] as f64).sum();
            let n = (2 * r + 1) as f64;
            for x in 0..w {
                b[y * w + x] = (acc / n) as f32;
                acc += row[(x + r + 1) % w] as f64 - row[(x + w - r) % w] as f64;
            }
        }
        // columns (clamped at the poles)
        let r = ((r_km / dy).round() as isize).max(0);
        for x in 0..w {
            let mut acc = 0f64;
            let at = |y: isize| b[(y.clamp(0, h as isize - 1) as usize) * w + x] as f64;
            for i in -r..=r {
                acc += at(i);
            }
            let n = (2 * r + 1) as f64;
            for y in 0..h as isize {
                a[y as usize * w + x] = (acc / n) as f32;
                acc += at(y + r + 1) - at(y - r);
            }
        }
    }
    a
}

/// How the ground shapes the weather, on a lat/lon grid (Earth only):
/// R ground height under the clouds (0–6 km, smoothed), G orographic lift
/// (0.5 = flat; above: wind blowing up a slope, below: down it), B aridity
/// (subtropical continental interiors, rain shadows), A land fraction.
fn climate_map(land: Option<&space_physics::terrain::Terrain>) -> Vec<u8> {
    let (w, h) = (CLIMATE_W, CLIMATE_H);
    let Some(t) = land else {
        return [0u8, 128, 0, 0].repeat(w * h);
    };
    let lat_of = |y: usize| (0.5 - (y as f64 + 0.5) / h as f64) * std::f64::consts::PI;
    let lon_of = |x: usize| ((x as f64 + 0.5) / w as f64 - 0.5) * std::f64::consts::TAU;
    // ground height (0 at sea) and land mask
    let rows: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                s.spawn(move || {
                    (k..h)
                        .step_by(threads)
                        .map(|y| {
                            let lat = lat_of(y);
                            let mut e = vec![0f32; w];
                            let mut l = vec![0f32; w];
                            for x in 0..w {
                                let lon = lon_of(x);
                                let dir = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
                                if t.water_depth(dir) <= 0.0 {
                                    l[x] = 1.0;
                                    e[x] = t.base_height(lat, lon).max(0.0) as f32;
                                }
                            }
                            (y, e, l)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<(usize, Vec<f32>, Vec<f32>)> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|r| r.0);
        all.into_iter().map(|r| (r.1, r.2)).collect()
    });
    let elev: Vec<f32> = rows.iter().flat_map(|r| r.0.iter().copied()).collect();
    let landm: Vec<f32> = rows.iter().flat_map(|r| r.1.iter().copied()).collect();
    let (elev_s, elev_g, cont, land_s) = std::thread::scope(|s| {
        let a = s.spawn(|| blur_eq(&elev, 40.0));
        let b = s.spawn(|| blur_eq(&elev, 25.0));
        let c = s.spawn(|| blur_eq(&blur_eq(&landm, 250.0), 250.0));
        let d = s.spawn(|| blur_eq(&landm, 20.0));
        (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), d.join().unwrap())
    });
    // prevailing surface wind (east, north) by latitude: trades, westerlies, polar easterlies
    let wind = |lat: f64| {
        let u = -(3.0 * lat).cos();
        let v = -0.25 * (2.0 * lat).sin() * if lat.abs() < 30f64.to_radians() { 1.0 } else { -1.0 };
        (u, v)
    };
    let dy = 20_015_000.0 / h as f64;
    let at = |f: &[f32], x: isize, y: isize| f[(y.clamp(0, h as isize - 1) as usize) * w + (x.rem_euclid(w as isize) as usize)];
    let mut out = vec![0u8; w * h * 4];
    out.chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let lat = lat_of(y);
        let dx = 40_075_000.0 / w as f64 * lat.cos().max(0.02);
        let (u, v) = wind(lat);
        let (yi, al) = (y as isize, lat.abs().to_degrees());
        for x in 0..w {
            let xi = x as isize;
            let gx = (at(&elev_g, xi + 1, yi) - at(&elev_g, xi - 1, yi)) as f64 / (2.0 * dx);
            let gy = (at(&elev_g, xi, yi - 1) - at(&elev_g, xi, yi + 1)) as f64 / (2.0 * dy);
            let oro = ((u * gx + v * gy) * 150.0).clamp(-1.0, 1.0);
            // rain shadow: highest ground up to ~800 km upwind, above this spot
            let e0 = elev_g[y * w + x] as f64;
            let mut up = 0f64;
            for k in 1..=20 {
                let d = k as f64 * 40_000.0;
                let (sx, sy) = (-u * d / dx, v * d / dy);
                up = up.max(at(&elev_g, xi + sx.round() as isize, yi + sy.round() as isize) as f64);
            }
            let l = land_s[y * w + x] as f64;
            let shadow = ((up - e0 - 400.0) / 2500.0).clamp(0.0, 1.0) * l;
            let c = cont[y * w + x] as f64;
            let sub = (-((al - 24.0) / 9.0).powi(2)).exp();
            let ss = |a: f64, b: f64, x: f64| {
                let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let arid = ((sub * ss(0.3, 0.85, c) * 1.25 + shadow * 0.9 + 0.3 * ss(0.75, 0.97, c) * (1.0 - sub)) * l.max(ss(0.3, 0.8, c))).clamp(0.0, 1.0);
            let o = x * 4;
            row[o] = ((elev_s[y * w + x] as f64 / 6000.0).clamp(0.0, 1.0) * 255.0) as u8;
            row[o + 1] = ((0.5 + 0.5 * oro) * 255.0) as u8;
            row[o + 2] = (arid * 255.0) as u8;
            row[o + 3] = (l.clamp(0.0, 1.0) * 255.0) as u8;
        }
    });
    out
}

fn weather_map(land: Option<&space_physics::terrain::Terrain>) -> Vec<u8> {
    // storm centres in the mid-latitudes (deterministic)
    let storms: Vec<([f64; 3], f64, f64)> = (0..18)
        .map(|i| {
            let h = hash3(i, 7, 3, 99);
            let north = i % 2 == 0;
            let lat = (38.0 + unit(h) * 26.0).to_radians() * if north { 1.0 } else { -1.0 };
            let lon = (unit(h.rotate_left(9)) * 360.0 - 180.0).to_radians();
            let radius = 0.10 + unit(h.rotate_left(17)) * 0.10; // radians (~600-1300 km)
            let spin = if north { 1.0 } else { -1.0 } * (2.2 + unit(h.rotate_left(25)) * 1.6);
            ([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], radius, spin)
        })
        .collect();
    let rows: Vec<Vec<u8>> = std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
        let storms = &storms;
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let mut rows = Vec::new();
                    for y in (t..WEATHER_H).step_by(threads) {
                        let mut row = vec![0u8; WEATHER_W * 4];
                        let lat = (0.5 - (y as f64 + 0.5) / WEATHER_H as f64) * std::f64::consts::PI;
                        for x in 0..WEATHER_W {
                            let lon = ((x as f64 + 0.5) / WEATHER_W as f64 - 0.5) * std::f64::consts::TAU;
                            let mut p = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
                            // spiral storms: swirl the sampling position around each centre
                            let mut storm = 0.0f64;
                            for &(c, r, spin) in storms {
                                let d = (p[0] * c[0] + p[1] * c[1] + p[2] * c[2]).clamp(-1.0, 1.0).acos();
                                if d < r * 1.6 {
                                    let k = (1.0 - d / (r * 1.6)).max(0.0);
                                    let ang = spin * k * k;
                                    // rotate p about axis c by ang (Rodrigues)
                                    let (sa, ca) = ang.sin_cos();
                                    let cx = [c[1] * p[2] - c[2] * p[1], c[2] * p[0] - c[0] * p[2], c[0] * p[1] - c[1] * p[0]];
                                    let cd = c[0] * p[0] + c[1] * p[1] + c[2] * p[2];
                                    p = [0, 1, 2].map(|i| p[i] * ca + cx[i] * sa + c[i] * cd * (1.0 - ca));
                                    storm = storm.max(k);
                                }
                            }
                            let al = lat.abs().to_degrees();
                            let g = |m: f64, w: f64| (-((al - m) / w).powi(2)).exp();
                            // (the sim starts on 1 January: the ITCZ sits just south of the equator then,
                            // further south over the summer continents)
                            let itcz = (-((lat.to_degrees() + 3.0) / 10.0).powi(2)).exp();
                            let subtrop = g(24.0, 8.0);
                            let midlat = g(52.0, 12.0);
                            let polar = ((al - 60.0) / 15.0).clamp(0.0, 1.0);
                            let climate = (0.57 + 0.12 * itcz - 0.18 * subtrop + 0.17 * midlat + 0.15 * polar + 0.25 * storm).clamp(0.05, 0.95);
                            // large weather systems, then smaller cloud fields
                            let big = fbm(p.map(|v| v * 3.0), 5, 1);
                            let cells = fbm(p.map(|v| v * 22.0), 3, 2);
                            let n = big * 0.75 + cells * 0.35;
                            let mut cov = ((n + 0.5 - (1.0 - climate) * 0.85) * 1.7).clamp(0.0, 1.0);
                            // marine stratocumulus decks on the subtropical / polar oceans
                            // (they form over cool sea, and burn off within ~100 km inland)
                            let sea = land.map_or(1.0, |t| if t.water_depth(DVec3::new(p[0], p[1], p[2])) > 0.0 { 1.0 } else { 0.25 });
                            let deck = ((fbm(p.map(|v| v * 4.0), 4, 5) + 0.05) * 3.0).clamp(0.0, 1.0) * (subtrop * 0.8 + polar * 0.9 + midlat * 0.3) * sea;
                            cov = cov.max(deck * 0.9);
                            // type: thunderstorms in the ITCZ and storm cores, trade cumulus,
                            // towering cumulus behind fronts, stratocumulus decks
                            let conv = (itcz * 1.1 + 0.45 * fbm(p.map(|v| v * 9.0), 3, 3) + 0.25 * midlat * (1.0 - storm)).clamp(0.0, 1.0);
                            let ty = (0.3 + 0.95 * conv * (0.45 + 0.55 * cov) - 0.35 * deck - 0.15 * polar).clamp(0.0, 1.0);
                            // frontal stratiform bands: spiral arms of the storms and long zonal bands
                            // (meandering, like the jets: straight zonal bands had ruler-straight edges)
                            let band = fbm([p[0] * 3.0, p[1] * 3.0, (p[2] + fbm(p.map(|v| v * 2.0), 3, 10) * 0.07) * 16.0], 4, 6);
                            let front = (((band + 0.15) * 2.5).clamp(0.0, 1.0) * (midlat * 0.8 + storm * 0.8)
                                + storm * storm * 0.6)
                                .clamp(0.0, 1.0);
                            // cirrus: streaks along the jet streams and anvil debris over the ITCZ
                            // (meandering: the jet wanders north and south by a few degrees; on
                            // straight zonal noise the streaks' edges ran ruler-straight)
                            let wz = fbm(p.map(|v| v * 2.2), 3, 9) * 0.06;
                            let streak = fbm([p[0] * 2.5, p[1] * 2.5, (p[2] + wz) * 14.0], 4, 4);
                            // (+ 0.4: cirrus covers ~20-30 % of the globe outside the jets too, in patches)
                            let jets = g(42.0, 10.0) + itcz * 0.6 + storm * 0.5 + 0.4;
                            // (a soft ramp: x2 and clamped, the streaks were flat-topped plateaus
                            // with hard edges, a +90 fog wedge from orbit)
                            let ci = {
                                let v = ((streak + 0.2) * 1.6 * jets).clamp(0.0, 1.0);
                                v * v * (3.0 - 2.0 * v)
                            };
                            let o = x * 4;
                            row[o] = (cov * 255.0) as u8;
                            row[o + 1] = (ty * 255.0) as u8;
                            row[o + 2] = (ci * 255.0) as u8;
                            row[o + 3] = (front * 255.0) as u8;
                        }
                        rows.push((y, row));
                    }
                    rows
                })
            })
            .collect();
        let mut all: Vec<(usize, Vec<u8>)> = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|r| r.0);
        all.into_iter().map(|r| r.1).collect()
    });
    rows.concat()
}

// ------------------------------------------------------------------ GPU side

/// Uniforms shared by every shader that includes `GLSL` (in this order).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AtmoU {
    pub a: [f32; 4],    // ground radius, top radius, Rayleigh H, Mie H [km]
    pub ray: [f32; 4],  // Rayleigh scattering /km, Mie g
    pub mie: [f32; 4],  // Mie scattering /km, w: cloud coverage multiplier
    pub mext: [f32; 4], // Mie extinction /km, w: horizon gap the sky pass fills [km]
    pub oz: [f32; 4],   // ozone absorption /km, w: clouds on
    pub cam: [f32; 4],  // camera rel. planet centre [km], w: exposure
    pub sun: [f32; 4],  // direction to the sun, w: sun visibility
    pub body: Mat4,     // world → body-fixed
    pub cl: [f32; 4],   // x: time [s], y: radians per pixel, z: sun angular radius, w: cloud buffer width
    pub cld: [f32; 4],  // cloud layer: base, top [km above ground], scale, kind (AtmoParams::cloud)
    pub mode: [f32; 4], // x: 1 = leave rays that hit the ground to the globe, y: cloud buffer height (0 = march here), zw: buffer / screen size
    pub q: [f32; 4],    // quality: x cloud step multiplier
}

pub fn uniform_descs() -> Vec<UniformDesc> {
    let f4 = |n: &str| UniformDesc::new(n, UniformType::Float4);
    vec![
        f4("atm_a"),
        f4("atm_ray"),
        f4("atm_mie"),
        f4("atm_mext"),
        f4("atm_oz"),
        f4("atm_cam"),
        f4("atm_sun"),
        UniformDesc::new("atm_body", UniformType::Mat4),
        f4("atm_cl"),
        f4("atm_cld"),
        f4("atm_mode"),
        f4("atm_q"),
    ]
}

/// Texture samplers `GLSL` needs (bind in this order after a shader's own).
pub const IMAGES: [&str; 5] = ["tlut", "weather", "cnoise", "ctex", "wterr"];

/// One body's atmosphere, ready to draw this frame.
#[derive(Clone, Copy)]
pub struct AtmoFrame {
    pub u: AtmoU,
    pub images: [TextureId; 5],
    pub params: AtmoParams,
}

pub const GLSL: &str = r#"
uniform sampler2D tlut;
uniform sampler2D weather;
uniform sampler2D cnoise;
uniform sampler2D ctex;
uniform sampler2D wterr;
uniform vec4 atm_a;
uniform vec4 atm_ray;
uniform vec4 atm_mie;
uniform vec4 atm_mext;
uniform vec4 atm_oz;
uniform vec4 atm_cam;
uniform vec4 atm_sun;
uniform mat4 atm_body;
uniform vec4 atm_cl;
uniform vec4 atm_cld;
uniform vec4 atm_mode;
uniform vec4 atm_q;

const float PI = 3.14159265;
const float E_SUN = 20.0;
// cloud layer of this body (Earth: 1.2-11 km, scale 1; gas giants and Venus are
// Earth's clouds scaled up: every length x CL_S, extinction / CL_S)
#define CL_BOT atm_cld.x
#define CL_TOP atm_cld.y
#define CL_S atm_cld.z
#define CL_KIND atm_cld.w
const float CI_ALT = 11.5;
#define SIGMA (7.0 / atm_cld.z)
const int CL_STEPS = 96;      // from above the clouds
const int CL_STEPS_MAX = 160;  // from under or inside them (long grazing paths)
const int CL_STEPS_LOOP = 240; // loop bound: CL_STEPS_MAX at the Ultra step multiplier

vec2 sphere_hit(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float l = length(ro);
    float c = (l - r) * (l + r);
    float d = b * b - c;
    if (d < 0.0) return vec2(1e9, -1e9);
    d = sqrt(d);
    return vec2(-b - d, -b + d);
}

float remap(float v, float a, float b, float c, float d) {
    return c + (v - a) / (b - a) * (d - c);
}

vec3 sun_trans(vec3 p) {
    float r = length(p);
    float mu = dot(p, atm_sun.xyz) / r;
    float x = sqrt(clamp((r - atm_a.x) / (atm_a.y - atm_a.x), 0.0, 1.0));
    vec3 t = texture2D(tlut, vec2(mu * 0.498 + 0.5, x * 0.984 + 0.008)).rgb;
    return t * t * atm_sun.w;
}

float phase_r(float c) { return 0.0596831 * (1.0 + c * c); }
float phase_hg(float c, float g) {
    float g2 = g * g;
    return 0.0795775 * (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5);
}

// single scattering + a multiple-scattering term over [ta, tb]
void scatter(vec3 ro, vec3 rd, float ta, float tb, out vec3 L, out vec3 T) {
    L = vec3(0.0);
    T = vec3(1.0);
    if (tb <= ta) return;
    float nu = dot(rd, atm_sun.xyz);
    float pr = phase_r(nu);
    float pm = phase_hg(nu, atm_ray.w);
    float prev = ta;
    for (int i = 0; i < 14; i++) {
        float f = (float(i) + 1.0) / 14.0;
        float t = ta + (tb - ta) * f * f;
        float dt = t - prev;
        vec3 p = ro + rd * (t - dt * 0.5);
        prev = t;
        float h = max(length(p) - atm_a.x, 0.0);
        float dr = exp(-h / atm_a.z);
        float dm = exp(-h / atm_a.w);
        float doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
        vec3 ext = atm_ray.rgb * dr + atm_mext.rgb * dm + atm_oz.rgb * doz;
        vec3 sr = atm_ray.rgb * dr;
        vec3 sm = atm_mie.rgb * dm;
        vec3 st = sun_trans(p);
        // (+ an isotropic share for the aerosol: multiple scattering in haze spreads
        // light to all angles, so distant land fades into a bright veil sideways to
        // the sun too, not only in the forward lobe. It grows with the haze already
        // crossed: thin haze (looking down from an airliner) scatters once, and a
        // fixed share drew a milky veil over the land there)
        float iso = 0.08 * (1.0 - T.r);
        vec3 S = E_SUN * (st * (sr * pr + sm * (pm + iso)) + (sr + sm) * (st * 0.015 + 0.0015 * atm_sun.w * max(dot(normalize(p), atm_sun.xyz) + 0.2, 0.0)));
        vec3 tr = exp(-ext * dt);
        L += T * (S - S * tr) / max(ext, vec3(1e-8));
        T *= tr;
    }
}

// ---- clouds
vec4 noise3(vec3 p) {
    p = fract(p);
    float z = p.z * 64.0 - 0.5;
    float zi = floor(z);
    float f = z - zi;
    float s0 = mod(zi + 64.0, 64.0);
    float s1 = mod(zi + 65.0, 64.0);
    vec2 uv = (p.xy * 63.0 + 0.5) / 512.0;
    vec2 o0 = vec2(mod(s0, 8.0), floor(s0 / 8.0)) * 0.125;
    vec2 o1 = vec2(mod(s1, 8.0), floor(s1 / 8.0)) * 0.125;
    return mix(texture2D(cnoise, o0 + uv), texture2D(cnoise, o1 + uv), f);
}

// Tiling-free noise: two samples at incommensurate scales and orientations,
// cross-faded by a slow selector, with the blend's variance restored so the
// contrast is the same everywhere. Breaks up the lattice the tiling texture
// would otherwise repeat on, and mixes puff sizes (×1 and ×1.55).
vec4 noise3x(vec3 p, float s, float tail) {
    float w = smoothstep(0.3, 0.7, noise3(p / (s * 8.3) + vec3(0.5, 0.2, 0.9)).g);
    vec4 a = vec4(0.0), b = vec4(0.0);
    // (only where the two are actually blended does it cost both samples)
    if (w < 0.999) a = noise3(p / s);
    if (w > 0.001) b = noise3(mat3(0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6) * p / (s * 1.55) + vec3(0.31, 0.77, 0.13));
    // (tail > 1: a blend of two is more Gaussian, with thinner tails, and the
    // small-cumulus threshold lives in the upper tail)
    float k = tail * inversesqrt(w * w + (1.0 - w) * (1.0 - w));
    const vec4 mean = vec4(0.276, 0.477, 0.476, 0.474);   // channel means (NOISE_STATS=1)
    return clamp(mean + (mix(a, b, w) - mean) * k, 0.0, 1.0);
}

// body-fixed position, moved by the winds (easterly trades, westerlies)
vec3 wind_pos(vec3 p) {
    vec3 bf = (atm_body * vec4(p, 0.0)).xyz;
    float lat = abs(bf.z) / length(bf);
    float w = -0.9e-6 * (1.0 - smoothstep(0.35, 0.55, lat)) + 2.4e-6 * smoothstep(0.45, 0.7, lat) * (1.0 - smoothstep(0.9, 0.98, lat));
    float a = w * atm_cl.x;
    float c = cos(a), s = sin(a);
    return vec3(c * bf.x + s * bf.y, -s * bf.x + c * bf.y, bf.z);
}

// ground under body-fixed position g: climate_map (R ground height /6 km,
// G orographic lift 0.5 = none, B aridity, A land)
vec4 climate_at(vec3 g) {
    vec3 n = normalize(g);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    float lon = atan(n.y, n.x);
    return texture2D(wterr, vec2(fract(lon / (2.0 * PI) + 0.5), 0.5 - lat / PI));
}

vec4 weather_map_at(vec3 bf) {
    vec3 n = normalize(bf);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    float lon = atan(n.y, n.x);
    return texture2D(weather, vec2(fract(lon / (2.0 * PI) + 0.5), 0.5 - lat / PI));
}

// Tropical cyclones (hurricanes / typhoons / cyclones), drawn analytically: the
// weather map's ~40 km texels are far too coarse for an eye. January: the southern
// hemisphere's season. xy: lat, lon [deg]; z: eyewall radius [km]; w: intensity.
vec4 tc_def(int i) {
    if (i == 0) return vec4(-19.0, 54.0, 32.0, 1.0);    // Mascarene basin, east of Madagascar
    if (i == 1) return vec4(-14.5, 117.0, 24.0, 0.85);  // off north-west Australia
    return vec4(-16.5, 173.0, 40.0, 0.7);               // near Fiji
}
// weather (R cover, G type, B cirrus, A stratiform/front) with the cyclones in it
vec4 weather_at(vec3 bf) {
    vec4 w = weather_map_at(bf);
    vec3 n = normalize(bf);
    float re = atm_a.x;
    for (int i = 0; i < 3; i++) {
        vec4 tc = tc_def(i);
        float la = radians(tc.x), lo = radians(tc.y);
        vec3 c = vec3(cos(la) * cos(lo), cos(la) * sin(lo), sin(la));
        float cd = dot(n, c);
        if (cd < 0.99) continue;   // > ~900 km away
        float d = acos(clamp(cd, -1.0, 1.0)) * re;
        float rm = tc.z;
        float x = d / rm;
        vec3 e1 = normalize(cross(vec3(0.0, 0.0, 1.0), c));
        vec3 e2 = cross(c, e1);
        float th = atan(dot(n, e2), dot(n, e1));
        // southern hemisphere: clockwise seen from above; the bands turn slowly
        float spin = tc.x < 0.0 ? -1.0 : 1.0;
        float rot = th * spin + atm_cl.x * 2e-5;
        // log-spiral rain bands wound inward to the eyewall, broken up by noise
        // an asymmetric shield: the storm reaches further out on one side
        x *= 1.0 / (1.0 + 0.3 * cos(th - 1.3 + float(i)));
        float s = rot + 2.4 * log(max(x, 0.6));
        vec4 nz = noise3(bf / 60.0 + vec3(float(i) * 7.0, 0.0, atm_cl.x * 1e-5));
        // main arms: width varies along each arm; secondary arms wound at another pitch
        float band = pow(0.5 + 0.5 * cos(2.0 * s + 2.0 * (nz.r - 0.5)), mix(0.5, 2.2, nz.b));
        float s2 = rot + 1.6 * log(max(x, 0.6)) + 1.7;
        band = max(band, 0.65 * pow(0.5 + 0.5 * cos(3.0 * s2 + 3.0 * (nz.a - 0.5)), 2.0));
        band *= smoothstep(1.0, 2.0, x) * (1.0 - smoothstep(10.0, 22.0, x)) * smoothstep(0.1, 0.5, nz.g + 0.3);
        // eyewall: a ring of the deepest towers; central dense overcast inside ~4 rm
        float wall = exp(-pow((x - 1.0) / 0.38, 2.0));
        float cdo = 1.0 - smoothstep(2.5, 5.5 + 2.0 * nz.b, x);
        float eye = 1.0 - smoothstep(0.45, 1.05, x);   // (a soft wall: 0.55-0.95 read as a pasted-on coin from 4000 km)
        float k = tc.w;
        float cov = max(max(wall, cdo * 0.97), band * 0.95) * k;
        // cirrus outflow: a wide shield, frayed into streaks curling the other way
        float so = -rot + 1.2 * log(max(x, 1.0));
        float streak = 0.5 + 0.5 * cos(5.0 * so + 3.0 * nz.a);
        float shield = (1.0 - smoothstep(4.0, 9.0 + 4.0 * nz.r, x)) + streak * (1.0 - smoothstep(8.0, 16.0, x)) * smoothstep(3.0, 6.0, x) * 0.7;
        float ci = clamp(shield, 0.0, 1.0) * k;
        float wt = clamp(max(cov, ci), 0.0, 1.0);
        w.r = max(w.r * (1.0 - 0.5 * wt), cov);
        // (the eyewall and bands are cumulonimbus; under the canopy the overcast is a
        // solid mass, not scattered towers)
        w.g = mix(w.g, 0.97, clamp(max(wall, band * (1.0 - cdo)) * k, 0.0, 1.0));
        w.g = mix(w.g, 0.62, clamp(cdo * (1.0 - wall) * k, 0.0, 1.0));
        // cirrus above 1 = a solid canopy (the CDO seen from above), see cirrus()
        w.b = max(w.b, ci)
            + max(1.0 - smoothstep(3.0, 6.5 + 2.0 * nz.b, x), band * 0.7) * k * (1.0 - eye);
        // (+ a stratiform base between the bands: a clear moat made the storm a donut)
        w.a = max(w.a, cdo * 0.85 * k + band * 0.8 * k + 0.35 * k * (1.0 - smoothstep(4.0, 12.0, x)));
        // the eye: clear (only low cloud debris), down to the sea
        // (a floor of low stratocumulus: from orbit a real eye is grey-blue, not black sea)
        w = mix(w, vec4(0.04 + 0.25 * smoothstep(0.55, 0.8, nz.g), 0.05, 0.0, 0.0), eye);
    }
    return w;
}

// ridged noise: thin bright threads where the noise crosses its middle value
// (centred on the Worley channels' median, 0.47, and narrow: they spread only
// +-0.15, so 1 - |2n - 1| sat at 0.7-1 nearly everywhere and the "threads" were a
// flat veil, +-2 grey levels from orbit)
float ridge(float n) { float r = clamp(1.0 - abs(n - 0.47) * 3.5, 0.0, 1.0); return r * r; }
// the broad ridge the cirrus coverage was tuned on (0.7-1 over most of the field)
float ridge0(float n) { return 1.0 - abs(2.0 * n - 1.0); }

// a cyclone's outflow cirrus at bf: thin ice combed into fine curved streaks spiralling
// out (against the low-level bands) to ~150-300 km, fraying at its edge. Drawn as its
// own sheet in cirrus(): raising the ordinary cirrus coverage there let almost none
// of it through the wisps' threshold.
float tc_outflow(vec3 bf) {
    vec3 n = normalize(bf);
    float o = 0.0;
    for (int i = 0; i < 3; i++) {
        vec4 tc = tc_def(i);
        float la = radians(tc.x), lo = radians(tc.y);
        vec3 c = vec3(cos(la) * cos(lo), cos(la) * sin(lo), sin(la));
        float cd = dot(n, c);
        if (cd < 0.96) continue;
        float x = acos(clamp(cd, -1.0, 1.0)) * atm_a.x / tc.z;
        vec3 e1 = normalize(cross(vec3(0.0, 0.0, 1.0), c));
        vec3 e2 = cross(c, e1);
        float th = atan(dot(n, e2), dot(n, e1));
        float spin = tc.x < 0.0 ? -1.0 : 1.0;
        float rot = th * spin + atm_cl.x * 2e-5;
        x *= 1.0 / (1.0 + 0.15 * cos(th - 1.3 + float(i)));
        vec4 nz = noise3(bf / 60.0 + vec3(float(i) * 7.0, 0.0, atm_cl.x * 1e-5));
        // (~50 km breaks: at bf / 14 and bf / 50 the cells speckled the sheet from orbit)
        vec4 nf = noise3(bf / 200.0 + vec3(float(i) * 3.0, 1.0, 0.0));
        float so = -rot + 1.2 * log(max(x, 1.0));
        // streaks ~15-30 km apart, broken along their length; the outer edge wanders
        // (irregular fibres: a ridged noise across the spiral, stretched along it; a pure
        // cosine drew evenly spaced zebra stripes)
        // (one octave, coarse: a finer second one aliased into speckle from orbit)
        // (broad, soft fibres over a thin veil: at so * 3 on the 8-cell channel the ridges were
        // 1-2 px wide from 400 km and broke into speckle)
        // (thin and long: ~100 fibres around the storm, stretched along the spiral; on the
        // 4-period channel at so * 0.8 they came out as round 40-80 px blotches)
        // (density in narrow ridges, clear sea between: as a broad ridge the sheet came out
        // an even milky haze; ISS photos show separate streaks over ~30-50% of the area)
        // (averaged over a short run along the streak, so it's silky lengthwise: thresholding
        // one sample turned the noise's fine octaves into a sugary stipple. No extra warp:
        // nf.g varies every ~25 km, and even a 0.6 shift by it scrambled the streaks into
        // an isotropic cellular net)
        vec3 sq = vec3(so * 1.6 + 0.5 * nz.a, log(max(x, 1.0)) * 0.12, float(i) * 1.7);
        // (the Perlin-Worley channel, 4 periods: the 8-cell channel's finer octaves were
        // ~2-5 km round cells cut by the threshold, a sugary grain inside the streaks)
        float sn = noise3(sq).r + 0.22;
        // (the top ~25% of the noise, stretched ~13:1 along the spiral: a ridge at 0.47, the
        // channel's median, was dense almost everywhere with speckled dark gaps)
        float st = 0.1 + 2.3 * smoothstep(0.45, 0.8, sn);   // (0.5-0.75: the steep ramp turned the fine octaves into grain)
        // (out past the rain bands, which reach ~8 rm: inside them it was hidden under the deck)
        // (out to ~25-35 rm, ~1000 km, thinning with distance: ending at ~12 rm it only
        // whitened the outer band and left the open sea around the storm untouched)
        float ring = smoothstep(3.0, 6.0, x) * (1.0 - smoothstep(14.0, 26.0 + 10.0 * nz.r + 6.0 * (nf.b - 0.47), x));
        ring *= 1.0 - 0.55 * smoothstep(8.0, 24.0, x);
        // (a mild modulation: gated by smoothstep on this ~50 km noise it broke into round
        // 40-80 px blotches, mottled altostratus rather than streaks)
        o = max(o, ring * st * (0.65 + 0.7 * clamp(nf.r, 0.0, 0.5)) * tc.w);
    }
    return o;
}

// Expected value of clamp((x - e0) / (e1 - e0)) when x is spread uniformly over ±spread:
// lets sub-pixel noise fade into its average instead of popping (cloud LOD).
float soft_ramp(float x, float e0, float e1, float spread) {
    float w = e1 - e0 + 2.0 * spread;
    return clamp((x - 0.5 * (e0 + e1)) / w + 0.5, 0.0, 1.0);
}

// Cloud density (0…1) at p. `fp`: size of a pixel there [km]. Noise smaller than
// the pixel is replaced by its mean and spread, so a field of small cumulus seen
// from far away becomes a thin veil of the same average opacity rather than
// noise, and nothing pops as the camera moves.
// 1 for view rays; 0 for sun rays, which reach a cloud's lit surface and see its
// full density even where the view ray sees only an area average
float cl_thin = 1.0;
// march jitter, also used to offset the light march (fixed light steps drew
// contour bands along the shading)
float cl_jit = 0.5;
// colour (linear albedo) of the cloud at the last cloud_density() sample
vec3 cl_alb = vec3(1.0);

// Gas giants (kind 1) and Venus (kind 2): a deck whose colour comes from the
// body's map. Bright zones are high, thick ammonia cloud; dark belts lie deeper;
// eddies and storms are sheared into streaks along the bands. Lengths below are
// in Earth-scaled km (actual / CL_S), so the noise sizes match Earth's clouds.
float deck_density(vec3 p, float fp) {
    float h = length(p) - atm_a.x;
    if (h < CL_BOT || h > CL_TOP) return 0.0;
    vec3 bf = (atm_body * vec4(p, 0.0)).xyz;
    vec3 n = normalize(bf);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    float lon = atan(n.y, n.x);
    float re = atm_a.x / CL_S;
    float fe = fp / CL_S;
    float hz = (h - CL_BOT) / CL_S;
    bool venus = CL_KIND > 1.5;
    // noise in (longitude, latitude, height) coordinates; a whole number of
    // tiles around the planet so the date line has no seam. Zonal stretch:
    // eddies are drawn out along the bands by the shear
    float stretch = venus ? 2.0 : 4.0;
    float k1 = floor(2.0 * PI * re / (160.0 * stretch));
    vec3 q1 = vec3(lon / (2.0 * PI) * k1, lat * re / 160.0, hz / 40.0);
    vec4 nb = noise3(q1 + vec3(0.0, 0.0, atm_cl.x * 2e-6));
    // turbulence warps the map lookup: wavy band edges, festoons, eddies
    vec2 uv = vec2(fract(lon / (2.0 * PI)), 0.5 - lat / PI);
    vec2 warp = (nb.gb - 0.5) * vec2(0.006, 0.003) * (venus ? 2.0 : 1.0);
    vec3 col = texture2D(weather, uv + warp).rgb;
    float lum = dot(col, vec3(0.3, 0.55, 0.15));
    float hr = (h - CL_BOT) / (CL_TOP - CL_BOT);
    // billowy cells on the tops (~25 Earth-km), faded once sub-pixel
    float fc = smoothstep(0.5, 3.0, fe);
    float cell = 0.5;
    if (fc < 1.0) {
        float k2 = floor(2.0 * PI * re / (36.0 * stretch * 0.5));
        vec4 n2 = noise3(vec3(lon / (2.0 * PI) * k2, lat * re / 36.0, hz / 10.0) + vec3(0.37, 0.0, atm_cl.x * 5e-6));
        cell = mix(n2.r * 0.7 + n2.g * 0.3, 0.5, fc);
    }
    // fine curls (~5 Earth-km)
    float fine = 0.5;
    float ff = smoothstep(0.1, 0.8, fe);
    if (ff < 1.0) {
        float k3 = floor(2.0 * PI * re / 12.0);
        fine = mix(noise3(vec3(lon / (2.0 * PI) * k3, lat * re / 6.0, hz / 3.0) + vec3(0.71)).g, 0.5, ff);
    }
    float top;
    if (venus) {
        // a nearly level deck: gentle undulation, little contrast
        top = 0.8 + 0.12 * (nb.r - 0.5) + 0.06 * (cell - 0.5) + 0.03 * (fine - 0.5);
    } else {
        // zones ride high, belts sit deep; convective storms bubble up in the zones
        top = 0.35 + 0.45 * smoothstep(0.3, 0.75, lum) + 0.18 * (nb.r - 0.5) + 0.2 * (cell - 0.5) + 0.08 * (fine - 0.5);
    }
    float soft = venus ? 0.25 : 0.06;
    float d = 1.0 - smoothstep(top - soft, top, hr);
    if (d <= 0.0) return 0.0;
    // colour: the map, with the eddy texture as small brightness variations
    vec3 c = pow(max(col, vec3(0.0)), vec3(2.2));
    // the maps are processed composites with flattened contrast; photos from
    // close by (Juno, Cassini) show deeper belt colour
    float cl0 = dot(c, vec3(0.3, 0.55, 0.15));
    c = max(mix(vec3(cl0), c, 1.35), vec3(0.0));
    c *= mix(0.75, 1.05, smoothstep(0.25, 0.7, lum));
    float tex = 1.0 + 0.35 * (cell - 0.5) + 0.15 * (fine - 0.5);
    if (venus) {
        // in visible light Venus is a pale, almost uniform cream: the map's
        // contrast is mostly ultraviolet markings, so keep only a trace of it
        float l = dot(c, vec3(0.3, 0.55, 0.15));
        c = mix(vec3(0.8, 0.74, 0.56), c / max(l, 1e-3) * 0.7, 0.15);
        tex = 1.0 + 0.08 * (cell - 0.5);
    }
    cl_alb = c * tex;
    return venus ? d * 0.5 : d;
}

float cloud_density(vec3 p, float fp) {
    if (CL_KIND > 0.5) return deck_density(p, fp);
    cl_alb = vec3(1.0);
    float h = length(p) - atm_a.x;
    if (h < CL_BOT || h > CL_TOP) return 0.0;
    // the ground under the clouds: they ride up over high ground (a 4 km plateau
    // has its cumulus at ~5 km, not inside the hills), merging back toward the
    // tropopause, which stays put
    vec4 tc = climate_at((atm_body * vec4(p, 0.0)).xyz);
    float lift = tc.r * 6.0 * 0.9;
    h -= lift * (1.0 - h / CL_TOP);
    if (h < CL_BOT) return 0.0;
    vec3 bf = wind_pos(p);
    vec4 w = weather_at(bf);
    float cov = clamp(w.r * atm_mie.w, 0.0, 1.0);
    float fr = clamp(w.a * min(atm_mie.w, 1.5), 0.0, 1.0);
    // weather follows the terrain: deserts and rain shadows dry out, air forced
    // up windward slopes builds cloud along the ranges, the lee side clears
    float oro = tc.g * 2.0 - 1.0;
    float arid = tc.b;
    cov = cov * (1.0 - 0.85 * arid) + 0.55 * max(oro, 0.0) * (1.0 - 0.6 * arid);
    cov = clamp(cov * (1.0 - 0.55 * max(-oro, 0.0)), 0.0, 1.0);
    fr *= 1.0 - 0.6 * arid;
    if (cov < 0.02 && fr < 0.02) return 0.0;
    // forced ascent over the ranges: heaped cumulus and towers rather than a flat deck
    float ty = clamp(w.g + 0.3 * max(oro, 0.0) * tc.a, 0.0, 1.0);
    // ~40 km clusters: groups of cells, storm cores, anvil extent
    // (two tiling samples at incommensurate scales and orientations, so no grid shows)
    vec4 nc = noise3(bf / 150.0 + vec3(17.0, 3.0, 9.0));
    vec4 nd = noise3(mat3(0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6) * bf / 97.0);
    float cl0 = clamp(remap(nc.r, (nc.g * 0.7 + nc.b * 0.3) - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
    float cl1 = clamp(remap(nd.r, (nd.g * 0.7 + nd.b * 0.3) - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);
    float cluster = clamp((cl0 + cl1 - 1.0) * 1.3 + 0.5, 0.0, 1.0);
    // ~3 km cells (individual cumulus, stratocumulus lumps); fade when sub-pixel
    float fc = smoothstep(0.5, 2.5, fp);
    float cell = 0.5;
    if (fc < 1.0) {
        vec4 n = noise3x(bf + vec3(0.0, 0.0, atm_cl.x * 22e-6), 22.0, 1.0);
        float wl = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
        cell = mix(clamp(remap(n.r, wl - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0), 0.5, fc);
    }
    // from far away the 15 km cells' finer octaves are sub-pixel too: widen the spread
    // so a stratocumulus deck becomes a soft textured sheet, not a binary mask with holes
    float spread = 0.32 * fc + 0.3 * smoothstep(2.0, 8.0, fp);
    float far = 0.0;   // how much of the result is an area average
    // ~15 km cells: stratocumulus cells, cumulonimbus clusters
    vec4 nm = noise3x(bf + vec3(180.0, 420.0, 60.0), 60.0, 1.0);
    float med = clamp(remap(nm.r, (nm.g * 0.6 + nm.b * 0.4) - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0);

    // ---- fair-weather (trade) cumulus: ~1 km cells lined up in streets along the wind
    float fw = smoothstep(0.12, 0.3, ty) * (1.0 - smoothstep(0.5, 0.68, ty));
    if (fw > 0.0) {
        float fs = smoothstep(0.35, 1.6, fp);
        float small = 0.5;
        if (fs < 1.0) {
            vec4 ns = noise3x(bf + vec3(63.0, 28.0, 14.0 + atm_cl.x * 21e-6), 7.0, 1.12);
            small = mix(clamp(remap(ns.r, (ns.g * 0.6 + ns.b * 0.4) - 1.0, 1.0, 0.0, 1.0), 0.0, 1.0), 0.5, fs);
        }
        // roll vortices: bands ~6 km apart running east-west, broken every few tens of km
        vec3 nn = normalize(bf);
        vec3 east = normalize(vec3(-nn.y, nn.x, 0.0) + vec3(1e-6));
        float across = dot(bf, cross(nn, east));
        float along = dot(bf, east);
        float roll = 0.5 + 0.5 * sin(across * 1.05 + 2.0 * nm.g);
        float st = noise3(vec3(along / 90.0, across / 14.0, 0.37)).r;
        // (rolls only hint at streets: at full strength they drew rows of dashes from orbit)
        float org = mix(0.5, roll * 0.25 + st * 0.5 + 0.12, 1.0 - smoothstep(0.6, 3.0, fp));
        // real fields are organised on every scale (cloud sizes follow a power law,
        // N(D) ~ D^-2): mesoscale lifting decides where puffs merge into large
        // clumps and where clear gaps open, the small cells only shape them.
        // (small cells alone drew an even salt-and-pepper field of dots)
        cell = mix(cell, small * 0.55 + org * 0.2 + med * 0.4 + cluster * 0.28 - 0.22, fw);
        // a sparse puff field's threshold sits in the noise's upper tail: a wide
        // stand-in spread puts far too much mass above it, and from orbit the
        // field turned into a grey near-overcast veil. Use the noise's real spread.
        spread *= 1.0 - 0.6 * fw;
    }
    // between thunderstorm towers the shallow cumulus is scattered, not a sheet
    float cbw = smoothstep(0.68, 0.95, ty) * smoothstep(0.15, 0.5, cov);
    float covs = mix(cov, cov * 0.32, cbw);

    // ---- convective family: stratocumulus, cumulus, towering cumulus, cumulonimbus
    float d = 0.0;
    float topk = ty < 0.35 ? mix(2.2, 3.4, ty / 0.35) : mix(3.4, CL_TOP - 0.4, smoothstep(0.35, 1.0, ty));
    // towers grow out of the strongest clusters
    float top = CL_BOT + (topk - CL_BOT) * mix(1.0, 0.45 + 0.75 * cluster, smoothstep(0.3, 0.6, ty));
    // real cumulus fields are not one height: most cells stop at 1-3 km, but where
    // mesoscale lift is strongest some grow into congestus (4-7 km) and a few punch
    // up to 9-10 km (~30 000 ft). Growth comes from the same noise that clumps the
    // field, so the tall ones rise out of the big clusters. Stratocumulus stays flat.
    float conv = smoothstep(0.08, 0.4, ty) * smoothstep(0.08, 0.3, cov);
    // life cycle: a cumulus grows, towers and collapses again within an hour or so;
    // a slowly drifting noise in time makes cells rise and decay rather than sit frozen
    float life = noise3(bf / 35.0 + vec3(0.0, 0.0, atm_cl.x / 5400.0)).r;
    float grow = smoothstep(0.42, 0.82, med * 0.45 + cluster * 0.55 + 0.35 * (cell - 0.5) + 0.3 * (life - 0.5));
    float gtop = mix(4.0, CL_TOP - 1.3, grow * grow);
    top = max(top, mix(top, gtop, grow * conv));
    // cloud bases vary a few hundred metres from cloud to cloud and cluster to
    // cluster (moisture and lift differ): at one exact height, distant bases merged
    // into a single ruler-straight dark line along the horizon
    // (plus a 100-150 km term: far away the cells are averaged out, and the bases
    // of a whole distant field still lined up into straight dark streaks)
    // (offset up so it never dips under CL_BOT, where the layer's hard floor would
    // cut every low base to one flat height again)
    float bvar = max(0.6 + 0.35 * (med - 0.5) + 0.25 * (cell - 0.5) + 0.9 * (nd.b - 0.5) + 0.6 * (nc.a - 0.5), 0.0);
    top = min(top + 0.7 * bvar, CL_TOP - 0.2);   // higher bases, higher tops: same depth
    float hr = (h - CL_BOT - bvar) / (top - CL_BOT - bvar);
    if (hr < 1.0 && cov > 0.02) {
        float sc = 1.0 - smoothstep(0.0, 0.35, ty);   // stratocumulus: flat lumpy deck
        // stratocumulus: closed cells ~15 km across, lumpy inside
        // cumulus: clumps from the mesoscale (15-150 km), individual cells inside them
        float x = mix(med * 0.4 + cluster * 0.32 + cell * 0.6 - 0.04, med * 0.55 + cell * 0.35 + 0.3, sc);
        // threshold rises with height: flat bases, rounded (cauliflower) domes
        float near = 1.0 - smoothstep(0.06, 0.4, fp);
        // (- 0.08 near: the deep erosion up close eats volume the far LOD keeps)
        float thr = 0.98 - covs * 0.8 + mix(0.55 * hr * hr * (1.0 - 0.45 * grow * conv) + 0.3 * grow * conv * smoothstep(0.7, 1.0, hr), 0.25 * hr, sc) + 0.08 * fw - 0.08 * near;
        // small cumulus have crisp edges: a narrow ramp
        // resolved up close the body ramps in gently (a density gradient from rim
        // to core), so the detail noise below can carve whole cauliflower lobes
        // out of it instead of only nibbling a razor-thin rim
        d = soft_ramp(x, thr, thr + mix(mix(0.16, 0.08, fw), 0.26, near), spread) * smoothstep(0.0, 0.05, hr);
        far = fc;
    }
    // ---- cumulonimbus: wide towers to the tropopause, flat anvils spreading far
    // beyond them, an overshooting dome over the strongest updrafts
    if (cbw > 0.0) {
        float core = med * 0.65 + cluster * 0.55;
        float hn2 = (h - CL_BOT) / (CL_TOP - 0.8 - CL_BOT);
        // towers narrow a little with height; billowy flanks from the cell noise
        // towers only over the strongest cores, with clear gaps (and the shallower
        // field) between them: from orbit an ITCZ cluster is towers and anvils, not one slab
        float tt = 1.08 - 0.45 * cbw + 0.12 * hn2;
        float tower = soft_ramp(core + 0.3 * (cell - 0.5), tt, tt + 0.1, spread * 0.5)
            * smoothstep(0.0, 0.03, hn2) * (1.0 - smoothstep(0.98, 1.0, hn2));
        // overshooting top: a dome above the anvil where the core is strongest
        float dome = soft_ramp(core, 1.12 - 0.1 * cbw, 1.2, spread * 0.3) * smoothstep(1.06, 0.98, hn2) * step(0.95, hn2);
        // anvil: a sheet in the top ~15 % of the column, much wider than the tower
        float an = smoothstep(0.8, 0.87, hn2) * (1.0 - smoothstep(0.95, 1.0, hn2));
        // (thinner and less extensive than before: merged anvils hid the towers under a flat white sheet)
        float anvil = soft_ramp(core * 0.55 + cluster * 0.55 + cell * 0.2, 1.1 - 0.42 * cbw, 1.4 - 0.42 * cbw, spread * 0.3) * an * 0.32;
        d = max(d, max(max(tower, dome) * cbw, anvil * cbw));
    }
    // ---- frontal layer (altostratus / nimbostratus): streaky sheets 2.5–7 km with
    // a lumpy, uneven top (embedded convection) that catches low sun
    if (fr > 0.02 && h > 2.0 && h < 8.5) {
        vec3 q = vec3(bf.x / 80.0, bf.y / 80.0, bf.z / 28.0);
        vec4 n = noise3(q + vec3(5.0, 11.0, 2.0));
        float st = n.r * 0.55 + n.g * 0.3 + cell * 0.25;
        float base = 2.6 + 1.2 * n.b;
        float ftop = 4.6 + 2.6 * fr * n.g + 1.6 * (cell - 0.5) + 0.8 * (cluster - 0.5);
        float vp = smoothstep(base - 0.3, base + 0.4, h) * (1.0 - smoothstep(ftop - 0.9, ftop, h));
        float f = soft_ramp(st, 1.0 - fr * 0.75, 1.15 - fr * 0.75, spread * 0.6) * vp;
        // (thicker where the stratiform rain is heavy: a cyclone's bands are solid sheets)
        f *= mix(0.35 + 0.9 * cell, 0.8, fc) * mix(0.6, 1.4, smoothstep(0.6, 1.0, fr));
        d = max(d, f);
    }
    if (d <= 0.0) return 0.0;
    // ~300 m detail: wispy bases, billowy tops; fades out when sub-pixel
    // (kept to ~0.15-0.8 km pixels: fading it at 0.06 left cumulus seen from 20-50 km as
    // flat white cotton blobs with no lit domes or shaded crevices)
    float fd = smoothstep(0.15, 0.8, fp);
    if (fd < 1.0) {
        vec4 n = noise3x(bf + vec3(0.0, 0.0, atm_cl.x * 4e-5), 2.0, 1.0);
        float df = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
        // ~60 m curls on edges seen up close (from the ground or a plane)
        float ff = smoothstep(0.004, 0.03, fp);
        if (ff < 1.0) df = mix(df * 0.88 + noise3(bf / 0.55 + vec3(atm_cl.x * 1e-4)).g * 0.12, df, ff);
        // wispy at the base, billowy (cauliflower) further up
        df = mix(df, 1.0 - df, clamp(hr * 4.0, 0.0, 1.0));
        // deep erosion: rounded lobes (Worley spheres) bitten out of the gradient,
        // then a narrow ramp so each lobe has a crisp, solid-looking surface
        // (erosion bites the rims only: a cloud's interior stays solid instead of
        // crumbling into a field of separate crumbs)
        // (df * 0.45: the noise only rounds off the surface into smooth lobes; deeper
        // erosion punched blue-sky pinholes through the body that read as grain)
        float er = clamp(remap(d, df * 0.55, 1.0, 0.0, 1.0), 0.0, 1.0);
        // (a soft rim: real cumulus edges are fuzzy wisps, and a razor-thin ramp
        // aliased into stair-steps at reduced cloud resolution)
        // (0.18: at 0.3 the rims faded over several pixels from 8-30 km, edge sharpness
        // ~0.01 against ~0.03 in photos)
        er = smoothstep(0.0, 0.3, er);   // smooth, rounded surfaces (like a subdivided mesh), no crumbs
        // resolved up close, a cumulus is far denser than its area average:
        // sharp edges and bright, solid-looking domes instead of soft smoke
        d = mix(er * 2.2, d * 0.82, fd);
    }
    // an area average of opaque puffs lets light through the gaps: convert the
    // covered fraction to an equivalent thin density over the layer
    if (far > 0.0 && cl_thin > 0.5) {
        float layer = max(top - CL_BOT, 0.8);
        float thin = -log(1.0 - 0.96 * clamp(d, 0.0, 1.0)) / (SIGMA * layer * 0.6);
        // ...but where the puffs merge into a solid mass (high cover) it has a top
        // surface the sun shades and the eye sees, as in a photo: keep it dense
        // only sparse fields thin out: a broken deck seen from orbit keeps its
        // body (thinned plates inside it drew flat grey "leopard spots")
        float sparse = max(fw, 1.0 - smoothstep(0.25, 0.55, cov));
        d = mix(d, min(thin, d), far * sparse * (1.0 - smoothstep(0.4, 0.75, d)));
    }
    // whole regions ~30-80 km across differ in optical thickness: thin, low cloud next
    // to thick convective tops (from orbit a uniform deck read as flat; between-region
    // spread 6 against 12-25 in ISS photos)
    vec4 nrg = noise3(bf / 300.0 + vec3(5.0, 11.0, 2.0));
    d *= mix(0.45, 1.5, smoothstep(0.3, 0.65, nrg.g * 0.7 + nrg.b * 0.3));
    return d;
}

float light_od(vec3 p, float fp) {
    // where the view sees a far field as its area average (a thin veil standing in
    // for puffs and the gaps between them), the light must see the same average:
    // lit through full-density puffs the veil came out as a dark grey band at the
    // distance where the switch happens
    cl_thin = fp > 1.2 ? 1.0 : 0.0;
    float od = 0.0;
    // starts fine and keeps the view's detail level for the first steps, so the
    // billows on a cloud's top shadow each other (cauliflower relief) instead of
    // the light seeing a smoothed blob
    float stp = 0.06 * CL_S;
    vec3 q = p - atm_sun.xyz * stp * cl_jit;
    vec3 l = atm_sun.xyz;
    for (int j = 0; j < 7; j++) {
        q += l * stp;
        od += cloud_density(q, max(fp, stp * 0.35)) * stp;
        stp *= 1.8;
    }
    cl_thin = 1.0;
    // (x1.5: the light path through a cumulus is denser than the view's smoothed
    // density; at x1 the flanks facing away from the sun stayed nearly as white as
    // the sunlit tops seen from above)
    return od * SIGMA * 1.6;
}

// raymarch the cloud layer between c0 and c1: rgb luminance, a transmittance
vec4 march_clouds(vec3 ro, vec3 rd, float c0, float c1, float jitter, out float tdepth) {
    vec3 L = vec3(0.0);
    float T = 1.0;
    float wsum = 0.0, tsum = 0.0;
    float nu = dot(rd, atm_sun.xyz);
    float len = min(c1 - c0, 220.0 * CL_S);
    // steps grow in proportion to distance (a constant size on screen): tens of
    // metres in the cloud just overhead, kilometres near the horizon or from orbit
    bool above = length(ro) > atm_a.x + CL_TOP;
    // sun gain: brighter tops from above, rising with altitude (at 12 everywhere the
    // 30 km view clipped into a flat white plateau, while from orbit the brightest tops
    // still fell short of the clip at 225-240)
    float sgain = above ? mix(9.0, 13.5, smoothstep(40.0, 300.0, length(ro) - atm_a.x)) : 8.0;
    // from above, where the weather holds only low cloud (no fronts, no towers),
    // start at the top of the low clouds instead of the shell top: the steps then
    // go to the cumulus themselves (finer, less noisy) rather than to empty air
    if (above && CL_KIND < 0.5) {
        vec4 w0 = weather_at(wind_pos(ro + rd * c0));
        vec4 w1 = weather_at(wind_pos(ro + rd * (c0 + len)));
        float fr = max(w0.a, w1.a) * min(atm_mie.w, 1.5);
        float ty = max(w0.g, w1.g);
        if (fr < 0.02 && ty < 0.08) {   // (above that, cumulus can tower to ~10 km: the skip sliced their tops flat)
            vec3 g0 = (atm_body * vec4(ro + rd * c0, 0.0)).xyz, g1 = (atm_body * vec4(ro + rd * (c0 + len), 0.0)).xyz;
            float lm = max(climate_at(g0).r, climate_at(g1).r) * 6.0 * 0.9;
            float tl = sphere_hit(ro, rd, atm_a.x + 3.9 + lm + 0.3).x;
            if (tl > c0 && tl < 1e8) { len -= tl - c0; c0 = tl; }
        }
    }
    float c0s = max(c0, 0.4 * CL_S);
    float nsteps = floor((above ? float(CL_STEPS) : float(CL_STEPS_MAX)) * clamp(atm_q.x, 0.25, 1.5));
    float gr = pow((c0s + len) / c0s, 1.0 / nsteps) - 1.0;
    float t = c0 + max(c0s * gr, 0.02 * CL_S) * jitter;
    cl_jit = jitter;
    // sky light: Earth's blue sky; above a gas giant's or Venus's deck the light
    // comes mostly from the deck itself
    vec3 sky = CL_KIND > 0.5 ? vec3(0.5, 0.48, 0.44) : vec3(0.32, 0.5, 0.95);
    for (int i = 0; i < CL_STEPS_LOOP; i++) {
        if (float(i) >= nsteps) break;
        // (t - c0 + c0s): the series gr was sized for, also when the march starts at
        // the camera (inside the cloud shell, c0 = 0); t alone would run out of steps
        // short of clouds below a plane or a high-flying craft
        float dt = max((t - c0 + c0s) * gr, 0.02 * CL_S);
        if (T < 0.02 || t > c0 + len) break;
        vec3 p = ro + rd * t;
        // a pixel's footprint stretches along the ray where it grazes the layer
        // (distant clouds near the horizon): average over the geometric mean
        // (from below, a distant cloud's side is a surface, not a stretched footprint)
        float graze = above ? abs(dot(rd, normalize(p))) : 1.0;
        float fp = t * atm_cl.y / sqrt(clamp(graze, 0.03, 1.0));
        // detail finer than the step along the ray can't be sampled: one step lands
        // in a lobe, the next in a gap, and every pixel draws a different pattern
        // (a grainy, pixelated speckle across distant cloud banks). Smooth the
        // detail to what the steps can resolve.
        fp = max(fp, dt * 0.12);
        float d = cloud_density(p, fp);
        if (d > 0.0) {
            vec3 alb = cl_alb;
            float ext = d * SIGMA;
            float od = light_od(p, fp);
            cl_jit = fract(cl_jit + 0.618034);
            vec3 sunc = sun_trans(p) * E_SUN;
            // multiple-scattering octaves (brighter, softer interiors) and silver lining
            float ms = 0.0;
            float a = 1.0, b = 1.0, g = 1.0;
            // (from above, octaves falling 0.38x give the flanks away from the sun their
            // shade; from below the same falloff crushed the bases to a grey slab: the
            // diffuse light through a cloud is what lights its base)
            float af = above ? 0.3 : 0.5;
            // (from above the first octave's shadowing is steeper: at 0.38 / 1.0 the tops
            // were bright but flat, interior contrast ~6 against >= 10 in photos)
            float ob = above ? 1.3 : 1.0;
            for (int k = 0; k < 4; k++) {
                ms += a * exp(-od * b * ob) * (phase_hg(nu, 0.72 * g) * 0.7 + phase_hg(nu, -0.25 * g) * 0.3);
                // (b falls by 0.5 per octave, not 0.4: light leaking through a thick
                // cumulus kept its base nearly as bright as its top seen from below)
                a *= af; b *= 0.5; g *= 0.5;
            }
            float powder = 1.0 - 0.8 * exp(-ext * 0.8 * CL_S);
            float hn = clamp((length(p) - atm_a.x - CL_BOT) / (6.0 * CL_S), 0.0, 1.0);
            float day = smoothstep(-0.12, 0.3, dot(normalize(p), atm_sun.xyz)) * atm_sun.w;
            // sky light from above, less of it deep inside and under the cloud
            // (a cloud's shaded flanks are several times darker than its sunlit
            // tops: that contrast is what makes a cloud field look 3-D from above)
            // (floored: skylight reaches a tall tower's flanks and base from the side and below,
            // whatever the column of cloud between it and the sun; unfloored they went black)
            vec3 amb = (sky * (0.3 + 0.35 * hn) + vec3(0.2) * (1.0 - hn) * 0.3) * day * E_SUN * 0.02 * max(exp(-od * 0.12), 0.3)
                // light bounced off the ground and the cloud field lights the bases grey, not black
                + vec3(0.85, 0.88, 0.92) * day * E_SUN * 0.005 * (1.0 - hn)
                    // seen edge-on from far away, a field's bases blend with the lit flanks
                    // and the bright haze between them, not one dark slab: without this the
                    // distant bases drew straight dark streaks along the horizon
                    * (1.0 + 2.0 * smoothstep(15.0, 70.0, t) * float(!above));
            // (sunlit tops of real cumulus sit at the white point: 245-255 in a photo)
            vec3 S = sunc * ms * powder * sgain + amb;
            float tr = exp(-ext * dt);
            float w = T * (1.0 - tr);
            // aerial perspective between where the ray entered the cloud layer and this
            // sample: near the horizon that is up to 200 km of air, which turns a distant
            // cumulus base pale blue-grey (without it they drew dark smears at the horizon)
            vec3 lc = S * alb;
            if (CL_KIND < 0.5) {
                float hh = max(length(p) - atm_a.x, 0.0);
                vec3 hr_ = atm_ray.rgb * exp(-hh / atm_a.z);
                vec3 hm_ = atm_mie.rgb * exp(-hh / atm_a.w);
                vec3 hext = hr_ + atm_mext.rgb * exp(-hh / atm_a.w);
                vec3 lsat = sunc * (hr_ * phase_r(nu) + hm_ * (phase_hg(nu, atm_ray.w) + 0.08) + (hr_ + hm_) * 0.015) / max(hext, vec3(1e-6));
                // (x2.5 from below: in a real view along the cloud layer, the boundary-layer haze
                // under and among the clouds is far thicker than the clean air the profile
                // gives at their height; distant bases melt into the bright horizon haze)
                vec3 th = exp(-hext * max(t - c0, 0.0) * (above ? 1.0 : 2.5));
                lc = lc * th + lsat * (1.0 - th);
            }
            L += lc * w;
            wsum += w;
            tsum += t * w;
            T *= tr;
        }
        t += dt;
    }
    tdepth = wsum > 1e-4 ? tsum / wsum : c1;
    return vec4(L, T);
}


// thin cirrus sheet: rgb luminance, a opacity.
// Real cirrus is ice falling out of small generating heads and being drawn into long
// fibres by the wind shear: hooked "mares' tails" (uncinus), parallel threads
// (fibratus), dense tufts (spissatus), a milky veil where it's widespread
// (cirrostratus) and now and then ripples of tiny cells (cirrocumulus).
vec4 cirrus(vec3 ro, vec3 rd, float t) {
    vec3 p = ro + rd * t;
    vec3 bf = wind_pos(p);
    float c = weather_at(bf).b;
    float ofl = tc_outflow(bf);
    if (c < 0.02 && ofl < 0.005) return vec4(0.0);
    // > 1: a cyclone's dense canopy, a solid sheet of ice cloud
    float canopy = clamp(c - 1.0, 0.0, 1.0);
    c = min(c, 1.0);
    float fp = t * atm_cl.y;
    float tm = atm_cl.x;
    // a local frame along the upper wind (west to east) and across it
    vec3 nn = normalize(bf);
    vec3 east = normalize(cross(vec3(0.0, 0.0, 1.0), nn) + vec3(1e-4, 0.0, 0.0));
    vec3 north = cross(nn, east);
    float u = dot(bf, east), v = dot(bf, north);
    // patches of cirrus ~100-300 km, slowly evolving
    vec4 big = noise3(vec3(u / 160.0, v / 110.0, tm * 2e-5));
    // warp: the fibres curl and hook where the generating heads sit
    vec4 wp = noise3(vec3(u / 40.0, v / 18.0, 3.7 + tm * 4e-5));
    // (plus a 300-km meander: unwarped, the long strands ran ruler-straight across a whole view)
    vec4 mw = noise3(vec3(u / 300.0, v / 300.0, 1.9));
    float uw = u + (wp.r - 0.5) * 30.0;
    float vw = v + (wp.g - 0.5) * 20.0 + (mw.r - 0.5) * 160.0;
    // the hook: each streak bends across the wind toward its head
    vw += 6.0 * (wp.a - 0.5) * (wp.r - 0.5) * 4.0;
    // fibres on three scales, strongly stretched along the wind and ridged so they
    // read as threads: ~8 km strands (resolved even from orbit), ~3 km and ~1 km
    // threads up close. A real cirrus sheet is faint (optical depth ~0.03-0.3):
    // from orbit it only lightens the sea a little, in fibrous streaks.
    float f0 = ridge0(noise3(vec3(uw / 140.0, vw / 9.0, 2.7)).b);
    float f1 = 0.5, f2 = 0.5;
    float lod1 = smoothstep(0.4, 2.0, fp), lod2 = smoothstep(0.1, 0.6, fp);
    if (lod1 < 1.0) f1 = mix(ridge0(noise3(vec3(uw / 45.0, vw / 3.0, 1.3)).r), 0.5, lod1);
    if (lod2 < 1.0) f2 = mix(ridge0(noise3(vec3(uw / 14.0, vw / 0.9, 5.1)).g), 0.5, lod2);
    float fib = f0 * 0.45 + f1 * 0.35 + f2 * 0.2;
    // where it's sparse: separate wisps; where it's widespread: a veil with threads in it
    float cover = c * (0.55 + 0.9 * big.r) - 0.15;
    float wisps = soft_ramp(big.g * 0.3 + fib * 0.8, 1.0 - cover * 0.6, 1.3 - cover * 0.6, 0.12 + 0.1 * lod1);
    // (x0.6: a frontal band came out a +90 fog wedge over the sea; real ones are +15-30)
    float veil = smoothstep(0.6, 1.0, cover) * (0.06 + 0.12 * fib);
    // (contrast between filaments: at fib^2 the veil came out flat to +-2 from orbit)
    float d = max(wisps * (0.03 + 0.55 * fib * fib * fib), veil * (0.4 + 1.2 * f0 * f0));
    // break the strands up along their length (patches 50-100 km): unbroken they ran
    // across a whole orbital view like searchlight beams
    d *= smoothstep(0.3, 0.7, noise3(vec3(uw / 70.0, vw / 30.0, 4.4)).g + 0.15 * (big.r - 0.5));
    // visible strands: a narrow ridge ~1 km across the wind (1-3 px from orbit) that
    // modulates the density about its mean (~1), so the sheet reads as threads with
    // gaps instead of a flat veil. (Fed into the coverage threshold instead, its wide
    // spread tipped the wisps into a grey sheet over a whole ocean.)
    // (~4 km apart, ~1.5 km wide: a 1 km ridge faded to its mean at orbital pixel sizes)
    float sr = mix(ridge(noise3(vec3(uw / 140.0, vw / 30.0, 2.7)).g), 0.43, smoothstep(2.0, 5.0, fp));
    // (most of the ice in the threads, little between: at 0.3 + 1.6 sr on a faint veil
    // the threads were +-3 grey levels, invisible)
    d *= 0.15 + 2.6 * sr * sr;
    // cirrocumulus: patches of tiny rippled cells
    // (patches ~100 km, in ~10% of the cirrus: from big.b, a 10-km Worley, they sat
    // everywhere, and their 100-m cells, far below a pixel from orbit, averaged into a
    // grey veil with the ripples aliased into diagonal streaks)
    float ccp = smoothstep(0.66, 0.8, noise3(vec3(u / 900.0, v / 700.0, 3.3)).g) * smoothstep(0.2, 0.5, c);
    if (ccp > 0.0 && fp < 0.25) {
        float rip = 0.5 + 0.5 * sin(v * 6.0 + 3.0 * wp.r);
        float cc = noise3(vec3(u / 0.9, v / 0.6, 9.0)).g * 0.6 + rip * 0.4;
        d = max(d, ccp * smoothstep(0.62, 0.8, cc) * 0.5 * (1.0 - smoothstep(0.05, 0.25, fp)));
    }
    // a cyclone's canopy: thick, but striated by the outflow and lumpy over the towers
    float bumps = noise3(vec3(u / 18.0, v / 18.0, 6.1)).r;
    d = max(d, canopy * (0.5 + 0.25 * fib + 0.25 * bumps));
    // (not times fib: its ~0.5 km threads are sub-pixel from orbit and speckled the sheet)
    d = max(d, clamp(ofl, 0.0, 1.0) * 0.15);   // (0.3: its brightest 1% was +72 over the sea)
    d = clamp(d, 0.0, 0.95);
    if (d <= 0.003) return vec4(0.0);
    float nu = dot(rd, atm_sun.xyz);
    vec3 sunc = sun_trans(p) * E_SUN;
    float day = smoothstep(-0.12, 0.3, dot(normalize(p), atm_sun.xyz)) * atm_sun.w;
    // ice: strongly forward scattering, bright and white, faintly blue-lit from the sky
    vec3 col = sunc * (phase_hg(nu, 0.6) * 0.7 + 0.08) * 3.0 + vec3(0.32, 0.5, 0.95) * day * E_SUN * 0.03;
    // a cyclone's canopy is lumpy: overshooting tops ~5-15 km across stand up bright,
    // the troughs between them sit in shade (flat, the core read as an airbrushed disc)
    if (canopy > 0.0) {
        vec4 tb = noise3(vec3(u / 9.0, v / 9.0, 2.2 + tm * 3e-5));
        float relief = (tb.g - 0.47) * 1.4 + (noise3(vec3(u / 3.0, v / 3.0, 8.1)).b - 0.47) * 0.5 * (1.0 - smoothstep(0.5, 2.0, fp));
        col *= 1.0 + canopy * clamp(relief, -0.35, 0.3);
    }
    return vec4(col * d, d);
}

// altocumulus / altostratus: a thin mid-level sheet (~4-5 km) of small rounded
// cells, often in rows across the wind ("mackerel sky"), in patches ahead of
// fronts and in unsettled weather. From below the cells are grey in the middle
// with bright, thin edges; from above they're white.
const float AC_ALT = 4.6;
vec4 altocumulus(vec3 ro, vec3 rd, float t) {
    vec3 p = ro + rd * t;
    vec3 bf = wind_pos(p);
    vec4 w = weather_at(bf);
    float tm = atm_cl.x;
    vec3 nn = normalize(bf);
    vec3 east = normalize(cross(vec3(0.0, 0.0, 1.0), nn) + vec3(1e-4, 0.0, 0.0));
    vec3 north = cross(nn, east);
    float u = dot(bf, east), v = dot(bf, north);
    // where: ahead of / around fronts and in the mid-latitudes' unsettled air, as
    // patches 30-200 km across; rarely in the dry subtropics
    // (G, a Worley fBm, median 0.47 +- 0.15: the Perlin-Worley R channel's median is
    // 0.25 and it almost never passed 0.5, so the layer never formed anywhere)
    vec4 pn = noise3(vec3(u / 600.0, v / 450.0, 7.0 + tm * 3e-5));
    float amt = clamp(w.a * 1.3 + 0.2 * w.g * w.r + 0.2, 0.0, 1.0) * smoothstep(0.6, 0.72, pn.g + 0.25 * w.a);
    if (amt < 0.02) return vec4(0.0);
    float fp = t * atm_cl.y;
    // cells ~1-2 km, in rows across the wind where the shear is right
    float rows = smoothstep(0.4, 0.6, pn.b);
    vec4 wp = noise3(vec3(u / 25.0, v / 25.0, 2.0));
    float uw = u + (wp.r - 0.5) * 8.0, vw = v + (wp.g - 0.5) * 8.0;
    float lod = smoothstep(0.15, 1.2, fp);
    float cell = 0.4;
    if (lod < 1.0) {
        float n1 = noise3(vec3(uw / 4.0, vw / 4.0, 4.0 + tm * 1e-4)).g;   // ~0.5 km cells
        float n2 = noise3(vec3(uw / 1.5, vw / 1.5, 1.0)).b;
        float rip = 0.5 + 0.5 * sin(uw * 3.2 + 2.5 * wp.b);
        // (far off, unresolved: 0.4, under the cells' median 0.47, so the sheet averages
        // to its sparse coverage; at 0.5 it drew a milky veil over half of every orbit view)
        cell = mix(mix(n1 * 0.75 + n2 * 0.25, n1 * 0.45 + rip * 0.45 + n2 * 0.1, rows), 0.4, lod);
    }
    // (cell noise rarely passes 0.7: at 1.0 - amt * 0.55 the sheet never showed in any view)
    // (at most ~45 % cells: at 0.64 - amt * 0.3 a front's full amt filled ~70 % and,
    // unresolved from orbit, read as a smooth fog wedge along the front)
    float d = soft_ramp(cell, 0.7 - amt * 0.2, 0.9 - amt * 0.2, 0.22 * lod);
    // widespread: merges into a grey altostratus sheet
    // (only on a front's warm side: everywhere amt ran high, as over the whole ITCZ,
    // it laid a grey sheet over the ocean)
    // (thin and lumpy: altostratus is a grey sheet the sun shows through, not a white deck)
    d = max(d, smoothstep(0.7, 1.0, amt) * smoothstep(0.5, 0.9, w.a) * 0.3 * (0.6 + 0.8 * pn.b));
    d = clamp(d * 0.7, 0.0, 0.85);
    if (d <= 0.003) return vec4(0.0);
    bool below = length(ro) < atm_a.x + AC_ALT;
    float nu = dot(rd, atm_sun.xyz);
    vec3 sunc = sun_trans(p) * E_SUN;
    float day = smoothstep(-0.12, 0.3, dot(normalize(p), atm_sun.xyz)) * atm_sun.w;
    // thick cell centres block the sun seen from below; thin edges glow
    float thick = d * d;
    float lit = below ? (exp(-thick * 3.0) * (phase_hg(nu, 0.6) * 0.8 + 0.15) + 0.22) : (phase_hg(nu, 0.3) + 0.35);
    vec3 col = sunc * lit * 1.3 + vec3(0.32, 0.5, 0.95) * day * E_SUN * 0.03;
    return vec4(col * d, d);
}

// where a ray crosses the cloud shell before distance tb: (enter, leave)
vec2 cloud_span(vec3 ro, vec3 rd, float tb) {
    float rc = length(ro);
    vec2 outer = sphere_hit(ro, rd, atm_a.x + CL_TOP);
    vec2 inner = sphere_hit(ro, rd, atm_a.x + CL_BOT);
    float c0 = max(outer.x, 0.0);
    float c1 = min(outer.y, tb);
    if (rc < atm_a.x + CL_BOT) c0 = max(c0, inner.y);
    else if (inner.x > 0.0 && inner.x < 1e8) c1 = min(c1, inner.x);
    return vec2(c0, c1);
}

// all clouds along a ray up to tb: rgb luminance, a transmittance; tc: their mean depth
vec4 cloud_layer(vec3 ro, vec3 rd, float tb, float jitter, out float tc) {
    vec4 cl = vec4(0.0, 0.0, 0.0, 1.0);
    tc = tb;
    float rc = length(ro);
    vec2 cs = cloud_span(ro, rd, tb);
    if (cs.y > cs.x) cl = march_clouds(ro, rd, cs.x, cs.y, jitter, tc);
    // altocumulus (thin mid-level sheet): like the cirrus, layered by which side we're on
    // (tall towers poke through it; the order is approximate there)
    vec2 ac = sphere_hit(ro, rd, atm_a.x + AC_ALT);
    float tac = rc < atm_a.x + AC_ALT ? ac.y : ac.x;
    if (CL_KIND < 0.5 && tac > 0.0 && tac < tb && ac.x < 1e8) {
        vec4 c = altocumulus(ro, rd, tac);
        if (rc < atm_a.x + AC_ALT) cl = vec4(cl.rgb + cl.a * c.rgb, cl.a * (1.0 - c.a));
        else cl = vec4(c.rgb + (1.0 - c.a) * cl.rgb, cl.a * (1.0 - c.a));
        if (cl.a > 0.98) tc = tac;
    }
    // cirrus: behind the cumulus from below, in front of it from above
    vec2 ci = sphere_hit(ro, rd, atm_a.x + CI_ALT);
    float tci = rc < atm_a.x + CI_ALT ? ci.y : ci.x;
    if (CL_KIND < 0.5 && tci > 0.0 && tci < tb) {
        vec4 c = cirrus(ro, rd, tci);
        if (rc < atm_a.x + CI_ALT) cl = vec4(cl.rgb + cl.a * c.rgb, cl.a * (1.0 - c.a));
        else cl = vec4(c.rgb + (1.0 - c.a) * cl.rgb, cl.a * (1.0 - c.a));
        if (cl.a > 0.98) tc = tci;
    }
    return cl;
}

// The cloud pass's result at this pixel. Its alpha is −(transmittance + 0.25) where
// the ray hit the ground, so upsampling never mixes ground and sky texels across the
// horizon (that would blur and smear the limb).
// Returns alpha < 0 when no texel nearby is on our side of the horizon.
vec4 cloud_buffer(bool ground) {
    vec2 sz = vec2(atm_cl.w, atm_mode.y);
    vec2 lp = gl_FragCoord.xy * atm_mode.zw - 0.5;
    vec2 i = floor(lp);
    vec2 f = lp - i;
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int k = 0; k < 4; k++) {
        vec2 o = vec2(mod(float(k), 2.0), floor(float(k) / 2.0));
        vec4 c = texture2D(ctex, (clamp(i + o, vec2(0.0), sz - 1.0) + 0.5) / sz);
        bool g = c.a < -0.125;
        float w = (g == ground) ? (o.x > 0.5 ? f.x : 1.0 - f.x) * (o.y > 0.5 ? f.y : 1.0 - f.y) + 1e-4 : 0.0;
        c.a = g ? -c.a - 0.25 : c.a;
        acc += c * w;
        wsum += w;
    }
    if (wsum <= 0.0) return vec4(0.0, 0.0, 0.0, -1.0);
    return acc / wsum;
}

// everything between the camera and distance tmax along rd: luminance and transmittance
// Earth's airglow: the oxygen green line, a thin shell ~95 km up that glows all
// night. Seen edge-on it is the faint green band over the limb in night photos.
vec3 airglow(vec3 ro, vec3 rd, float tmax, float jitter) {
    if (CL_KIND > 0.5 || atm_oz.w < 0.5) return vec3(0.0);
    float R = atm_a.x + 95.0;
    vec2 o = sphere_hit(ro, rd, R + 6.0);
    if (o.y <= 0.0) return vec3(0.0);
    vec2 i = sphere_hit(ro, rd, R - 6.0);
    float acc = 0.0;
    for (int seg = 0; seg < 2; seg++) {
        // the parts of the ray inside the shell: in front of the inner sphere and beyond it
        float t0 = seg == 0 ? max(o.x, 0.0) : max(i.y, 0.0);
        float t1 = seg == 0 ? (i.y > 0.0 ? i.x : o.y) : (i.y > 0.0 ? o.y : 0.0);
        t1 = min(t1, tmax);
        if (t1 <= t0) continue;
        float dt = (t1 - t0) / 16.0;
        for (int k = 0; k < 16; k++) {
            float h = length(ro + rd * (t0 + dt * (float(k) + jitter))) - R;
            // (a ~5 km thick layer: seen edge-on it is a thin line, not a band)
            acc += exp(-h * h / 6.0) * dt;
        }
    }
    return vec3(0.30, 1.0, 0.36) * acc * 3.2e-5;
}

void render_ray(vec3 ro, vec3 rd, float tmax, float jitter, out vec3 L, out vec3 T) {
    L = airglow(ro, rd, tmax, jitter);
    T = vec3(1.0);
    vec2 top = sphere_hit(ro, rd, atm_a.y);
    if (top.y <= 0.0) return;
    float ta = max(top.x, 0.0);
    float tb = min(top.y, tmax);
    if (tb <= ta) return;
    vec4 cl = vec4(0.0, 0.0, 0.0, 1.0);
    float split = tb;
    if (atm_oz.w > 0.5) {
        float tc = tb;
        if (atm_mode.y > 0.5) {
            // accumulated by the cloud pass; only if the shell starts before what we hit
            vec2 cs = cloud_span(ro, rd, tb);
            vec2 ci = sphere_hit(ro, rd, atm_a.x + CI_ALT);
            float first = min(cs.y > cs.x ? cs.x : 1e9, ci.y > 0.0 && CL_KIND < 0.5 ? max(ci.x, 0.0) : 1e9);
            if (first < tb) {
                cl = cloud_buffer(tmax < 1e8);
                tc = first;
                // right at the horizon: march here rather than borrow the other side's clouds
                if (cl.a < 0.0) cl = cloud_layer(ro, rd, tb, jitter, tc);
            }
        } else {
            cl = cloud_layer(ro, rd, tb, jitter, tc);
        }
        if (cl.a < 0.995) split = clamp(tc, ta, tb);
    }
    vec3 L1, T1, L2, T2;
    scatter(ro, rd, ta, split, L1, T1);
    scatter(ro, rd, split, tb, L2, T2);
    L += L1 + T1 * (cl.rgb + cl.a * L2);
    T = T1 * cl.a * T2;
}

// ground albedo (imagery, display-referred) -> radiance on the tone curve's scale
// (~E_SUN / pi: a Lambertian ground under the same sun as the haze in front of it;
// at 4 the land drowned in haze from an airliner's height and looked dark from the ground)
#define GROUND_K 6.4
// linear radiance -> display, like a camera: a filmic curve (ACES fit: a toe
// that keeps dark ocean dark, a shoulder that rolls bright cloud off instead of
// clipping), then the sRGB-like gamma that lifts midtones and shadows
vec3 tonemap(vec3 L) {
    vec3 x = max(L, vec3(0.0)) * atm_cam.w;
    // (normalised so x = 3 reaches white: the bare fit only got there at x ~ 7, and
    // sunlit cloud tops stalled at 232-240 while a photo's sit at 245-255)
    vec3 f = clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14) * 1.048, 0.0, 1.0);
    return pow(f, vec3(1.0 / 2.2));
}

// fraction of sunlight that gets through the clouds to the point p on the ground;
// `fp`: pixel size there [km], the same LOD as the clouds themselves
float cloud_shadow(vec3 p, float fp) {
    if (CL_KIND > 0.5) return 1.0;
    vec3 l = atm_sun.xyz;
    float mu = max(dot(normalize(p), l), 0.08);
    float hp = length(p) - atm_a.x;
    float od = 0.0;
    // sunlight sees a cloud's full density (like light_od), not the view's area average
    cl_thin = 0.0;
    for (int k = 0; k < 5; k++) {
        // 1.7, 2.2, 3.7, 6.2, 9.7 km over the sea, raised with the cloud layer over high ground
        float ht = 1.7 + float(k) * float(k) * 0.5 + max(hp, 0.0) * 0.9 * (1.0 - 0.1 * float(k));
        if (ht > hp) od += cloud_density(p + l * (ht - hp) / mu, fp) * (0.7 + float(k) * 0.4);
    }
    cl_thin = 1.0;
    return exp(-od * 4.0);
}

float ign(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}
// white-noise hash (no line structure, unlike IGN, which showed through as
// diagonal stripes wherever the history could not average it away)
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
"#;

const VS: &str = r#"#version 100
attribute vec2 in_pos;
uniform vec4 rect;
varying highp vec2 v_ndc;
void main() {
    vec2 p = mix(rect.xy, rect.zw, in_pos);
    v_ndc = p;
    gl_Position = vec4(p, 0.0, 1.0);
}"#;

const FS_MAIN: &str = r#"
uniform vec4 view_f;   // forward, w: tan(fovy / 2)
uniform vec4 view_r;   // right, w: aspect
uniform vec4 view_u;   // up
varying highp vec2 v_ndc;
void main() {
    vec3 rd = normalize(view_f.xyz + view_r.xyz * v_ndc.x * view_f.w * view_r.w + view_u.xyz * v_ndc.y * view_f.w);
    vec3 ro = atm_cam.xyz;
    vec2 g = sphere_hit(ro, rd, atm_a.x);
    bool ground = g.y > 0.0 && g.x < 1e8;
    // rays that hit the ground belong to the globe, except within a few km of
    // grazing: there the mesh's flat edges fall short of the round horizon, so
    // draw an approximate ground (replacing what is behind) to fill the gap
    bool fill = false;
    if (ground && atm_mode.x > 0.5) {
        float b = length(cross(ro, rd));
        if (b < atm_a.x - atm_mext.w) discard;
        fill = true;
    }
    float tmax = ground ? max(g.x, 0.0) : 1e9;
    vec3 L, T;
    render_ray(ro, rd, tmax, hash12(gl_FragCoord.xy), L, T);
    vec3 col = tonemap(L);
    float tr = dot(T, vec3(0.333));
    if (fill) {
        vec3 p = ro + rd * tmax;
        vec3 n = normalize(p);
        float geo = dot(n, atm_sun.xyz);
        float day = smoothstep(-0.15, 0.35, geo) * atm_sun.w;
        vec3 sky = atm_ray.rgb / max(atm_ray.b, 1e-6) * 0.2 * day + 0.002;
        // sea, or (over land, from the climate map) a dry-grass tone, so the
        // slivers this shows through between terrain patches do not read as lines
        float landf = CL_KIND < 0.5 ? climate_at((atm_body * vec4(p, 0.0)).xyz).a : 0.0;
        vec3 gcol = mix(vec3(0.036, 0.08, 0.125), vec3(0.36, 0.32, 0.2), landf);
        vec3 gc = pow(gcol, vec3(2.2)) * (sun_trans(p) * 1.25 * max(geo, 0.0) + sky);
        col = tonemap(L + gc * T * GROUND_K);
        tr = 0.0;
    }
    if (!ground) {
        // the sun's disc, reddened by the air in front of it
        float nu = dot(rd, atm_sun.xyz);
        float disc = smoothstep(cos(atm_cl.z * 1.25), cos(atm_cl.z * 0.85), nu);
        col += (1.0 - exp(-T * disc * atm_sun.w * 60.0)) * (1.0 - tr * 0.5);
    }
    col += (hash12(gl_FragCoord.yx + 17.0) - 0.5) / 255.0;
    gl_FragColor = vec4(col, tr);
}"#;

// The clouds' shadow at the camera (for things not drawn by the globe shader).
const FS_PROBE: &str = r#"
varying highp vec2 v_ndc;
void main() {
    float s = atm_cam.w > 0.0 ? cloud_shadow(atm_cam.xyz, 0.02) : 1.0;
    gl_FragColor = vec4(s, s, s, 1.0);
}"#;

// Cloud pass 1: march one pixel of every k × k block of the full-resolution
// screen (which one rotates every frame) into a low-resolution buffer.
const FS_CLOUDS: &str = r#"
uniform vec4 view_f;   // forward, w: tan(fovy / 2)
uniform vec4 view_r;   // right, w: aspect
uniform vec4 view_u;   // up
uniform vec4 rs;       // xy: full-resolution size, z: k, w: march jitter offset
uniform vec4 rs2;      // xy: this buffer's size, zw: pixel offset inside each block this frame
varying highp vec2 v_ndc;
void main() {
    vec2 lp = floor(gl_FragCoord.xy);
    vec2 px = lp * rs.z + rs2.zw + 0.5;
    vec2 sj = vec2(fract(rs.w * 7.31 + 0.13), fract(rs.w * 3.77 + 0.71)) - 0.5;
    vec2 ndc = (px + sj) / rs.xy * 2.0 - 1.0;
    vec3 rd = normalize(view_f.xyz + view_r.xyz * ndc.x * view_f.w * view_r.w + view_u.xyz * ndc.y * view_f.w);
    vec3 ro = atm_cam.xyz;
    vec2 g = sphere_hit(ro, rd, atm_a.x);
    bool ground = g.y > 0.0 && g.x < 1e8;
    float tb = ground ? max(g.x, 0.0) : 1e9;
    vec2 top = sphere_hit(ro, rd, atm_a.y);
    vec4 cur = vec4(0.0, 0.0, 0.0, 1.0);
    if (top.y > 0.0) {
        float tc;
        // (per pixel and per frame white noise: IGN's diagonal structure, and
        // IGN sampled every k-th full-res pixel, showed as stripes and hatching)
        cur = cloud_layer(ro, rd, min(tb, top.y), hash12(lp + vec2(rs.w * 1731.0, rs.w * 977.0) + rs2.zw * 37.0), tc);
        if (!(all(greaterThan(cur, vec4(-1e4))) && all(lessThan(cur, vec4(1e4))))) cur = vec4(0.0, 0.0, 0.0, 1.0);
    }
    float ta = clamp(cur.a, 0.0, 1.0);
    gl_FragColor = vec4(max(cur.rgb, vec3(0.0)), ground ? -(ta + 0.25) : ta);
}"#;

// Cloud pass 2 (full resolution): the pixel marched this frame is blended into
// the history; the others reproject the history, clamped to the spread of the
// fresh samples around them so moving clouds do not ghost.
const FS_RESOLVE: &str = r#"
uniform sampler2D ccur;
uniform vec4 view_f;
uniform vec4 view_r;
uniform vec4 view_u;
uniform vec4 pview_f;  // previous frame's camera, same layout
uniform vec4 pview_r;
uniform vec4 pview_u;
uniform vec4 pcam;     // previous camera position [km], w: 1 = history valid
uniform vec4 rs;       // xy: full-resolution size, z: k, w: blend weight of a fresh sample
uniform vec4 rs2;      // xy: low-resolution size, zw: pixel offset marched this frame
varying highp vec2 v_ndc;

bool bad(vec4 v) {
    return !(all(greaterThan(v, vec4(-1e4))) && all(lessThan(v, vec4(1e4))));
}
// decode a texel: alpha < 0 marks rays that hit the ground
vec4 dec(vec4 c, out bool g) {
    g = c.a < -0.125;
    c.a = g ? -c.a - 0.25 : c.a;
    return c;
}
// previous frame's full-resolution result at uv, from texels on our side of the horizon
vec4 history(vec2 uv, bool ground) {
    vec2 lp = uv * rs.xy - 0.5;
    vec2 i = floor(lp);
    vec2 f = lp - i;
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int k = 0; k < 4; k++) {
        vec2 o = vec2(mod(float(k), 2.0), floor(float(k) / 2.0));
        vec4 c = texture2D(ctex, (clamp(i + o, vec2(0.0), rs.xy - 1.0) + 0.5) / rs.xy);
        if (bad(c)) continue;
        bool g;
        c = dec(c, g);
        if (g != ground) continue;
        float w = (o.x > 0.5 ? f.x : 1.0 - f.x) * (o.y > 0.5 ? f.y : 1.0 - f.y) + 1e-4;
        acc += c * w;
        wsum += w;
    }
    if (wsum < 0.05) return vec4(0.0, 0.0, 0.0, -1.0);
    return acc / wsum;
}
// this frame's low-res result interpolated at full-res pixel px: texel lp holds the
// ray through pixel lp*k + rs2.zw, so weight the four texels around (px - rs2.zw)/k
// (a block-constant pick drew every cloud edge as k x k stair-steps)
vec4 upsample(vec2 px, bool ground) {
    vec2 lp = (px - rs2.zw) / rs.z;
    vec2 i = floor(lp);
    vec2 f = lp - i;
    vec4 acc = vec4(0.0);
    float wsum = 0.0;
    for (int k = 0; k < 4; k++) {
        vec2 o = vec2(mod(float(k), 2.0), floor(float(k) / 2.0));
        vec4 c = texture2D(ccur, (clamp(i + o, vec2(0.0), rs2.xy - 1.0) + 0.5) / rs2.xy);
        bool g;
        c = dec(c, g);
        if (g != ground || c.a < 0.0) continue;
        float w = (o.x > 0.5 ? f.x : 1.0 - f.x) * (o.y > 0.5 ? f.y : 1.0 - f.y) + 1e-4;
        acc += c * w;
        wsum += w;
    }
    if (wsum < 0.02) return vec4(0.0, 0.0, 0.0, -1.0);
    return acc / wsum;
}
void main() {
    vec2 px = floor(gl_FragCoord.xy);
    vec2 ndc = (px + 0.5) / rs.xy * 2.0 - 1.0;
    vec3 rd = normalize(view_f.xyz + view_r.xyz * ndc.x * view_f.w * view_r.w + view_u.xyz * ndc.y * view_f.w);
    vec3 ro = atm_cam.xyz;
    vec2 g = sphere_hit(ro, rd, atm_a.x);
    bool ground = g.y > 0.0 && g.x < 1e8;
    float tb = ground ? max(g.x, 0.0) : 1e9;
    vec2 lp = floor(px / rs.z);
    vec2 sub = px - lp * rs.z;
    // fresh samples around this pixel (same side of the horizon): mean and spread
    vec4 m1 = vec4(0.0), m2 = vec4(0.0);
    float n = 0.0;
    vec4 own = vec4(0.0, 0.0, 0.0, -1.0);
    for (int k = 0; k < 9; k++) {
        vec2 o = vec2(mod(float(k), 3.0), floor(float(k) / 3.0)) - 1.0;
        vec2 q = clamp(lp + o, vec2(0.0), rs2.xy - 1.0);
        bool cg;
        vec4 c = dec(texture2D(ccur, (q + 0.5) / rs2.xy), cg);
        if (cg != ground) continue;
        float w = (k == 4) ? 2.0 : 1.0;
        m1 += c * w;
        m2 += c * c * w;
        n += w;
        if (k == 4) own = c;
    }
    bool fresh = all(equal(sub, rs2.zw)) && own.a >= 0.0;
    vec4 mean = n > 0.0 ? m1 / n : vec4(0.0, 0.0, 0.0, 1.0);
    vec4 sd = n > 0.0 ? sqrt(max(m2 / n - mean * mean, vec4(0.0))) : vec4(0.0);
    // in thin, nearly uniform cloud (open sea from orbit) the march's per-texel
    // noise is larger than the real structure and read as a 2x2 checker:
    // there, take the neighbourhood mean instead of the lone fresh sample
    float flat_ = 1.0 - smoothstep(0.004, 0.03, sd.a);
    // a smooth blur centred on this pixel (four bilinear taps half a block away):
    // the 3x3 texel mean is constant over each k x k block, and mixing it in drew
    // the whole cloud layer as a grid of 2x2 blocks
    vec4 blur = vec4(0.0);
    float nb = 0.0;
    for (int k = 0; k < 4; k++) {
        vec2 o = (vec2(mod(float(k), 2.0), floor(float(k) / 2.0)) - 0.5) * rs.z;
        vec4 c = upsample(px + o, ground);
        if (c.a < 0.0) continue;
        blur += c;
        nb += 1.0;
    }
    blur = nb > 0.0 ? blur / nb : mean;
    own = mix(own, blur, 0.8 * flat_);
    // light spatial denoise everywhere: the lone fresh sample carries the march's
    // jitter noise; a little of the 3x3 mean removes the speckle without blurring
    // edges much (the history then averages the rest over frames)
    // (edge-aware: only where this sample agrees with its surroundings; across a
    // cloud's rim it kept the edges soft)
    own = mix(own, blur, 0.3 * (1.0 - smoothstep(0.03, 0.12, abs(own.a - blur.a))));
    vec4 up = upsample(px, ground);
    if (up.a < 0.0) up = blur;
    vec4 outc = fresh ? own : up;
    if (pcam.w > 0.5) {
        vec2 cs = cloud_span(ro, rd, tb);
        float d = cs.y > cs.x ? 0.5 * (cs.x + cs.y) : 1e4;
        vec3 q = ro + rd * d - pcam.xyz;
        float z = dot(q, pview_f.xyz);
        if (z > 0.0) {
            vec2 puv = vec2(dot(q, pview_r.xyz) / (z * pview_f.w * pview_r.w), dot(q, pview_u.xyz) / (z * pview_f.w)) * 0.5 + 0.5;
            if (puv.x > 0.0 && puv.x < 1.0 && puv.y > 0.0 && puv.y < 1.0) {
                vec4 h = history(puv, ground);
                if (h.a >= 0.0) {
                    // (no clipping once the camera has settled, rs.w < 0.03: the clip box comes from
                    // this frame's noisy samples and yanked the history around every frame)
                    if (n > 0.0 && rs.w > 0.03) {
                        // variance clipping: keep history within what the fresh samples allow
                        vec4 lo = min(blur, up) - sd * 2.5 - vec4(vec3(0.01), 0.02);
                        vec4 hi = max(blur, up) + sd * 2.5 + vec4(vec3(0.01), 0.02);
                        h = clamp(h, lo, hi);
                    }
                    // (non-fresh pixels lean a little on the smooth upsample too, so a
                    // still camera does not freeze the history's blocks in place)
                    outc = fresh ? mix(h, own, rs.w) : mix(h, up, rs.w * 0.5);
                    // (scaled by the blend weight: at full strength it mixed a quarter of this
                    // frame's noisy samples into every pixel, every frame, and settled views shimmered)
                    outc = mix(outc, mix(outc, blur, 0.5), flat_ * min(1.0, rs.w * 3.0));
                    float r = ign(gl_FragCoord.yx + rs2.zw * 7.0) - 0.5;
                    outc.rgb += r * max(outc.rgb, vec3(1e-3)) * 2e-3;
                    outc.a += r * 2e-3;
                }
            }
        }
    }
    float ta = clamp(outc.a, 0.0, 1.0);
    gl_FragColor = vec4(max(outc.rgb, vec3(0.0)), ground ? -(ta + 0.25) : ta);
}"#;

#[repr(C)]
struct CloudU {
    rect: [f32; 4],
    atmo: AtmoU,
    view_f: [f32; 4],
    view_r: [f32; 4],
    view_u: [f32; 4],
    rs: [f32; 4],
    rs2: [f32; 4],
}

#[repr(C)]
struct ResolveU {
    rect: [f32; 4],
    atmo: AtmoU,
    view_f: [f32; 4],
    view_r: [f32; 4],
    view_u: [f32; 4],
    pview_f: [f32; 4],
    pview_r: [f32; 4],
    pview_u: [f32; 4],
    pcam: [f32; 4],
    rs: [f32; 4],
    rs2: [f32; 4],
}

/// What the previous cloud frame was rendered from.
#[derive(Clone, Copy)]
struct CloudHistory {
    body: usize,
    cam: [f32; 3],
    f: [f32; 4],
    r: [f32; 4],
    u: [f32; 4],
    time: f32,
}

/// The low-resolution march buffer and the full-resolution ping-pong history.
struct CloudTargets {
    full: (u32, u32),
    low: (u32, u32),
    cur: (TextureId, RenderPass),
    hist: [(TextureId, RenderPass); 2],
}

#[repr(C)]
struct SkyU {
    rect: [f32; 4],
    atmo: AtmoU,
    view_f: [f32; 4],
    view_r: [f32; 4],
    view_u: [f32; 4],
}

pub struct Atmospheres {
    pipeline: Pipeline,
    vb: BufferId,
    ib: BufferId,
    weather: TextureId,
    cnoise: TextureId,
    luts: HashMap<usize, (AtmoParams, TextureId)>,
    /// colour maps of bodies whose clouds take their colour from one
    albedo: HashMap<String, TextureId>,
    asset_dir: Option<std::path::PathBuf>,
    cloud_pipeline: Pipeline,
    resolve_pipeline: Pipeline,
    probe_pipeline: Pipeline,
    probe: (TextureId, RenderPass),
    /// the probe's last reading, smoothed: the camera's auto-exposure meters on it
    shade: f32,
    /// this frame's exposure relative to the body's base exposure (night and
    /// meter), for things that tone-map themselves (ship, ground scatter)
    pub exp_scale: f32,
    targets: Option<CloudTargets>,
    current: usize,
    history: Option<CloudHistory>,
    frame: u32,
    /// frames the camera has held still (clouds settle instead of shimmering)
    still: u32,
    black: TextureId,
    /// terrain / climate map (climate_map) and a neutral stand-in for other bodies
    climate: TextureId,
    neutral: TextureId,
}

pub fn fs_header() -> String {
    format!("#version 100\nprecision highp float;\n{GLSL}")
}

impl Atmospheres {
    /// `land`: Earth's terrain, to keep marine cloud decks over the sea.
    pub fn new(land: Option<&space_physics::terrain::Terrain>, asset_dir: Option<&std::path::Path>) -> Self {
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let mut uniforms = vec![UniformDesc::new("rect", UniformType::Float4)];
        uniforms.extend(uniform_descs());
        uniforms.extend(["view_f", "view_r", "view_u"].map(|n| UniformDesc::new(n, UniformType::Float4)));
        let fs = format!("{}{FS_MAIN}", fs_header());
        let shader = ctx
            .new_shader(
                ShaderSource::Glsl { vertex: VS, fragment: &fs },
                ShaderMeta { images: IMAGES.iter().map(|s| s.to_string()).collect(), uniforms: UniformBlockLayout { uniforms } },
            )
            .unwrap_or_else(|e| panic!("atmosphere shader: {e:?}"));
        let blend = BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::Value(BlendValue::SourceAlpha));
        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[VertexAttribute::new("in_pos", VertexFormat::Float2)],
            shader,
            PipelineParams {
                depth_test: Comparison::Always,
                depth_write: false,
                color_blend: Some(blend),
                alpha_blend: Some(BlendState::new(Equation::Add, BlendFactor::Zero, BlendFactor::One)),
                ..Default::default()
            },
        );
        let verts: [f32; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let vb = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&verts));
        let ib = ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&idx));
        let tex = |ctx: &mut dyn RenderingBackend, data: &[u8], w: usize, h: usize, wrap: TextureWrap| {
            ctx.new_texture_from_data_and_format(
                data,
                TextureParams {
                    width: w as u32,
                    height: h as u32,
                    format: TextureFormat::RGBA8,
                    wrap,
                    min_filter: FilterMode::Linear,
                    mag_filter: FilterMode::Linear,
                    ..Default::default()
                },
            )
        };
        let t0 = std::time::Instant::now();
        let (noise, weather) = std::thread::scope(|s| {
            let n = s.spawn(cloud_noise);
            let c = s.spawn(|| climate_map(land));
            let w = weather_map(land);
            (n.join().unwrap(), (w, c.join().unwrap()))
        });
        let (weather, climate) = weather;
        if std::env::var("VIEWER_DEBUG").is_ok() {
            eprintln!("cloud noise + weather in {:.2} s", t0.elapsed().as_secs_f64());
        }
        if let Ok(path) = std::env::var("VIEWER_DUMP_WEATHER") {
            // debugging aid: the generated weather map (R coverage, G type, B cirrus, A fronts)
            let _ = image::RgbaImage::from_raw(WEATHER_W as u32, WEATHER_H as u32, weather.clone()).map(|i| i.save(path));
        }
        if let Ok(path) = std::env::var("VIEWER_DUMP_CLIMATE") {
            // debugging aid: R ground height, G orographic lift, B aridity, A land
            let _ = image::RgbaImage::from_raw(CLIMATE_W as u32, CLIMATE_H as u32, climate.clone()).map(|i| i.save(path));
        }
        let cnoise = tex(ctx, &noise, 512, 512, TextureWrap::Clamp);
        let weather = tex(ctx, &weather, WEATHER_W, WEATHER_H, TextureWrap::Repeat);
        let climate = tex(ctx, &climate, CLIMATE_W, CLIMATE_H, TextureWrap::Repeat);
        let neutral = tex(ctx, &[0, 128, 0, 0], 1, 1, TextureWrap::Clamp);
        let f4s = |names: &[&str]| -> Vec<UniformDesc> {
            std::iter::once(UniformDesc::new("rect", UniformType::Float4))
                .chain(uniform_descs())
                .chain(names.iter().map(|n| UniformDesc::new(n, UniformType::Float4)))
                .collect()
        };
        let mk_pipe = |ctx: &mut dyn RenderingBackend, fs: &str, images: Vec<String>, uniforms: Vec<UniformDesc>| {
            let sh = ctx
                .new_shader(ShaderSource::Glsl { vertex: VS, fragment: &format!("{}{fs}", fs_header()) }, ShaderMeta { images, uniforms: UniformBlockLayout { uniforms } })
                .unwrap_or_else(|e| panic!("cloud shader: {e:?}"));
            ctx.new_pipeline(
                &[BufferLayout::default()],
                &[VertexAttribute::new("in_pos", VertexFormat::Float2)],
                sh,
                PipelineParams { depth_test: Comparison::Always, depth_write: false, ..Default::default() },
            )
        };
        let imgs: Vec<String> = IMAGES.iter().map(|s| s.to_string()).collect();
        let cloud_pipeline = mk_pipe(ctx, FS_CLOUDS, imgs.clone(), f4s(&["view_f", "view_r", "view_u", "rs", "rs2"]));
        let mut rimgs = imgs;
        rimgs.push("ccur".to_string());
        let resolve_pipeline = mk_pipe(ctx, FS_RESOLVE, rimgs, f4s(&["view_f", "view_r", "view_u", "pview_f", "pview_r", "pview_u", "pcam", "rs", "rs2"]));
        let black = tex(ctx, &[0, 0, 0, 255], 1, 1, TextureWrap::Clamp);
        let probe_pipeline = mk_pipe(ctx, FS_PROBE, IMAGES.iter().map(|s| s.to_string()).collect(), f4s(&[]));
        let pt = ctx.new_render_texture(TextureParams { width: 1, height: 1, format: TextureFormat::RGBA8, ..Default::default() });
        let probe = (pt, ctx.new_render_pass(pt, None));
        Self { pipeline, vb, ib, weather, cnoise, luts: HashMap::new(), albedo: HashMap::new(), asset_dir: asset_dir.map(|p| p.to_path_buf()), cloud_pipeline, resolve_pipeline, probe_pipeline, probe, shade: 1.0, exp_scale: 1.0, targets: None, current: 0, history: None, frame: 0, still: 0, black, climate, neutral }
    }

    /// `<name>_color.jpg` of body `b` as an equirectangular texture (u = 0 at
    /// longitude 0, like the globe's), or a flat texture of its colour.
    fn albedo_map(&mut self, b: &CelestialBody) -> TextureId {
        let name = b.name.to_lowercase();
        if let Some(&t) = self.albedo.get(&name) {
            return t;
        }
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let img = self.asset_dir.as_ref().and_then(|d| image::open(d.join(format!("{name}_color.jpg"))).ok()).map(|i| {
            let i = if i.width() > 4096 { i.resize(4096, 2048, image::imageops::FilterType::Triangle) } else { i };
            i.to_rgba8()
        });
        let params = TextureParams {
            format: TextureFormat::RGBA8,
            wrap: TextureWrap::Repeat,
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            ..Default::default()
        };
        let t = match img {
            Some(i) => {
                let t = ctx.new_texture_from_data_and_format(i.as_raw(), TextureParams { width: i.width(), height: i.height(), ..params });
                ctx.texture_set_wrap(t, TextureWrap::Repeat, TextureWrap::Clamp);
                ctx.texture_generate_mipmaps(t);
                t
            }
            None => {
                let c = b.color.map(|v| (v * 255.0) as u8);
                ctx.new_texture_from_data_and_format(&[c[0], c[1], c[2], 255], TextureParams { width: 1, height: 1, ..params })
            }
        };
        self.albedo.insert(name, t);
        t
    }

    /// This frame's atmosphere of body `id`. `cam_rel` = camera − body centre [m],
    /// `sun` = direction to the sun from the body.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(&mut self, id: BodyId, b: &CelestialBody, cam_rel: DVec3, rot: DQuat, sun: DVec3, sun_visible: f32, sun_ang_radius: f64, time: f64, view: &View) -> Option<AtmoFrame> {
        if !self.luts.contains_key(&id.0) {
            let p = AtmoParams::of(b)?;
            let lut = transmittance_lut(&p);
            let ctx = unsafe { get_internal_gl() }.quad_context;
            let t = ctx.new_texture_from_data_and_format(
                &lut,
                TextureParams {
                    width: LUT_W as u32,
                    height: LUT_H as u32,
                    format: TextureFormat::RGBA8,
                    wrap: TextureWrap::Clamp,
                    min_filter: FilterMode::Linear,
                    mag_filter: FilterMode::Linear,
                    ..Default::default()
                },
            );
            self.luts.insert(id.0, (p, t));
        }
        let (p, lut) = *self.luts.get(&id.0)?;
        let c = cam_rel / 1000.0;
        let inv = rot.conjugate();
        let (bx, by, bz) = (inv.rotate(DVec3::X), inv.rotate(DVec3::Y), inv.rotate(DVec3::Z));
        let body = Mat4::from_cols(
            Vec4::new(bx.x as f32, bx.y as f32, bx.z as f32, 0.0),
            Vec4::new(by.x as f32, by.y as f32, by.z as f32, 0.0),
            Vec4::new(bz.x as f32, bz.y as f32, bz.z as f32, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        // a camera on the night side exposes for the night (an astronaut's night
        // photo is a long, high-ISO exposure): the airglow, the twilight arc and
        // city lights show, as in the ISS night photography
        let geo = c.normalize_or_zero().dot(sun) as f32;
        let night = if p.clouds && p.cloud[3] < 0.5 { 1.0 + 11.0 * smoothstep32(0.12, -0.3, geo) } else { 1.0 };
        // ...and near the ground it meters the scene: in cloud shade or under a low
        // sun it opens up (about a stop), as a photographer's camera would
        let low = 1.0 - smoothstep32(5.0, 30.0, (c.length() - p.ground as f64) as f32);
        let light = self.shade * smoothstep32(0.0, 0.5, geo).max(0.05);
        let meter = if p.clouds && p.cloud[3] < 0.5 { 1.0 + low * (1.0 / (0.5 + 0.5 * light) - 1.0).min(1.0) } else { 1.0 };
        let night = night * meter;
        // from orbit the camera sees mostly the bright blue path radiance over a dark sea:
        // astronaut photos are exposed a little shorter than a ground shot
        let high = if p.clouds && p.cloud[3] < 0.5 { smoothstep32(20.0, 120.0, (c.length() - p.ground as f64) as f32) } else { 0.0 };
        let night = night * (1.0 - 0.14 * high);
        self.exp_scale = night;
        let coverage = std::env::var("VIEWER_CLOUDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        let u = AtmoU {
            a: [p.ground, p.top, p.h_r, p.h_m],
            ray: [p.rayleigh[0], p.rayleigh[1], p.rayleigh[2], p.mie_g],
            mie: [p.mie_scat[0], p.mie_scat[1], p.mie_scat[2], coverage],
            // the globe mesh's flat patches fall short of the round horizon by about
            // (patch size)^2 / 8R, which scales with the camera's altitude; from the
            // ground the gap is metres, from orbit kilometres
            mext: [p.mie_ext[0], p.mie_ext[1], p.mie_ext[2], ((c.length() - p.ground as f64) * 0.02).clamp(0.01, 6.0) as f32],
            oz: [p.ozone[0], p.ozone[1], p.ozone[2], if p.clouds && coverage > 0.0 { 1.0 } else { 0.0 }],
            cam: [c.x as f32, c.y as f32, c.z as f32, p.exposure * night],
            sun: [sun.x as f32, sun.y as f32, sun.z as f32, sun_visible],
            body,
            cl: [(time.rem_euclid(864_000.0)) as f32, 2.0 * (view.fovy * 0.5).tan() / window::screen_size().1, sun_ang_radius as f32, 0.0],
            cld: p.cloud,
            mode: [0.0; 4],
            q: [crate::gfx::get().cloud_steps, 1.0, night, 0.0],
        };
        // gas giants and Venus: the cloud layer's colours come from the body's map
        let weather = if p.cloud[3] > 0.5 { self.albedo_map(b) } else { self.weather };
        let climate = if p.cloud[3] > 0.5 { self.neutral } else { self.climate };
        Some(AtmoFrame { u, images: [lut, weather, self.cnoise, self.black, climate], params: p })
    }

    /// Render this frame's clouds of the body the camera is at, temporally upscaled:
    /// one pixel of every k × k block is marched (a different one each frame, with
    /// a different march jitter), then a full-resolution resolve blends it into the
    /// reprojected history and fills the other pixels from it. Points `f` at the result.
    pub fn clouds(&mut self, id: BodyId, f: &mut AtmoFrame, view: &View) {
        if f.u.oz[3] < 0.5 {
            self.history = None;
            return;
        }
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let (sw, sh) = window::screen_size();
        let k = crate::gfx::get().cloud_k;
        let full = ((sw as u32).max(16), (sh as u32).max(16));
        let low = (full.0.div_ceil(k), full.1.div_ceil(k));
        if self.targets.as_ref().map(|t| (t.full, t.low)) != Some((full, low)) {
            if let Some(t) = self.targets.take() {
                for (tex, pass) in [t.cur, t.hist[0], t.hist[1]] {
                    ctx.delete_render_pass(pass);
                    ctx.delete_texture(tex);
                }
            }
            let mk = |ctx: &mut dyn RenderingBackend, (w, h): (u32, u32)| {
                let t = ctx.new_render_texture(TextureParams {
                    width: w,
                    height: h,
                    format: TextureFormat::RGBA16F,
                    wrap: TextureWrap::Clamp,
                    min_filter: FilterMode::Nearest,
                    mag_filter: FilterMode::Nearest,
                    ..Default::default()
                });
                (t, ctx.new_render_pass(t, None))
            };
            let cur = mk(ctx, low);
            let hist = [mk(ctx, full), mk(ctx, full)];
            self.targets = Some(CloudTargets { full, low, cur, hist });
            self.history = None;
        }
        let t = self.targets.as_ref().unwrap();
        let tan = (view.fovy * 0.5).tan();
        let aspect = sw / sh;
        let v4 = |d: DVec3, w: f32| [d.x as f32, d.y as f32, d.z as f32, w];
        let (vf, vr, vu) = (v4(view.forward, tan), v4(view.right, aspect), v4(view.up, 0.0));
        let cam = [f.u.cam[0], f.u.cam[1], f.u.cam[2]];
        let time = f.u.cl[0];
        // history is usable if it is the same body, the camera did not jump and time did not race ahead
        let mut weight = 1.0f32;
        let mut pcam = [0.0f32; 4];
        let (mut pf, mut pr, mut pu) = (vf, vr, vu);
        if let Some(h) = self.history {
            let jump = ((h.cam[0] - cam[0]).powi(2) + (h.cam[1] - cam[1]).powi(2) + (h.cam[2] - cam[2]).powi(2)).sqrt();
            let dt = (time - h.time).abs();
            if h.body == id.0 && jump < 30.0 && dt < 600.0 {
                // (0.12 when steady: ~8 jittered frames averaged per pixel, as production
                // volumetric clouds do; at 0.3 the march's per-pixel grain stayed visible)
                weight = if dt > 20.0 { 0.8 } else if dt > 2.0 { 0.5 } else if jump > 0.5 { 0.25 } else { 0.08 };
                // a still camera: after a few dozen frames, settle into a ~50-frame
                // average so the march's per-frame noise no longer shimmers at the edges
                // (the clouds' own drift is far below a pixel per frame)
                let moved = jump > 0.002 || (h.f[0] - vf[0]).abs() + (h.f[1] - vf[1]).abs() + (h.f[2] - vf[2]).abs() > 1e-5;
                self.still = if moved || dt > 0.5 { 0 } else { self.still.saturating_add(1) };
                if std::env::var("VIEWER_DEBUG_STILL").is_ok() { eprintln!("still {} jump {} dt {} w {}", self.still, jump, dt, weight); }
                if self.still > 32 {
                    weight = weight.min(0.02);
                }
                pcam = [h.cam[0], h.cam[1], h.cam[2], 1.0];
                (pf, pr, pu) = (h.f, h.r, h.u);
            }
        }
        self.frame = self.frame.wrapping_add(1);
        // visit the k × k pixels of each block in a scattered (Bayer-like) order
        let n = k * k;
        let idx = (self.frame % n * (if n == 4 { 3 } else { 1 })) % n;
        let (ox, oy) = if n == 4 { [(0, 0), (1, 1), (1, 0), (0, 1)][(self.frame % 4) as usize] } else { (idx % k, idx / k) };
        let jitter = (self.frame % 64) as f32 * 0.618_034 / n as f32;
        let rs = [full.0 as f32, full.1 as f32, k as f32, jitter];
        let rs2 = [low.0 as f32, low.1 as f32, ox as f32, oy as f32];
        let mut au = f.u;
        au.mode = [0.0; 4];
        let quad = Bindings { vertex_buffers: vec![self.vb], index_buffer: self.ib, images: vec![] };
        // 1: march
        let u = CloudU { rect: [-1.0, -1.0, 1.0, 1.0], atmo: au, view_f: vf, view_r: vr, view_u: vu, rs, rs2 };
        ctx.begin_pass(Some(t.cur.1), PassAction::Nothing);
        ctx.apply_pipeline(&self.cloud_pipeline);
        ctx.apply_bindings(&Bindings { images: vec![f.images[0], f.images[1], f.images[2], self.black, f.images[4]], ..quad.clone() });
        ctx.apply_uniforms(UniformsSource::table(&u));
        ctx.draw(0, 6, 1);
        ctx.end_render_pass();
        // 2: resolve into the full-resolution history
        let (src, dst) = (self.current, 1 - self.current);
        let u = ResolveU {
            rect: [-1.0, -1.0, 1.0, 1.0],
            atmo: au,
            view_f: vf,
            view_r: vr,
            view_u: vu,
            pview_f: pf,
            pview_r: pr,
            pview_u: pu,
            pcam,
            rs: [full.0 as f32, full.1 as f32, k as f32, weight],
            rs2,
        };
        ctx.begin_pass(Some(t.hist[dst].1), PassAction::Nothing);
        ctx.apply_pipeline(&self.resolve_pipeline);
        ctx.apply_bindings(&Bindings { images: vec![f.images[0], f.images[1], f.images[2], t.hist[src].0, f.images[4], t.cur.0], ..quad });
        ctx.apply_uniforms(UniformsSource::table(&u));
        ctx.draw(0, 6, 1);
        ctx.end_render_pass();
        self.current = dst;
        self.history = Some(CloudHistory { body: id.0, cam, f: vf, r: vr, u: vu, time });
        f.images[3] = t.hist[dst].0;
        f.u.mode[1] = full.1 as f32;
        f.u.mode[2] = 1.0;
        f.u.mode[3] = 1.0;
        f.u.cl[3] = full.0 as f32;
    }

    /// Fraction of sunlight the clouds let through at the camera (1 off Earth or above the clouds).
    pub fn probe_shadow(&mut self, f: &AtmoFrame) -> f32 {
        if f.u.oz[3] < 0.5 || f.params.cloud[3] > 0.5 {
            return 1.0;
        }
        let ctx = unsafe { get_internal_gl() }.quad_context;
        #[repr(C)]
        struct ProbeU {
            rect: [f32; 4],
            atmo: AtmoU,
        }
        let mut au = f.u;
        au.mode = [0.0; 4];
        let u = ProbeU { rect: [-1.0, -1.0, 1.0, 1.0], atmo: au };
        ctx.begin_pass(Some(self.probe.1), PassAction::Nothing);
        ctx.apply_pipeline(&self.probe_pipeline);
        ctx.apply_bindings(&Bindings { vertex_buffers: vec![self.vb], index_buffer: self.ib, images: vec![f.images[0], f.images[1], f.images[2], self.black, f.images[4]] });
        ctx.apply_uniforms(UniformsSource::table(&u));
        ctx.draw(0, 6, 1);
        ctx.end_render_pass();
        let mut px = [255u8; 4];
        ctx.texture_read_pixels(self.probe.0, &mut px);
        let s = px[0] as f32 / 255.0;
        self.shade += (s - self.shade) * 0.1;
        s
    }

    /// Draw the sky / atmosphere over what is on screen: rgb + dst × transmittance.
    /// `skip_ground`: rays that hit the planet are left to the LOD globe.
    /// `extent`: angular radius of the atmosphere seen from the camera (None = fills the view).
    pub fn draw(&self, f: &AtmoFrame, view: &View, skip_ground: bool, center: Option<(DVec3, f64)>) {
        let ctx = unsafe { get_internal_gl() }.quad_context;
        let (w, h) = window::screen_size();
        let aspect = w / h;
        let tan = (view.fovy * 0.5).tan();
        // screen rectangle that holds the atmosphere's disc
        let mut rect = [-1.0f32, -1.0, 1.0, 1.0];
        if let Some((dir, ang)) = center {
            let z = dir.dot(view.forward);
            if z > 0.2 && ang < 0.6 {
                let (x, y) = (dir.dot(view.right) / z, dir.dot(view.up) / z);
                let r = ang.tan() / z.powi(2).max(0.2) * 1.15 + 0.01;
                let (tx, ty) = ((tan * aspect) as f64, tan as f64);
                rect = [((x - r) / tx) as f32, ((y - r) / ty) as f32, ((x + r) / tx) as f32, ((y + r) / ty) as f32];
                rect = rect.map(|v| v.clamp(-1.0, 1.0));
                if rect[0] >= rect[2] || rect[1] >= rect[3] {
                    return;
                }
            }
        }
        let mut u = f.u;
        u.mode[0] = if skip_ground { 1.0 } else { 0.0 };
        let v4 = |d: DVec3, w: f32| [d.x as f32, d.y as f32, d.z as f32, w];
        let su = SkyU { rect, atmo: u, view_f: v4(view.forward, tan), view_r: v4(view.right, aspect), view_u: v4(view.up, 0.0) };
        ctx.begin_default_pass(PassAction::Nothing);
        ctx.apply_pipeline(&self.pipeline);
        ctx.apply_bindings(&Bindings { vertex_buffers: vec![self.vb], index_buffer: self.ib, images: f.images.to_vec() });
        ctx.apply_uniforms(UniformsSource::table(&su));
        ctx.draw(0, 6, 1);
        ctx.end_render_pass();
    }
}

impl AtmoU {
    pub fn zeroed() -> Self {
        AtmoU {
            a: [1.0, 2.0, 1.0, 1.0],
            ray: [0.0; 4],
            mie: [0.0; 4],
            mext: [0.0; 4],
            oz: [0.0; 4],
            cam: [0.0, 0.0, 0.0, 1.0],
            sun: [0.0; 4],
            body: Mat4::IDENTITY,
            cl: [0.0; 4],
            cld: [1.2, 11.0, 1.0, 0.0],
            mode: [0.0; 4],
            q: [1.0, 1.0, 0.0, 0.0],
        }
    }
}

fn smoothstep32(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
