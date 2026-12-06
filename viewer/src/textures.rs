//! Procedural planet textures (equirectangular), generated at startup.
//! u = longitude / 2π (body-fixed, 0 at prime meridian), v = 0 at north pole.

use macroquad::prelude::*;

fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn value_noise(p: Vec3, seed: u32) -> f32 {
    let f = p.floor();
    let (ix, iy, iz) = (f.x as i32, f.y as i32, f.z as i32);
    let t = p - f;
    let s = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let lerp = |a: f32, b: f32, k: f32| a + (b - a) * k;
    let c = |dx, dy, dz| hash(ix + dx, iy + dy, iz + dz, seed);
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), s.x);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), s.x);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), s.x);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), s.x);
    lerp(lerp(x00, x10, s.y), lerp(x01, x11, s.y), s.z)
}

/// Fractal noise in [0, 1].
pub fn fbm(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 0.5, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * value_noise(p * freq, seed + o * 1013);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// `f` returns (rgb, a). Alpha carries night-side city-light intensity.
fn generate(w: u16, h: u16, f: impl Fn(Vec3, f32) -> ([f32; 3], f32)) -> Texture2D {
    let mut img = Image::gen_image_color(w, h, BLACK);
    for j in 0..h {
        let lat = std::f32::consts::FRAC_PI_2 - (j as f32 + 0.5) / h as f32 * std::f32::consts::PI;
        for i in 0..w {
            let lon = (i as f32 + 0.5) / w as f32 * std::f32::consts::TAU;
            let n = vec3(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
            let (c, a) = f(n, lat);
            img.set_pixel(i as u32, j as u32, Color::new(c[0], c[1], c[2], a));
        }
    }
    let tex = Texture2D::from_image(&img);
    tex.set_filter(FilterMode::Linear);
    tex
}

pub fn earth() -> Texture2D {
    generate(2048, 1024, |n, lat| {
        // domain-warped continents
        let warp = vec3(fbm(n * 1.5 + 7.0, 3, 11), fbm(n * 1.5 + 13.0, 3, 12), fbm(n * 1.5 + 19.0, 3, 13));
        let h = fbm(n * 2.2 + warp * 1.2, 7, 1);
        let sea = 0.52;
        let alat = lat.abs();
        let mut lights = 0.0;
        let mut c = if h < sea {
            let depth = smoothstep(sea - 0.12, sea, h);
            mix([0.02, 0.07, 0.20], [0.06, 0.28, 0.42], depth)
        } else {
            let moisture = fbm(n * 3.0 + 31.0, 5, 2);
            let desert_band = 1.0 - smoothstep(0.15, 0.35, (alat - 0.42).abs());
            let dry = smoothstep(0.45, 0.60, moisture * 0.6 + desert_band * 0.5);
            let veg = mix([0.10, 0.28, 0.08], [0.22, 0.36, 0.12], fbm(n * 9.0, 3, 3));
            let land = mix(veg, [0.62, 0.52, 0.34], dry);
            let mountains = smoothstep(sea + 0.10, sea + 0.22, h);
            // cities: clustered, fewer in deserts, mountains and high latitudes
            let coast = 1.0 - smoothstep(sea, sea + 0.08, h) * 0.6;
            let cluster = smoothstep(0.55, 0.75, fbm(n * 7.0 + 90.0, 4, 77));
            lights = cluster * coast * (1.0 - 0.8 * dry) * (1.0 - mountains) * (1.0 - smoothstep(1.0, 1.2, alat));
            mix(land, [0.38, 0.33, 0.28], mountains)
        };
        // ice caps
        let ice_edge = 1.20 + (fbm(n * 6.0, 3, 4) - 0.5) * 0.25;
        if alat > ice_edge || (h >= sea && alat > ice_edge - 0.15) {
            c = [0.92, 0.94, 0.97];
            lights = 0.0;
        }
        // clouds
        let cw = vec3(fbm(n * 2.0 + 41.0, 3, 21), fbm(n * 2.0 + 47.0, 3, 22), 0.0);
        let cloud = fbm(n * 3.5 + cw * 2.0, 6, 20);
        let band = 0.06 * (lat * 6.0).cos();
        let cover = smoothstep(0.50, 0.70, cloud + band);
        (mix(c, [0.96, 0.97, 1.0], cover * 0.92), (lights * (1.0 - cover * 0.8)).clamp(0.0, 1.0))
    })
}

pub fn moon() -> Texture2D {
    generate(1024, 512, |n, _| {
        let base = 0.48 + (fbm(n * 6.0, 6, 50) - 0.5) * 0.35;
        let maria = smoothstep(0.50, 0.42, fbm(n * 1.6, 4, 51));
        let craters = smoothstep(0.80, 0.86, fbm(n * 14.0, 2, 52)) * 0.25;
        let g = (base * (1.0 - 0.45 * maria) + craters).clamp(0.0, 1.0);
        ([g, g * 0.98, g * 0.95], 0.0)
    })
}

pub fn plain(r: f32, g: f32, b: f32, seed: u32) -> Texture2D {
    generate(256, 128, |n, lat| {
        let k = 0.85 + 0.3 * fbm(vec3(n.x * 2.0, n.y * 2.0, lat * 8.0), 4, seed);
        ([r * k, g * k, b * k], 0.0)
    })
}
