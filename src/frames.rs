//! Coordinate frames and precision management.
//!
//! The precision problem, and how this crate solves it:
//!
//! | Scale                    | f32 precision | f64 precision |
//! |--------------------------|---------------|---------------|
//! | 10 km (KSP physics bubble)| ~1 mm         | ~2 nm         |
//! | 1 AU                     | ~16 km        | ~3 cm         |
//! | 40 AU (outer system)     | ~1000 km      | ~1 mm-ish     |
//! | 4 light years            | useless       | ~8 m          |
//! | 50 000 light years       | useless       | ~100 km       |
//!
//! So we use three layers:
//!
//! 1. **Galactic** — [`GalacticPos`]: integer sector (`i64` ×3) + `f64` offset
//!    inside a ~7 AU sector. Sub-millimetre precision anywhere in a volume far
//!    larger than the observable universe. Used for star positions and ships in
//!    interstellar space.
//! 2. **System / body-relative** — plain `f64` relative to a *reference body*
//!    (a planet, moon or star). A vessel near a moon stores its state relative
//!    to that moon, so precision is always relative to the nearest big thing.
//!    Switching reference body is a pure change of coordinates — it never alters
//!    the physics (unlike KSP's SOI switches).
//! 3. **Render** — [`FloatingOrigin`]: positions are made camera-relative in
//!    `f64` and only then cast to `f32` for the GPU. Physics never sees `f32`,
//!    so there is no "Krakensbane" and no phantom forces.

use crate::math::DVec3;

/// Size of a galactic sector: 2^40 m ≈ 1.1e12 m ≈ 7.35 AU.
/// Power of two so sector arithmetic is exact.
pub const SECTOR_SIZE: f64 = 1_099_511_627_776.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GalacticPos {
    pub sector: [i64; 3],
    /// Offset within the sector, kept in `[0, SECTOR_SIZE)`.
    pub offset: DVec3,
}

impl GalacticPos {
    pub const ORIGIN: GalacticPos = GalacticPos { sector: [0; 3], offset: DVec3::ZERO };

    /// Construct from a (possibly huge, lossy) metre position. Prefer
    /// [`GalacticPos::from_light_years`] or offsets for exact placement.
    pub fn from_metres(p: DVec3) -> Self {
        GalacticPos::ORIGIN.offset_by(p)
    }

    pub fn from_light_years(x: f64, y: f64, z: f64) -> Self {
        let ly = crate::constants::LIGHT_YEAR;
        let split = |v: f64| {
            let m = v * ly;
            let s = (m / SECTOR_SIZE).floor();
            (s as i64, m - s * SECTOR_SIZE)
        };
        let (sx, ox) = split(x);
        let (sy, oy) = split(y);
        let (sz, oz) = split(z);
        GalacticPos { sector: [sx, sy, sz], offset: DVec3::new(ox, oy, oz) }.normalized()
    }

    fn normalized(mut self) -> Self {
        let mut o = self.offset.to_array();
        for i in 0..3 {
            let carry = (o[i] / SECTOR_SIZE).floor();
            if carry != 0.0 {
                self.sector[i] += carry as i64;
                o[i] -= carry * SECTOR_SIZE;
            }
            // guard against rounding o[i] == SECTOR_SIZE
            if o[i] >= SECTOR_SIZE {
                self.sector[i] += 1;
                o[i] -= SECTOR_SIZE;
            }
        }
        self.offset = DVec3::from_array(o);
        self
    }

    pub fn offset_by(self, d: DVec3) -> Self {
        GalacticPos { sector: self.sector, offset: self.offset + d }.normalized()
    }

    /// `self - other` as metres. The sector difference is computed in integers
    /// first, so the result is precise to f64 *relative to the separation*.
    pub fn sub(self, other: GalacticPos) -> DVec3 {
        let ds = |i: usize| (self.sector[i] - other.sector[i]) as f64 * SECTOR_SIZE;
        DVec3::new(ds(0), ds(1), ds(2)) + (self.offset - other.offset)
    }

    pub fn distance(self, other: GalacticPos) -> f64 {
        self.sub(other).length()
    }
}

/// Render-side floating origin. The physics never uses this.
///
/// Every frame: `origin.set(camera_galactic_position)` (or keep it and let
/// [`FloatingOrigin::maybe_rebase`] move it occasionally), then for each object
/// `origin.to_render(object_pos)` gives an `f32` position for the GPU that is
/// precise near the camera.
#[derive(Clone, Copy, Debug, Default)]
pub struct FloatingOrigin {
    pub origin: GalacticPos,
    /// Rebase when the camera drifts farther than this from the origin [m].
    pub rebase_distance: f64,
}

impl FloatingOrigin {
    pub fn new(origin: GalacticPos) -> Self {
        Self { origin, rebase_distance: 2_000.0 }
    }

    /// Returns `Some(shift)` if the origin moved; renderers that cache f32
    /// positions (particles, trails) must subtract `shift` from them.
    pub fn maybe_rebase(&mut self, camera: GalacticPos) -> Option<DVec3> {
        let d = camera.sub(self.origin);
        if d.length() > self.rebase_distance {
            self.origin = camera;
            Some(d)
        } else {
            None
        }
    }

    pub fn to_render(&self, p: GalacticPos) -> [f32; 3] {
        p.sub(self.origin).as_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::LIGHT_YEAR;

    #[test]
    fn millimetre_precision_at_galactic_distances() {
        // A ship 30 000 ly away moves 1 mm; we must still see that.
        let far = GalacticPos::from_light_years(30_000.0, -12_000.0, 500.0);
        let moved = far.offset_by(DVec3::new(0.001, 0.0, 0.0));
        let d = moved.sub(far);
        // offset ulp inside a 2^40 m sector is 2^-13 m ≈ 0.12 mm
        assert!((d.x - 0.001).abs() < 2e-4, "{d:?}");
        // plain f64 cannot:
        let x = 30_000.0 * LIGHT_YEAR;
        assert_eq!(x + 0.001 - x, 0.0);
    }

    #[test]
    fn crossing_sector_boundaries() {
        let a = GalacticPos { sector: [5, 0, -3], offset: DVec3::new(SECTOR_SIZE - 1.0, 0.0, 0.5) };
        let b = a.offset_by(DVec3::new(2.0, -1.0, -1.0));
        assert_eq!(b.sector, [6, -1, -4]);
        assert!((b.sub(a) - DVec3::new(2.0, -1.0, -1.0)).length() < 1e-3);
    }

    #[test]
    fn render_positions_are_precise_near_camera() {
        let cam = GalacticPos::from_light_years(4.2, 0.0, 0.0);
        let fo = FloatingOrigin::new(cam);
        let obj = cam.offset_by(DVec3::new(1.234, 0.0, 0.0));
        let r = fo.to_render(obj);
        assert!((r[0] - 1.234).abs() < 1e-3);
    }
}
