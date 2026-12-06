//! Double-precision vector / quaternion / matrix math.
//!
//! Everything in the simulation is `f64`. Single precision (`f32`) only ever
//! appears at the very last step, when converting a position *relative to the
//! camera* for the renderer (see [`crate::frames::FloatingOrigin`]).

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: DVec3 = DVec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const X: DVec3 = DVec3 { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: DVec3 = DVec3 { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: DVec3 = DVec3 { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn splat(v: f64) -> Self {
        Self::new(v, v, v)
    }
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }
    /// Overflow/underflow-safe length (uses `hypot`).
    #[inline]
    pub fn length(self) -> f64 {
        self.x.hypot(self.y).hypot(self.z)
    }
    #[inline]
    pub fn distance(self, o: Self) -> f64 {
        (self - o).length()
    }
    #[inline]
    pub fn normalize(self) -> Self {
        self / self.length()
    }
    #[inline]
    pub fn normalize_or_zero(self) -> Self {
        let l = self.length();
        if l > 0.0 && l.is_finite() {
            self / l
        } else {
            Self::ZERO
        }
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    #[inline]
    pub fn max_abs(self) -> f64 {
        self.x.abs().max(self.y.abs()).max(self.z.abs())
    }
    /// Lossy conversion for rendering. Only call this on *camera-relative* vectors.
    #[inline]
    pub fn as_f32(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub fn from_array(a: [f64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }
    /// Any unit vector perpendicular to `self`.
    pub fn any_orthonormal(self) -> Self {
        let n = self.normalize_or_zero();
        let other = if n.x.abs() < 0.9 { Self::X } else { Self::Y };
        n.cross(other).normalize()
    }
}

macro_rules! impl_vec_ops {
    ($t:ty) => {
        impl Add for $t {
            type Output = $t;
            #[inline]
            fn add(self, o: $t) -> $t {
                <$t>::new(self.x + o.x, self.y + o.y, self.z + o.z)
            }
        }
        impl Sub for $t {
            type Output = $t;
            #[inline]
            fn sub(self, o: $t) -> $t {
                <$t>::new(self.x - o.x, self.y - o.y, self.z - o.z)
            }
        }
        impl Mul<f64> for $t {
            type Output = $t;
            #[inline]
            fn mul(self, s: f64) -> $t {
                <$t>::new(self.x * s, self.y * s, self.z * s)
            }
        }
        impl Mul<$t> for f64 {
            type Output = $t;
            #[inline]
            fn mul(self, v: $t) -> $t {
                v * self
            }
        }
        impl Div<f64> for $t {
            type Output = $t;
            #[inline]
            fn div(self, s: f64) -> $t {
                <$t>::new(self.x / s, self.y / s, self.z / s)
            }
        }
        impl Neg for $t {
            type Output = $t;
            #[inline]
            fn neg(self) -> $t {
                <$t>::new(-self.x, -self.y, -self.z)
            }
        }
        impl AddAssign for $t {
            #[inline]
            fn add_assign(&mut self, o: $t) {
                *self = *self + o;
            }
        }
        impl SubAssign for $t {
            #[inline]
            fn sub_assign(&mut self, o: $t) {
                *self = *self - o;
            }
        }
        impl MulAssign<f64> for $t {
            #[inline]
            fn mul_assign(&mut self, s: f64) {
                *self = *self * s;
            }
        }
        impl DivAssign<f64> for $t {
            #[inline]
            fn div_assign(&mut self, s: f64) {
                *self = *self / s;
            }
        }
    };
}
impl_vec_ops!(DVec3);

/// Unit quaternion (w + xi + yj + zk) for orientation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DQuat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Default for DQuat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DQuat {
    pub const IDENTITY: DQuat = DQuat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    pub fn from_axis_angle(axis: DVec3, angle: f64) -> Self {
        let a = axis.normalize_or_zero();
        let (s, c) = (angle * 0.5).sin_cos();
        Self { w: c, x: a.x * s, y: a.y * s, z: a.z * s }.normalize()
    }

    /// Rotation that takes `from` onto `to` (both need not be unit length).
    pub fn from_rotation_arc(from: DVec3, to: DVec3) -> Self {
        let a = from.normalize();
        let b = to.normalize();
        let d = a.dot(b);
        if d < -1.0 + 1e-12 {
            return Self::from_axis_angle(a.any_orthonormal(), std::f64::consts::PI);
        }
        let c = a.cross(b);
        Self { w: 1.0 + d, x: c.x, y: c.y, z: c.z }.normalize()
    }

    pub fn normalize(self) -> Self {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        Self { w: self.w / n, x: self.x / n, y: self.y / n, z: self.z / n }
    }

    pub fn conjugate(self) -> Self {
        Self { w: self.w, x: -self.x, y: -self.y, z: -self.z }
    }

    pub fn rotate(self, v: DVec3) -> DVec3 {
        // v' = v + 2w(q×v) + 2 q×(q×v)
        let q = DVec3::new(self.x, self.y, self.z);
        let t = 2.0 * q.cross(v);
        v + self.w * t + q.cross(t)
    }

    /// Advance orientation by a *world-space* angular velocity over `dt`
    /// using the exact exponential map (no first-order drift).
    pub fn integrate(self, omega_world: DVec3, dt: f64) -> Self {
        let w = omega_world.length();
        if w * dt < 1e-300 {
            return self;
        }
        (DQuat::from_axis_angle(omega_world, w * dt) * self).normalize()
    }

    pub fn to_mat3(self) -> DMat3 {
        DMat3::from_cols(
            self.rotate(DVec3::X),
            self.rotate(DVec3::Y),
            self.rotate(DVec3::Z),
        )
    }

    pub fn angle_to(self, o: Self) -> f64 {
        let d = (self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z).abs().min(1.0);
        2.0 * d.acos()
    }
}

impl Mul for DQuat {
    type Output = DQuat;
    fn mul(self, b: DQuat) -> DQuat {
        let a = self;
        DQuat {
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        }
    }
}

/// Row-major 3x3 matrix.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DMat3 {
    pub m: [[f64; 3]; 3],
}

impl DMat3 {
    pub const ZERO: DMat3 = DMat3 { m: [[0.0; 3]; 3] };
    pub const IDENTITY: DMat3 = DMat3 { m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };

    pub fn from_cols(a: DVec3, b: DVec3, c: DVec3) -> Self {
        Self { m: [[a.x, b.x, c.x], [a.y, b.y, c.y], [a.z, b.z, c.z]] }
    }
    pub fn diagonal(d: DVec3) -> Self {
        Self { m: [[d.x, 0.0, 0.0], [0.0, d.y, 0.0], [0.0, 0.0, d.z]] }
    }
    /// Outer product a bᵀ
    pub fn outer(a: DVec3, b: DVec3) -> Self {
        let a = a.to_array();
        let b = b.to_array();
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = a[i] * b[j];
            }
        }
        Self { m }
    }
    pub fn transpose(self) -> Self {
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = self.m[j][i];
            }
        }
        Self { m }
    }
    pub fn mul_vec(self, v: DVec3) -> DVec3 {
        let m = &self.m;
        DVec3::new(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        )
    }
    pub fn mul_mat(self, o: DMat3) -> DMat3 {
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = (0..3).map(|k| self.m[i][k] * o.m[k][j]).sum();
            }
        }
        DMat3 { m }
    }
    pub fn scale(self, s: f64) -> DMat3 {
        let mut r = self;
        r.m.iter_mut().flatten().for_each(|v| *v *= s);
        r
    }
    pub fn add(self, o: DMat3) -> DMat3 {
        let mut r = self;
        for i in 0..3 {
            for j in 0..3 {
                r.m[i][j] += o.m[i][j];
            }
        }
        r
    }
    pub fn determinant(self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }
    pub fn inverse(self) -> Option<DMat3> {
        let det = self.determinant();
        if det.abs() < 1e-300 || !det.is_finite() {
            return None;
        }
        let m = &self.m;
        let inv = [
            [
                m[1][1] * m[2][2] - m[1][2] * m[2][1],
                m[0][2] * m[2][1] - m[0][1] * m[2][2],
                m[0][1] * m[1][2] - m[0][2] * m[1][1],
            ],
            [
                m[1][2] * m[2][0] - m[1][0] * m[2][2],
                m[0][0] * m[2][2] - m[0][2] * m[2][0],
                m[0][2] * m[1][0] - m[0][0] * m[1][2],
            ],
            [
                m[1][0] * m[2][1] - m[1][1] * m[2][0],
                m[0][1] * m[2][0] - m[0][0] * m[2][1],
                m[0][0] * m[1][1] - m[0][1] * m[1][0],
            ],
        ];
        Some(DMat3 { m: inv }.scale(1.0 / det))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_rotation_and_inverse() {
        let q = DQuat::from_axis_angle(DVec3::Z, std::f64::consts::FRAC_PI_2);
        let v = q.rotate(DVec3::X);
        assert!((v - DVec3::Y).length() < 1e-15);
        let m = q.to_mat3();
        assert!((m.mul_vec(DVec3::X) - DVec3::Y).length() < 1e-15);
        let back = q.conjugate().rotate(v);
        assert!((back - DVec3::X).length() < 1e-15);
    }

    #[test]
    fn matrix_inverse() {
        let a = DMat3 { m: [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]] };
        let i = a.mul_mat(a.inverse().unwrap());
        for r in 0..3 {
            for c in 0..3 {
                let e = if r == c { 1.0 } else { 0.0 };
                assert!((i.m[r][c] - e).abs() < 1e-14);
            }
        }
    }
}
