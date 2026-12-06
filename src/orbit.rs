//! Two-body orbital mechanics.
//!
//! * Universal-variable propagation (one code path for elliptic, parabolic and
//!   hyperbolic orbits — no special cases that jitter near e = 1).
//! * Safeguarded Newton solver: the time-of-flight function is monotonic in the
//!   universal anomaly, so a bracketed Newton/bisection hybrid *always* converges.
//! * Elliptic propagation is reduced modulo the period first, so propagating a
//!   thousand years ahead is as accurate as propagating one orbit.
//! * Classical elements ↔ state vectors, robust for circular / equatorial orbits.

use crate::math::DVec3;
use std::f64::consts::{PI, TAU};

/// Stumpff functions c2(ψ), c3(ψ) with series expansion near zero.
pub fn stumpff(psi: f64) -> (f64, f64) {
    if psi.abs() < 1e-3 {
        // Taylor series, accurate to ~1e-17 in this range
        let c2 = 1.0 / 2.0 - psi / 24.0 + psi * psi / 720.0 - psi * psi * psi / 40320.0;
        let c3 = 1.0 / 6.0 - psi / 120.0 + psi * psi / 5040.0 - psi * psi * psi / 362880.0;
        (c2, c3)
    } else if psi > 0.0 {
        let s = psi.sqrt();
        ((1.0 - s.cos()) / psi, (s - s.sin()) / (s * psi))
    } else {
        let s = (-psi).sqrt();
        ((1.0 - s.cosh()) / psi, (s.sinh() - s) / (s * -psi))
    }
}

/// Propagate a two-body state `(r0, v0)` around a body of gravitational parameter
/// `mu` by `dt` seconds (may be negative). Returns `(r, v)`.
pub fn propagate_kepler(mu: f64, r0: DVec3, v0: DVec3, dt: f64) -> (DVec3, DVec3) {
    if dt == 0.0 {
        return (r0, v0);
    }
    let r0n = r0.length();
    let v0sq = v0.length_squared();
    let sqrt_mu = mu.sqrt();
    let alpha = 2.0 / r0n - v0sq / mu; // 1/a
    let rdotv = r0.dot(v0);

    // Reduce dt modulo the orbital period for bound orbits.
    let mut dt = dt;
    if alpha > 1e-15 {
        let period = TAU / (alpha.powf(1.5) * sqrt_mu);
        if dt.abs() > period {
            dt %= period;
        }
    }

    let tof = |chi: f64| -> (f64, f64) {
        let psi = chi * chi * alpha;
        let (c2, c3) = stumpff(psi);
        let t = (rdotv / sqrt_mu * chi * chi * c2 + (1.0 - alpha * r0n) * chi * chi * chi * c3
            + r0n * chi)
            / sqrt_mu;
        let r = chi * chi * c2 + rdotv / sqrt_mu * chi * (1.0 - psi * c3) + r0n * (1.0 - psi * c2);
        (t, r) // dt/dchi = r / sqrt_mu
    };

    // Initial guess (Vallado)
    let mut chi = if alpha > 1e-15 {
        sqrt_mu * dt * alpha
    } else if alpha < -1e-15 {
        let a = 1.0 / alpha;
        let s = dt.signum();
        let arg = (-2.0 * mu * alpha * dt)
            / (rdotv + s * (-mu * a).sqrt() * (1.0 - r0n * alpha));
        if arg > 0.0 && arg.is_finite() {
            s * (-a).sqrt() * arg.ln()
        } else {
            sqrt_mu * dt / r0n
        }
    } else {
        sqrt_mu * dt / r0n
    };

    // Build a bracket [lo, hi] with tof(lo) <= dt <= tof(hi). tof is monotonic increasing.
    let (mut lo, mut hi) = if dt > 0.0 { (0.0, chi.abs().max(1e-12)) } else { (-chi.abs().max(1e-12), 0.0) };
    if dt > 0.0 {
        let mut n = 0;
        while tof(hi).0 < dt && n < 200 {
            lo = hi;
            hi *= 2.0;
            n += 1;
        }
    } else {
        let mut n = 0;
        while tof(lo).0 > dt && n < 200 {
            hi = lo;
            lo *= 2.0;
            n += 1;
        }
    }
    if !(chi > lo && chi < hi) {
        chi = 0.5 * (lo + hi);
    }

    let tol = 1e-14 * dt.abs().max(1e-9);
    for _ in 0..100 {
        let (t, r) = tof(chi);
        let err = t - dt;
        if !t.is_finite() {
            hi = chi;
            chi = 0.5 * (lo + hi);
            continue;
        }
        if err.abs() <= tol {
            break;
        }
        if err > 0.0 {
            hi = chi;
        } else {
            lo = chi;
        }
        let newton = chi - err * sqrt_mu / r;
        chi = if newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        if (hi - lo).abs() <= f64::EPSILON * chi.abs() {
            break;
        }
    }

    let psi = chi * chi * alpha;
    let (c2, c3) = stumpff(psi);
    let chi2 = chi * chi;
    let f = 1.0 - chi2 / r0n * c2;
    let g = dt - chi2 * chi / sqrt_mu * c3;
    let r = r0 * f + v0 * g;
    let rn = r.length();
    let gdot = 1.0 - chi2 / rn * c2;
    let fdot = sqrt_mu / (rn * r0n) * chi * (psi * c3 - 1.0);
    let v = r0 * fdot + v0 * gdot;
    (r, v)
}

/// Classical orbital elements. Angles in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalElements {
    /// Semi-major axis [m]; negative for hyperbolic, `f64::INFINITY` for parabolic.
    pub semi_major_axis: f64,
    pub eccentricity: f64,
    pub inclination: f64,
    pub longitude_of_ascending_node: f64,
    pub argument_of_periapsis: f64,
    /// True anomaly at the reference epoch.
    pub true_anomaly: f64,
}

impl OrbitalElements {
    /// Build from a circular-or-elliptic description using mean anomaly.
    pub fn from_mean_anomaly(
        a: f64,
        e: f64,
        i: f64,
        lan: f64,
        argp: f64,
        mean_anomaly: f64,
    ) -> Self {
        let nu = true_anomaly_from_mean(mean_anomaly, e);
        Self {
            semi_major_axis: a,
            eccentricity: e,
            inclination: i,
            longitude_of_ascending_node: lan,
            argument_of_periapsis: argp,
            true_anomaly: nu,
        }
    }

    pub fn semi_latus_rectum(&self) -> f64 {
        if self.semi_major_axis.is_infinite() {
            // parabolic: caller must have set periapsis via a = inf; we can't recover p
            f64::NAN
        } else {
            self.semi_major_axis * (1.0 - self.eccentricity * self.eccentricity)
        }
    }

    pub fn periapsis(&self) -> f64 {
        self.semi_major_axis * (1.0 - self.eccentricity)
    }
    pub fn apoapsis(&self) -> f64 {
        if self.eccentricity >= 1.0 {
            f64::INFINITY
        } else {
            self.semi_major_axis * (1.0 + self.eccentricity)
        }
    }
    pub fn period(&self, mu: f64) -> f64 {
        if self.eccentricity >= 1.0 {
            f64::INFINITY
        } else {
            TAU * (self.semi_major_axis.powi(3) / mu).sqrt()
        }
    }

    /// Convert to inertial state vectors (relative to the central body).
    pub fn to_state(&self, mu: f64) -> (DVec3, DVec3) {
        let e = self.eccentricity;
        let p = self.semi_latus_rectum();
        let nu = self.true_anomaly;
        let (sn, cn) = nu.sin_cos();
        let r_pf = DVec3::new(p * cn / (1.0 + e * cn), p * sn / (1.0 + e * cn), 0.0);
        let k = (mu / p).sqrt();
        let v_pf = DVec3::new(-k * sn, k * (e + cn), 0.0);
        let rot = |v: DVec3| perifocal_to_inertial(v, self.longitude_of_ascending_node, self.inclination, self.argument_of_periapsis);
        (rot(r_pf), rot(v_pf))
    }

    /// Derive elements from state vectors. Handles circular and equatorial orbits
    /// with well-defined conventions instead of producing NaNs.
    pub fn from_state(mu: f64, r: DVec3, v: DVec3) -> Self {
        let h = r.cross(v);
        let hn = h.length();
        let rn = r.length();
        let n = DVec3::Z.cross(h); // node vector
        let nn = n.length();
        let e_vec = (v.cross(h) / mu) - r / rn;
        let e = e_vec.length();
        let energy = v.length_squared() / 2.0 - mu / rn;
        let a = if (e - 1.0).abs() < 1e-12 { f64::INFINITY } else { -mu / (2.0 * energy) };
        let i = (h.z / hn).clamp(-1.0, 1.0).acos();

        const EPS: f64 = 1e-11;
        let equatorial = nn < EPS * hn;
        let circular = e < EPS;

        let lan = if equatorial {
            0.0
        } else {
            let l = (n.x / nn).clamp(-1.0, 1.0).acos();
            if n.y < 0.0 { TAU - l } else { l }
        };

        let argp = if circular {
            0.0
        } else if equatorial {
            // longitude of periapsis measured from +X
            let w = e_vec.y.atan2(e_vec.x);
            let w = if h.z < 0.0 { -w } else { w };
            w.rem_euclid(TAU)
        } else {
            let w = (n.dot(e_vec) / (nn * e)).clamp(-1.0, 1.0).acos();
            if e_vec.z < 0.0 { TAU - w } else { w }
        };

        let nu = if circular {
            if equatorial {
                // true longitude
                let l = r.y.atan2(r.x);
                let l = if h.z < 0.0 { -l } else { l };
                l.rem_euclid(TAU)
            } else {
                // argument of latitude
                let u = (n.dot(r) / (nn * rn)).clamp(-1.0, 1.0).acos();
                if r.z < 0.0 { TAU - u } else { u }
            }
        } else {
            let c = (e_vec.dot(r) / (e * rn)).clamp(-1.0, 1.0);
            let nu = c.acos();
            if r.dot(v) < 0.0 { TAU - nu } else { nu }
        };

        Self {
            semi_major_axis: a,
            eccentricity: e,
            inclination: i,
            longitude_of_ascending_node: lan,
            argument_of_periapsis: argp,
            true_anomaly: nu,
        }
    }
}

fn perifocal_to_inertial(v: DVec3, lan: f64, inc: f64, argp: f64) -> DVec3 {
    let (so, co) = lan.sin_cos();
    let (si, ci) = inc.sin_cos();
    let (sw, cw) = argp.sin_cos();
    DVec3::new(
        (co * cw - so * sw * ci) * v.x + (-co * sw - so * cw * ci) * v.y,
        (so * cw + co * sw * ci) * v.x + (-so * sw + co * cw * ci) * v.y,
        (sw * si) * v.x + (cw * si) * v.y,
    )
}

/// Solve Kepler's equation for the eccentric (e<1) or hyperbolic (e>1) anomaly.
pub fn eccentric_anomaly_from_mean(m: f64, e: f64) -> f64 {
    if e < 1.0 {
        let m = (m + PI).rem_euclid(TAU) - PI;
        // Starting at π for high e is guaranteed to converge (Charles & Tatum).
        let mut ea = if e > 0.8 { PI * m.signum() } else { m };
        for _ in 0..60 {
            let f = ea - e * ea.sin() - m;
            let d = f / (1.0 - e * ea.cos());
            ea -= d;
            if d.abs() < 1e-15 {
                break;
            }
        }
        ea
    } else {
        let mut h = m.signum() * (2.0 * m.abs() / e + 1.8).ln();
        for _ in 0..100 {
            let f = e * h.sinh() - h - m;
            let d = f / (e * h.cosh() - 1.0);
            h -= d;
            if d.abs() < 1e-15 * h.abs().max(1.0) {
                break;
            }
        }
        h
    }
}

pub fn true_anomaly_from_mean(m: f64, e: f64) -> f64 {
    if e < 1e-15 {
        return m.rem_euclid(TAU);
    }
    let ea = eccentric_anomaly_from_mean(m, e);
    if e < 1.0 {
        let nu = 2.0 * ((1.0 + e).sqrt() * (ea / 2.0).sin()).atan2((1.0 - e).sqrt() * (ea / 2.0).cos());
        nu.rem_euclid(TAU)
    } else {
        2.0 * (((e + 1.0) / (e - 1.0)).sqrt() * (ea / 2.0).tanh()).atan()
    }
}

/// Sphere-of-influence (Laplace) radius. Used ONLY for choosing a convenient
/// reference frame and for UI; gravity is always computed from all bodies.
pub fn laplace_soi(semi_major_axis: f64, mass_body: f64, mass_parent: f64) -> f64 {
    semi_major_axis * (mass_body / mass_parent).powf(0.4)
}

/// Hill sphere radius (stability region for moons / Lagrange-point scale).
pub fn hill_radius(semi_major_axis: f64, ecc: f64, mass_body: f64, mass_parent: f64) -> f64 {
    semi_major_axis * (1.0 - ecc) * (mass_body / (3.0 * mass_parent)).cbrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    const MU_EARTH: f64 = 3.986_004_418e14;

    fn energy(mu: f64, r: DVec3, v: DVec3) -> f64 {
        v.length_squared() / 2.0 - mu / r.length()
    }

    #[test]
    fn circular_orbit_full_period_returns_home() {
        let r0 = DVec3::new(7.0e6, 0.0, 0.0);
        let v0 = DVec3::new(0.0, (MU_EARTH / 7.0e6).sqrt(), 0.0);
        let period = TAU * (7.0e6f64.powi(3) / MU_EARTH).sqrt();
        let (r, v) = propagate_kepler(MU_EARTH, r0, v0, period);
        assert!((r - r0).length() < 1e-6, "{:?}", r - r0);
        assert!((v - v0).length() < 1e-9);
    }

    #[test]
    fn many_periods_no_drift() {
        // 1 million orbits ahead in a single call: modulo reduction keeps it exact.
        let r0 = DVec3::new(7.0e6, 0.0, 0.0);
        let v0 = DVec3::new(0.0, 8000.0, 100.0);
        let el = OrbitalElements::from_state(MU_EARTH, r0, v0);
        let p = el.period(MU_EARTH);
        let (r, _) = propagate_kepler(MU_EARTH, r0, v0, p * 1.0e6 + 1234.5);
        let (r_ref, _) = propagate_kepler(MU_EARTH, r0, v0, 1234.5);
        // fmod is exact; remaining error from p's own rounding (~1e-16 relative * 1e6 orbits)
        assert!((r - r_ref).length() < 50.0, "{}", (r - r_ref).length());
    }

    #[test]
    fn hyperbolic_and_near_parabolic() {
        for &v_mult in &[0.999_999_9, 1.0, 1.000_000_1, 1.5, 3.0] {
            let r0 = DVec3::new(7.0e6, 1.0e5, 0.0);
            let vesc = (2.0 * MU_EARTH / r0.length()).sqrt();
            let v0 = DVec3::new(0.0, vesc * v_mult, 500.0);
            let e0 = energy(MU_EARTH, r0, v0);
            let h0 = r0.cross(v0);
            for &dt in &[60.0, 3600.0, 86400.0, -5000.0] {
                let (r, v) = propagate_kepler(MU_EARTH, r0, v0, dt);
                let e1 = energy(MU_EARTH, r, v);
                let scale = v0.length_squared();
                assert!(((e1 - e0) / scale).abs() < 1e-10, "v_mult {v_mult} dt {dt}: dE {}", e1 - e0);
                assert!((r.cross(v) - h0).length() / h0.length() < 1e-10);
                // round trip
                let (rb, vb) = propagate_kepler(MU_EARTH, r, v, -dt);
                assert!((rb - r0).length() < 1e-3, "round trip {}", (rb - r0).length());
                assert!((vb - v0).length() < 1e-6);
            }
        }
    }

    #[test]
    fn elements_round_trip() {
        let cases = [
            OrbitalElements::from_mean_anomaly(2.4e7, 0.7, 0.5, 1.0, 2.0, 0.3),
            OrbitalElements::from_mean_anomaly(7.0e6, 0.0001, 1.2, 4.0, 0.5, 5.0),
            OrbitalElements::from_mean_anomaly(4.2e7, 0.3, 3.0, 0.2, 1.0, 2.0),
        ];
        for el in cases {
            let (r, v) = el.to_state(MU_EARTH);
            let back = OrbitalElements::from_state(MU_EARTH, r, v);
            assert!((back.semi_major_axis - el.semi_major_axis).abs() / el.semi_major_axis < 1e-10);
            assert!((back.eccentricity - el.eccentricity).abs() < 1e-10);
            assert!((back.inclination - el.inclination).abs() < 1e-10);
            let (r2, v2) = back.to_state(MU_EARTH);
            assert!((r2 - r).length() < 1e-4);
            assert!((v2 - v).length() < 1e-9);
        }
    }

    #[test]
    fn circular_equatorial_does_not_nan() {
        let r = DVec3::new(7.0e6, 0.0, 0.0);
        let v = DVec3::new(0.0, (MU_EARTH / 7.0e6).sqrt(), 0.0);
        let el = OrbitalElements::from_state(MU_EARTH, r, v);
        assert!(el.eccentricity < 1e-12);
        for x in [el.inclination, el.longitude_of_ascending_node, el.argument_of_periapsis, el.true_anomaly] {
            assert!(x.is_finite());
        }
        let (r2, v2) = el.to_state(MU_EARTH);
        assert!((r2 - r).length() < 1e-6 && (v2 - v).length() < 1e-9);
    }
}
