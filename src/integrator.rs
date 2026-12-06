//! Numerical integrators.
//!
//! * [`Dopri5`]: adaptive Dormand–Prince 5(4) with error control. Step size is
//!   chosen by the physics, not by the frame rate, so the same code handles a
//!   1-second docking burn and a 10-year interplanetary coast at maximum warp,
//!   *with engines running*. This removes KSP's "no thrust during warp" and
//!   "orbit changes when you leave warp" problems.
//! * Fixed-step symplectic helpers live in [`crate::rigidbody`].

/// An ODE right-hand side: dy/dt = f(t, y). `t` is seconds relative to the
/// start of the integration call (keeps time values small and precise).
pub trait OdeSystem<const N: usize> {
    fn derivative(&mut self, t: f64, y: &[f64; N]) -> [f64; N];
}

impl<const N: usize, F: FnMut(f64, &[f64; N]) -> [f64; N]> OdeSystem<N> for F {
    fn derivative(&mut self, t: f64, y: &[f64; N]) -> [f64; N] {
        self(t, y)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tolerance {
    pub relative: f64,
    /// Absolute tolerance per component (component scale matters: metres vs m/s vs kg).
    pub absolute: f64,
}

impl Default for Tolerance {
    fn default() -> Self {
        Self { relative: 1e-12, absolute: 1e-6 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct IntegrationStats {
    pub accepted_steps: u32,
    pub rejected_steps: u32,
    /// Suggested next step size (pass back in to continue efficiently).
    pub next_step: f64,
}

#[derive(Debug)]
pub enum IntegrationError {
    StepSizeUnderflow { t: f64 },
    TooManySteps { t: f64 },
    NonFinite { t: f64 },
}

pub struct Dopri5 {
    pub tolerance: Tolerance,
    pub max_steps: u32,
    pub min_step: f64,
    pub max_step: f64,
}

impl Default for Dopri5 {
    fn default() -> Self {
        Self { tolerance: Tolerance::default(), max_steps: 1_000_000, min_step: 1e-9, max_step: f64::INFINITY }
    }
}

// Dormand–Prince coefficients
const C2: f64 = 1.0 / 5.0;
const C3: f64 = 3.0 / 10.0;
const C4: f64 = 4.0 / 5.0;
const C5: f64 = 8.0 / 9.0;
const A21: f64 = 1.0 / 5.0;
const A31: f64 = 3.0 / 40.0;
const A32: f64 = 9.0 / 40.0;
const A41: f64 = 44.0 / 45.0;
const A42: f64 = -56.0 / 15.0;
const A43: f64 = 32.0 / 9.0;
const A51: f64 = 19372.0 / 6561.0;
const A52: f64 = -25360.0 / 2187.0;
const A53: f64 = 64448.0 / 6561.0;
const A54: f64 = -212.0 / 729.0;
const A61: f64 = 9017.0 / 3168.0;
const A62: f64 = -355.0 / 33.0;
const A63: f64 = 46732.0 / 5247.0;
const A64: f64 = 49.0 / 176.0;
const A65: f64 = -5103.0 / 18656.0;
const B1: f64 = 35.0 / 384.0;
const B3: f64 = 500.0 / 1113.0;
const B4: f64 = 125.0 / 192.0;
const B5: f64 = -2187.0 / 6784.0;
const B6: f64 = 11.0 / 84.0;
// error coefficients (b - b*)
const E1: f64 = 71.0 / 57600.0;
const E3: f64 = -71.0 / 16695.0;
const E4: f64 = 71.0 / 1920.0;
const E5: f64 = -17253.0 / 339200.0;
const E6: f64 = 22.0 / 525.0;
const E7: f64 = -1.0 / 40.0;

#[inline]
fn axpy<const N: usize>(y: &[f64; N], terms: &[(f64, &[f64; N])], h: f64) -> [f64; N] {
    let mut out = *y;
    for i in 0..N {
        let mut s = 0.0;
        for (c, k) in terms {
            s += c * k[i];
        }
        out[i] += h * s;
    }
    out
}

impl Dopri5 {
    pub fn with_tolerance(relative: f64, absolute: f64) -> Self {
        Self { tolerance: Tolerance { relative, absolute }, ..Default::default() }
    }

    /// Integrate from t=0 to `t_end` (may be negative). `h0` is an initial step
    /// guess (use the previous `next_step` when continuing). `scale` gives a
    /// per-component multiplier on the absolute tolerance.
    pub fn integrate<const N: usize, S: OdeSystem<N>>(
        &self,
        sys: &mut S,
        y0: [f64; N],
        t_end: f64,
        h0: f64,
        scale: &[f64; N],
    ) -> Result<([f64; N], IntegrationStats), IntegrationError> {
        let mut stats = IntegrationStats::default();
        if t_end == 0.0 {
            stats.next_step = h0;
            return Ok((y0, stats));
        }
        let dir = t_end.signum();
        let mut t = 0.0;
        let mut y = y0;
        let mut h = if h0.is_finite() && h0 != 0.0 { h0.abs() } else { (t_end.abs() * 1e-3).max(self.min_step) };
        h = h.min(self.max_step).min(t_end.abs());
        let mut k1 = sys.derivative(t, &y);
        let tol = self.tolerance;

        loop {
            if stats.accepted_steps + stats.rejected_steps > self.max_steps {
                return Err(IntegrationError::TooManySteps { t });
            }
            let remaining = (t_end - t) * dir;
            if remaining <= 0.0 {
                break;
            }
            let last = h >= remaining;
            let hs = if last { remaining } else { h } * dir;

            let k2 = sys.derivative(t + C2 * hs, &axpy(&y, &[(A21, &k1)], hs));
            let k3 = sys.derivative(t + C3 * hs, &axpy(&y, &[(A31, &k1), (A32, &k2)], hs));
            let k4 = sys.derivative(t + C4 * hs, &axpy(&y, &[(A41, &k1), (A42, &k2), (A43, &k3)], hs));
            let k5 = sys.derivative(
                t + C5 * hs,
                &axpy(&y, &[(A51, &k1), (A52, &k2), (A53, &k3), (A54, &k4)], hs),
            );
            let k6 = sys.derivative(
                t + hs,
                &axpy(&y, &[(A61, &k1), (A62, &k2), (A63, &k3), (A64, &k4), (A65, &k5)], hs),
            );
            let y_new = axpy(&y, &[(B1, &k1), (B3, &k3), (B4, &k4), (B5, &k5), (B6, &k6)], hs);
            let k7 = sys.derivative(t + hs, &y_new);

            // error estimate (RMS norm)
            let mut err = 0.0;
            for i in 0..N {
                let e = hs * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
                let sc = tol.absolute * scale[i] + tol.relative * y[i].abs().max(y_new[i].abs());
                err += (e / sc).powi(2);
            }
            let err = (err / N as f64).sqrt();

            if !err.is_finite() {
                if h <= self.min_step {
                    return Err(IntegrationError::NonFinite { t });
                }
                h *= 0.1;
                stats.rejected_steps += 1;
                continue;
            }

            let factor = if err == 0.0 { 5.0 } else { (0.9 * err.powf(-0.2)).clamp(0.2, 5.0) };
            if err <= 1.0 {
                t = if last { t_end } else { t + hs };
                y = y_new;
                k1 = k7; // FSAL
                stats.accepted_steps += 1;
                if !last {
                    h = (h * factor).min(self.max_step);
                } else {
                    stats.next_step = (h * factor).min(self.max_step);
                }
            } else {
                stats.rejected_steps += 1;
                h *= factor.min(1.0);
                if h < self.min_step {
                    return Err(IntegrationError::StepSizeUnderflow { t });
                }
            }
        }
        if stats.next_step == 0.0 {
            stats.next_step = h;
        }
        Ok((y, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator() {
        let mut f = |_t: f64, y: &[f64; 2]| [y[1], -y[0]];
        let (y, st) = Dopri5::with_tolerance(1e-12, 1e-12)
            .integrate(&mut f, [1.0, 0.0], 100.0 * std::f64::consts::TAU, 0.1, &[1.0; 2])
            .unwrap();
        assert!((y[0] - 1.0).abs() < 1e-8, "{y:?}");
        assert!(y[1].abs() < 1e-8);
        assert!(st.accepted_steps > 0);
    }

    #[test]
    fn backwards() {
        let mut f = |_t: f64, y: &[f64; 1]| [y[0]];
        let (y, _) = Dopri5::with_tolerance(1e-13, 1e-13).integrate(&mut f, [1.0], -1.0, 0.0, &[1.0]).unwrap();
        assert!((y[0] - (-1.0f64).exp()).abs() < 1e-10, "{}", y[0] - (-1.0f64).exp());
    }
}
