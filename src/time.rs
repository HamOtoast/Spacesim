//! Universal time that does not lose precision as the campaign gets old.
//!
//! A plain `f64` of seconds loses sub-millisecond resolution after a few
//! thousand years, which matters for interstellar campaigns. We store whole
//! seconds as `i64` (±292 billion years) plus a fractional `f64` in `[0, 1)`,
//! giving sub-femtosecond resolution forever.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UniversalTime {
    secs: i64,
    frac: f64,
}

impl UniversalTime {
    pub const EPOCH: UniversalTime = UniversalTime { secs: 0, frac: 0.0 };

    pub fn new(secs: i64, frac: f64) -> Self {
        Self { secs, frac }.normalized()
    }

    pub fn from_seconds(s: f64) -> Self {
        let whole = s.floor();
        Self { secs: whole as i64, frac: s - whole }.normalized()
    }

    fn normalized(mut self) -> Self {
        if !(0.0..1.0).contains(&self.frac) {
            let carry = self.frac.floor();
            self.secs += carry as i64;
            self.frac -= carry;
            if self.frac >= 1.0 {
                // can happen from rounding when frac was tiny negative
                self.secs += 1;
                self.frac = 0.0;
            }
        }
        self
    }

    pub fn whole_seconds(self) -> i64 {
        self.secs
    }
    pub fn fraction(self) -> f64 {
        self.frac
    }

    /// Lossy, only for display/logging.
    pub fn as_f64(self) -> f64 {
        self.secs as f64 + self.frac
    }

    /// Returns `self + dt`. Large `dt` values are split so that no precision is lost.
    pub fn add_seconds(self, dt: f64) -> Self {
        let whole = dt.trunc();
        Self { secs: self.secs + whole as i64, frac: self.frac + (dt - whole) }.normalized()
    }

    /// `self - earlier` in seconds. Exact as long as the result fits in f64's 53 bits
    /// of integer seconds (≈ 285 million years) plus the fractional part.
    pub fn seconds_since(self, earlier: UniversalTime) -> f64 {
        (self.secs - earlier.secs) as f64 + (self.frac - earlier.frac)
    }

    /// Integer second difference, useful for exact modular arithmetic with periods.
    pub fn whole_seconds_since(self, earlier: UniversalTime) -> (i64, f64) {
        (self.secs - earlier.secs, self.frac - earlier.frac)
    }
}

impl PartialOrd for UniversalTime {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        match self.secs.cmp(&o.secs) {
            Ordering::Equal => self.frac.partial_cmp(&o.frac),
            ord => Some(ord),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_precision_loss_after_a_million_years() {
        let million_years = 1.0e6 * 365.25 * 86400.0;
        let mut t = UniversalTime::from_seconds(million_years);
        // Add 1 microsecond a million times.
        for _ in 0..1_000_000 {
            t = t.add_seconds(1e-6);
        }
        let diff = t.seconds_since(UniversalTime::from_seconds(million_years));
        assert!((diff - 1.0).abs() < 1e-9, "diff = {diff}");
        // A plain f64 accumulator fails this badly:
        let mut f = million_years;
        for _ in 0..1_000_000 {
            f += 1e-6;
        }
        assert!((f - million_years - 1.0).abs() > 1e-3);
    }

    #[test]
    fn negative_and_ordering() {
        let a = UniversalTime::from_seconds(-1.25);
        assert_eq!(a.whole_seconds(), -2);
        assert!((a.fraction() - 0.75).abs() < 1e-15);
        let b = a.add_seconds(1.5);
        assert!(b > a);
        assert!((b.as_f64() - 0.25).abs() < 1e-15);
    }
}
