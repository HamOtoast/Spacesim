//! Physical constants (SI units throughout: m, kg, s, N, Pa, K).

/// Newtonian gravitational constant [m³ kg⁻¹ s⁻²]
pub const G: f64 = 6.674_30e-11;
/// Speed of light in vacuum [m/s]
pub const C: f64 = 299_792_458.0;
/// Standard gravity, used for Isp conversion [m/s²]
pub const G0: f64 = 9.806_65;
/// Universal gas constant [J mol⁻¹ K⁻¹]
pub const R_GAS: f64 = 8.314_462_618;
/// Stefan–Boltzmann constant [W m⁻² K⁻⁴]
pub const SIGMA_SB: f64 = 5.670_374_419e-8;

pub const AU: f64 = 1.495_978_707e11;
pub const LIGHT_YEAR: f64 = 9.460_730_472_580_8e15;
pub const PARSEC: f64 = 3.085_677_581_491_367e16;

pub const SECONDS_PER_DAY: f64 = 86_400.0;
pub const SECONDS_PER_YEAR: f64 = 365.25 * SECONDS_PER_DAY;
