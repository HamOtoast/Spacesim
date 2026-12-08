//! Apollo Command/Service Module, built procedurally at real dimensions.
//! Vessel axes: +Y is the nose (CM apex), the SPS engine fires toward −Y.

use crate::render::to_vec3;
use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use space_physics::math::DVec3;
use space_physics::vessel::{Engine, Part, Vessel};

pub const SM_RADIUS: f64 = 1.956;
pub const SM_LENGTH: f64 = 7.49;
pub const CM_HEIGHT: f64 = 3.48;
const SM_TOP: f64 = SM_LENGTH * 0.5;
const NOZZLE_EXIT_Y: f64 = -SM_TOP - 2.85;

/// Physics parts: Service Module (root, with SPS) and the Command Module.
pub fn apollo_parts() -> Vec<Part> {
    let mut sm = Part::new("Service Module", None, DVec3::ZERO, 6_110.0, SM_RADIUS, SM_LENGTH);
    sm.propellant = 18_410.0;
    sm.drag_cd = 0.9;
    sm.engine = Some(Engine {
        thrust_vacuum: 91_190.0,
        isp_vacuum: 314.0,
        isp_sea_level: 150.0,
        direction: DVec3::Y,
        throttle: 0.0,
        active: true,
    });
    let mut cm = Part::new("Command Module", Some(0), DVec3::new(0.0, SM_TOP + CM_HEIGHT * 0.35, 0.0), 5_560.0, SM_RADIUS, CM_HEIGHT);
    cm.drag_cd = 0.5;
    // the bell is part of the SM's mass budget; as a part it gives the landing
    // code the true lowest point of the vehicle
    let mut bell = Part::new("SPS nozzle", Some(0), DVec3::new(0.0, -SM_TOP - 1.425, 0.0), 300.0, 1.25, 2.85);
    bell.drag_cd = 0.0;
    sm.dry_mass -= bell.dry_mass;
    vec![sm, cm, bell]
}

struct Builder {
    pos: Vec<DVec3>,
    nrm: Vec<DVec3>,
    col: Vec<[u8; 4]>,
    idx: Vec<u16>,
}

impl Builder {
    fn vert(&mut self, p: DVec3, n: DVec3, c: [u8; 4]) -> u16 {
        self.pos.push(p);
        self.nrm.push(n);
        self.col.push(c);
        (self.pos.len() - 1) as u16
    }

    /// Surface of revolution about +Y through `profile` = [(y, r)].
    fn lathe(&mut self, profile: &[(f64, f64)], segs: usize, color: [u8; 4]) {
        for w in profile.windows(2) {
            let ((y0, r0), (y1, r1)) = (w[0], w[1]);
            // outward normal of the profile segment
            let (dy, dr) = (y1 - y0, r1 - r0);
            let len = (dy * dy + dr * dr).sqrt().max(1e-9);
            let (ny, nr) = (-dr / len, dy / len);
            let base = self.pos.len() as u16;
            for s in 0..=segs {
                let a = s as f64 / segs as f64 * std::f64::consts::TAU;
                let (sa, ca) = a.sin_cos();
                let radial = DVec3::new(ca, 0.0, sa);
                let n = (radial * nr + DVec3::Y * ny).normalize_or_zero();
                // panel lines: slightly darker every 60°
                let c = if s % (segs / 6).max(1) == 0 { shade(color, 0.85) } else { color };
                self.vert(DVec3::new(ca * r0, y0, sa * r0), n, c);
                self.vert(DVec3::new(ca * r1, y1, sa * r1), n, c);
            }
            for s in 0..segs as u16 {
                let a = base + s * 2;
                self.idx.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
            }
        }
    }

    fn disc(&mut self, y: f64, r: f64, up: bool, segs: usize, color: [u8; 4]) {
        let n = if up { DVec3::Y } else { -DVec3::Y };
        let c = self.vert(DVec3::new(0.0, y, 0.0), n, color);
        for s in 0..=segs {
            let a = s as f64 / segs as f64 * std::f64::consts::TAU;
            self.vert(DVec3::new(a.cos() * r, y, a.sin() * r), n, color);
        }
        for s in 0..segs as u16 {
            self.idx.extend_from_slice(&[c, c + 1 + s, c + 2 + s]);
        }
    }

    /// Axis-aligned box in a local frame (centre, half extents, basis).
    fn cuboid(&mut self, center: DVec3, half: DVec3, basis: [DVec3; 3], color: [u8; 4]) {
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let n = basis[axis] * sign;
                let (u, v) = (basis[(axis + 1) % 3], basis[(axis + 2) % 3]);
                let (hu, hv) = ([half.x, half.y, half.z][(axis + 1) % 3], [half.x, half.y, half.z][(axis + 2) % 3]);
                let c = center + n * [half.x, half.y, half.z][axis];
                let base = self.pos.len() as u16;
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    self.vert(c + u * (a * hu) + v * (b * hv), n, color);
                }
                self.idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
}

fn shade(c: [u8; 4], k: f32) -> [u8; 4] {
    [(c[0] as f32 * k) as u8, (c[1] as f32 * k) as u8, (c[2] as f32 * k) as u8, c[3]]
}

const SHIP_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 lpos;
uniform vec3 sun_dir;
uniform vec3 sun_light;
uniform vec3 ambient;
uniform vec3 fill_dir;
uniform vec3 fill_color;
float vhash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.545); }
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(vhash(i), vhash(i + vec2(1.0, 0.0)), f.x), mix(vhash(i + vec2(0.0, 1.0)), vhash(i + vec2(1.0, 1.0)), f.x), f.y);
}
void main() {
    vec3 n = normalize(vnormal);
    vec3 v = normalize(-vpos);
    if (dot(n, v) < 0.0) n = -n; // two-sided (nozzle interior)
    float metal = color.a;
    vec3 tint = vec3(1.0);
    // surface detail from the vessel-fixed position: (arc length, height) on the hull
    float rr = length(lpos.xz);
    float ang = atan(lpos.z, lpos.x);
    vec2 sp = vec2(ang * rr, lpos.y);
    float dist = length(vpos);
    // detail fades once it is sub-pixel (no derivatives in GLSL ES 100)
    float fine = 1.0 - smoothstep(25.0, 90.0, dist);
    // lines are at least ~1.5 px wide (fainter when widened), or they break into dots
    float lw = max(0.015, dist * 0.0018);
    float la = 0.015 / lw;
    if (metal > 0.7 && metal < 0.9 && rr > 1.9) {
        // Service Module aluminium: six bay panels with seams, panels a touch
        // different in sheen (each sheet rolled separately), faint lengthwise grain
        float sec = (ang + 3.14159265) / 1.0471976;
        float sd = abs(fract(sec) - 0.5);
        float seam = 1.0 - (1.0 - smoothstep(0.0, lw, (0.5 - sd) * 1.0471976 * rr)) * 0.5 * la * fine;
        float panel = vhash(vec2(floor(sec), 3.0));
        tint *= seam * (0.94 + 0.1 * panel);
        float grain = vnoise(vec2(sp.x * 40.0, sp.y * 1.5));
        metal *= 0.85 + 0.25 * grain * fine;
        n = normalize(n + vec3(0.0, (grain - 0.5) * 0.04, 0.0));
    } else if (metal > 0.2 && metal < 0.35 && rr > 1.9) {
        // radiator panels: white paint over coolant tubes, fine vertical ribs
        float rib = abs(fract(sp.x / 0.16) - 0.5) * 0.16;
        tint *= 1.0 - (1.0 - smoothstep(0.0, lw * 1.5, rib)) * 0.16 * la * fine;
        float sec = (ang + 3.14159265) / 1.0471976;
        tint *= 1.0 - (1.0 - smoothstep(0.0, lw, (0.5 - abs(fract(sec) - 0.5)) * 1.0471976 * rr)) * 0.5 * la * fine;
        tint *= 0.96 + 0.06 * vnoise(sp * vec2(3.0, 0.7));
    } else if (metal > 0.95) {
        // Command Module: crinkled reflective tape, many tiny mirror facets
        vec2 q = sp * 3.5;
        vec2 g = vec2(vnoise(q) - vnoise(q + vec2(0.37, 0.0)), vnoise(q) - vnoise(q + vec2(0.0, 0.37)));
        vec2 g2 = vec2(vnoise(q * 3.1 + 7.0) - 0.5, vnoise(q * 2.7 + 3.0) - 0.5);
        vec3 t1 = normalize(vec3(-lpos.z, 0.0, lpos.x) + 1e-5);
        n = normalize(n + (g.x * 0.3 + g2.x * 0.08) * fine * t1 + (g.y * 0.3 + g2.y * 0.08) * fine * normalize(cross(n, t1)));
        // strips of tape run up the cone
        float strip = abs(fract(sp.x / 0.3) - 0.5) * 0.3;
        tint *= 1.0 - (1.0 - smoothstep(0.0, lw, strip)) * 0.25 * la * fine;
    }
    vec3 d = max(dot(n, sun_dir), 0.0) * sun_light;
    vec3 h = normalize(sun_dir + v);
    vec3 spec = (pow(max(dot(n, h), 0.0), 90.0) * 2.5 + pow(max(dot(n, h), 0.0), 12.0) * 0.25) * sun_light * metal;
    // planet-shine: a source covering much of the sky, so the light wraps round
    float w = clamp(dot(n, fill_dir) * 0.6 + 0.4, 0.0, 1.0);
    vec3 fill = fill_color * w * w * 1.3;
    // linear lighting of the sRGB base colour, re-encoded for display
    vec3 base = pow(color.rgb * tint, vec3(2.2));
    // polished aluminium is mostly mirror: little diffuse, the planet and the sun reflected
    vec3 c = base * (ambient + fill + d * 1.1) * (1.0 - 0.72 * metal) + spec;
    // polished metal and foil mirror their surroundings: sky (or space) above the
    // horizon, the lit planet below it; stronger at grazing angles (Fresnel)
    vec3 rf = reflect(-v, n);
    float below = smoothstep(-0.05, 0.05, dot(rf, fill_dir));
    vec3 env = mix(ambient * 1.6, fill_color * 2.6 + ambient * 0.3, below);
    float fres = 0.5 + 0.5 * pow(1.0 - max(dot(n, v), 0.0), 4.0);
    c += env * base * metal * fres;
    gl_FragColor = vec4(pow(1.0 - exp(-c * 1.1), vec3(1.0 / 2.2)), 1.0);
}"#;

/// Plume length [m] for a vacuum factor (1 = vacuum, 0 = sea level).
fn plume_length(vac: f64) -> f64 {
    32.0 + 8.0 * vac
}

/// SPS nozzle exit radius [m].
const EXIT_R: f64 = 1.25;

/// Half width [m] of the box the plume is ray-marched in (wide enough for the
/// faint vacuum fan, which spreads at ~40°).
fn plume_half_width(vac: f64) -> f64 {
    let len = plume_length(vac);
    let kh = 0.1 + (0.9 - 0.1) * vac;
    EXIT_R * (1.0 + len * kh) * 1.7 + 0.5
}

/// The volume the plume is drawn in: a box from the nozzle exit downstream.
fn plume_box(vac: f64, near_ground: bool) -> Builder {
    let mut p = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
    let len = plume_length(vac);
    // room for the dust cloud rolling out along the ground
    let w = if near_ground { plume_half_width(vac).max(16.0) } else { plume_half_width(vac) };
    p.cuboid(DVec3::new(0.0, NOZZLE_EXIT_Y - len * 0.5, 0.0), DVec3::new(w, len * 0.5, w), [DVec3::X, DVec3::Y, DVec3::Z], [255; 4]);
    p
}

const PLUME_VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    vnormal = normal.xyz;
    vpos = position;
}"#;

/// Volumetric exhaust: each pixel integrates the glow of the gas along its ray
/// through the plume (optically thin, so light just adds up). The gas leaves
/// the nozzle hot (white-yellow), cools and spreads downstream. In air the
/// over-expanded jet is pinched into a column with shock diamonds and orange
/// edges; in vacuum it fans out into a faint, nearly invisible plume. Turbulent
/// eddies scroll downstream at the exhaust speed.
const PLUME_FRAG: &str = r#"#version 100
precision highp float;
varying highp vec3 vnormal;
varying highp vec3 vpos;
uniform vec4 pl;      // x: time, y: throttle, z: vacuum factor, w: plume length [m]
uniform vec4 p_org;   // nozzle exit centre (camera-relative), w: box half width
uniform vec4 p_ax;    // downstream axis
uniform vec4 p_u;     // two axes across the plume
uniform vec4 p_v;
uniform vec4 p_gnd;   // ground plane (camera-relative): dot(p_gnd.xyz, x) = p_gnd.w
uniform vec4 p_sun;   // direction to the sun, w: sunlight (0 in shadow)

const float RE = 1.25;      // exit radius [m]

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

float core_r(float x, float V) {
    // vacuum: a ~15° core. In air the over-expanded jet separates inside the bell
    // and necks to ~0.6 of the exit, then a turbulent mixing layer widens it
    float vac = RE * (1.0 + x * 0.27);
    float air = RE * (0.6 + 0.4 * exp(-x / 0.9)) * (1.0 + 0.07 * x);
    return mix(air, vac, V);
}

// ground plane in the plume's frame: dot(g.xyz, p) = g.w
vec4 g;
vec3 sun_l;   // direction to the sun in the plume's frame

// glowing gas (rgb) and dust optical depth (a) per metre at p
vec4 field(vec3 p) {
    float V = pl.z;
    float above = dot(g.xyz, p) - g.w;
    if (above < 0.0) return vec4(0.0);
    float len = pl.w;
    float x = p.x;
    float r2 = dot(p.yz, p.yz);
    float a2 = RE * RE;
    vec3 e = vec3(0.0);
    float dust = 0.0;
    float fade = 1.0 - smoothstep(0.4 * len, len, x);
    if (x >= 0.0 && x <= len) {
        float Rc = core_r(x, V);
        float Rh = RE * (1.0 + x * mix(0.1, 0.9, V));
        float spread = a2 / (Rc * Rc);
        // air: eddies stream away at the exhaust speed; vacuum: steady flow,
        // fine streaks along the flow lines
        vec3 np = vec3(x * 0.45 - pl.x * 40.0 * (1.0 - V), p.y / (0.35 * Rc + 0.4), p.z / (0.35 * Rc + 0.4));
        float n = vnoise(np) * 0.6 + vnoise(np * 2.3 + 7.0) * 0.4;
        float turb = mix(1.0, 0.45 + 1.1 * n, smoothstep(0.5, 6.0, x) * (1.0 - V));
        vec2 dir = p.yz / (sqrt(r2) + 1e-3);
        float streak = 0.8 + 0.4 * vnoise(vec3(dir * 9.0, sqrt(r2) / (x + 2.0) * 3.0));
        float core = exp(-2.6 * r2 / (Rc * Rc)) * spread * turb * mix(1.0, streak, V);
        float halo = exp(-2.0 * r2 / (Rh * Rh)) * a2 / (Rh * Rh);
        // shock cells in air: gentle brightness bands ~0.7 D apart, each weaker
        float lam = 1.8;
        float cells = pow(0.5 + 0.5 * cos(6.2832 * (x - 0.9) / lam), 3.0) * pow(0.62, x / lam);
        float shock = 1.0 + (1.0 - V) * (0.5 * cells - 0.1);
        // air: a long translucent salmon-pink column; vacuum: a short warm glow
        // that fades from pale yellow to amber within a few metres, plus a long faint tail
        float air = core * exp(-x / 24.0) * shock * 0.17;
        float vglow = core * (exp(-x / 3.5) * 0.09 + exp(-x / 14.0) * 0.016);
        vec3 cair = vec3(1.0, 0.64, 0.4);
        vec3 cvac = mix(vec3(0.55, 0.32, 0.2), vec3(1.0, 0.95, 0.75), exp(-x / 2.0));
        e += mix(cair * air, cvac * vglow, V) + mix(vec3(0.9, 0.45, 0.25), vec3(0.6, 0.45, 0.35), V) * halo * exp(-x / 10.0) * mix(0.02, 0.008, V);
        // sunlight scattered by the droplets and soot in the exhaust (neutral, forward-peaked)
        float nu = dot(normalize(vec3(1.0, 0.0, 0.0)), sun_l);
        float scat = (core * 0.6 + halo * 0.4) * p_sun.w * 0.02 * (0.4 + 1.6 * pow(0.5 + 0.5 * nu, 4.0));
        e += vec3(0.92, 0.95, 1.0) * scat * mix(0.3, 2.0, V);
        e *= fade;
    }
    // where the jet reaches the ground: exhaust and dust boil up and roll outward,
    // an opaque tan cloud lit by the sun
    float gx = g.w / min(g.x, -1e-3);
    if (gx > 0.0 && gx < len) {
        vec3 hit = vec3(gx, 0.0, 0.0);
        vec3 q = p - hit;
        float rho = length(q - g.xyz * dot(q, g.xyz));
        float force = exp(-gx / 10.0) * (1.0 - V);
        vec3 bp = q * 0.45 + vec3(0.0, 0.0, pl.x * 0.6);
        float b = vnoise(bp) * 0.55 + vnoise(bp * 2.1 + 3.0) * 0.3 + vnoise(bp * 4.3 + 9.0) * 0.15;
        float shape = exp(-above / (1.2 + 0.35 * rho)) * exp(-rho / 5.0) * smoothstep(0.0, 1.5, rho + 0.5);
        dust = max(shape * 1.6 - 0.35 + (b - 0.5) * 1.2, 0.0) * force * 1.8;
        // a little flame light right at the impact point
        e += vec3(1.0, 0.6, 0.3) * exp(-rho / 1.5) * exp(-above / 0.6) * force * 0.06;
    }
    float wall = 1.0 - smoothstep(0.55 * p_org.w, 0.95 * p_org.w, max(abs(p.y), abs(p.z)));
    return vec4(e, dust) * wall;
}

void main() {
    vec3 rd = normalize(vpos);
    // ray in the plume's frame: x downstream from the exit, y, z across
    vec3 o = -vec3(dot(p_org.xyz, p_ax.xyz), dot(p_org.xyz, p_u.xyz), dot(p_org.xyz, p_v.xyz));
    vec3 d = vec3(dot(rd, p_ax.xyz), dot(rd, p_u.xyz), dot(rd, p_v.xyz));
    d = sign(d) * max(abs(d), vec3(1e-6)) + vec3(1e-7);
    float w = p_org.w;
    vec3 t0 = (vec3(0.0, -w, -w) - o) / d;
    vec3 t1 = (vec3(pl.w, w, w) - o) / d;
    vec3 tmn = min(t0, t1), tmx = max(t0, t1);
    float tn = max(max(tmn.x, tmn.y), tmn.z);
    float tf = min(min(tmx.x, tmx.y), tmx.z);
    if (tf <= max(tn, 0.0)) discard;
    g = vec4(dot(p_gnd.xyz, p_ax.xyz), dot(p_gnd.xyz, p_u.xyz), dot(p_gnd.xyz, p_v.xyz),
             p_gnd.w - dot(p_gnd.xyz, p_org.xyz));
    sun_l = vec3(dot(p_sun.xyz, p_ax.xyz), dot(p_sun.xyz, p_u.xyz), dot(p_sun.xyz, p_v.xyz));
    // stop at the ground
    float dg = dot(g.xyz, d);
    float tg = (g.w - dot(g.xyz, o)) / dg;
    bool hits_ground = dg < 0.0 && tg < tf;
    if (hits_ground) tf = max(tg, 0.0);
    // one fragment per pixel: the entry face from outside, the exit face from inside
    bool inside = tn <= 0.0;
    bool front = dot(vnormal, rd) < 0.0;
    if (inside == front) discard;
    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + fract(pl.x * 7.31));
    vec3 acc = vec3(0.0);
    float T = 1.0;
    float t = max(tn, 0.0);
    // dust is lit by the sun from above and by the sky
    vec3 dust_col = vec3(0.78, 0.6, 0.42) * (0.35 + 0.65 * p_sun.w * max(dot(g.xyz, sun_l), 0.0)) * 0.55;
    for (int i = 0; i < 96; i++) {
        if (t >= tf || T < 0.02) break;
        vec3 p = o + d * t;
        float rr = length(p.yz);
        float dt = clamp(0.28 * max(core_r(max(p.x, 0.0), pl.z), 0.6 * rr), 0.04, 8.0);
        dt = min(dt, tf - t);
        vec4 f = field(o + d * (t + dt * jit));
        float tr = exp(-f.a * dt);
        acc += T * (f.rgb * dt + dust_col * (1.0 - tr));
        T *= tr;
        t += dt;
    }
    // looking into the bell: the gas is transparent, the throat deep inside glows
    // dimly (hot spot at the centre, dark at the lip); brighter in shadow/night
    vec3 pe = o + d * tf;
    if (pe.x < 0.02 && !hits_ground) {
        float re = length(pe.yz) / RE;
        acc += T * vec3(1.0, 0.62, 0.3) * exp(-re * re / 0.15) * mix(0.7, 0.3, p_sun.w);
    }
    acc *= pl.y;
    float a = (1.0 - T) * pl.y;
    // premultiplied: glowing gas adds, dust covers what is behind it
    gl_FragColor = vec4(1.0 - exp(-acc * 1.3), a);
}"#;

pub struct ShipModel {
    local: Builder,
    mesh: Mesh,
    plume_local: Builder,
    plume: Mesh,
    material: Material,
    plume_mat: Material,
}

impl ShipModel {
    pub fn new() -> Self {
        let mut b = Builder { pos: vec![], nrm: vec![], col: vec![], idx: vec![] };
        // alpha channel = specular strength
        // polished aluminium, and the white-painted radiator band
        let sm_silver = [214, 216, 220, 200];
        let sm_dark = [226, 226, 228, 70];
        let cm_foil = [236, 236, 240, 255];
        let heat = [96, 70, 50, 20];
        // niobium nozzle extension: matte blue-grey
        let nozzle = [150, 165, 176, 35];
        let quad = [205, 205, 210, 90];
        let segs = 48;
        // Service Module: silver with darker radiator band
        b.lathe(&[(-SM_TOP, SM_RADIUS), (-1.2, SM_RADIUS)], segs, sm_silver);
        b.lathe(&[(-1.2, SM_RADIUS), (1.0, SM_RADIUS)], segs, sm_dark);
        b.lathe(&[(1.0, SM_RADIUS), (SM_TOP, SM_RADIUS)], segs, sm_silver);
        b.disc(-SM_TOP, SM_RADIUS, false, segs, sm_dark);
        b.disc(SM_TOP, SM_RADIUS, true, segs, heat);
        // Command Module: aft heat-shield rim, 57° cone, docking tunnel
        let apex = SM_TOP + CM_HEIGHT;
        b.lathe(&[(SM_TOP, SM_RADIUS), (SM_TOP + 0.08, SM_RADIUS)], segs, heat);
        b.lathe(&[(SM_TOP + 0.08, SM_RADIUS), (apex - 0.62, 0.62)], segs, cm_foil);
        b.lathe(&[(apex - 0.62, 0.62), (apex - 0.45, 0.42)], segs, cm_foil);
        b.lathe(&[(apex - 0.45, 0.42), (apex, 0.42)], segs, [150, 150, 155, 120]);
        b.disc(apex, 0.42, true, segs, [90, 90, 95, 40]);
        // SPS engine bell (throat → 1.25 m exit radius)
        b.lathe(&[(-SM_TOP + 0.05, 0.50), (-SM_TOP - 0.35, 0.45), (-SM_TOP - 1.0, 0.70), (-SM_TOP - 1.9, 0.98), (NOZZLE_EXIT_Y, 1.25)], segs, nozzle);
        // four RCS quads, rotated 7.25° from the Y-Z axes
        for k in 0..4 {
            let a = (k as f64 * 90.0 + 7.25).to_radians();
            let out = DVec3::new(a.cos(), 0.0, a.sin());
            let tan = DVec3::Y.cross(out);
            let c = out * (SM_RADIUS + 0.18) + DVec3::Y * 2.65;
            b.cuboid(c, DVec3::new(0.22, 0.45, 0.3), [out, DVec3::Y, tan], quad);
            // thruster nozzles: up, down, and both sides
            for dir in [DVec3::Y, -DVec3::Y, tan, -tan] {
                let nc = c + dir * (if dir.y.abs() > 0.5 { 0.52 } else { 0.36 });
                b.cuboid(nc, DVec3::new(0.06, 0.06, 0.06), [out, DVec3::Y, tan], [60, 60, 64, 60]);
            }
        }
        // high-gain antenna: boom + four small dishes on the aft end
        let boom_dir = DVec3::new(-0.6, -0.35, 0.72).normalize();
        let boom_base = DVec3::new(-1.2, -SM_TOP + 0.1, 1.45);
        b.cuboid(boom_base + boom_dir * 1.0, DVec3::new(0.05, 1.0, 0.05), [boom_dir.cross(DVec3::Z).normalize_or_zero(), boom_dir, DVec3::Z.cross(boom_dir).cross(boom_dir).normalize_or_zero()], [180, 180, 185, 60]);
        let tip = boom_base + boom_dir * 2.0;
        for (dx, dz) in [(-0.4, -0.4), (0.4, -0.4), (-0.4, 0.4), (0.4, 0.4)] {
            let c = tip + DVec3::new(dx, 0.0, dz);
            b.cuboid(c, DVec3::new(0.38, 0.05, 0.38), [DVec3::X, DVec3::Y, DVec3::Z], [225, 225, 230, 60]);
        }

        let p = plume_box(1.0, false);

        let make_mesh = |b: &Builder| Mesh {
            vertices: b
                .pos
                .iter()
                .zip(&b.col)
                .map(|(p, c)| Vertex { position: Vec3::ZERO, uv: Vec2::new(p.x as f32, p.z as f32), color: *c, normal: Vec4::ZERO })
                .collect(),
            indices: b.idx.clone(),
            texture: None,
        };
        let mesh = make_mesh(&b);
        let plume = make_mesh(&p);
        let material = load_material(
            ShaderSource::Glsl { vertex: VERTEX, fragment: SHIP_FRAG },
            MaterialParams {
                pipeline_params: PipelineParams { depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() },
                uniforms: vec![
                    UniformDesc::new("sun_dir", UniformType::Float3),
                    UniformDesc::new("sun_light", UniformType::Float3),
                    UniformDesc::new("ambient", UniformType::Float3),
                    UniformDesc::new("fill_dir", UniformType::Float3),
                    UniformDesc::new("fill_color", UniformType::Float3),
                ],
                ..Default::default()
            },
        )
        .expect("ship shader");
        let plume_mat = load_material(
            ShaderSource::Glsl { vertex: PLUME_VERTEX, fragment: PLUME_FRAG },
            MaterialParams {
                uniforms: ["pl", "p_org", "p_ax", "p_u", "p_v", "p_gnd", "p_sun"].iter().map(|n| UniformDesc::new(n, UniformType::Float4)).collect(),
                pipeline_params: PipelineParams {
                    depth_test: Comparison::LessOrEqual,
                    depth_write: false,
                    color_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::OneMinusValue(BlendValue::SourceAlpha))),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .expect("plume shader");
        Self { local: b, mesh, plume_local: p, plume, material, plume_mat }
    }

    /// Draw at true scale; `cam` is the camera position in the vessel's frame.
    /// `fill`: light reflected from the planet below (direction toward it, colour).
    /// `pressure`: ambient air pressure [Pa] (shapes the exhaust plume).
    /// `ground`: the ground plane under the ship (camera-relative: up, offset), if any.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, v: &Vessel, cam: DVec3, sun_dir: DVec3, sun_light: Vec3, ambient: Vec3, fill: (DVec3, Vec3), pressure: f64, ground: Option<(DVec3, f64)>) {
        let q = v.body.orientation;
        let origin = v.body.point_to_world(DVec3::ZERO) - cam;
        let place = |b: &Builder, mesh: &mut Mesh| {
            for (i, vtx) in mesh.vertices.iter_mut().enumerate() {
                vtx.position = to_vec3(origin + q.rotate(b.pos[i]));
                let n = q.rotate(b.nrm[i]);
                vtx.normal = vec4(n.x as f32, n.y as f32, n.z as f32, b.pos[i].y as f32);
            }
        };
        place(&self.local, &mut self.mesh);
        self.material.set_uniform("sun_dir", to_vec3(sun_dir));
        self.material.set_uniform("sun_light", sun_light);
        self.material.set_uniform("ambient", ambient);
        self.material.set_uniform("fill_dir", to_vec3(fill.0));
        self.material.set_uniform("fill_color", fill.1);
        gl_use_material(&self.material);
        draw_mesh(&self.mesh);

        let throttle = v.parts[0].engine.map_or(0.0, |e| if v.propellant() > 0.0 { e.throttle } else { 0.0 });
        if throttle > 0.0 {
            // vacuum: the exhaust balloons out; at sea level it stays a column
            let vac = (-pressure / 12_000.0).exp();
            self.plume_local = plume_box(vac, ground.is_some_and(|(up, h)| {
                let org = origin + q.rotate(DVec3::new(0.0, NOZZLE_EXIT_Y, 0.0));
                (up.dot(org) - h) / (-q.rotate(-DVec3::Y).dot(up)).max(1e-3) < plume_length(vac)
            }));
            if self.plume.vertices.len() != self.plume_local.pos.len() {
                self.plume = Mesh { vertices: vec![Vertex { position: Vec3::ZERO, uv: Vec2::ZERO, color: [0; 4], normal: Vec4::ZERO }; self.plume_local.pos.len()], indices: self.plume_local.idx.clone(), texture: None };
            }
            place(&self.plume_local, &mut self.plume);
            let flicker = 0.95 + 0.05 * (get_time() * 61.0).sin() as f32;
            let v4 = |d: DVec3, w: f64| vec4(d.x as f32, d.y as f32, d.z as f32, w as f32);
            let org = origin + q.rotate(DVec3::new(0.0, NOZZLE_EXIT_Y, 0.0));
            self.plume_mat.set_uniform("pl", vec4(get_time() as f32 % 1000.0, throttle as f32 * flicker, vac as f32, plume_length(vac) as f32));
            let near_ground = ground.is_some_and(|(up, h)| {
                let ax = q.rotate(-DVec3::Y);
                (up.dot(org) - h) / (-ax.dot(up)).max(1e-3) < plume_length(vac)
            });
            let w = if near_ground { plume_half_width(vac).max(16.0) } else { plume_half_width(vac) };
            self.plume_mat.set_uniform("p_org", v4(org, w));
            self.plume_mat.set_uniform("p_ax", v4(q.rotate(-DVec3::Y), 0.0));
            self.plume_mat.set_uniform("p_u", v4(q.rotate(DVec3::X), 0.0));
            self.plume_mat.set_uniform("p_v", v4(q.rotate(DVec3::Z), 0.0));
            // far below when there is no ground
            let (gup, gh) = ground.unwrap_or((DVec3::Y, -1e9));
            // (a little below the true surface: the drawn terrain differs by a fraction of a metre)
            self.plume_mat.set_uniform("p_gnd", v4(gup, gh - 0.8));
            let lit = (sun_light.x + sun_light.y + sun_light.z) as f64 / 3.0;
            self.plume_mat.set_uniform("p_sun", v4(sun_dir, lit.min(1.0)));
            gl_use_material(&self.plume_mat);
            draw_mesh(&self.plume);
        }
        gl_use_default_material();
    }
}

const VERTEX: &str = r#"#version 100
attribute vec3 position;
attribute vec2 texcoord;
attribute vec4 color0;
attribute vec4 normal;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec3 vnormal;
varying highp vec3 vpos;
varying highp vec3 lpos;
uniform mat4 Model;
uniform mat4 Projection;
void main() {
    gl_Position = Projection * Model * vec4(position, 1.0);
    // logarithmic depth, shared with the terrain (globe.rs LOG_DEPTH_K)
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * 0.060206 - 1.0) * gl_Position.w;
    uv = texcoord;
    // the vessel-fixed position (x, z in texcoord, y in normal.w) for surface detail
    lpos = vec3(texcoord.x, normal.w, texcoord.y);
    color = color0 / 255.0;
    vnormal = normal.xyz;
    vpos = position;
}"#;
