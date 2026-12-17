// Shared physics numeric guard constants and deterministic 32-bit PCG / Box-Muller RNG helpers.
// `// #include`d by the physics shaders at build time (crates/hive-gpu/build.rs) and kept in parity with
// `crates/hive-core/src/potentials.rs`.

const R_SAFE_MIN: f32 = 1e-4;
const SIGMA_RATIO_MAX: f32 = 20.0;
const MIE_RATIO_MIN: f32 = 1e-6;
const EXP_CLAMP_MIN: f32 = -60.0;
const EXP_CLAMP_MAX: f32 = 60.0;
const EXP_REPULSIVE_MAX: f32 = 30.0;
const TERSOFF_BZ_MIN: f32 = 1e-12;
const SW_S_MIN: f32 = 1e-4;
const SW_DENOM_EPS: f32 = -1e-3;
const SOFT_WALL_CLAMP_EPS: f32 = 1e-4;
const BUCKINGHAM_R6_MIN: f32 = 1e-18;

fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) / 4294967296.0;
}

fn rand_normal2(s0: u32, s1: u32) -> vec2<f32> {
    let u1 = clamp(rand_f32(s0), 1e-6, 0.999999);
    let u2 = rand_f32(s1);
    let r = sqrt(-2.0 * log(u1));
    let ang = 6.28318530718 * u2;
    return vec2<f32>(r * cos(ang), r * sin(ang));
}

fn wrap_i32(v: i32, n: i32) -> i32 {
    let nu = u32(n);
    if (v < 0) {
        return n - 1 - i32(u32(-(v + 1)) % nu);
    }
    return i32(u32(v) % nu);
}
