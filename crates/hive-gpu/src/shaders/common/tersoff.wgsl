// Shared Tersoff smooth cutoff value and derivative helpers.

// Returns `vec2(fc, dfc/dr)` for the Tersoff smooth cutoff centered at `cutoff_r` with half-width `cutoff_d`.
fn tersoff_cutoff(r: f32, cutoff_r: f32, cutoff_d: f32) -> vec2<f32> {
    let d = max(cutoff_d, 1e-5);
    let lower = cutoff_r - d;
    let upper = cutoff_r + d;
    if (r <= lower) {
        return vec2<f32>(1.0, 0.0);
    } else if (r >= upper) {
        return vec2<f32>(0.0, 0.0);
    } else {
        let arg = 1.57079632679 * (r - cutoff_r) / d;
        let fc = 0.5 - 0.5 * sin(arg);
        let dfc = -(0.78539816339 / d) * cos(arg);
        return vec2<f32>(fc, dfc);
    }
}

// Returns only the Tersoff smooth cutoff weight `fc(r)`.
fn tersoff_fc(r: f32, cutoff_r: f32, cutoff_d: f32) -> f32 {
    return tersoff_cutoff(r, cutoff_r, cutoff_d).x;
}
