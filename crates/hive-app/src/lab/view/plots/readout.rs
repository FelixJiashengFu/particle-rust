//! Diffraction readout helpers shared by the plot painter and the view cache.
use super::num;

pub(in crate::lab::view) fn wavevector_metrics(
    h: i32,
    k: i32,
    spacing: [f64; 2],
) -> (f64, Option<f64>) {
    let k_mag = (f64::from(h) * spacing[0]).hypot(f64::from(k) * spacing[1]);
    let d_spacing = (k_mag > 0.0 && k_mag.is_finite()).then_some(std::f64::consts::TAU / k_mag);
    (k_mag, d_spacing)
}

pub(in crate::lab::view) fn format_diffraction_readout(
    h: i32,
    k: i32,
    intensity: f64,
    spacing: [f64; 2],
) -> String {
    let (k_mag, d_spacing) = wavevector_metrics(h, k, spacing);
    format!(
        "({h}, {k})  S={}  |k|={}  d={}",
        num(Some(intensity)),
        num(Some(k_mag)),
        num(d_spacing)
    )
}

pub(in crate::lab::view) fn top_three_peaks(
    points: &[hive_analytics::scattering::ReciprocalPoint],
) -> ([hive_analytics::scattering::ReciprocalPoint; 3], usize) {
    let dummy = hive_analytics::scattering::ReciprocalPoint {
        index: [0, 0],
        intensity: f64::NEG_INFINITY,
    };
    let mut top = [dummy; 3];
    let mut len = 0usize;
    for &pt in points {
        let mut insert_at = len;
        for (i, existing) in top.iter().enumerate().take(len) {
            if pt.intensity.total_cmp(&existing.intensity).is_gt() {
                insert_at = i;
                break;
            }
        }
        if insert_at < 3 {
            let new_len = (len + 1).min(3);
            for j in (insert_at + 1..new_len).rev() {
                top[j] = top[j - 1];
            }
            top[insert_at] = pt;
            len = new_len;
        }
    }
    (top, len)
}
