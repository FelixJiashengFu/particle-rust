//! The instantaneous pressure tensor and the parts of it that transport analysis needs.

use serde::{Deserialize, Serialize};

/// Symmetric pressure tensor in the order `[xx, yy, zz, xy, xz, yz]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PressureTensor(pub [f64; 6]);

impl PressureTensor {
    /// Isotropic pressure: a third of the trace, or half of it in 2D.
    pub fn mean(&self, is_3d: bool) -> f64 {
        let [xx, yy, zz, ..] = self.0;
        if is_3d {
            (xx + yy + zz) / 3.0
        } else {
            (xx + yy) / 2.0
        }
    }
}
