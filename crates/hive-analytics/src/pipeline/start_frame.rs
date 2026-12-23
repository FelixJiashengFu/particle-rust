use serde::{Deserialize, Serialize};

/// The saved frame a run was started from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartFrameProvenance {
    pub path: String,
    pub sha256: String,
    /// Index within the file, starting at 0.
    pub frame: usize,
    pub step: u64,
}
