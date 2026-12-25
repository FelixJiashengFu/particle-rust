mod buffer_plan;
mod validator;

#[cfg(test)]
mod tests;

use std::fmt;

pub use buffer_plan::{
    checked_sw_triplet_count, BufferPlanEntry, BufferValidationKind, SimulationBufferPlan,
    SwBufferPlan,
};
pub use validator::GpuLimitsValidator;

/// Maximum number of elements supported by the 3-level Blelloch prefix sum (`512^3`).
pub const PREFIX_SUM_BLOCK_ELEMS: u32 = 512;
pub const MAX_PREFIX_SUM_ELEMENTS: u32 =
    PREFIX_SUM_BLOCK_ELEMS * PREFIX_SUM_BLOCK_ELEMS * PREFIX_SUM_BLOCK_ELEMS;

/// `limits` with the buffer sizes that the adapter allows. WebGPU guarantees only 128 MiB in one
/// storage binding, which holds the neighbor lists of 131072 Stillinger-Weber atoms. All other
/// limits stay as they are, so the shaders keep running everywhere.
pub fn with_buffer_limits_of(adapter: &wgpu::Limits, limits: wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..limits
    }
}

/// Structured error returned when a requested GPU allocation, dispatch, or render target
/// exceeds the active `wgpu::Device` hardware limits or overflows buffer size arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuLimitError {
    Overflow {
        context: &'static str,
    },
    BufferSizeExceeded {
        label: &'static str,
        requested_bytes: u64,
        limit_bytes: u64,
    },
    StorageBindingSizeExceeded {
        label: &'static str,
        requested_bytes: u64,
        limit_bytes: u64,
    },
    WorkgroupsExceeded {
        label: &'static str,
        requested_workgroups: u32,
        limit_workgroups: u32,
    },
    PrefixSumElementsExceeded {
        requested: u32,
        max_supported: u32,
    },
    GridCellsExceeded {
        requested: u32,
        max_supported: u32,
    },
    InvalidTextureDimension {
        width: u32,
        height: u32,
    },
    TextureDimensionExceeded {
        width: u32,
        height: u32,
        max_dimension: u32,
    },
}

impl fmt::Display for GpuLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow { context } => {
                write!(f, "GPU size calculation overflowed for `{context}`")
            }
            Self::BufferSizeExceeded { label: l, requested_bytes: r, limit_bytes: m } => write!(
                f,
                "GPU buffer `{l}` requires {r} bytes, exceeding device max_buffer_size ({m} bytes)"
            ),
            Self::StorageBindingSizeExceeded { label: l, requested_bytes: r, limit_bytes: m } => write!(
                f,
                "GPU storage buffer `{l}` requires {r} bytes, exceeding device max_storage_buffer_binding_size ({m} bytes)"
            ),
            Self::WorkgroupsExceeded { label: l, requested_workgroups: r, limit_workgroups: m } => write!(
                f,
                "Compute dispatch `{l}` requires {r} workgroups, exceeding device max_compute_workgroups_per_dimension ({m})"
            ),
            Self::PrefixSumElementsExceeded { requested: r, max_supported: m } => write!(
                f,
                "Prefix sum requested {r} elements, exceeding maximum supported ({m})"
            ),
            Self::GridCellsExceeded { requested: r, max_supported: m } => write!(
                f,
                "Spatial grid requested {r} cells, exceeding maximum supported ({m})"
            ),
            Self::InvalidTextureDimension { width: w, height: h } => write!(
                f,
                "Invalid render dimensions {w}x{h}: width and height must be at least 1"
            ),
            Self::TextureDimensionExceeded { width: w, height: h, max_dimension: m } => write!(
                f,
                "Requested render dimensions {w}x{h} exceed device max_texture_dimension_2d ({m})"
            ),
        }
    }
}

impl std::error::Error for GpuLimitError {}
