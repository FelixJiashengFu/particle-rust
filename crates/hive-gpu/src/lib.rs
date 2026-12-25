#![cfg_attr(test, allow(clippy::too_many_lines))]

pub mod camera;
pub mod compute;
pub mod engine;
pub mod frame_readback;
pub mod glass;
pub mod limits;
pub mod prefix_sum;
pub mod readback;
pub mod renderer;
#[allow(dead_code)]
pub(crate) mod shader_data;
pub mod shaders;
pub mod types;

pub use camera::{Camera3D, CameraPreset, Ray};
pub use engine::GpuSimulation;
pub use frame_readback::{CompletedFrame, FrameReadbackRing};
pub use glass::{
    GlassCompositor, GlassFrame, GlassMaterial, GlassPress, GlassShape, MAX_GLASS_SHAPES,
};
pub use limits::{with_buffer_limits_of, GpuLimitError, GpuLimitsValidator};
pub use readback::{
    build_particle_snapshot, InspectedParticle, RawSnapshotReadback, READBACK_RING_SLOTS,
};
pub use renderer::{
    OffscreenRenderContext, RenderFrameStats, SceneRenderer, TrailReplaySeed, TrailSeedKey,
};
pub use types::{
    BackdropPattern, BackdropStyle, BrushMode, BrushPreview, BrushState, ColorMode, Colormap,
    GpuStatsOut, PlotBrushMode, ScalarFilterMode, SceneBackground, TrailMetaGpu, VisualOptions,
    VisualUniformsGpu, MAX_TRAIL_PARTICLES, TRAIL_RING_SLOTS,
};
