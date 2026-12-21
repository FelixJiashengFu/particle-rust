use bytemuck::{Pod, Zeroable};

use crate::types::{VisualOptions, MAX_GPU_BONDS};

/// 32-byte precomputed Stillinger-Weber neighbor bond record shared with `sw_three_body.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SwBondGpu {
    /// `[u_hat.x, u_hat.y, u_hat.z, inv_r]` where `u = pos_j - pos_i`.
    pub u_hat_inv_r: [f32; 4],
    pub exp_term: f32,
    pub alpha: f32,
    pub neighbor_idx: u32,
    pub type_j: u32,
}

/// 144-byte GPU uniform struct for coloring, filtering, slab slicing, plot brushing,
/// bond extraction, and fragment shading.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VisualUniformsGpu {
    /// `[color_mode, colormap, show_bonds, show_hidden_sites]`
    pub modes: [u32; 4],
    /// `[selected_orig_id, has_selected, max_bonds, 0]`
    pub select_meta: [u32; 4],
    /// `[color_min, color_max, use_manual_range (0/1), bond_radius_scale]`
    pub range_params: [f32; 4],
    /// `[ambient, fog_strength, sphere_scale, cam_distance]`
    pub lighting: [f32; 4],
    /// `[r, g, b, a]` in sRGB 0..1
    pub bg_color: [f32; 4],
    /// `[species_mask_lo, species_mask_hi, filter_flags, isolate_cluster_id]`
    /// `filter_flags` layout:
    /// - bits `0..2`: `scalar_filter_mode` (0 = off, 1 = hide, 2 = dim)
    /// - bit `2`: `hide_cluster_noise`
    /// - bit `3`: `has_isolate_cluster`
    /// - bits `4..7`: `slab_axis_mask` (bit 4 = X, bit 5 = Y, bit 6 = Z)
    /// - bits `8..12`: `plot_brush_mode`
    /// - bits `12..16`: `scalar_filter_metric` (`ColorMode` discriminant)
    pub filter_meta: [u32; 4],
    /// `[scalar_filter_min, scalar_filter_max, plot_brush_min, plot_brush_max]`
    pub filter_bounds: [f32; 4],
    /// `[slab_min_x, slab_min_y, slab_min_z, 0.0]`
    pub slab_min: [f32; 4],
    /// `[slab_max_x, slab_max_y, slab_max_z, 0.0]`
    pub slab_max: [f32; 4],
}

impl VisualUniformsGpu {
    /// Packs `VisualOptions` and camera distance into the 16-byte-aligned GPU uniform buffer.
    pub fn from_options(visual: &VisualOptions, cam_distance: f32) -> Self {
        let use_manual = visual.color_range_min.is_some() && visual.color_range_max.is_some();
        let species_lo = visual.species_visibility_mask as u32;
        let species_hi = (visual.species_visibility_mask >> 32) as u32;
        let filter_flags = (visual.scalar_filter_mode.as_u32() & 0x3)
            | (u32::from(visual.hide_cluster_noise) << 2)
            | (u32::from(visual.isolate_cluster_id.is_some()) << 3)
            | ((visual.slab_axis_mask & 0x7) << 4)
            | ((visual.plot_brush_mode.as_u32() & 0xF) << 8)
            | ((visual.scalar_filter_metric.as_u32() & 0xF) << 12);
        Self {
            modes: [
                visual.color_mode.as_u32(),
                visual.colormap.as_u32(),
                u32::from(visual.show_bonds),
                u32::from(visual.show_hidden_sites),
            ],
            select_meta: [
                visual.selected_orig_id.unwrap_or(u32::MAX),
                u32::from(visual.selected_orig_id.is_some()),
                MAX_GPU_BONDS,
                0,
            ],
            range_params: [
                visual.color_range_min.unwrap_or(0.0),
                visual.color_range_max.unwrap_or(1.0),
                if use_manual { 1.0 } else { 0.0 },
                visual.bond_radius_scale.max(0.1),
            ],
            lighting: [
                visual.ambient,
                visual.fog_strength,
                visual.sphere_scale.max(0.05),
                cam_distance.max(1.0),
            ],
            bg_color: visual.background_color,
            filter_meta: [
                species_lo,
                species_hi,
                filter_flags,
                visual.isolate_cluster_id.unwrap_or(u32::MAX),
            ],
            filter_bounds: [
                visual.scalar_filter_min,
                visual.scalar_filter_max,
                visual.plot_brush_min,
                visual.plot_brush_max,
            ],
            slab_min: [
                visual.slab_min[0],
                visual.slab_min[1],
                visual.slab_min[2],
                0.0,
            ],
            slab_max: [
                visual.slab_max[0],
                visual.slab_max[1],
                visual.slab_max[2],
                0.0,
            ],
        }
    }
}

/// 336-byte GPU camera uniform struct shared across sphere, bond, and line render passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CameraUniformsGpu {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    /// `[eye_x, eye_y, eye_z, is_ortho (0/1)]`
    pub cam_pos: [f32; 4],
    /// `[right_x, right_y, right_z, ortho_half_height]`
    pub cam_right: [f32; 4],
    /// `[up_x, up_y, up_z, aspect]`
    pub cam_up: [f32; 4],
    /// `[fwd_x, fwd_y, fwd_z, sphere_scale]`
    pub cam_forward: [f32; 4],
    /// `[width, height, near, far]`
    pub viewport: [f32; 4],
}

/// 48-byte instanced GPU bond segment generated by `color_and_bonds.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BondInstanceGpu {
    /// `[ax, ay, az, radius]`
    pub pos_a_rad: [f32; 4],
    /// `[bx, by, bz, f32::from_bits(style)]`
    pub pos_b_style: [f32; 4],
    /// `[r, g, b, a]`
    pub color: [f32; 4],
}

/// 16-byte `wgpu` indirect draw arguments (`vertex_count`, `instance_count`, `first_vertex`, `first_instance`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawIndirectArgsGpu {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// 32-byte line vertex for simulation box, spatial grid, and brush ring overlays.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LineVertexGpu {
    pub pos: [f32; 4],
    pub color: [f32; 4],
}

/// 16-byte per-particle ring metadata stored in the GPU trail buffer (`trail_update.wgsl`, `trails.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TrailMetaGpu {
    /// Next write slot index in `0..TRAIL_RING_SLOTS`.
    pub head: u32,
    /// Number of valid recorded positions in `0..=TRAIL_RING_SLOTS`.
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 32-byte uniform parameters for GPU trail history updates and rendering.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TrailUniformsGpu {
    /// `[particle_count, max_particles, trail_length (clamped 2..=128), use_jump_thresh (0/1)]`
    pub counts: [u32; 4],
    /// `[jump_thresh2, 0.0, 0.0, 0.0]`
    pub params: [f32; 4],
}

/// 32-byte dynamic GPU thermostat & reduction scratch state.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ThermoStateGpu {
    /// `[nose_hoover_xi, last_scale, last_target_v2, 0.0]`
    pub state: [f32; 4],
    /// `[metric_min, metric_max, 0, 0]` (reserved / debug)
    pub bounds: [f32; 4],
}

/// 112-byte uniform of the scene backdrop pass (`background.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BackgroundUniformsGpu {
    /// `[r, g, b, mode]` sRGB colour at the top; mode 0 = solid, 1 = two stops, 2 = three.
    pub top: [f32; 4],
    /// `[r, g, b, 0]` sRGB colour in the middle (three stops).
    pub mid: [f32; 4],
    /// `[r, g, b, 1]` sRGB colour at the bottom (the solid colour).
    pub bottom: [f32; 4],
    /// `[r, g, b, strength]` radial glow.
    pub glow: [f32; 4],
    /// `[aspect, glow_x, glow_y, glow_radius]` in uv units.
    pub params: [f32; 4],
    /// `[kind, strength, scale, seed]` of the procedural pattern.
    pub pattern: [f32; 4],
    /// `[r, g, b, 0]` pattern colour.
    pub pattern_color: [f32; 4],
}
