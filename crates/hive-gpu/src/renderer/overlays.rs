use glam::Vec3;

use crate::camera::Camera3D;
use crate::engine::GpuSimulation;
use crate::types::{BrushMode, LineVertexGpu, VisualOptions};

const INITIAL_LINE_VERTEX_CAP: usize = 16_384;

/// Owned dynamic vertex buffer for CPU-generated overlay lines (box, grid, brush ring).
pub(super) struct OverlayLineBuffer {
    vbuf: wgpu::Buffer,
    cap: usize,
    vertex_count: u32,
}

impl OverlayLineBuffer {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lines_vertex_buffer"),
            size: (INITIAL_LINE_VERTEX_CAP * std::mem::size_of::<LineVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            vbuf,
            cap: INITIAL_LINE_VERTEX_CAP,
            vertex_count: 0,
        }
    }

    /// Rebuilds overlay line vertices and uploads them to the GPU.
    /// Returns the number of bytes uploaded (`0` when no overlay lines are active).
    pub(super) fn rebuild(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &GpuSimulation,
        camera: &Camera3D,
        visual: &VisualOptions,
    ) -> usize {
        let mut verts: Vec<LineVertexGpu> = Vec::with_capacity(256);
        let cfg = sim.config();
        let is_3d = cfg.simulation.three_dimensions;
        let box_arr = cfg.simulation.size.as_array(is_3d);

        if visual.show_box {
            push_box_wireframe(&mut verts, box_arr, is_3d);
        }
        if visual.show_grid {
            let (cell_size, cells) = cfg.effective_grid();
            push_grid_lines(&mut verts, box_arr, cell_size, cells, is_3d);
        }
        if let Some(bp) = visual.brush_preview {
            if bp.active && bp.radius > 0.0 {
                push_brush_ring(&mut verts, bp.position, bp.radius, bp.mode, camera, is_3d);
            }
        }

        self.vertex_count = verts.len() as u32;
        if verts.is_empty() {
            return 0;
        }
        if verts.len() > self.cap {
            self.cap = verts.len().next_power_of_two();
            self.vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lines_vertex_buffer"),
                size: (self.cap * std::mem::size_of::<LineVertexGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let bytes = bytemuck::cast_slice(&verts);
        queue.write_buffer(&self.vbuf, 0, bytes);
        bytes.len()
    }

    pub(super) fn draw<'a>(
        &'a self,
        rpass: &mut wgpu::RenderPass<'a>,
        pipeline: &'a wgpu::RenderPipeline,
        bind_group: &'a wgpu::BindGroup,
    ) {
        if self.vertex_count > 0 {
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, bind_group, &[]);
            rpass.set_vertex_buffer(0, self.vbuf.slice(..));
            rpass.draw(0..self.vertex_count, 0..1);
        }
    }
}

fn push_line(verts: &mut Vec<LineVertexGpu>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    verts.push(LineVertexGpu {
        pos: [a[0], a[1], a[2], 1.0],
        color,
    });
    verts.push(LineVertexGpu {
        pos: [b[0], b[1], b[2], 1.0],
        color,
    });
}

fn push_box_wireframe(verts: &mut Vec<LineVertexGpu>, box_arr: [f32; 3], is_3d: bool) {
    let c = [0.35, 0.48, 0.66, 0.72];
    let w = box_arr[0];
    let h = box_arr[1];
    let d = if is_3d { box_arr[2] } else { 0.0 };

    if !is_3d {
        push_line(verts, [0.0, 0.0, 0.0], [w, 0.0, 0.0], c);
        push_line(verts, [w, 0.0, 0.0], [w, h, 0.0], c);
        push_line(verts, [w, h, 0.0], [0.0, h, 0.0], c);
        push_line(verts, [0.0, h, 0.0], [0.0, 0.0, 0.0], c);
        return;
    }

    let pts = [
        [0.0, 0.0, 0.0],
        [w, 0.0, 0.0],
        [w, h, 0.0],
        [0.0, h, 0.0],
        [0.0, 0.0, d],
        [w, 0.0, d],
        [w, h, d],
        [0.0, h, d],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in edges {
        push_line(verts, pts[i], pts[j], c);
    }
    let ax_len = w.min(h).min(d) * 0.14;
    push_line(
        verts,
        [0.0, 0.0, 0.0],
        [ax_len, 0.0, 0.0],
        [0.95, 0.35, 0.35, 0.9],
    );
    push_line(
        verts,
        [0.0, 0.0, 0.0],
        [0.0, ax_len, 0.0],
        [0.35, 0.90, 0.45, 0.9],
    );
    push_line(
        verts,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, ax_len],
        [0.35, 0.65, 0.98, 0.9],
    );
}

fn push_grid_lines(
    verts: &mut Vec<LineVertexGpu>,
    box_arr: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
) {
    let c = [0.24, 0.32, 0.44, 0.28];
    let w = box_arr[0];
    let h = box_arr[1];
    let step_x = (cells[0].div_ceil(40)).max(1);
    let step_y = (cells[1].div_ceil(40)).max(1);

    for ix in (step_x..cells[0]).step_by(step_x as usize) {
        let x = (ix as f32 * cell_size[0]).min(w);
        push_line(verts, [x, 0.0, 0.0], [x, h, 0.0], c);
    }
    for iy in (step_y..cells[1]).step_by(step_y as usize) {
        let y = (iy as f32 * cell_size[1]).min(h);
        push_line(verts, [0.0, y, 0.0], [w, y, 0.0], c);
    }
    if is_3d {
        let d = box_arr[2];
        let step_z = (cells[2].div_ceil(24)).max(1);
        for iz in (step_z..cells[2]).step_by(step_z as usize) {
            let z = (iz as f32 * cell_size[2]).min(d);
            push_line(verts, [0.0, 0.0, z], [w, 0.0, z], c);
            push_line(verts, [0.0, 0.0, z], [0.0, h, z], c);
        }
    }
}

fn push_brush_ring(
    verts: &mut Vec<LineVertexGpu>,
    center: [f32; 3],
    radius: f32,
    mode: BrushMode,
    camera: &Camera3D,
    is_3d: bool,
) {
    let col = match mode {
        BrushMode::Attract => [0.22, 0.90, 0.72, 0.90],
        BrushMode::Repel => [0.98, 0.38, 0.38, 0.90],
        BrushMode::Vortex => [0.75, 0.45, 0.98, 0.90],
        BrushMode::Heat => [0.98, 0.68, 0.20, 0.90],
        BrushMode::Freeze => [0.35, 0.82, 1.00, 0.90],
        BrushMode::Off => [0.70, 0.75, 0.85, 0.55],
    };
    let (ax_u, ax_v) = if is_3d {
        let (_, r, u, _) = camera.basis();
        (r, u)
    } else {
        (Vec3::X, Vec3::Y)
    };
    let c = Vec3::from_array(center);
    let segs = 48;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let p0 = c + (ax_u * a0.cos() + ax_v * a0.sin()) * radius;
        let p1 = c + (ax_u * a1.cos() + ax_v * a1.sin()) * radius;
        push_line(verts, p0.to_array(), p1.to_array(), col);
    }
}
