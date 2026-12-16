#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

#[test]
fn periodic_wrapping_and_unwrapped_msd_continuity() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 20.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.0, 10.0, 0.0], [5.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // Moves +5.0 total in X -> crosses x=20 boundary!
    let snap = gpu.readback_snapshot().expect("wrapped snapshot");
    assert_eq!(snap.len(), 1);
    assert!(
        snap.positions[0][0] >= 0.0 && snap.positions[0][0] < 20.0,
        "wrapped x={}",
        snap.positions[0][0]
    );
    assert!(
        (snap.positions[0][0] - 4.0).abs() < 1e-3,
        "expected wrapped x~4.0, got {}",
        snap.positions[0][0]
    );
    assert!(
        (snap.unwrapped_positions[0][0] - 24.0).abs() < 1e-3,
        "expected unwrapped x~24.0, got {}",
        snap.unwrapped_positions[0][0]
    );
}

#[test]
fn reflect_boundary_unwrapped_positions_match_positions_and_cpu() {
    let single_yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 20.0
  threeDimensions: false
  boundary: reflect
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(single_yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.1, 10.0, 0.0], [5.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // Travels +5.0 -> overshoots and reflects off x=20 wall to x=15.9
    let snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(snap.len(), 1);
    assert!(
        (snap.positions[0][0] - 15.9).abs() < 1e-3,
        "expected reflected x~15.9, got {}",
        snap.positions[0][0]
    );
    assert!(
        snap.velocities[0][0] < 0.0,
        "expected reflected vx < 0, got {}",
        snap.velocities[0][0]
    );
    for d in 0..3 {
        assert!(
            (snap.unwrapped_positions[0][d] - snap.positions[0][d]).abs() < 1e-5,
            "Reflect unwrapped[{d}]={} != pos[{d}]={}",
            snap.unwrapped_positions[0][d],
            snap.positions[0][d]
        );
    }
    assert_eq!(snap.unwrapped_positions[0][2], 0.0);

    // Multi-particle Reflect CPU-GPU parity with wall collisions
    let parity_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.02
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: reflect
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 6.0
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.8, distribution: 1 }
interactions:
  gravity:
    A: { fx: 15.0, fy: -10.0, fz: 0.0 }
"#;
    let pcfg = parse_yaml_config(parity_yaml).unwrap();
    let mut cpu = CpuSimulation::new(&pcfg, 42);
    let mut gpu = GpuSimulation::new_headless(&pcfg, 42).unwrap();
    cpu.step(60);
    gpu.step(60);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(cpu_snap.len(), gpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        for d in 0..3 {
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - gpu_snap.positions[g_idx][d]).abs()
                    < 1e-5,
                "GPU Reflect unwrapped != pos at orig_id {oid} axis {d}: unwrapped={} pos={}",
                gpu_snap.unwrapped_positions[g_idx][d],
                gpu_snap.positions[g_idx][d]
            );
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - cpu_snap.unwrapped_positions[c_idx][d])
                    .abs()
                    < 5e-3,
                "Reflect unwrapped CPU-GPU mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_snap.unwrapped_positions[c_idx][d],
                gpu_snap.unwrapped_positions[g_idx][d]
            );
        }
        assert_eq!(gpu_snap.unwrapped_positions[g_idx][2], 0.0);
    }
}

#[test]
fn soft_wall_boundary_unwrapped_positions_match_positions_and_cpu() {
    let single_yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 25.0
  threeDimensions: false
  boundary: softWall
  wallSigma: 0.5
  wallEpsilon: 0.0
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(single_yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.0, 10.0, 0.0], [10.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // High velocity drives particle past x=20 -> clamped at box bound
    let snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(snap.len(), 1);
    assert!(
        snap.positions[0][0] >= 19.99 && snap.positions[0][0] < 20.0,
        "expected clamped x near 20.0, got {}",
        snap.positions[0][0]
    );
    for d in 0..3 {
        assert!(
            (snap.unwrapped_positions[0][d] - snap.positions[0][d]).abs() < 1e-5,
            "SoftWall unwrapped[{d}]={} != pos[{d}]={}",
            snap.unwrapped_positions[0][d],
            snap.positions[0][d]
        );
    }
    assert_eq!(snap.unwrapped_positions[0][2], 0.0);

    // Multi-particle SoftWall CPU-GPU parity with high velocity pushing into clamping bounds
    let parity_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.02
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: softWall
  wallSigma: 0.5
  wallEpsilon: 0.0
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 4.0
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.8, distribution: 1 }
interactions:
  gravity:
    A: { fx: 30.0, fy: 0.0, fz: 0.0 }
"#;
    let pcfg = parse_yaml_config(parity_yaml).unwrap();
    let mut cpu = CpuSimulation::new(&pcfg, 99);
    let mut gpu = GpuSimulation::new_headless(&pcfg, 99).unwrap();
    cpu.step(50);
    gpu.step(50);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(cpu_snap.len(), gpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        for d in 0..3 {
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - gpu_snap.positions[g_idx][d]).abs()
                    < 1e-5,
                "GPU SoftWall unwrapped != pos at orig_id {oid} axis {d}: unwrapped={} pos={}",
                gpu_snap.unwrapped_positions[g_idx][d],
                gpu_snap.positions[g_idx][d]
            );
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - cpu_snap.unwrapped_positions[c_idx][d])
                    .abs()
                    < 5e-3,
                "SoftWall unwrapped CPU-GPU mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_snap.unwrapped_positions[c_idx][d],
                gpu_snap.unwrapped_positions[g_idx][d]
            );
        }
        assert_eq!(gpu_snap.unwrapped_positions[g_idx][2], 0.0);
    }
}

#[test]
fn cpu_gpu_cell_binning_parity_non_cubic_periodic_boxes() {
    use hive_core::{AuxParticleGpu, ParticleGpu, SimUniformsGpu, SimulationConfig};
    use wgpu::util::DeviceExt;

    // Borrow headless device/queue from a minimal GpuSimulation
    let base_cfg = SimulationConfig::default();
    let gpu = GpuSimulation::new_headless(&base_cfg, 1).expect("GPU headless init");
    let device = gpu.device().clone();
    let queue = gpu.queue().clone();

    let shader_src = hive_gpu::shaders::SPATIAL_HASH;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("spatial_hash_parity_test"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("spatial_hash_parity_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("spatial_hash_parity_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipe_zero = make_pipe("zero_cells");
    let pipe_count = make_pipe("count_cells");
    let pipe_scatter = make_pipe("scatter_particles");

    let cases: &[([f32; 3], f32, bool)] = &[
        ([160.0, 113.0, 1.0], 12.0, false),
        ([24.0, 29.0, 33.0], 4.5, true),
        ([37.3, 19.7, 51.1], 6.4, true),
    ];

    for &(dims, min_grid, is_3d) in cases {
        let mut cfg = SimulationConfig::default();
        cfg.simulation.three_dimensions = is_3d;
        cfg.simulation.boundary = BoundaryMode::Periodic;
        cfg.simulation.size.width = dims[0];
        cfg.simulation.size.height = dims[1];
        cfg.simulation.size.depth = dims[2];
        cfg.simulation.min_grid_size = min_grid;

        let (cell_size, cells) = cfg.effective_grid();
        let total_cells = (cells[0] * cells[1] * cells[2]) as usize;

        let axis_samples = |len: f32, cw: f32, n: u32| -> Vec<f32> {
            let mut v = vec![
                -len,
                2.0 * len,
                -1e-3,
                -1e-7,
                0.0,
                1e-4,
                cw - 1e-3,
                cw + 1e-3,
                len - cw - 1e-3,
                len - cw + 1e-3,
                len - 1e-3,
                len - 1e-5,
                len,
                len + 1e-3,
            ];
            if n >= 2 {
                v.push((n - 1) as f32 * cw - 5e-4);
                v.push((n - 1) as f32 * cw + 5e-4);
            }
            v
        };
        let xs = axis_samples(dims[0], cell_size[0], cells[0]);
        let ys = axis_samples(dims[1], cell_size[1], cells[1]);
        let zs = if is_3d {
            axis_samples(dims[2], cell_size[2], cells[2])
        } else {
            vec![0.0]
        };

        let mut test_coords = Vec::new();
        for (ix, &x) in xs.iter().enumerate() {
            for (iy, &y) in ys.iter().enumerate() {
                let z = zs[(ix + iy) % zs.len()];
                test_coords.push([x, y, z]);
            }
        }
        if is_3d {
            for &z in &zs {
                test_coords.push([xs[0], ys[0], z]);
                test_coords.push([dims[0] - 1e-3, dims[1] - 1e-3, z]);
            }
        }

        cfg.simulation.count = test_coords.len() as u32;
        let uniforms: SimUniformsGpu = cfg.to_gpu_uniforms(0, 0);
        let n_particles = test_coords.len();
        let particles_src: Vec<ParticleGpu> = test_coords
            .iter()
            .enumerate()
            .map(|(i, &p)| ParticleGpu {
                pos_radius: [p[0], p[1], p[2], 1.0],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                force_pot: [0.0; 4],
                meta: [0, i as u32, u32::MAX, 0],
            })
            .collect();
        let aux_src = vec![AuxParticleGpu::default(); n_particles];

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let p_src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&particles_src),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let a_src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&aux_src),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cell_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cell_cursor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let p_dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<AuxParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: p_src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a_src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cell_cursor_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: p_dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: a_dst_buf.as_entire_binding(),
                },
            ],
        });

        let counts_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 1) zero_cells + count_cells
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&pipe_zero);
            pass.dispatch_workgroups((total_cells as u32).div_ceil(64), 1, 1);
            pass.set_pipeline(&pipe_count);
            pass.dispatch_workgroups((n_particles as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(
            &cell_counts_buf,
            0,
            &counts_read,
            0,
            (total_cells * 4) as u64,
        );
        queue.submit(Some(enc.finish()));
        let slice = counts_read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let counts: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        counts_read.unmap();

        let mut offsets = vec![0u32; total_cells];
        let mut running = 0u32;
        for c in 0..total_cells {
            offsets[c] = running;
            running += counts[c];
        }
        assert_eq!(running as usize, n_particles);
        queue.write_buffer(&cell_offsets_buf, 0, bytemuck::cast_slice(&offsets));

        // 2) scatter_particles
        let p_dst_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc2 = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc2.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&pipe_scatter);
            pass.dispatch_workgroups((n_particles as u32).div_ceil(64), 1, 1);
        }
        enc2.copy_buffer_to_buffer(
            &p_dst_buf,
            0,
            &p_dst_read,
            0,
            (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
        );
        queue.submit(Some(enc2.finish()));
        let p_slice = p_dst_read.slice(..);
        let (tx2, rx2) = std::sync::mpsc::channel();
        p_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx2.recv().unwrap().unwrap();
        let scattered: Vec<ParticleGpu> =
            bytemuck::cast_slice(&p_slice.get_mapped_range().unwrap()).to_vec();
        p_dst_read.unmap();

        let mut gpu_cell_of = vec![usize::MAX; n_particles];
        for c in 0..total_cells {
            let start = offsets[c] as usize;
            let end = start + counts[c] as usize;
            for p in &scattered[start..end] {
                gpu_cell_of[p.meta[1] as usize] = c;
            }
        }

        for (i, &pos) in test_coords.iter().enumerate() {
            let cpu_cid = cfg.cell_index_for_pos(pos);
            let gpu_cid = gpu_cell_of[i];
            assert_eq!(
                cpu_cid, gpu_cid,
                "CPU/GPU cell binning mismatch for box={dims:?} is_3d={is_3d} pos={pos:?}: cpu={cpu_cid} gpu={gpu_cid}"
            );
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_non_divisible_periodic_2d_and_3d() {
    // Non-divisible 2D Morse periodic box (matches 01_morse_liquids geometry 160x160 / minGridSize=12.0)
    let morse_2d_yaml = r#"
simulation:
  count: 96
  minGridSize: 12.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.8
  size: { width: 160, height: 160, depth: 160 }
particles:
  A: { color: "38bdf8", radius: 1.35, distribution: 1 }
interactions:
  morse:
    A-A: { De: 1.5, a: 0.5, re: 3.5 }
"#;
    compare_gpu_vs_cpu_parity(morse_2d_yaml, 25, 101, 5e-3, 5e-3);

    // Non-divisible 3D Stillinger-Weber periodic box (matches 06_stillinger_weber_3d geometry 24^3 / minGridSize=4.5)
    let sw_3d_yaml = r#"
simulation:
  count: 48
  minGridSize: 4.5
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 15000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 24, height: 29, depth: 33 }
particles:
  Si: { color: "f59e0b", radius: 0.9, distribution: 1 }
interactions:
  stillinger_weber:
    Si-Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.3333333
"#;
    compare_gpu_vs_cpu_parity(sw_3d_yaml, 20, 202, 5e-3, 5e-3);
}

#[test]
fn reflect_folds_multiple_wall_crossings_on_both_backends() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 0
  dT: 0.5
  boundary: reflect
  maxVelocity: 100
  integrator: velocityVerlet
  thermostat: none
  size: { width: 10, height: 10 }
particles:
  A: { color: "ffffff", radius: 1, mass: 1, distribution: 1 }
"#,
        )
        .unwrap(),
    )
    .unwrap();

    // Initial position, velocity, reflected position, and reflected velocity.
    let cases = [
        (3.0, 4.0, 5.0, 4.0),
        (9.0, 6.0, 8.0, -6.0),
        (1.0, -6.0, 2.0, 6.0),
        (3.0, 92.0, 9.0, 92.0),
        (2.0, -62.0, 9.0, 62.0),
        (3.0, -68.0, 9.0, -68.0),
        (2.0, -84.0, 1e-5, 84.0),
        (2.0, 96.0, 10.0 - 1e-5, -96.0),
    ];
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (id, &(x, vx, _, _)) in cases.iter().enumerate() {
        gpu.spawn_particle(0, [x, 5.0, 0.0], [vx, 0.0, 0.0]);
        particles.push(ParticleGpu {
            pos_radius: [x, 5.0, 0.0, 1.0],
            vel_inv_mass: [vx, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [0, id as u32, u32::MAX, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, 5.0, 0.0, 0.0],
        });
    }
    let mut cpu = CpuSimulation::from_particles(&cfg, particles, aux, 1);
    cpu.step(1);
    gpu.step(1);
    for snap in [cpu.snapshot(), gpu.readback_snapshot().unwrap()] {
        assert_eq!(snap.len(), cases.len());
        for (i, &id) in snap.orig_ids.iter().enumerate() {
            let (_, _, expected_x, expected_vx) = cases[id as usize];
            assert!(
                (snap.positions[i][0] - expected_x).abs() < 1e-6,
                "position for {id}"
            );
            assert_eq!(snap.velocities[i][0], expected_vx, "velocity for {id}");
            assert_eq!(snap.unwrapped_positions[i], snap.positions[i]);
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_soft_wall_corner_clamping_2d_and_3d() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    for is_3d in [false, true] {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(&format!(
                r#"
simulation:
  count: 0
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 50.0
  maxForce: 40.0
  threeDimensions: {is_3d}
  boundary: softWall
  wallSigma: 2.5
  wallEpsilon: 2.0
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 12, height: 12, depth: 12 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }}
"#
            ))
            .unwrap(),
        )
        .unwrap();

        let coords: Vec<[f32; 3]> = if is_3d {
            vec![
                [0.02, 0.02, 0.02],
                [11.98, 0.03, 11.97],
                [0.15, 11.85, 6.0],
                [6.0, 6.0, 6.0],
            ]
        } else {
            vec![
                [0.02, 0.02, 0.0],
                [11.98, 0.03, 0.0],
                [0.15, 11.85, 0.0],
                [6.0, 6.0, 0.0],
            ]
        };

        let mut gpu = GpuSimulation::new_headless(&cfg, 5).unwrap();
        let mut particles = Vec::new();
        let mut aux = Vec::new();
        for (id, &pos) in coords.iter().enumerate() {
            gpu.spawn_particle(0, pos, [0.0, 0.0, 0.0]);
            particles.push(ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 1.0],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                force_pot: [0.0; 4],
                meta: [0, id as u32, u32::MAX, 0],
            });
            aux.push(AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            });
        }
        let mut cpu = CpuSimulation::from_particles(&cfg, particles, aux, 5);

        // Step 1 computes forces on both backends and integrates once.
        cpu.step(1);
        gpu.step(1);

        let cpu_snap = cpu.snapshot();
        let gpu_snap = gpu.readback_snapshot().unwrap();
        let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
        for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
            cpu_by_orig[oid as usize] = idx;
        }
        for g_idx in 0..gpu_snap.len() {
            let oid = gpu_snap.orig_ids[g_idx] as usize;
            let c_idx = cpu_by_orig[oid];
            for d in 0..3 {
                let df = (cpu_snap.forces[c_idx][d] - gpu_snap.forces[g_idx][d]).abs();
                assert!(
                    df < 1e-3,
                    "is_3d={is_3d} orig_id={oid} axis={d} force mismatch: cpu={} gpu={}",
                    cpu_snap.forces[c_idx][d],
                    gpu_snap.forces[g_idx][d]
                );
                let dp = (cpu_snap.positions[c_idx][d] - gpu_snap.positions[g_idx][d]).abs();
                assert!(
                    dp < 1e-4,
                    "is_3d={is_3d} orig_id={oid} axis={d} pos mismatch: cpu={} gpu={}",
                    cpu_snap.positions[c_idx][d],
                    gpu_snap.positions[g_idx][d]
                );
            }
        }
    }
}
