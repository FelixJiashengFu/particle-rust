//! Verifies the 3-level GPU Blelloch exclusive prefix sum against a CPU reference scan.
//! Needs a GPU adapter (or Mesa lavapipe).

#![allow(clippy::too_many_lines)]

use hive_gpu::prefix_sum::PrefixSumPipeline;
use pollster::block_on;
use wgpu::util::DeviceExt;

fn run_gpu_scan(input: &[u32]) -> Vec<u32> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = hive_gpu::engine::request_headless_adapter(&instance)
        .expect("GPU or software fallback adapter required");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("prefix_sum_test_dev"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("GPU device required");

    let n = input.len() as u32;
    let mut pipeline = PrefixSumPipeline::new(&device, n.max(1)).expect("valid prefix sum");

    let src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ps_src"),
        contents: bytemuck::cast_slice(input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ps_dst"),
        size: (input.len() as u64) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ps_readback"),
        size: (input.len() as u64) * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let dispatch = pipeline
        .prepare_bind_groups(&device, &queue, &src, &dst, n)
        .expect("prepare prefix sum");
    let mut encoder = device.create_command_encoder(&Default::default());
    pipeline
        .encode(&mut encoder, &dispatch)
        .expect("encode prefix sum");
    encoder.copy_buffer_to_buffer(&dst, 0, &readback, 0, (input.len() as u64) * 4);
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap();
    let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    readback.unmap();
    out
}

#[test]
fn gpu_prefix_sum_matches_cpu_scan() {
    for &size in &[1usize, 63, 256, 4097, 65536, 262144] {
        let input: Vec<u32> = (0..size).map(|i| ((i * 17 + 3) % 13) as u32).collect();
        let mut expected = Vec::with_capacity(size);
        let mut acc = 0u32;
        for &x in &input {
            expected.push(acc);
            acc += x;
        }
        let got = run_gpu_scan(&input);
        assert_eq!(got, expected, "mismatch for size={size}");
    }
}

#[test]
fn headless_adapter_request_succeeds_with_fallback() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = hive_gpu::engine::request_headless_adapter(&instance)
        .expect("GPU or software fallback adapter should be available");
    assert!(
        !adapter.get_info().name.is_empty(),
        "adapter name should be non-empty"
    );
}
