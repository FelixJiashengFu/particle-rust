use std::time::{Duration, Instant};

use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu};
use pollster::block_on;

use super::ring::AsyncReadbackRing;
use super::sync_staging::map_staging_batch;
use super::{
    map_buffer_read_sync, SnapshotReadbackRequest, SnapshotReadbackRing, READBACK_RING_SLOTS,
};

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = crate::engine::request_headless_adapter(&instance).ok()?;
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("readback_test_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .ok()
}

fn create_snapshot_sources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    particle_count: usize,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let p_bytes = (particle_count.max(1) * std::mem::size_of::<ParticleGpu>()) as u64;
    let a_bytes = (particle_count.max(1) * std::mem::size_of::<AuxParticleGpu>()) as u64;
    let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
    let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;

    let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_particles_src"),
        size: p_bytes,
        usage,
        mapped_at_creation: false,
    });
    let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_aux_src"),
        size: a_bytes,
        usage,
        mapped_at_creation: false,
    });
    let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_stats_src"),
        size: s_bytes,
        usage,
        mapped_at_creation: false,
    });

    let particles = vec![ParticleGpu::default(); particle_count.max(1)];
    let aux = vec![AuxParticleGpu::default(); particle_count.max(1)];
    let stats = GpuStatsOut::default();
    queue.write_buffer(&particles_buf, 0, bytemuck::cast_slice(&particles));
    queue.write_buffer(&aux_buf, 0, bytemuck::cast_slice(&aux));
    queue.write_buffer(&stats_buf, 0, bytemuck::bytes_of(&stats));

    (particles_buf, aux_buf, stats_buf)
}

#[test]
fn a_panic_of_wgpu_during_a_wait_becomes_an_error() {
    let err = super::without_panic(|| -> Result<(), wgpu::PollError> { panic!("device lost") })
        .expect_err("the panic must not get through");
    assert!(err.to_string().contains("device was lost"), "{err:#}");
    let timeout = super::without_panic(|| Err::<(), _>(wgpu::PollError::Timeout));
    assert!(timeout.is_err());
    assert_eq!(
        super::without_panic(|| Ok::<_, wgpu::PollError>(3)).unwrap(),
        3
    );
}

#[test]
fn map_buffer_read_sync_propagates_mapping_and_callback_errors() {
    let Some((device, _queue)) = headless_device() else {
        eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
        return;
    };

    // A callback error propagates and the buffer is still unmapped cleanly.
    let readable = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_readable"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cb_err = map_buffer_read_sync(
        &device,
        &readable,
        "cb_fail",
        |_bytes| -> anyhow::Result<()> { anyhow::bail!("simulated parse error") },
    )
    .expect_err("callback error should propagate");
    assert!(cb_err.to_string().contains("simulated parse error"));

    // Mapping again succeeds, so the failed callback left the buffer unmapped.
    let len = map_buffer_read_sync(&device, &readable, "cb_retry", |bytes| Ok(bytes.len()))
        .expect("buffer should be unmapped and re-mappable");
    assert_eq!(len, 16);

    // Mapping a buffer without MAP_READ returns an error with context instead of panicking.
    let non_mappable = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_non_mappable"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let map_err = map_buffer_read_sync(&device, &non_mappable, "bad_map", |b| Ok(b.len()))
        .expect_err("mapping non-MAP_READ buffer should fail");
    let _ = block_on(scope.pop());
    assert!(
        map_err.to_string().contains("bad_map"),
        "error should include label context: {map_err:#}"
    );

    // Partial batch map failure still unmaps every buffer that succeeded.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let batch_err = map_staging_batch(
        &device,
        None,
        [(&readable, 16, "ok"), (&non_mappable, 16, "bad_batch")],
        |_| Ok(()),
    )
    .expect_err("batch with non-MAP_READ buffer should fail");
    let _ = block_on(scope.pop());
    assert!(batch_err.to_string().contains("bad_batch"));
    assert_eq!(
        map_buffer_read_sync(&device, &readable, "retry_after_batch", |b| Ok(b.len())).unwrap(),
        16
    );
}

#[test]
fn snapshot_ring_empty_request_skips_allocation_and_discards_stale_generation() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
        return;
    };

    let (particles_src, aux_src, stats_src) = create_snapshot_sources(&device, &queue, 1);
    let mut ring = SnapshotReadbackRing::new();

    let req = SnapshotReadbackRequest {
        particles_src: &particles_src,
        aux_src: &aux_src,
        stats_src: &stats_src,
        counter_src: &stats_src,
        steps_submitted: 3,
        particle_cap: 64,
        particle_count: 0,
        generation: 7,
        step: 42,
        sim_time: 1.25,
        box_size: hive_core::BoxSize::default(),
    };
    assert!(ring.request(&device, &queue, req));
    assert!(ring.has_inflight());
    assert_eq!(ring.slot_count(), 0);
    assert_eq!(ring.allocated_cap(), 0);

    // Matching generation returns the empty snapshot and clears inflight state.
    let (snap, steps) = ring
        .poll(&device, 7)
        .expect("matching generation should yield empty snapshot");
    assert_eq!(steps.done, steps.submitted, "nothing had to be done");
    assert_eq!(snap.buffer_generation, 7);
    assert_eq!(snap.step, 42);
    assert_eq!(snap.sim_time, 1.25);
    assert!(snap.particles.is_empty());
    assert!(snap.aux.is_empty());
    assert!(!ring.has_inflight());

    // Stale generation discards pending_empty cleanly.
    assert!(ring.request(&device, &queue, req));
    assert!(ring.has_inflight());
    assert!(ring.poll(&device, 8).is_none());
    assert!(!ring.has_inflight());
}

#[test]
fn snapshot_ring_saturation_reuse_and_stale_generation_discard() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
        return;
    };

    let (particles_src, aux_src, stats_src) = create_snapshot_sources(&device, &queue, 4);
    let mut ring = SnapshotReadbackRing::new();
    let make_req = |generation: u64, step: u64| SnapshotReadbackRequest {
        particles_src: &particles_src,
        aux_src: &aux_src,
        stats_src: &stats_src,
        counter_src: &stats_src,
        steps_submitted: 3,
        particle_cap: 64,
        particle_count: 4,
        generation,
        step,
        sim_time: step as f64 * 0.1,
        box_size: hive_core::BoxSize::default(),
    };

    // Fill all ring slots; an extra request while saturated must return false.
    for i in 0..READBACK_RING_SLOTS {
        assert!(ring.request(&device, &queue, make_req(1, (i + 1) as u64)));
    }
    assert!(ring.has_inflight());
    assert_eq!(ring.slot_count(), READBACK_RING_SLOTS);
    assert!(
        !ring.request(&device, &queue, make_req(1, 99)),
        "ring should refuse requests once all slots are busy"
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut latest = None;
    while ring.has_inflight() {
        if let Some(snap) = ring.poll(&device, 1) {
            latest = Some(snap);
        }
        assert!(
            Instant::now() < deadline,
            "timed out draining snapshot ring"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let (latest, steps) = latest.expect("polling saturated ring should yield a snapshot");
    assert_eq!((steps.done, steps.submitted), (0, 3));
    assert_eq!(latest.step, READBACK_RING_SLOTS as u64);
    assert_eq!(latest.particles.len(), 4);
    assert_eq!(latest.aux.len(), 4);

    // Stale generation readback must be discarded while still unmapping and recycling the slot.
    assert!(ring.request(&device, &queue, make_req(1, 50)));
    assert!(ring.has_inflight());
    while ring.has_inflight() {
        assert!(
            ring.poll(&device, 2).is_none(),
            "stale generation readback must be discarded"
        );
        assert!(Instant::now() < deadline, "timed out draining stale slot");
        std::thread::sleep(Duration::from_millis(1));
    }

    // Slot was unmapped and recycled, so a fresh request succeeds.
    assert!(ring.request(&device, &queue, make_req(1, 51)));
    let mut recovered = None;
    while ring.has_inflight() {
        if let Some(snap) = ring.poll(&device, 1) {
            recovered = Some(snap);
        }
        assert!(Instant::now() < deadline, "timed out polling recycled slot");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(recovered.expect("recycled slot should complete").0.step, 51);
}

#[test]
fn async_ring_partial_map_failed_unmaps_only_ready_buffers_and_recycles_slot() {
    let Some((device, _queue)) = headless_device() else {
        eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
        return;
    };

    let mut ring: AsyncReadbackRing<3, usize> = AsyncReadbackRing::new();
    ring.ensure_allocated(1, false, |idx| {
        let readable = |name: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{name}_{idx}")),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let non_mappable = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("bad_buf_{idx}")),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        [readable("ok_a"), non_mappable, readable("ok_c")]
    });

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let submitted = ring.submit_into_idle_slot(1, 10, 0.5, 1, [16, 16, 16], |_| {});
    assert!(submitted);
    assert!(ring.has_inflight());

    let deadline = Instant::now() + Duration::from_secs(5);
    while ring.has_inflight() {
        let decoded: Option<()> = ring.poll(&device, 1, "test", |_, _, _, _, _| {
            panic!("decode must not be called when any buffer fails to map");
        });
        assert!(decoded.is_none());
        assert!(
            Instant::now() < deadline,
            "timed out waiting for partial MAP_FAILED slot to recycle"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let _ = block_on(scope.pop());

    // Buffers 0 and 2 reached MAP_READY and must have been unmapped cleanly so they can be
    // mapped again, whereas buffer 1 (MAP_FAILED) was never unmapped.
    let slot0 = &ring.slots[0];
    let len0 = map_buffer_read_sync(&device, &slot0.buffers[0], "retry_0", |b| Ok(b.len()))
        .expect("ready buffer 0 should have been unmapped after partial MAP_FAILED");
    let len2 = map_buffer_read_sync(&device, &slot0.buffers[2], "retry_2", |b| Ok(b.len()))
        .expect("ready buffer 2 should have been unmapped after partial MAP_FAILED");
    assert_eq!(len0, 16);
    assert_eq!(len2, 16);
}
