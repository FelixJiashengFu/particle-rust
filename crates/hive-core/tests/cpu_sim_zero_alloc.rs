#![allow(clippy::too_many_lines)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use hive_core::{parse_yaml_config, CpuSimulation};

struct CountingAlloc;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn assert_steady_state_zero_allocs(pool: &rayon::ThreadPool, label: &str, yaml: &str) {
    let cfg = parse_yaml_config(yaml).expect("valid config");
    // Both initialization and stepping use this pool. Otherwise construction can
    // start the global Rayon workers while this test is about to count allocations.
    let mut sim = pool.install(|| {
        let mut sim = CpuSimulation::new(&cfg, 42);
        sim.step(5);
        sim
    });

    pool.install(|| {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        ALLOC_BYTES.store(0, Ordering::SeqCst);
        COUNTING_ENABLED.store(true, Ordering::SeqCst);
        sim.step(10);
        COUNTING_ENABLED.store(false, Ordering::SeqCst);
    });

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "{label}: expected 0 heap allocations during steady-state step(), got {allocs} ({bytes} bytes)"
    );
}

#[test]
fn steady_state_steps_perform_zero_heap_allocations() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("rayon pool");

    // Visit every worker, then give the idle pool a chance to park. On macOS its
    // first park lazily allocates the worker's pthread mutex and condition variable.
    // Running warm-up steps continuously can leave some workers on that cold path.
    pool.broadcast(|_| {});
    std::thread::sleep(Duration::from_millis(50));

    // 1. Pairwise Morse above PARALLEL_GRID_THRESHOLD (parallel grid + parallel forces + write-back)
    let morse_parallel = r#"
simulation:
  count: 2500
  minGridSize: 10.0
  dT: 0.005
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 160, height: 160, depth: 160 }
particles:
  A: { color: "e2e8f0", radius: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 3.0, a: 1.0, re: 3.5 }
"#;
    assert_steady_state_zero_allocs(&pool, "morse_2d_parallel_2500", morse_parallel);

    // 2. Pairwise Morse below PARALLEL_GRID_THRESHOLD (serial grid fallback + buffer reuse)
    let morse_serial = r#"
simulation:
  count: 256
  minGridSize: 10.0
  dT: 0.005
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 60, height: 60, depth: 60 }
particles:
  A: { color: "e2e8f0", radius: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 3.0, a: 1.0, re: 3.5 }
"#;
    assert_steady_state_zero_allocs(&pool, "morse_2d_serial_256", morse_serial);

    // 3. Tersoff (requires_local_count() == true, parallel grid + in-place aux local counts)
    let tersoff_parallel = r#"
simulation:
  count: 2500
  minGridSize: 8.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 2.0
  targetVelocityStrength: 1.0
  size: { width: 180, height: 180, depth: 180 }
particles:
  Si: { color: "60a5fa", radius: 1.1, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si:
      A: 500.0
      B: 80.0
      lambda1: 2.8
      lambda2: 1.4
      beta: 0.35
      n: 2.0
      cutoffR: 3.0
      cutoffD: 0.25
"#;
    assert_steady_state_zero_allocs(&pool, "tersoff_2d_parallel_2500", tersoff_parallel);

    // 4. Stillinger-Weber 3D (three-body scratch buffers)
    let sw_3d = r#"
simulation:
  count: 128
  minGridSize: 6.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 24, height: 24, depth: 24 }
particles:
  Si: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.33333334
"#;
    assert_steady_state_zero_allocs(&pool, "stillinger_weber_3d_128", sw_3d);
}
