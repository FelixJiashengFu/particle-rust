// Counts the steps that the GPU carried out; see engine/health.rs.

struct Progress {
    steps: atomic<u32>,
    // Copied from the particles before this pass, which therefore waits for the last one that
    // wrote them.
    after: u32,
};

@group(0) @binding(0) var<storage, read_write> progress: Progress;

// One workgroup for each step.
@compute @workgroup_size(1, 1, 1)
fn count_steps() {
    atomicAdd(&progress.steps, 1u);
}
