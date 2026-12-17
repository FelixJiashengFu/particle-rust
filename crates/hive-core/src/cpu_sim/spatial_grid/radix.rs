use rayon::prelude::*;

use crate::config::MAX_GRID_CELLS;

/// Wrapper for a raw mutable pointer into a pre-allocated slice that is written at
/// strictly disjoint indices across Rayon worker threads.
#[derive(Copy, Clone)]
struct SendPtr<T> {
    ptr: *mut T,
    #[cfg(debug_assertions)]
    len: usize,
}

// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline]
    fn from_mut_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            #[cfg(debug_assertions)]
            len: slice.len(),
        }
    }

    /// # Safety
    /// Caller must ensure `idx < len` and no other thread concurrently reads or writes `idx`.
    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        #[cfg(debug_assertions)]
        debug_assert!(
            idx < self.len,
            "SendPtr::write out of bounds: {idx} >= {}",
            self.len
        );
        // SAFETY: Disjointness and bounds are guaranteed by caller.
        unsafe {
            self.ptr.add(idx).write(val);
        }
    }
}

/// Number of bits sorted per LSD radix pass. Two 9-bit passes cover up to `2^18 = 262,144` cells.
pub(super) const RADIX_BITS: u32 = 9;
pub(super) const RADIX_BUCKETS: usize = 1 << RADIX_BITS;
pub(super) const RADIX_MASK: usize = RADIX_BUCKETS - 1;

const _: () = assert!((MAX_GRID_CELLS as usize) <= RADIX_BUCKETS * RADIX_BUCKETS);

/// Exclusive prefix sum over per-chunk 512-bucket histograms in `(bucket, chunk)` order.
/// Preserves chunk order and intra-chunk particle order for a stable radix pass.
pub(super) fn prefix_sum_radix_hist(radix_hist: &mut [u32], actual_chunks: usize) {
    debug_assert_eq!(radix_hist.len(), actual_chunks * RADIX_BUCKETS);
    let mut offset = 0u32;
    for bucket in 0..RADIX_BUCKETS {
        for chunk in 0..actual_chunks {
            let idx = chunk * RADIX_BUCKETS + bucket;
            let cnt = radix_hist[idx];
            radix_hist[idx] = offset;
            offset += cnt;
        }
    }
}

/// Scatters packed `(cid << 32) | orig_idx` entries from `src` to `dst` using the
/// 9-bit digit at bit offset `shift` and the exclusive offsets in `radix_hist`.
pub(super) fn scatter_radix_pass(
    src: &[u64],
    dst: &mut [u64],
    radix_hist: &mut [u32],
    chunk_size: usize,
    shift: u32,
) {
    debug_assert_eq!(src.len(), dst.len());
    let dst_ptr = SendPtr::from_mut_slice(dst);
    src.par_chunks(chunk_size)
        .zip(radix_hist.par_chunks_mut(RADIX_BUCKETS))
        .for_each(|(src_chunk, offsets)| {
            for &entry in src_chunk {
                let bucket = ((entry >> shift) as usize) & RADIX_MASK;
                let dst_idx = offsets[bucket] as usize;
                offsets[bucket] += 1;
                // SAFETY: `prefix_sum_radix_hist` assigns each (chunk, bucket) a strictly
                // disjoint range in `0..src.len()` whose length equals the exact count of
                // elements with `bucket` in this chunk.
                unsafe {
                    dst_ptr.write(dst_idx, entry);
                }
            }
        });
}

/// Populates `cell_starts` and `cell_ends` in one parallel pass over sorted cell boundaries,
/// matching `rebuild_serial` identically (including leading, gap, and trailing empty cells).
pub(super) fn build_cell_bounds_parallel(
    sorted: &[u64],
    cell_starts: &mut [u32],
    cell_ends: &mut [u32],
    total_cells: usize,
) {
    let n = sorted.len();
    debug_assert!(n > 0);
    debug_assert_eq!(cell_starts.len(), total_cells);
    debug_assert_eq!(cell_ends.len(), total_cells);

    let starts_ptr = SendPtr::from_mut_slice(cell_starts);
    let ends_ptr = SendPtr::from_mut_slice(cell_ends);

    // SAFETY: `sorted` is monotonically non-decreasing in cell ID (`entry >> 32`).
    // Every cell `c in 0..total_cells` has its `cell_starts[c]` and `cell_ends[c]` written
    // by a strictly disjoint iteration index `i in 0..n`:
    // - `i == 0` writes leading empty cells `0..first_cid` and `cell_starts[first_cid]`.
    // - Each boundary `i > 0` with `prev_cid < cid` writes `cell_ends[prev_cid]`,
    //   gap empty cells `(prev_cid + 1)..cid`, and `cell_starts[cid]`.
    // - `i == n - 1` writes `cell_ends[last_cid]` and trailing empty cells `(last_cid + 1)..total_cells`.
    // When `n == 1`, `i == 0` and `i + 1 == n` execute sequentially on the same thread.
    (0..n).into_par_iter().for_each(|i| {
        let cid = (sorted[i] >> 32) as usize;
        let idx = i as u32;
        if i == 0 {
            unsafe {
                for c in 0..cid {
                    starts_ptr.write(c, 0);
                    ends_ptr.write(c, 0);
                }
                starts_ptr.write(cid, 0);
            }
        } else {
            let prev_cid = (sorted[i - 1] >> 32) as usize;
            if prev_cid != cid {
                debug_assert!(prev_cid < cid);
                unsafe {
                    ends_ptr.write(prev_cid, idx);
                    for c in (prev_cid + 1)..cid {
                        starts_ptr.write(c, idx);
                        ends_ptr.write(c, idx);
                    }
                    starts_ptr.write(cid, idx);
                }
            }
        }
        if i + 1 == n {
            let n_u32 = n as u32;
            unsafe {
                ends_ptr.write(cid, n_u32);
                for c in (cid + 1)..total_cells {
                    starts_ptr.write(c, n_u32);
                    ends_ptr.write(c, n_u32);
                }
            }
        }
    });
}
