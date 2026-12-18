//! Per-pair force accumulation for the CPU force loop, including the `r^2`-only fast path.

use super::*;

pub(super) struct PairAccum<'a> {
    pub(super) net_force: Vec3,
    pub(super) pe: f32,
    pub(super) virial: f32,
    pub(super) scratch: Option<&'a mut ForceChunkScratch>,
    pub(super) row: Option<[f32; MAX_SPECIES_COUNT]>,
}

impl PairAccum<'_> {
    #[inline(always)]
    pub(super) fn add<const HALF: bool>(
        &mut self,
        j: usize,
        force: Vec3,
        v: f32,
        virial_term: f32,
    ) {
        self.net_force += force;
        self.pe += 0.5 * v;
        if HALF {
            let out = self.scratch.as_deref_mut().expect("half-shell workspace");
            out.force_pot[j] += (-force).extend(0.5 * v);
            self.virial += virial_term;
        } else {
            self.virial += 0.5 * virial_term;
        }
    }
}

/// One neighbor `j` of the current particle, already filtered by cutoff.
#[derive(Copy, Clone)]
pub(super) struct PairSample {
    pub(super) j: usize,
    pub(super) type_j: usize,
    pub(super) idx: usize,
    pub(super) dr: Vec3,
    pub(super) r2: f32,
}

#[inline(always)]
pub(super) fn eval_pair_interaction<const HALF: bool, const SW: bool>(
    pair: PairSample,
    evaluate: bool,
    collect: bool,
    bufs: ForceBuffers<'_>,
    max_force: f32,
    acc: &mut PairAccum<'_>,
) {
    let PairSample {
        j,
        type_j,
        idx,
        dr,
        r2,
    } = pair;
    let cache = &bufs.pair_cache.entries[idx];
    let entry = &bufs.pair_table[idx];
    if cache.r2_only && !collect {
        if let Some((v, f_over_r)) = eval_pairwise_r2_fast(entry, cache, r2, max_force) {
            if f_over_r != 0.0 || v != 0.0 {
                acc.add::<HALF>(j, dr * f_over_r, v, r2 * f_over_r);
            }
            return;
        }
    }
    let r = r2.sqrt();
    if evaluate {
        let b = acc.row.as_ref().map_or(0.0, |row| row[type_j]);
        let (v, f) = eval_pairwise_entry_cached(entry, cache, r, b, max_force);
        if f != 0.0 || v != 0.0 {
            let inv_r = 1.0 / r;
            acc.add::<HALF>(j, (dr * inv_r) * f, v, r * f);
        }
    }
    if collect {
        let out = acc.scratch.as_deref_mut().expect("angular workspace");
        record_sw_neighbor(&mut out.neighbors, j, type_j, dr, r, entry);
    }
}
