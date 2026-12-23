//! Stillinger–Weber neighbor lists and three-body forces around one apex.

use super::*;

#[derive(Copy, Clone)]
pub(super) struct SwNeighbor {
    pub(super) idx: usize,
    pub(super) type_id: usize,
    /// Vector from the apex to this neighbor.
    pub(super) u: Vec3,
    pub(super) pre: SwPrecomputedPair,
}

#[inline]
pub(super) fn record_sw_neighbor(
    neighbors: &mut Vec<SwNeighbor>,
    j: usize,
    type_id: usize,
    dr: Vec3,
    r: f32,
    entry: &PairInteractionGpu,
) {
    if (entry.meta[0] & PAIR_STILLINGER_WEBER) == 0 {
        return;
    }
    let u = -dr;
    if let Some(pre) =
        SwPrecomputedPair::new(u, r, entry.sw_two[1], entry.sw_two[2], entry.sw_angle[0])
    {
        neighbors.push(SwNeighbor {
            idx: j,
            u,
            pre,
            type_id,
        });
    }
}

/// Energy and forces on the apex and both arms of one triplet.
pub(super) struct TripletForces {
    pub(super) energy: f32,
    pub(super) center: Vec3,
    pub(super) arm_a: Vec3,
    pub(super) arm_b: Vec3,
}

/// Visits every interacting pair of arms around an apex of species `type_i` once.
#[inline(always)]
pub(super) fn for_each_triplet(
    neighbors: &[SwNeighbor],
    sw_triplets: &[SwTripletGpu],
    type_i: usize,
    n_species: usize,
    mut visit: impl FnMut(&SwNeighbor, &SwNeighbor, TripletForces),
) {
    for (a, na) in neighbors.iter().enumerate() {
        for nb in &neighbors[a + 1..] {
            let Some(&triplet) =
                sw_triplets.get(sw_triplet_index(type_i, na.type_id, nb.type_id, n_species))
            else {
                continue;
            };
            if triplet.params[3] <= 0.0 {
                continue;
            }
            let (energy, center, arm_a, arm_b) = stillinger_weber_three_body_precomputed(
                &na.pre,
                &nb.pre,
                triplet.params[0],
                triplet.params[1],
                triplet.params[2],
            );
            visit(
                na,
                nb,
                TripletForces {
                    energy,
                    center,
                    arm_a,
                    arm_b,
                },
            );
        }
    }
}

#[inline]
pub(super) fn accumulate_sw_triplets(
    scratch: &mut ForceChunkScratch,
    bufs: ForceBuffers<'_>,
    type_i: usize,
    n_species: usize,
    net_force_i: &mut Vec3,
    pe_i: &mut f32,
    virial_i: &mut f32,
) {
    let ForceChunkScratch {
        force_pot,
        neighbors,
        ..
    } = scratch;
    for_each_triplet(
        neighbors,
        bufs.sw_triplets,
        type_i,
        n_species,
        |na, nb, f| {
            let pe_share = f.energy / 3.0;
            *net_force_i += f.center;
            *pe_i += pe_share;
            force_pot[na.idx] += f.arm_a.extend(pe_share);
            force_pot[nb.idx] += f.arm_b.extend(pe_share);
            *virial_i += na.u.dot(f.arm_a) + nb.u.dot(f.arm_b);
        },
    );
}
