// Chemical reactions: proximity-gated pair reactions (A + B -> C + D)
// plus spontaneous convertTo probabilistic transmutation.
//
// A particle reacts at most once per step. Every particle proposes to the first partner whose draw
// succeeds, and a pair reacts when its proposal is the strongest of all that involve either
// particle. The losers propose again, for a fixed number of rounds. The outcome does not depend on
// the order in which the threads run.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"

struct ReactionRuleGpu {
    types: vec4<u32>,  // [reactant_a, reactant_b, product_a, product_b]
    params: vec4<f32>, // [cutoff, probability, energy_barrier, 0.0]
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(3) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(4) var<storage, read> reactions: array<ReactionRuleGpu>;
@group(0) @binding(5) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> cell_counts: array<u32>;
struct Claim {
    // Index of the particle that this one proposed to, or one of the two values below.
    partner: atomic<u32>,
    // Strongest proposal that involves this particle. Smaller is stronger.
    bid: atomic<u32>,
    // Reaction rule of the proposal.
    rule: u32,
};
const NO_PARTNER: u32 = 0xFFFFFFFEu;
const REACTED: u32 = 0xFFFFFFFFu;
const NO_BID: u32 = 0xFFFFFFFFu;

// The first three words are the indirect dispatch size for refreshing product forces.
struct ReactionState {
    workgroups_x: atomic<u32>,
    workgroups_y: u32,
    workgroups_z: u32,
    claims: array<Claim>,
};
@group(0) @binding(7) var<storage, read_write> reaction_state: ReactionState;

fn mark_species_changed() {
    atomicStore(&reaction_state.workgroups_x, (uniforms.counts.x + 63u) / 64u);
}

// Rank of the proposal of particle `id`. The hash maps different inputs to different outputs, so
// no two proposals of a step are equally strong.
fn proposal_bid(id: u32) -> u32 {
    return pcg_hash(id ^ (uniforms.modes.z * 747796405u) ^ uniforms.modes.w ^ 0x2545f491u);
}

@compute @workgroup_size(64, 1, 1)
fn zero_claims(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    atomicStore(&reaction_state.claims[id].partner, 0u);
    atomicStore(&reaction_state.claims[id].bid, NO_BID);
    if (id == 0u) {
        atomicStore(&reaction_state.workgroups_x, 0u);
        reaction_state.workgroups_y = 1u;
        reaction_state.workgroups_z = 1u;
    }
}

@compute @workgroup_size(64, 1, 1)
fn clear_bids(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < uniforms.counts.x) {
        atomicStore(&reaction_state.claims[gid.x].bid, NO_BID);
    }
}

@compute @workgroup_size(64, 1, 1)
fn propose_reactions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let last = atomicLoad(&reaction_state.claims[id].partner);
    if (last == REACTED || last == NO_PARTNER) {
        return;
    }
    let rxn_count = min(uniforms.flags.w, arrayLength(&reactions));
    if (rxn_count == 0u) {
        return;
    }

    let pi = particles_in[id];
    let ti = pi.p_meta.x;
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let grid_cells = vec3<u32>(
        max(uniforms.grid_cells.x, 1u),
        max(uniforms.grid_cells.y, 1u),
        max(uniforms.grid_cells.z, 1u),
    );

    let cell = grid_cell_coord(pi.pos_radius.xyz, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);

    let step_idx = uniforms.modes.z;
    let rng_key = uniforms.modes.w;
    var salt = 1u;

    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) { continue; }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell.y + dy, grid_cells.y, boundary);
            if (ncy < 0) { continue; }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell.x + dx, grid_cells.x, boundary);
                if (ncx < 0) { continue; }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var j = start; j < end; j += 1u) {
                    // The particle with the lower index proposes for the pair.
                    if (j <= id) {
                        continue;
                    }
                    let pj = particles_in[j];
                    let tj = pj.p_meta.x;

                    let dr = min_image_delta(pi.pos_radius.xyz, pj.pos_radius.xyz, uniforms.box_size.xyz, boundary, is_3d);
                    let d2 = dot(dr, dr);

                    for (var r_idx = 0u; r_idx < rxn_count; r_idx += 1u) {
                        let rxn = reactions[r_idx];
                        let ra = rxn.types.x;
                        let rb = rxn.types.y;
                        if (!((ti == ra && tj == rb) || (ti == rb && tj == ra))) {
                            continue;
                        }
                        let cutoff = rxn.params.x;
                        if (d2 > cutoff * cutoff) {
                            continue;
                        }
                        // Optional kinetic energy barrier check
                        let barrier = rxn.params.z;
                        if (barrier > 0.0) {
                            let dv = pi.vel_inv_mass.xyz - pj.vel_inv_mass.xyz;
                            let ke_rel = 0.5 * dot(dv, dv) / (pi.vel_inv_mass.w + pj.vel_inv_mass.w);
                            if (ke_rel < barrier) {
                                continue;
                            }
                        }

                        salt += 1u;
                        let u = rand_f32(pi.p_meta.y ^ (pj.p_meta.y * 1664525u) ^ (step_idx * 747796405u) ^ rng_key ^ salt);
                        if (rxn.params.y <= 0.0 || u > rxn.params.y) {
                            continue;
                        }

                        // The draw above counts even for a partner that is gone, so a pair has
                        // the same draw in every round.
                        if (atomicLoad(&reaction_state.claims[j].partner) == REACTED) {
                            continue;
                        }
                        let bid = proposal_bid(id);
                        atomicStore(&reaction_state.claims[id].partner, j);
                        reaction_state.claims[id].rule = r_idx;
                        atomicMin(&reaction_state.claims[id].bid, bid);
                        atomicMin(&reaction_state.claims[j].bid, bid);
                        return;
                    }
                }
            }
        }
    }
    atomicStore(&reaction_state.claims[id].partner, NO_PARTNER);
}

@compute @workgroup_size(64, 1, 1)
fn apply_pair_reactions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let j = atomicLoad(&reaction_state.claims[id].partner);
    if (j >= uniforms.counts.x) {
        return;
    }
    let bid = proposal_bid(id);
    if (atomicLoad(&reaction_state.claims[id].bid) != bid
        || atomicLoad(&reaction_state.claims[j].bid) != bid) {
        return;
    }
    atomicStore(&reaction_state.claims[id].partner, REACTED);
    atomicStore(&reaction_state.claims[j].partner, REACTED);

    var out_i = particles_in[id];
    var out_j = particles_in[j];
    let old = vec2<u32>(out_i.p_meta.x, out_j.p_meta.x);
    let types = reactions[reaction_state.claims[id].rule].types;
    let products = select(types.wz, types.zw, all(old == types.xy));
    let sp_i = species[products.x];
    let sp_j = species[products.y];
    out_i.p_meta.x = products.x;
    out_i.pos_radius.w = sp_i.phys.x;
    out_i.vel_inv_mass.w = sp_i.phys.z;
    particles_out[id] = out_i;
    out_j.p_meta.x = products.y;
    out_j.pos_radius.w = sp_j.phys.x;
    out_j.vel_inv_mass.w = sp_j.phys.z;
    particles_out[j] = out_j;
    if (any(products != old)) {
        mark_species_changed();
    }
}

@compute @workgroup_size(64, 1, 1)
fn apply_convert_to(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    if (atomicLoad(&reaction_state.claims[id].partner) == REACTED) {
        return;
    }
    var p = particles_out[id];
    let tid = p.p_meta.x;
    if (tid >= uniforms.counts.y) {
        return;
    }
    let sp = species[tid];
    let conv_target = sp.convert_meta.x;
    if (conv_target < 0) {
        return;
    }
    let target_u = u32(conv_target);
    if (target_u >= uniforms.counts.y) {
        return;
    }
    let chance = sp.convert_params.x;
    if (chance <= 0.0) {
        return;
    }
    let u = rand_f32(p.p_meta.y ^ (uniforms.modes.z * 2654435761u) ^ uniforms.modes.w ^ 0x6c078965u);
    if (u <= chance) {
        let sp_new = species[target_u];
        p.p_meta.x = target_u;
        p.pos_radius.w = sp_new.phys.x;
        p.vel_inv_mass.w = sp_new.phys.z;
        particles_out[id] = p;
        if (target_u != tid) {
            mark_species_changed();
        }
    }
}
