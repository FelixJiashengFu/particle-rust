// Shared visibility, slab culling, cluster filtering, and plot-brushing helpers.
// Parameterized on `VisualUniformsGpu` so both compute and render shaders compile cleanly.

// #include "common/sim_types.wgsl"
// #include "common/render_types.wgsl"

fn species_visible(vis: VisualUniformsGpu, tid: u32) -> bool {
    if (tid >= 64u) {
        return true;
    }
    if (tid < 32u) {
        return ((vis.filter_meta.x >> tid) & 1u) != 0u;
    }
    return ((vis.filter_meta.y >> (tid - 32u)) & 1u) != 0u;
}

fn in_slab(vis: VisualUniformsGpu, pos: vec3<f32>) -> bool {
    let mask = (vis.filter_meta.z >> 4u) & 7u;
    if ((mask & 1u) != 0u && (pos.x < vis.slab_min.x || pos.x > vis.slab_max.x)) {
        return false;
    }
    if ((mask & 2u) != 0u && (pos.y < vis.slab_min.y || pos.y > vis.slab_max.y)) {
        return false;
    }
    if ((mask & 4u) != 0u && (pos.z < vis.slab_min.z || pos.z > vis.slab_max.z)) {
        return false;
    }
    return true;
}

fn cluster_visible(vis: VisualUniformsGpu, cid: u32) -> bool {
    let flags = vis.filter_meta.z;
    if (((flags >> 2u) & 1u) != 0u && cid == 0xFFFFFFFFu) {
        return false;
    }
    if (((flags >> 3u) & 1u) != 0u && cid != vis.filter_meta.w) {
        return false;
    }
    return true;
}

fn matches_plot_brush(vis: VisualUniformsGpu, p: ParticleGpu) -> bool {
    let bmode = (vis.filter_meta.z >> 8u) & 15u;
    let bmin = vis.filter_bounds.z;
    let bmax = vis.filter_bounds.w;
    if (bmode == 1u) {
        let spd = length(p.vel_inv_mass.xyz);
        return spd >= bmin && spd <= bmax;
    } else if (bmode == 2u) {
        let cid = p.p_meta.z;
        if (cid == 0xFFFFFFFFu || bmin > bmax) {
            return false;
        }
        let cid_f = f32(cid);
        return cid_f >= bmin && cid_f <= bmax;
    } else if (bmode == 3u) {
        return p.pos_radius.x >= bmin && p.pos_radius.x <= bmax;
    } else if (bmode == 4u) {
        return p.pos_radius.y >= bmin && p.pos_radius.y <= bmax;
    } else if (bmode == 5u) {
        return p.pos_radius.z >= bmin && p.pos_radius.z <= bmax;
    }
    return false;
}
