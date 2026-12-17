use egui_plot::PlotPoint;

/// Identifies one cached plot series: a static name plus an index (pair, species, ...).
pub type PlotBufferId = (&'static str, usize);

/// `egui_plot` point buffers built from analytics data and drawn with `PlotPoints::Borrowed`,
/// so a frame whose data and options are unchanged allocates and converts nothing.
#[derive(Default)]
pub struct PlotBufferCache {
    entries: std::collections::HashMap<PlotBufferId, (Option<u64>, Vec<PlotPoint>)>,
    #[cfg(test)]
    rebuilds: usize,
}

impl PlotBufferCache {
    /// Hashes the generation and options a buffer depends on into its cache key.
    pub fn key(parts: impl std::hash::Hash) -> u64 {
        use std::hash::Hasher;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        parts.hash(&mut h);
        h.finish()
    }

    /// Rebuilds the buffer for `id` only when `key` changed since it was last built.
    pub fn ensure(&mut self, id: PlotBufferId, key: u64, build: impl FnOnce(&mut Vec<PlotPoint>)) {
        let entry = self.entries.entry(id).or_insert((None, Vec::new()));
        if entry.0 != Some(key) {
            entry.1.clear();
            build(&mut entry.1);
            entry.0 = Some(key);
            #[cfg(test)]
            {
                self.rebuilds += 1;
            }
        }
    }

    /// The buffer last built for `id` (empty if never built).
    pub fn get(&self, id: PlotBufferId) -> &[PlotPoint] {
        self.entries.get(&id).map_or(&[], |(_, pts)| pts.as_slice())
    }

    #[cfg(test)]
    pub fn rebuild_count(&self) -> usize {
        self.rebuilds
    }
}
