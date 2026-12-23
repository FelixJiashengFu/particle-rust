//! Memory-budget estimation and size-capped plain/gzip stream reader for Extended XYZ files.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;

use super::ExtendedXyzFrame;

pub(super) fn estimate_species_metadata_bytes(species_names: &[String]) -> usize {
    let count = species_names.len().max(1);
    let name_bytes: usize = if species_names.is_empty() {
        1 // default fallback species "A"
    } else {
        species_names.iter().map(|s| s.len()).sum()
    };
    count
        .saturating_mul(std::mem::size_of::<String>() + std::mem::size_of::<f32>() * 2)
        .saturating_add(name_bytes)
}

pub(super) fn estimate_frame_payload_bytes(
    n_particles: usize,
    has_cluster_id: bool,
    has_psi4: bool,
    has_psi6: bool,
    has_q4: bool,
    has_q6: bool,
) -> Result<usize> {
    let per_particle_base = std::mem::size_of::<[f32; 3]>() * 4 // positions, velocities, forces, unwrapped
        + std::mem::size_of::<f32>() * 2 // potential_energies, local_counts
        + std::mem::size_of::<u32>() * 2; // types, orig_ids
    let cluster_per_particle = if has_cluster_id {
        std::mem::size_of::<u32>()
    } else {
        0
    };
    let order_cols =
        usize::from(has_psi4) + usize::from(has_psi6) + usize::from(has_q4) + usize::from(has_q6);
    let order_per_particle = order_cols * std::mem::size_of::<f32>();
    let per_particle = per_particle_base + cluster_per_particle + order_per_particle;
    let particle_bytes = n_particles
        .checked_mul(per_particle)
        .ok_or_else(|| anyhow::anyhow!("estimated frame particle byte size overflows"))?;
    std::mem::size_of::<ExtendedXyzFrame>()
        .checked_add(particle_bytes)
        .ok_or_else(|| anyhow::anyhow!("estimated frame byte size overflows"))
}

/// Estimates the in-memory footprint (in bytes) of a parsed [`ExtendedXyzFrame`],
/// including the struct, particle arrays, optional [`OrderMetrics`], and per-frame species metadata.
pub fn estimate_extended_xyz_frame_bytes(frame: &ExtendedXyzFrame) -> usize {
    let snap = &frame.snapshot;
    let n = snap.positions.len();
    let per_particle = std::mem::size_of::<[f32; 3]>() * 4
        + std::mem::size_of::<f32>() * 2
        + std::mem::size_of::<u32>() * 2;
    let cluster_bytes = snap
        .cluster_ids
        .as_ref()
        .map_or(0, |c| c.len().saturating_mul(std::mem::size_of::<u32>()));
    let order_bytes = frame.order.as_ref().map_or(0, |ord| {
        (ord.per_particle_psi4.len()
            + ord.per_particle_psi6.len()
            + ord.per_particle_q4.len()
            + ord.per_particle_q6.len())
        .saturating_mul(std::mem::size_of::<f32>())
    });
    let species_bytes = estimate_species_metadata_bytes(&snap.species_names);
    std::mem::size_of::<ExtendedXyzFrame>()
        .saturating_add(n.saturating_mul(per_particle))
        .saturating_add(cluster_bytes)
        .saturating_add(order_bytes)
        .saturating_add(species_bytes)
}

pub(super) struct ParsedBudget {
    /// Frames read so far, for messages.
    pub(super) frame_number: usize,
    /// Frames in memory.
    pub(super) kept_frames: usize,
    pub(super) payload_bytes: usize,
    pub(super) max_bytes: usize,
}

impl ParsedBudget {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            frame_number: 0,
            kept_frames: 0,
            payload_bytes: 0,
            max_bytes,
        }
    }

    /// Accounts for dropping all frames read so far.
    pub(super) fn release(&mut self) {
        self.kept_frames = 0;
        self.payload_bytes = 0;
    }

    pub(super) fn check(&self, names: &[String]) -> Result<()> {
        let projected = self.payload_bytes.saturating_add(
            self.kept_frames
                .saturating_mul(estimate_species_metadata_bytes(names)),
        );
        if projected > self.max_bytes {
            bail!(
                "frame {}: estimated parsed trajectory memory ({projected} bytes) exceeds budget of {} bytes",
                self.frame_number,
                self.max_bytes
            );
        }
        Ok(())
    }
}

struct CappedReader<R> {
    inner: R,
    bytes_read: u64,
    max_bytes: u64,
}

impl<R> CappedReader<R> {
    fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            max_bytes,
        }
    }
}

impl<R: Read> Read for CappedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.max_bytes.saturating_sub(self.bytes_read);
        let to_read = (buf.len() as u64).min(remaining.saturating_add(1)) as usize;
        let n = self.inner.read(&mut buf[..to_read])?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        if self.bytes_read > self.max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "trajectory stream exceeds maximum allowed size of {} bytes",
                    self.max_bytes
                ),
            ));
        }
        Ok(n)
    }
}

/// Longest line of a trajectory. The header of a frame with the most species stays far below.
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Refuses endless lines, which would fill the memory where the whole stream has no limit.
pub(super) struct LineLimit<R> {
    inner: R,
    line_bytes: usize,
}

impl<R> LineLimit<R> {
    pub(super) fn new(inner: R) -> Self {
        Self {
            inner,
            line_bytes: 0,
        }
    }
}

impl<R: BufRead> Read for LineLimit<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let count = self.fill_buf()?.read(buf)?;
        self.consume(count);
        Ok(count)
    }
}

impl<R: BufRead> BufRead for LineLimit<R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.line_bytes > MAX_LINE_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("a line is longer than {MAX_LINE_BYTES} bytes"),
            ));
        }
        self.inner.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        // The buffer is still filled, so this reads nothing.
        if let Ok(buffer) = self.inner.fill_buf() {
            let used = &buffer[..amount.min(buffer.len())];
            self.line_bytes = match used.iter().rposition(|&byte| byte == b'\n') {
                Some(end) => used.len() - end - 1,
                None => self.line_bytes + used.len(),
            };
        }
        self.inner.consume(amount);
    }
}

pub(crate) fn trajectory_reader(path: &Path, max_bytes: u64) -> Result<(Box<dyn BufRead>, bool)> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buffered = BufReader::new(file);
    let head = buffered
        .fill_buf()
        .with_context(|| format!("failed to read {}", path.display()))?;
    let has_gzip_magic = head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b;
    let has_gz_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    if has_gzip_magic || has_gz_ext {
        let decoder = MultiGzDecoder::new(buffered);
        let capped = CappedReader::new(decoder, max_bytes);
        Ok((Box::new(BufReader::new(capped)), true))
    } else {
        let capped = CappedReader::new(buffered, max_bytes);
        Ok((Box::new(BufReader::new(capped)), false))
    }
}
