//! Binary form of what a run has collected. Every number keeps all its bits.

use anyhow::{Context, Result};
use hive_analytics::{FrameHealth, MsdOrigin, MsdPoint, ThermoPoint};

use super::{Head, TrajectoryMark};

/// A value that can be written and read back without loss, little-endian.
pub(super) trait Raw: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(input: &mut &[u8]) -> Result<Self>;
}

fn take<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    let (taken, rest) = input
        .split_at_checked(len)
        .context("the data end too early")?;
    *input = rest;
    Ok(taken)
}

/// Writes `items` with their number in front.
pub(super) fn put_all<T: Raw>(items: &[T], out: &mut Vec<u8>) {
    items.len().put(out);
    for item in items {
        item.put(out);
    }
}

macro_rules! raw_numbers {
    ($($number:ty),*) => {$(
        impl Raw for $number {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn get(input: &mut &[u8]) -> Result<Self> {
                let bytes = take(input, std::mem::size_of::<Self>())?;
                Ok(Self::from_le_bytes(bytes.try_into()?))
            }
        }
    )*};
}
raw_numbers!(u8, u32, u64, f32, f64);

impl Raw for usize {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        Ok(usize::try_from(u64::get(input)?)?)
    }
}

impl Raw for bool {
    fn put(&self, out: &mut Vec<u8>) {
        u8::from(*self).put(out);
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        Ok(u8::get(input)? != 0)
    }
}

impl Raw for String {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        let len = usize::get(input)?;
        Ok(std::str::from_utf8(take(input, len)?)?.to_string())
    }
}

impl<T: Raw> Raw for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        if let Some(value) = self {
            value.put(out);
        }
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        bool::get(input)?.then(|| T::get(input)).transpose()
    }
}

impl<T: Raw> Raw for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        put_all(self, out);
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        let len = usize::get(input)?;
        (0..len).map(|_| T::get(input)).collect()
    }
}

impl<T: Raw + Copy + Default, const N: usize> Raw for [T; N] {
    fn put(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|value| value.put(out));
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        let mut values = [T::default(); N];
        for value in &mut values {
            *value = T::get(input)?;
        }
        Ok(values)
    }
}

impl<A: Raw, B: Raw> Raw for (A, B) {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
        self.1.put(out);
    }
    fn get(input: &mut &[u8]) -> Result<Self> {
        Ok((A::get(input)?, B::get(input)?))
    }
}

/// Writes the fields in the given order. A field that is missing here does not compile.
macro_rules! raw_struct {
    ($name:ident { $($field:ident),* }) => {
        impl Raw for $name {
            fn put(&self, out: &mut Vec<u8>) {
                let Self { $($field),* } = self;
                $($field.put(out);)*
            }
            fn get(input: &mut &[u8]) -> Result<Self> {
                Ok(Self { $($field: Raw::get(input)?),* })
            }
        }
    };
}

raw_struct!(FrameHealth {
    step,
    particles,
    capped,
    non_finite
});
raw_struct!(Head {
    identity,
    hardware,
    planned_steps,
    run_step,
    out_xyz,
    trajectory
});

raw_struct!(TrajectoryMark { bytes, tail_sha256 });

raw_struct!(ThermoPoint {
    step,
    time,
    kinetic_energy,
    potential_energy,
    total_energy,
    temperature,
    msqv,
    pressure,
    per_species_msqv,
    per_species_counts,
    volume
});

raw_struct!(MsdPoint {
    time,
    msd,
    diffusion_coeff,
    per_species_msd,
    per_species_diffusion
});

raw_struct!(MsdOrigin {
    time,
    is_3d,
    positions
});
