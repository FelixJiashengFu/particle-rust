mod compound;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::ser::{Error as SerError, Serialize, Serializer};

use super::ensure_parent_dir;

pub use compound::FiniteCompound;

#[derive(Debug, Clone)]
pub(super) enum PathSegment {
    Field(String),
    Index(usize),
}

fn format_path(segments: &[PathSegment]) -> String {
    if segments.is_empty() {
        return "<root>".to_string();
    }
    let mut out = String::new();
    for seg in segments {
        match seg {
            PathSegment::Field(name) => {
                if !out.is_empty() {
                    out.push('.');
                }
                out.push_str(name);
            }
            PathSegment::Index(idx) => {
                out.push('[');
                out.push_str(&idx.to_string());
                out.push(']');
            }
        }
    }
    out
}

pub(super) fn format_map_key<T: Serialize + ?Sized>(key: &T) -> String {
    match serde_json::to_string(key) {
        Ok(raw) => raw
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(&raw)
            .to_string(),
        Err(_) => "<key>".to_string(),
    }
}

/// Serializer wrapper that rejects non-finite `f32`/`f64` values with the active field path
/// while permitting `Option::None` as JSON `null`.
pub struct FiniteJsonSerializer<'a, S> {
    inner: S,
    path: &'a RefCell<Vec<PathSegment>>,
}

impl<'a, S> FiniteJsonSerializer<'a, S> {
    fn new(inner: S, path: &'a RefCell<Vec<PathSegment>>) -> Self {
        Self { inner, path }
    }

    fn non_finite_error<E: SerError>(&self, val: impl std::fmt::Display) -> E {
        let path = format_path(&self.path.borrow());
        E::custom(format!("non-finite float ({val}) at '{path}'"))
    }
}

pub(super) struct FiniteSerialize<'a, T: ?Sized> {
    pub(super) value: &'a T,
    pub(super) path: &'a RefCell<Vec<PathSegment>>,
}

impl<T: Serialize + ?Sized> Serialize for FiniteSerialize<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.value
            .serialize(FiniteJsonSerializer::new(serializer, self.path))
    }
}

impl<'a, S: Serializer> Serializer for FiniteJsonSerializer<'a, S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = FiniteCompound<'a, S::SerializeSeq>;
    type SerializeTuple = FiniteCompound<'a, S::SerializeTuple>;
    type SerializeTupleStruct = FiniteCompound<'a, S::SerializeTupleStruct>;
    type SerializeTupleVariant = FiniteCompound<'a, S::SerializeTupleVariant>;
    type SerializeMap = FiniteCompound<'a, S::SerializeMap>;
    type SerializeStruct = FiniteCompound<'a, S::SerializeStruct>;
    type SerializeStructVariant = FiniteCompound<'a, S::SerializeStructVariant>;

    fn serialize_bool(self, v: bool) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_bool(v)
    }

    fn serialize_i8(self, v: i8) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_i8(v)
    }

    fn serialize_i16(self, v: i16) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_i16(v)
    }

    fn serialize_i32(self, v: i32) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_i32(v)
    }

    fn serialize_i64(self, v: i64) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_i64(v)
    }

    fn serialize_i128(self, v: i128) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_i128(v)
    }

    fn serialize_u8(self, v: u8) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_u8(v)
    }

    fn serialize_u16(self, v: u16) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_u16(v)
    }

    fn serialize_u32(self, v: u32) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_u32(v)
    }

    fn serialize_u64(self, v: u64) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_u64(v)
    }

    fn serialize_u128(self, v: u128) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_u128(v)
    }

    fn serialize_f32(self, v: f32) -> std::result::Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(self.non_finite_error(v));
        }
        self.inner.serialize_f32(v)
    }

    fn serialize_f64(self, v: f64) -> std::result::Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(self.non_finite_error(v));
        }
        self.inner.serialize_f64(v)
    }

    fn serialize_char(self, v: char) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_char(v)
    }

    fn serialize_str(self, v: &str) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_str(v)
    }

    fn serialize_bytes(self, v: &[u8]) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_bytes(v)
    }

    fn serialize_none(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_none()
    }

    fn serialize_some<T: ?Sized + Serialize>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_some(&FiniteSerialize {
            value,
            path: self.path,
        })
    }

    fn serialize_unit(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_unit()
    }

    fn serialize_unit_struct(
        self,
        name: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_unit_struct(name)
    }

    fn serialize_unit_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner
            .serialize_unit_variant(name, variant_index, variant)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_newtype_struct(
            name,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        )
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.serialize_newtype_variant(
            name,
            variant_index,
            variant,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        )
    }

    fn serialize_seq(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeSeq, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner.serialize_seq(len)?,
            self.path,
        ))
    }

    fn serialize_tuple(self, len: usize) -> std::result::Result<Self::SerializeTuple, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner.serialize_tuple(len)?,
            self.path,
        ))
    }

    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner.serialize_tuple_struct(name, len)?,
            self.path,
        ))
    }

    fn serialize_tuple_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner
                .serialize_tuple_variant(name, variant_index, variant, len)?,
            self.path,
        ))
    }

    fn serialize_map(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeMap, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner.serialize_map(len)?,
            self.path,
        ))
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStruct, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner.serialize_struct(name, len)?,
            self.path,
        ))
    }

    fn serialize_struct_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStructVariant, Self::Error> {
        Ok(FiniteCompound::new(
            self.inner
                .serialize_struct_variant(name, variant_index, variant, len)?,
            self.path,
        ))
    }

    fn collect_str<T: ?Sized + std::fmt::Display>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.collect_str(value)
    }
}

/// Serializes `value` into a `serde_json::Value`, rejecting any non-finite floats with
/// their field path while preserving `Option::None` as JSON `null`.
pub fn to_finite_json_value<T: Serialize + ?Sized>(value: &T) -> Result<serde_json::Value> {
    let path = RefCell::new(Vec::new());
    let ser = FiniteJsonSerializer::new(serde_json::value::Serializer, &path);
    value
        .serialize(ser)
        .map_err(|e| anyhow::anyhow!("cannot export summary JSON: {e}"))
}

/// Serializes `value` as JSON text, with or without indentation, rejecting any non-finite floats.
pub(crate) fn finite_json_bytes<T: Serialize + ?Sized>(value: &T, pretty: bool) -> Result<Vec<u8>> {
    let path = RefCell::new(Vec::new());
    let mut buf = Vec::new();
    if pretty {
        let mut ser = serde_json::Serializer::pretty(&mut buf);
        value.serialize(FiniteJsonSerializer::new(&mut ser, &path))
    } else {
        let mut ser = serde_json::Serializer::new(&mut buf);
        value.serialize(FiniteJsonSerializer::new(&mut ser, &path))
    }
    .map_err(|e| anyhow::anyhow!("cannot export summary JSON: {e}"))?;
    Ok(buf)
}

/// Serializes `value` as pretty-printed JSON to `path`, rejecting any non-finite floats
/// before creating or truncating the output file.
pub fn write_finite_json_pretty<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let buf = finite_json_bytes(value, true)?;
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(&buf)?;
    writeln!(w)?;
    w.flush()?;
    Ok(())
}

/// Writes a JSON summary report cleanly formatted to `path`, enforcing finite floats.
pub fn write_summary_json<T: Serialize + ?Sized>(path: &Path, summary: &T) -> Result<()> {
    write_finite_json_pretty(path, summary)
}
