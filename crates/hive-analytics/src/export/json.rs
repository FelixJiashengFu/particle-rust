use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::ser::{
    Error as SerError, Serialize, SerializeMap, SerializeSeq, SerializeStruct,
    SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
    Serializer,
};

use super::ensure_parent_dir;

#[derive(Debug, Clone)]
enum PathSegment {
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

fn format_map_key<T: Serialize + ?Sized>(key: &T) -> String {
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

struct FiniteSerialize<'a, T: ?Sized> {
    value: &'a T,
    path: &'a RefCell<Vec<PathSegment>>,
}

impl<T: Serialize + ?Sized> Serialize for FiniteSerialize<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.value
            .serialize(FiniteJsonSerializer::new(serializer, self.path))
    }
}

pub struct FiniteCompound<'a, C> {
    inner: C,
    path: &'a RefCell<Vec<PathSegment>>,
    index: usize,
    pending_key: Option<String>,
}

impl<'a, C> FiniteCompound<'a, C> {
    fn new(inner: C, path: &'a RefCell<Vec<PathSegment>>) -> Self {
        Self {
            inner,
            path,
            index: 0,
            pending_key: None,
        }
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

impl<C: SerializeSeq> SerializeSeq for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_element(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTuple> SerializeTuple for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_element(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTupleStruct> SerializeTupleStruct for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_field(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTupleVariant> SerializeTupleVariant for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_field(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeMap> SerializeMap for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_key<T: ?Sized + Serialize>(
        &mut self,
        key: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.pending_key = Some(format_map_key(key));
        self.inner.serialize_key(&FiniteSerialize {
            value: key,
            path: self.path,
        })
    }

    fn serialize_value<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let pushed = self.pending_key.take();
        if let Some(ref key) = pushed {
            self.path.borrow_mut().push(PathSegment::Field(key.clone()));
        }
        let res = self.inner.serialize_value(&FiniteSerialize {
            value,
            path: self.path,
        });
        if pushed.is_some() {
            self.path.borrow_mut().pop();
        }
        res
    }

    fn serialize_entry<K: ?Sized + Serialize, V: ?Sized + Serialize>(
        &mut self,
        key: &K,
        value: &V,
    ) -> std::result::Result<(), Self::Error> {
        let key_str = format_map_key(key);
        self.inner.serialize_key(&FiniteSerialize {
            value: key,
            path: self.path,
        })?;
        self.path.borrow_mut().push(PathSegment::Field(key_str));
        let res = self.inner.serialize_value(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeStruct> SerializeStruct for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.path
            .borrow_mut()
            .push(PathSegment::Field(key.to_string()));
        let res = self.inner.serialize_field(
            key,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        );
        self.path.borrow_mut().pop();
        res
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.inner.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeStructVariant> SerializeStructVariant for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.path
            .borrow_mut()
            .push(PathSegment::Field(key.to_string()));
        let res = self.inner.serialize_field(
            key,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        );
        self.path.borrow_mut().pop();
        res
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.inner.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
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

/// Serializes `value` as pretty-printed JSON to `path`, rejecting any non-finite floats
/// before creating or truncating the output file.
pub fn write_finite_json_pretty<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let path_stack = RefCell::new(Vec::new());
    let mut buf = Vec::new();
    {
        let mut json_ser = serde_json::Serializer::pretty(&mut buf);
        let ser = FiniteJsonSerializer::new(&mut json_ser, &path_stack);
        value
            .serialize(ser)
            .map_err(|e| anyhow::anyhow!("cannot export summary JSON: {e}"))?;
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;
    use std::collections::BTreeMap;

    #[derive(Serialize)]
    struct NestedPayload {
        temperature: f64,
        optional_metric: Option<f64>,
        box_size: [f32; 3],
        scores: BTreeMap<String, f64>,
    }

    #[derive(Serialize)]
    struct OuterPayload {
        wall_seconds: Option<f64>,
        nested: NestedPayload,
    }

    #[test]
    fn accepts_none_as_null_and_finite_floats() {
        let mut scores = BTreeMap::new();
        scores.insert("alpha".to_string(), 1.5);
        let payload = OuterPayload {
            wall_seconds: None,
            nested: NestedPayload {
                temperature: 1.25,
                optional_metric: None,
                box_size: [10.0, 20.0, 30.0],
                scores,
            },
        };
        let val = to_finite_json_value(&payload).expect("finite payload must serialize");
        assert!(val["wall_seconds"].is_null());
        assert!(val["nested"]["optional_metric"].is_null());
        assert_eq!(val["nested"]["temperature"], 1.25);
    }

    #[test]
    fn rejects_nan_and_infinities_with_field_path() {
        let mut payload = OuterPayload {
            wall_seconds: Some(f64::NAN),
            nested: NestedPayload {
                temperature: 1.0,
                optional_metric: Some(2.0),
                box_size: [1.0, 2.0, 3.0],
                scores: BTreeMap::new(),
            },
        };
        let err = to_finite_json_value(&payload).unwrap_err().to_string();
        assert!(err.contains("wall_seconds"), "unexpected error: {err}");

        payload.wall_seconds = None;
        payload.nested.box_size[1] = f32::INFINITY;
        let err = to_finite_json_value(&payload).unwrap_err().to_string();
        assert!(
            err.contains("nested.box_size[1]"),
            "unexpected error: {err}"
        );

        payload.nested.box_size[1] = 2.0;
        payload.nested.optional_metric = Some(f64::NEG_INFINITY);
        let err = to_finite_json_value(&payload).unwrap_err().to_string();
        assert!(
            err.contains("nested.optional_metric"),
            "unexpected error: {err}"
        );

        payload.nested.optional_metric = None;
        payload.nested.scores.insert("beta".to_string(), f64::NAN);
        let err = to_finite_json_value(&payload).unwrap_err().to_string();
        assert!(
            err.contains("nested.scores.beta"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn write_finite_json_pretty_does_not_create_file_on_error() {
        let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
        let path = _tmp_dir_1.path().join(format!(
            "hive_finite_json_no_file_{}.json",
            std::process::id()
        ));
        let bad = OuterPayload {
            wall_seconds: Some(f64::NAN),
            nested: NestedPayload {
                temperature: 1.0,
                optional_metric: None,
                box_size: [1.0, 2.0, 3.0],
                scores: BTreeMap::new(),
            },
        };
        assert!(write_finite_json_pretty(&path, &bad).is_err());
        assert!(!path.exists());
    }
}
