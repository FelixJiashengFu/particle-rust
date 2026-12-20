//! Recursive duplicate-key-rejecting JSON parsing helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::Deserializer;
use serde_json::Value;

/// Deserializes an arbitrary JSON value while rejecting duplicate keys in every nested object.
struct UniqueJsonValueSeed<'a> {
    source_name: &'a str,
}

impl<'de> DeserializeSeed<'de> for UniqueJsonValueSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueJsonVisitor<'a> {
            source_name: &'a str,
        }

        impl<'de> Visitor<'de> for UniqueJsonVisitor<'_> {
            type Value = Value;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "any valid JSON value with unique object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(Value::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(Value::Number(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(Value::Number(v.into()))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::Number::from_f64(v)
                    .map(Value::Number)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Value::String(v.to_owned()))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(Value::Null)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut vec = Vec::new();
                while let Some(el) = seq.next_element_seed(UniqueJsonValueSeed {
                    source_name: self.source_name,
                })? {
                    vec.push(el);
                }
                Ok(Value::Array(vec))
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut map = serde_json::Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    let val = access.next_value_seed(UniqueJsonValueSeed {
                        source_name: self.source_name,
                    })?;
                    if map.insert(key.clone(), val).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate key `{key}` in `{}`",
                            self.source_name
                        )));
                    }
                }
                Ok(Value::Object(map))
            }
        }

        deserializer.deserialize_any(UniqueJsonVisitor {
            source_name: self.source_name,
        })
    }
}

/// Parses a JSON string while rejecting duplicate keys in every object and trailing data.
pub fn parse_unique_json_str(raw: &str, source_name: &str) -> Result<Value, String> {
    let mut de = serde_json::Deserializer::from_str(raw);
    let value = UniqueJsonValueSeed { source_name }
        .deserialize(&mut de)
        .map_err(|e| format!("invalid JSON in `{source_name}`: {e}"))?;
    de.end()
        .map_err(|e| format!("trailing data in `{source_name}`: {e}"))?;
    Ok(value)
}

/// Reads and parses a JSON file while rejecting duplicate keys and trailing data.
pub fn parse_unique_json_file(path: &Path, source_name: &str) -> Result<Value, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    parse_unique_json_str(&raw, source_name)
}

/// Parses a JSON object mapping string keys to string values while rejecting duplicate keys.
pub fn parse_unique_string_map_str(
    raw: &str,
    source_name: &str,
) -> Result<BTreeMap<String, String>, String> {
    let value = parse_unique_json_str(raw, source_name)?;
    let obj = match value {
        Value::Object(map) => map,
        _ => {
            return Err(format!(
                "invalid locale catalog `{source_name}`: expected a JSON object mapping message keys to strings"
            ));
        }
    };

    let mut out = BTreeMap::new();
    for (key, val) in obj {
        match val {
            Value::String(s) => {
                out.insert(key, s);
            }
            _ => {
                return Err(format!(
                    "invalid locale catalog `{source_name}`: value for key `{key}` must be a string"
                ));
            }
        }
    }
    Ok(out)
}

/// Reads and parses a JSON string-to-string catalog file while rejecting duplicate keys.
pub fn parse_unique_string_map_file(
    path: &Path,
    source_name: &str,
) -> Result<BTreeMap<String, String>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read locale catalog `{}`: {e}", path.display()))?;
    parse_unique_string_map_str(&raw, source_name)
}
