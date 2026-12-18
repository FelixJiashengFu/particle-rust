//! Pure-Rust SHA-256 checksums, UTC timestamps, and study execution provenance.
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::time::{SystemTime, UNIX_EPOCH};

/// Internal payload schema version for `study.json` (Materials Lab study data).
///
/// This versions only the `study.json` payload structure, not the study bundle
/// contract. `manifest.json` (`crate::study_bundle::STUDY_SCHEMA_V2`, `"hive-study/2"`)
/// is the single bundle-level schema authority for all exported study directories.
pub const LAB_SCHEMA_VERSION: &str = "2.0.0";

/// Optional caller metadata passed into `study::run_with_provenance`.
#[derive(Debug, Clone, Default)]
pub struct ProvenanceInput {
    pub origin: String,
    pub cli_args: Option<Vec<String>>,
    pub source_preset: Option<String>,
    pub source_config_path: Option<String>,
    pub input_yaml: Option<String>,
}

/// Execution provenance embedded in `study.json` and `index.html`.
///
/// Bundle-level schema metadata lives in `manifest.json` (`hive-study/2`);
/// `schema_version` here identifies only the internal `study.json` payload version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyProvenance {
    /// Internal `study.json` payload version (`LAB_SCHEMA_VERSION`).
    pub schema_version: Cow<'static, str>,
    pub binary_version: Cow<'static, str>,
    pub timestamp_utc: String,
    pub target_platform: String,
    pub origin: String,
    pub cli_args: Option<Vec<String>>,
    pub source_preset: Option<String>,
    pub source_config_path: Option<String>,
    pub input_config_sha256: String,
}

impl StudyProvenance {
    pub fn build(input: ProvenanceInput, fallback_yaml: &str) -> Self {
        let origin = if input.origin.is_empty() {
            "api".to_owned()
        } else {
            input.origin
        };
        let hash_source = input.input_yaml.as_deref().unwrap_or(fallback_yaml);
        Self {
            schema_version: Cow::Borrowed(LAB_SCHEMA_VERSION),
            binary_version: Cow::Borrowed(env!("CARGO_PKG_VERSION")),
            timestamp_utc: utc_now_iso8601(),
            target_platform: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            origin,
            cli_args: input.cli_args,
            source_preset: input.source_preset,
            source_config_path: input.source_config_path,
            input_config_sha256: sha256_hex(hash_source.as_bytes()),
        }
    }
}

/// Formats the current UTC wall-clock time as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)
/// using Howard Hinnant's civil-from-days algorithm with zero external dependencies.
pub fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format_unix_utc(secs)
}

fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Civil date from days since 1970-01-01 (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub use crate::study_bundle::sha256_hex;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn utc_formatter_handles_epoch_and_leap_year() {
        assert_eq!(format_unix_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc(1_709_251_199), "2024-02-29T23:59:59Z");
        assert_eq!(format_unix_utc(1_709_251_200), "2024-03-01T00:00:00Z");
    }
}
