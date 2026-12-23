mod anchor_guard;
mod barostat_validation;
mod force_suggestions;
mod param_tags;
mod parser;
mod serializer;
mod sw_validation;
mod validation;

/// Maximum allowed YAML input size (1 MiB) to prevent memory exhaustion on untrusted configs.
pub const MAX_YAML_BYTES: usize = 1024 * 1024;

pub use barostat_validation::cutoff_problem;
pub use parser::parse_yaml_config;
pub use serializer::{canonicalize_param_path, serialize_yaml_config};
pub use validation::{
    ensure_valid_config, validate_config, OverrideUpdateError, ValidatedConfig, ValidationError,
    ValidationLevel, ValidationMessage,
};
