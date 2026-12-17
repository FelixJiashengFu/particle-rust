use hive_core::{
    parse_yaml_config, validate_config, SimulationConfig, ValidationLevel, ValidationMessage,
};

use crate::ui::i18n::{Msg, UiLang};

/// Live YAML editor buffer and validation diagnostics.
pub struct YamlEditorState {
    pub text: String,
    dirty: bool,
    parse_error: Option<String>,
    validation: Vec<ValidationMessage>,
}

impl YamlEditorState {
    /// Initializes a clean YAML editor buffer validated against `cfg`.
    pub fn new(text: String, cfg: &SimulationConfig) -> Self {
        Self {
            text,
            dirty: false,
            parse_error: None,
            validation: validate_config(cfg),
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn parse_error(&self) -> Option<&str> {
        self.parse_error.as_deref()
    }

    pub fn validation(&self) -> &[ValidationMessage] {
        &self.validation
    }

    /// Returns true if the YAML editor buffer has zero parse errors and zero `ValidationLevel::Error`.
    pub fn can_apply(&self) -> bool {
        self.parse_error.is_none()
            && !self
                .validation
                .iter()
                .any(|m| m.level == ValidationLevel::Error)
    }

    /// Re-runs live YAML parsing + `validate_config` as the user edits the YAML buffer.
    pub fn revalidate(&mut self) {
        self.dirty = true;
        match parse_yaml_config(&self.text) {
            Ok(cfg) => {
                self.validation = validate_config(&cfg);
                self.parse_error = None;
            }
            Err(err) => {
                self.parse_error = Some(err.to_string());
                self.validation.clear();
            }
        }
    }

    /// Replaces the buffer with clean YAML matching `cfg` and clears dirty/error state.
    pub fn reset_to_text(&mut self, text: String, cfg: &SimulationConfig) {
        self.text = text;
        self.dirty = false;
        self.parse_error = None;
        self.validation = validate_config(cfg);
    }

    /// One-line localized summary of error-level validation messages.
    pub fn invalid_config_message(&self, lang: UiLang) -> String {
        let errors: Vec<&str> = self
            .validation
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .map(|m| m.message.as_str())
            .collect();
        format!(
            "{} ({}: {}): {}",
            lang.tr(Msg::InvalidSimulationConfig),
            lang.tr(Msg::Errors),
            errors.len(),
            errors.join("; ")
        )
    }

    #[cfg(test)]
    pub fn set_validation_for_test(
        &mut self,
        parse_error: Option<String>,
        validation: Vec<ValidationMessage>,
    ) {
        self.parse_error = parse_error;
        self.validation = validation;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::builtin_presets;

    #[test]
    fn yaml_editor_tracks_dirty_and_validation_invariants() {
        let preset = &builtin_presets()[0];
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        let mut yaml = YamlEditorState::new(preset.yaml.to_string(), &cfg);
        assert!(!yaml.is_dirty());
        assert!(yaml.can_apply());
        assert!(yaml.parse_error().is_none());

        yaml.text = "simulation: [not valid".to_string();
        yaml.revalidate();
        assert!(yaml.is_dirty());
        assert!(!yaml.can_apply());
        assert!(yaml.parse_error().is_some());
        assert!(yaml.validation().is_empty());

        yaml.reset_to_text(preset.yaml.to_string(), &cfg);
        assert!(!yaml.is_dirty());
        assert!(yaml.can_apply());
        assert!(yaml.parse_error().is_none());
    }

    #[test]
    fn yaml_editor_blocks_apply_on_unknown_force_and_malformed_pair_scope() {
        let preset = &builtin_presets()[0];
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        let mut yaml = YamlEditorState::new(preset.yaml.to_string(), &cfg);

        yaml.text = r#"
simulation:
  count: 8
particles:
  Si: { mass: 1.0, distribution: 1.0 }
  O: { mass: 1.0, distribution: 1.0 }
interactions:
  lenard_jones:
    Si-O: { sigma: 1.0, epsilon: 1.0 }
"#
        .to_string();
        yaml.revalidate();
        assert!(!yaml.can_apply());
        let err = yaml.parse_error().expect("misspelled force must fail");
        assert!(err.contains("lenard_jones"), "unexpected error: {err}");
        assert!(err.contains("lennardJones"), "unexpected error: {err}");

        yaml.text = r#"
simulation:
  count: 8
particles:
  Si: { mass: 1.0, distribution: 1.0 }
interactions:
  lennard_jones:
    Si: { sigma: 1.0, epsilon: 1.0 }
"#
        .to_string();
        yaml.revalidate();
        assert!(!yaml.can_apply());
        let err = yaml.parse_error().expect("malformed pair scope must fail");
        assert!(err.contains("Si"), "unexpected error: {err}");
        assert!(err.contains("A-B"), "unexpected error: {err}");
    }
}
