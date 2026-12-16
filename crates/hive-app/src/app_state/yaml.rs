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
}
