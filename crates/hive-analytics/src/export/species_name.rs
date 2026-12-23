//! Species names in Extended XYZ files.

use anyhow::{bail, ensure, Result};

/// Sanitizes an Extended XYZ token or property name to remove spaces, commas, quotes, and delimiters.
fn sanitize_xyz_token(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.trim().chars() {
        if c == '"' || c == '\'' {
            continue;
        } else if c.is_whitespace() || c == ',' || c == ':' || c == '=' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// The name that stands for a species in files, without characters that would break the format.
pub(crate) fn written_species_name(name: &str, type_id: usize) -> String {
    sanitize_xyz_token(name, &format!("S{type_id}"))
}

/// The configured species that `name` in a file stands for. The writer changes characters that
/// would break the format, so a name may match in that form only.
pub(crate) fn configured_species(configured: &[String], name: &str) -> Result<usize> {
    let mut matches = configured
        .iter()
        .enumerate()
        .filter(|(index, known)| *known == name || written_species_name(known, *index) == name)
        .map(|(index, _)| index);
    let Some(first) = matches.next() else {
        bail!(
            "trajectory species `{name}` is not defined in the configuration (its species: {})",
            configured.join(", ")
        );
    };
    ensure!(
        matches.next().is_none(),
        "trajectory species `{name}` stands for more than one species of the configuration ({})",
        configured.join(", ")
    );
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_as_configured_or_as_written_but_never_by_guess() {
        let names = ["A one", "A_two", "A:two", "B"].map(String::from);
        let find = |name: &str| configured_species(&names, name);
        assert_eq!(find("B").unwrap(), 3);
        assert_eq!(find("A one").unwrap(), 0);
        assert_eq!(find("A_one").unwrap(), 0);
        assert!(find("C").unwrap_err().to_string().contains("not defined"));
        // Both are written like this, so an exact name does not settle it.
        assert!(find("A_two")
            .unwrap_err()
            .to_string()
            .contains("more than one"));
        assert_eq!(find("A:two").unwrap(), 2);
    }
}
