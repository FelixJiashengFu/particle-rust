use std::path::{Path, PathBuf};

pub(crate) fn shader_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders")
}

pub(crate) fn parse_and_validate_with_info(
    name: &str,
    source: &str,
) -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| e.emit_to_string_with_path(source, name))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| e.emit_to_string_with_path(source, name))?;
    Ok((module, info))
}

pub(crate) fn parse_and_validate(name: &str, source: &str) -> Result<naga::Module, String> {
    parse_and_validate_with_info(name, source).map(|(module, _)| module)
}
