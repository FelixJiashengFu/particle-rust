//! Parses and validates every composed WGSL shader with naga, the shader compiler inside wgpu,
//! and verifies that every shared WGSL struct layout (`span` and member `offset`) matches the
//! corresponding Rust `#[repr(C)]` `Pod` struct. Runs on CPU only, so CI catches broken shaders
//! and ABI drift without a GPU adapter.

#![allow(clippy::too_many_lines)]

#[allow(dead_code)]
#[path = "../../wgsl_preprocessor.rs"]
mod wgsl_preprocessor;

mod abi_and_uniforms;
mod common;
mod descriptors_and_hygiene;
mod shader_validation;
