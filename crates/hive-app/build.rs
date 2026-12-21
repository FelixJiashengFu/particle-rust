use std::env;
use std::path::Path;

fn main() {
    // The nested egui/wgpu startup frames exceed MSVC's default main stack in debug builds.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg-bin=particle-hive-rs=/STACK:8388608");
    }
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set");
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR is set");
    let locales_dir = Path::new(&manifest_dir).join("locales");

    for path in hive_i18n_build::rerun_paths(&locales_dir) {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    if let Err(err) = hive_i18n_build::generate_all(&locales_dir, Path::new(&out_dir)) {
        panic!("{err}");
    }

    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "Particle/Dance");
        res.set(
            "FileDescription",
            "GPU Force-Field & Molecular Dynamics Studio",
        );
        res.compile()
            .expect("Failed to compile Windows icon resource");
    }
}
