use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=TIMESTRAL_LIB_DIR");

    let dir = env::var_os("TIMESTRAL_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../../build/release"));

    let dir = dir
        .canonicalize()
        .expect("build libtimestral in build/release or set TIMESTRAL_LIB_DIR to its directory");

    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=timestral");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
