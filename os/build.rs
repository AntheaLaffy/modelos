// SPDX-License-Identifier: MIT
// Only ABI metadata is generated here. The canonical builder links the one
// production math object; ordinary host tests need no external math library.
use std::{env, path::PathBuf, process::Command};
fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .parent()
        .unwrap()
        .to_owned();
    let script = root.join("kernels/capture/cpu.py");
    println!("cargo:rerun-if-changed={}", script.display());
    println!(
        "cargo:rerun-if-changed={}",
        root.join("paths.toml").display()
    );
    let target = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("cpu_abi.rs");
    assert!(
        Command::new("python3")
            .arg(script)
            .arg("--abi-only")
            .arg(target)
            .status()
            .unwrap()
            .success(),
        "production CPU ABI extraction failed"
    );
}
