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
    // The `cpu-expert-check` example calls the production CPU kernels through
    // their C++ symbols, so an example link needs the one production math
    // object and the C++ runtime. Examples only: adding it to every target
    // breaks other crates' build scripts.
    let math = PathBuf::from("/workspaces/core/mtp-build/offload/cpu-production/production.o");
    if math.is_file() {
        println!("cargo:rustc-link-arg-examples={}", math.display());
        // The production object is built -fno-pic, so an example links it
        // only as a non-PIE image (tests/flash_cpu_layer.py passes the same).
        println!("cargo:rustc-link-arg-examples=-no-pie");
        println!("cargo:rustc-link-arg-examples=-lstdc++");
    }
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
