// SPDX-License-Identifier: MIT
// The canonical builder links the one production math object. Host tests
// link only the unchanged PLE decoder alongside generated ABI metadata.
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
    default_policy(&root.join("os"));
}

/// Build the policy object every Instance loads (`os/policy-default`) the way
/// any policy is built, for `policy::loaded` to include. Its
/// own `core` and `compiler_builtins` (with the `mem` routines) are built in,
/// so the object imports no symbol and the loader has nothing to resolve.
fn default_policy(os: &std::path::Path) {
    for path in ["policy-default/src", "policy-default/Cargo.toml", "policy-abi/src"] {
        println!("cargo:rerun-if-changed={}", os.join(path).display());
    }
    // Feature/test variants share the host object, its core and Cargo's build lock.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let target = out.ancestors().nth(3).unwrap().join("policy-default");
    println!("cargo:rustc-env=MODELOS_DEFAULT_POLICY={}/x86_64-unknown-linux-gnu/release/libmodelos_policy_default.so", target.display());
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args(["build", "--release", "--target", "x86_64-unknown-linux-gnu"])
        .args(["-Zbuild-std=core,compiler_builtins", "-Zbuild-std-features=compiler-builtins-mem"])
        .arg("--manifest-path")
        .arg(os.join("policy-default/Cargo.toml"))
        .arg("--target-dir")
        .arg(&target)
        // A kernel build's flags (a different code model, no redzone) would
        // make this object a different one, so the policy's own are set here.
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("CARGO_TARGET_DIR")
        .env("RUSTC_BOOTSTRAP", "1")
        .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "256")
        .env("RUSTFLAGS", "-C link-arg=-nostartfiles")
        .output()
        .expect("cargo builds the default policy");
    assert!(
        output.status.success(),
        "the default policy builds: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
