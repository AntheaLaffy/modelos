// SPDX-License-Identifier: MIT
// Host roots for the tests, read from `paths.toml`.
//
// Review item 11: a test read `/local-nvme/...` as a literal and returned
// quietly when the file was absent, so a run on a host laid out differently
// passed without testing anything. These helpers read the same
// `paths.toml` the CLI and the queued workers read, and a missing asset
// names the path it wanted instead of passing.
//
// Plain `//` rather than `//!` because an in-crate test module includes
// this file with `include!`, which cannot carry inner doc comments.
use std::{
    collections::BTreeMap,
    eprintln, format, fs, panic,
    path::{Path, PathBuf},
    string::{String, ToString},
    sync::LazyLock,
};

type Table = BTreeMap<String, String>;

/// The `[paths]` table of the repository's `paths.toml`, resolved once.
static PATHS: LazyLock<Table> = LazyLock::new(|| {
    // Tests are declared by `os/` and `models/`; the file is at the
    // repository root, one level above either crate manifest.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("a crate manifest has a parent");
    let file = root.join("paths.toml");
    let text =
        fs::read_to_string(&file).unwrap_or_else(|error| panic!("{}: {error}", file.display()));
    let mut table: Table = BTreeMap::new();
    let mut section = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            section = line == "[paths]";
            continue;
        }
        if !section {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim().trim_matches('"');
        let mut resolved = String::new();
        let mut rest = value;
        while let Some(at) = rest.find('{') {
            resolved.push_str(&rest[..at]);
            let Some(end) = rest[at..].find('}') else {
                break;
            };
            let name = &rest[at + 1..at + end];
            match table.get(name) {
                Some(inner) => resolved.push_str(inner),
                None => panic!("paths.toml: {key} names {{{name}}} before it is defined"),
            }
            rest = &rest[at + end + 1..];
        }
        resolved.push_str(rest);
        table.insert(key.to_string(), resolved);
    }
    table
});

fn table() -> &'static Table {
    &PATHS
}

/// One named root from `paths.toml`, so a test can build a path under it.
pub fn root(name: &str) -> PathBuf {
    match table().get(name) {
        Some(value) => PathBuf::from(value),
        None => panic!("paths.toml has no [paths] {name:?}"),
    }
}

/// An asset of the one boot base, `{boot_base}/{rest}`.
pub fn boot_asset(rest: &str) -> PathBuf {
    root("boot_base").join(rest)
}

/// A native Image of `model`, `{local_nvme}/assets/qwen3-{model}-native-image-runtime-v3-r1/image.bin`.
pub fn native_image(model: &str) -> PathBuf {
    root("local_nvme")
        .join("assets")
        .join(format!("qwen3-{model}-native-image-runtime-v3-r1"))
        .join("image.bin")
}

/// Replay fixtures use the retained raw parts when the native build replaces
/// the installed disk. An explicit `MODELOS_FLASH_PARTS` still selects its input.
pub fn flash_parts() -> PathBuf {
    match std::env::var_os("MODELOS_FLASH_PARTS") {
        Some(value) => PathBuf::from(value),
        None => {
            let saved = root("model_disks").join("item9-flash-agent-8k-20261123/flash-parts.raw");
            let path = if saved.is_file() {
                saved
            } else {
                root("model_disks").join("flash-parts.raw")
            };
            eprintln!("MODELOS_FLASH_PARTS unset; reading {}", path.display());
            path
        }
    }
}

/// `path` as a string, asserting it exists: a test that needs an asset names
/// the one it wanted rather than passing on a host without it.
pub fn present(path: PathBuf) -> String {
    assert!(
        path.exists(),
        "missing test asset: {} (see paths.toml)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// A `PathBuf` under the host's assets root by its own name,
/// `{local_nvme}/assets/{rest}`, checked to exist.
pub fn asset(rest: &str) -> String {
    present(root("local_nvme").join("assets").join(rest))
}
