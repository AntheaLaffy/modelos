// SPDX-License-Identifier: MIT
// Host roots and short Image read leases, from paths.toml.
use std::{
    collections::BTreeMap,
    format, fs, panic,
    path::{Path, PathBuf},
    string::{String, ToString},
    sync::LazyLock,
};

/// The `[paths]` table of the repository's `paths.toml`, resolved once.
static PATHS: LazyLock<BTreeMap<String, String>> = LazyLock::new(|| {
    // Crates and the architecture host tool share the repository's paths.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors()
        .find(|root| root.join("paths.toml").is_file())
        .expect("the crate belongs to a repository with paths.toml");
    let file = root.join("paths.toml");
    let text =
        fs::read_to_string(&file).unwrap_or_else(|error| panic!("{}: {error}", file.display()));
    let mut table = BTreeMap::<String, String>::new();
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

/// One named root from `paths.toml`, so a test can build a path under it.
pub fn root(name: &str) -> PathBuf {
    match PATHS.get(name) {
        Some(value) => PathBuf::from(value),
        None => panic!("paths.toml has no [paths] {name:?}"),
    }
}

#[cfg(test)]
pub fn image_lease() -> [std::fs::File; 2] {
    let build = root("build");
    [PathBuf::from(format!("{}.lock", build.display())), build.join(".build.lock")].map(|path| {
        let file = std::fs::File::open(path).unwrap();
        file.lock_shared().unwrap();
        file
    })
}

/// An asset of the one boot base, `{boot_base}/{rest}`.
pub fn boot_asset(rest: &str) -> PathBuf {
    root("boot_base").join(rest)
}

/// An explicit `MODELOS_NATIVE_IMAGE_<model>`, or the model's published Image.
pub fn native_image(model: &str) -> PathBuf {
    std::env::var_os(format!("MODELOS_NATIVE_IMAGE_{model}"))
        .map(PathBuf::from).unwrap_or_else(|| root("local_nvme").join(format!("assets/qwen3-{model}-native-image-recipe-r3/image.bin")))
}

/// The current replay fixture, or explicit `MODELOS_FLASH_PARTS`.
pub fn flash_parts() -> PathBuf {
    std::env::var_os("MODELOS_FLASH_PARTS").map(PathBuf::from)
        .unwrap_or_else(|| root("cache").join("flash-live8-captured/flash-parts.raw"))
}

/// An existing asset path as a string.
pub fn present(path: PathBuf) -> String {
    assert!(
        path.exists(),
        "missing test asset: {} (see paths.toml)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// An existing asset under `{local_nvme}/assets`.
pub fn asset(rest: &str) -> String {
    present(root("local_nvme").join("assets").join(rest))
}
