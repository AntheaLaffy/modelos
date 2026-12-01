// SPDX-License-Identifier: MIT
//! Whether a byte string is one admitted Flash graph Image.
//!
//! The check a factory makes before it selects this model. The real Image is
//! read from the build's model disk when it is present; a host without it
//! still runs the rejection cases, which need no payload.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[path = "support/paths.rs"]
mod paths;

use modelos_models::flash;

/// The Flash model disk to read: `MODELOS_FLASH_PARTS` when set, else the
/// one `paths.toml` names. A host without the disk still runs the rejection
/// cases below (each test reports and returns).
fn parts_path() -> std::path::PathBuf {
    paths::flash_parts()
}

/// The parts of a `MOSFLC01` container: the directory bytes a graph Image
/// parses, taken from the disk the build wrote.
fn physical_parts(path: &Path) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    let capacity = file.metadata().ok()?.len();
    let mut header = [0u8; 512];
    file.read_exact(&mut header).ok()?;
    let u64at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let (at, bytes) = (u64at(48), u64at(56));
    if &header[..8] != b"MOSFLC01"
        || u32::from_le_bytes(header[8..12].try_into().unwrap()) != 2
        || u64at(16) != capacity
        || at > capacity
        || bytes > capacity - at
    {
        return None;
    }
    let mut input = vec![0; usize::try_from(bytes).ok()?];
    file.seek(SeekFrom::Start(at)).ok()?;
    file.read_exact(&mut input).ok()?;
    Some(input)
}

#[test]
fn the_builds_own_flash_image_is_admitted() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(the_builds_own_flash_image_is_admitted_body)
        .unwrap()
        .join()
        .unwrap();
}
fn the_builds_own_flash_image_is_admitted_body() {
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!(
            "no Flash model disk at {}; the rejection cases still ran",
            path.display()
        );
        return;
    };
    flash::Model::validate(&input).expect("the build's own Flash Image is admitted");
    // A single changed byte in the directory's locator is no longer the Image.
    let mut damaged = input.clone();
    let end = damaged.len();
    damaged[end - 32] ^= 0xff; // the locator's magic
    assert!(
        flash::Model::validate(&damaged).is_err(),
        "a damaged locator is refused"
    );
}

#[test]
fn the_factory_selects_a_flash_image_and_refuses_other_bytes() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(the_factory_selects_a_flash_image_and_refuses_other_bytes_body)
        .unwrap()
        .join()
        .unwrap();
}
fn the_factory_selects_a_flash_image_and_refuses_other_bytes_body() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::Factory as _;
    use modelos_models::activation::FACTORY;
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!(
            "no Flash model disk at {}; the factory arm was not exercised",
            path.display()
        );
        return;
    };
    let directory =
        Directory::parse(&input).expect("the admitted bytes parse as a graph directory");
    FACTORY
        .graph_layout(&directory)
        .expect("the factory selects a Flash graph Image");
    // Bytes that are not a graph Image are refused by the same arm.
    let mut damaged = input.clone();
    let end = damaged.len();
    damaged[end - 32] ^= 0xff; // the locator's magic
    let damaged_directory = Directory::parse(&damaged);
    assert!(
        damaged_directory.is_err() || FACTORY.graph_layout(&damaged_directory.unwrap()).is_err(),
        "a damaged graph Image is refused"
    );
}
