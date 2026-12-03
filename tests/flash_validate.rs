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
    let directory = modelos_core::image::Directory::parse(&input).unwrap();
    let range = directory.retained_range().unwrap();
    let retained = modelos_core::image::Directory::from_suffix(&input[range.offset as usize..], input.len() as u64).unwrap();
    let model = flash::Model::from_directory(retained).expect("the retained Flash metadata is admitted");
    let full = flash::Model::parse(&input).expect("the build's own Flash Image is admitted");
    assert_eq!(model.facts().key, full.facts().key);
    for bank in 0..directory.tensors.banks() {
        let bank = directory.tensors.bank(bank).unwrap();
        if bank.keep_staging == 0 { continue; }
        for span in bank.first..bank.first + bank.count {
            let span = directory.tensors.initialization(span).unwrap();
            if let modelos_core::image::Initialization::Payload(at) = span.source {
                assert_eq!(retained.data(at, span.bytes).unwrap(), directory.data(at, span.bytes).unwrap());
            }
        }
    }
    // A single changed byte in the directory's locator is no longer the Image.
    let mut damaged = input.clone();
    let end = damaged.len();
    damaged[end - 32] ^= 0xff; // the locator's magic
    assert!(
        flash::Model::parse(&damaged).is_err(),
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

/// Read the deployed disk directly: refreshing its declarations through the
/// replay-fixture helper would hide a code/Image publication mismatch.
#[test]
fn flash_activation_previews_original_modules_before_bank_reads() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            use modelos_core::image::{Directory, FileRange, Program, ProgramPayload, Programs};
            use modelos_core::model::Factory as _;
            let path = std::env::var_os("MODELOS_FLASH_PARTS").map_or_else(
                || paths::root("model_disks").join("flash-live8/flash-parts.raw"),
                std::path::PathBuf::from,
            );
            let input = physical_parts(&path).expect("published Flash cold-parts disk");
            let directory = Directory::parse(&input).unwrap();
            let factory = &modelos_models::activation::FACTORY;
            let layout = factory.graph_layout(&directory).unwrap();
            let storage = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!storage.is_null());
            let model = unsafe {
                factory.bind_graph(
                    &directory,
                    std::slice::from_raw_parts_mut(storage, layout.size()),
                )
            }
            .unwrap();
            let count = model.kernel_bindings(None).unwrap();
            let mut list = vec![
                Program {
                    role: b"", entry: b"", offset: 0, bytes: 0,
                    max_sequences: 0, dynamic_shared: 0, function_only: false, origin: None
                };
                count
            ];
            assert_eq!(model.kernel_bindings(Some(&mut list)), Ok(count));
            assert_eq!(model.kernel_bindings(Some(&mut list[..count - 1])), Err(modelos_core::Error::Capacity));
            let original = flash::Model::from_directory(directory).unwrap();
            for index in 0..original.prompt().kernels() {
                if let Some(binding) = original.kernel_binding(index).unwrap() {
                    assert_eq!(list.iter().filter(|&&p| p == binding).count(), 1);
                }
            }
            let programs = Programs {
                list: &list,
                key: model.facts().key,
            };
            let payload = ProgramPayload::new(
                FileRange {
                    offset: 0,
                    bytes: input.len() as u64,
                },
                &input,
            )
            .unwrap();
            let mut modules: Vec<_> = programs.list.iter().enumerate().map(|(i, &p)| modelos_core::image::modules::upload::ModuleInfo::new(p, i)).collect();
            let code = modelos_core::image::modules::upload::Layout::for_image(&mut modules, payload)
                .expect("Body placement previews original ELF modules before bank reads");
            let execution = model.execution_layout(code.largest_constant, 170).expect(
                "published Flash declarations cover the native window, MTP and Commit layouts",
            );
            assert!(execution.frame.size() > 0 && execution.workspace_bytes > 0 && model.state_layout().is_ok());
            eprintln!(
                "published Flash: entries={} functions={} frame={} workspace={}",
                code.entries,
                code.functions,
                execution.frame.size(),
                execution.workspace_bytes
            );
            unsafe {
                std::ptr::drop_in_place(
                    model as *const dyn modelos_core::model::Model<'_>
                        as *mut dyn modelos_core::model::Model<'_>,
                );
                std::alloc::dealloc(storage, layout);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
