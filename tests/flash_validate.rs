// SPDX-License-Identifier: MIT
//! Whether a byte string is one admitted Flash graph Image.
//!
//! The check a factory makes before it selects this model. The real Image is
//! read from the build's model disk when it is present; a host without it
//! still runs the rejection cases, which need no payload.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use modelos_models::flash;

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
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}; the rejection cases still ran", path.display());
        return;
    };
    flash::Model::validate(&input).expect("the build's own Flash Image is admitted");
    // A single changed byte in the directory's locator is no longer the Image.
    let mut damaged = input.clone();
    let end = damaged.len();
    damaged[end - 1] ^= 0xff;
    assert!(flash::Model::validate(&damaged).is_err(), "a damaged locator is refused");
}

#[test]
fn bytes_that_are_not_a_graph_image_are_refused() {
    // Empty, a native Image's magic, a graph Image's magic with no directory
    // behind it, and a truncated graph Image: none of these is admitted.
    assert!(flash::Model::validate(&[]).is_err());
    assert!(flash::Model::validate(b"MOSFLS01").is_err());
    assert!(flash::Model::validate(b"MOSFLC01").is_err());
    let mut short = vec![0u8; 4096];
    short[..8].copy_from_slice(b"MOSFLS01");
    assert!(flash::Model::validate(&short).is_err());
    // The locator the parser reads is the last record; a zeroed one fails its
    // magic check rather than being trusted.
    let mut zeroed = vec![0u8; 4096];
    zeroed[..8].copy_from_slice(b"MOSFLS01");
    assert!(flash::Model::validate(&zeroed).is_err());
}
#[test]
fn the_factory_selects_a_flash_image_and_refuses_other_bytes() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::Factory as _;
    use modelos_models::activation::FACTORY;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}; the factory arm was not exercised", path.display());
        return;
    };
    let directory = Directory::parse(&input).expect("the admitted bytes parse as a graph directory");
    FACTORY
        .graph_layout(&directory)
        .expect("the factory selects a Flash graph Image");
    // Bytes that are not a graph Image are refused by the same arm.
    let mut damaged = input.clone();
    let end = damaged.len();
    damaged[end - 1] ^= 0xff;
    let damaged_directory = Directory::parse(&damaged);
    assert!(
        damaged_directory.is_err() || FACTORY.graph_layout(&damaged_directory.unwrap()).is_err(),
        "a damaged graph Image is refused"
    );
}

#[test]
fn a_native_only_factory_refuses_a_graph_image() {
    // Qwen's factory has no graph arm, so the default refusal is what a
    // native Image's factory answers even when the directory is a valid graph.
    use modelos_core::image::Directory;
    use modelos_core::model::activation::Factory as _;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    // The default arm is exercised through a factory that does not override it.
    struct NativeOnly;
    impl modelos_core::model::activation::Factory for NativeOnly {
        fn native_layout(
            &self,
            _: &modelos_core::image::NativeDirectory<'_>,
        ) -> modelos_core::Result<core::alloc::Layout> {
            Err(modelos_core::Error::Invalid)
        }
        unsafe fn bind_native<'a>(
            &self,
            _: modelos_core::image::NativeBinding<'a>,
            _: &'a mut [u8],
        ) -> modelos_core::Result<&'a dyn modelos_core::model::activation::Model<'a>> {
            Err(modelos_core::Error::Invalid)
        }
    }
    assert!(NativeOnly.graph_layout(&directory).is_err());
}

#[test]
fn the_flash_context_reports_the_images_own_facts() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    let mut storage = vec![0u64; layout.size().div_ceil(8)].into_boxed_slice();
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), layout.size())
    };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    let facts = model.facts();
    let description = directory.description();
    // The Image's own numbers, not a caller's.
    assert_eq!(facts.key, description.key);
    assert_eq!(facts.vocab, description.vocab);
    assert_eq!(facts.family, 2, "the graph family, not a native one");
    assert!(facts.layers > 0 && facts.hidden > 0, "geometry is read");
    assert!(facts.batch > 0, "the Live port's row count");
    eprintln!("facts: key={} vocab={} layers={} hidden={} batch={}",
        facts.key, facts.vocab, facts.layers, facts.hidden, facts.batch);
    // A Qwen native Image must not be admitted by this same arm.
    assert!(
        !matches!(facts.family, 0 | 1),
        "Qwen::validate_native refuses exactly these two"
    );
}

#[test]
fn the_flash_context_sizes_its_state_from_the_image() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    let mut storage = vec![0u64; layout.size().div_ceil(8)].into_boxed_slice();
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), layout.size())
    };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    let state = model.state_layout().expect("Flash sizes its state from the Image");
    assert!(state.kv_tokens > 0);
    assert_eq!(state.page_tokens, 1, "Flash commits per token, not per page");
    assert!(state.kv_bytes > 0, "the running bank has bytes");
    // One GDN layer's extent, and the total over every running region
    // (GDN layers, PLE, and each QSA layer's index regions), so the total
    // exceeds any multiple of one layer.
    assert!(state.kv_stride > 0 && state.kv_stride < state.kv_bytes);
    eprintln!("state: tokens={} layer={} bytes={}", state.kv_tokens, state.kv_stride, state.kv_bytes);
}

#[test]
fn a_flash_image_needs_every_kernel_it_names_in_the_registry() {
    use modelos_core::image::Directory;
    use modelos_core::image::modules::Registry;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    let mut storage = vec![0u64; layout.size().div_ceil(8)].into_boxed_slice();
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), layout.size())
    };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    let empty = Registry {
        entries: &[],
        functions: &[],
    };
    let flash_model = modelos_models::flash::Model::parse(&input).unwrap();
    let mut named = 0;
    for index in 0..flash_model.prompt().kernels() {
        if flash_model.prompt().kernel(index).unwrap().is_some() {
            named += 1;
        }
    }
    assert!(named > 0, "this assertion is not vacuous: the Image names kernels");
    assert!(
        model.validate_registry(empty).is_err(),
        "the Image names kernels, so an empty registry is missing all of them"
    );
    eprintln!("kernels named by the Image: {named}");
}

#[test]
fn the_flash_context_reads_its_wire_counts_from_the_templates() {
    use modelos_core::image::Directory;
    use modelos_core::image::modules::Registry;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = Path::new("/workspaces/core/mtp-build/model-disks/flash-parts.raw");
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    let mut storage = vec![0u64; layout.size().div_ceil(8)].into_boxed_slice();
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), layout.size())
    };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    let execution = model
        .execution_layout(Registry { entries: &[], functions: &[] })
        .expect("the templates declare their own wire");
    let staging = execution.staging();
    // The Image has ten templates; their counts are not a round number, which
    // is what makes these the Image's own rather than a formula's.
    assert!(staging.descriptors > 0 && staging.push_words > 0 && staging.kernels > 0);
    let mut qmds = 0usize;
    let mut pushes = 0usize;
    for i in 0..directory.graphs.count() {
        let t = directory.graphs.get(i).unwrap();
        qmds += t.qmds() as usize;
        pushes = pushes.max(t.pushes() as usize);
    }
    assert_eq!(staging.kernels, qmds);
    assert_eq!(staging.descriptors, qmds * 99 * 4);
    assert_eq!(staging.push_words, pushes);
    eprintln!(
        "wire: templates={} qmds={} descriptors={} push_words={}",
        directory.graphs.count(),
        qmds,
        staging.descriptors,
        staging.push_words
    );
}
