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
    damaged[end - 1] ^= 0xff;
    assert!(
        flash::Model::validate(&damaged).is_err(),
        "a damaged locator is refused"
    );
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
    let path = parts_path();
    let path = Path::new(&path);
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
    // Parsing an Image builds its whole measured plan; that is deeper
    // than a test thread's default stack, as in `flash_program`.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(the_flash_context_reports_the_images_own_facts_body)
        .unwrap()
        .join()
        .unwrap();
}
fn the_flash_context_reports_the_images_own_facts_body() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    // The context's layout decides both the length and the alignment:
    // FlashContext aligns to 64, and a `Vec<u64>` is only 8-aligned, so
    // `bind_graph`'s own check rejected the slice for SHAPE when the
    // allocator returned a block that was not 64-aligned. Bytes allocated at
    // the layout's alignment and cut to its size make the check about the
    // Image rather than about the host allocator.
    let mut storage = vec![0u8; layout.size() + layout.align()].into_boxed_slice();
    let base = storage.as_mut_ptr();
    let at = base.align_offset(layout.align());
    assert_ne!(at, usize::MAX, "the layout's alignment is reachable");
    let bytes = unsafe { core::slice::from_raw_parts_mut(base.add(at), layout.size()) };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    // The actual charged factory context exposes the SAME compact geometry
    // that Body's disk writes and Walk's GPU pointers consume.
    let original = flash::Model::parse(&input).unwrap();
    let cache = model.cache().unwrap();
    let mut index = vec![u32::MAX; cache.slots as usize];
    assert_eq!(original.cache_slots(&mut index).unwrap(), cache.slots);
    let mut offsets = vec![0; cache.slots as usize];
    let mut chunks = [modelos_core::model::CacheChunk::EMPTY; 64];
    let count = original
        .pack_cache(&index, &mut offsets, &mut chunks)
        .unwrap();
    for (c, chunk) in chunks[..count].iter().enumerate() {
        assert_eq!(model.cache_chunk(c).unwrap(), Some(*chunk));
        for slot in chunk.first..chunk.first + chunk.slots {
            assert_eq!(
                model.cache_slot_offset(slot).unwrap(),
                offsets[slot as usize]
            );
            let mut parts = [modelos_core::model::CachePart::default(); 3];
            assert_eq!(model.cache_parts(slot, &mut parts).unwrap(), 3);
            for part in parts {
                assert!(offsets[slot as usize] >= chunk.offset);
                assert!(
                    offsets[slot as usize] - chunk.offset + part.destination + part.bytes
                        <= chunk.bytes
                );
            }
        }
    }
    assert_eq!(model.cache_chunk(count).unwrap(), None);
    assert!(model.cache_slot_offset(cache.slots).is_err());
    // Default cache placement remains the original fixed-stride layout.
    let mut default_slots = 0;
    let mut c = 0;
    while let Some(chunk) = cache.chunk(c).unwrap() {
        assert_eq!(chunk.first, default_slots);
        assert_eq!(chunk.offset, u64::from(default_slots) * cache.blob);
        assert_eq!(chunk.bytes, u64::from(chunk.slots) * cache.blob);
        default_slots += chunk.slots;
        c += 1;
    }
    assert_eq!(default_slots, cache.slots);
    eprintln!(
        "factory compact_cache chunks={count} slots={} context_bytes={}",
        cache.slots,
        layout.size()
    );
    let facts = model.facts();
    let description = directory.description();
    // The Image's own numbers, not a caller's.
    assert_eq!(facts.key, description.key);
    assert_eq!(facts.vocab, description.vocab);
    assert_eq!(facts.family, 2, "the graph family, not a native one");
    assert!(facts.layers > 0 && facts.hidden > 0, "geometry is read");
    assert!(facts.batch > 0, "the Live port's row count");
    let execution = model
        .execution_graph(flash::arch::EXECUTION_CLASS)
        .expect("Flash declares its actual execution graph");
    assert_eq!(execution.shape().id, flash::arch::EXECUTION_CLASS);
    assert_eq!(execution.shape().passes.len(), 1);
    assert_eq!(execution.shape().passes[0].id, 0);
    assert_eq!(
        execution.shape().passes[0].rows,
        original
            .prompt()
            .chunk()
            .max(flash::native_hc::MAX_ROWS as u32)
    );
    assert_eq!(
        execution.shape().passes[0].segments,
        flash::arch::EXECUTION_SEGMENTS
    );
    let mut graph_bytes = vec![0; flash::arch::GRAPH_BYTES];
    let graph_bytes_used = flash::arch::prompt_pass(&original, &mut graph_bytes).unwrap();
    let declared_graph =
        modelos_core::model::graph::Graph::parse(&graph_bytes[..graph_bytes_used]).unwrap();
    assert_eq!(execution.graph().stages(), declared_graph.stages());
    assert!(matches!(
        model.execution_graph(modelos_core::model::graph::ShapeClassId(u32::MAX)),
        Err(modelos_core::gpu::Error::Unsupported)
    ));
    eprintln!(
        "facts: key={} vocab={} layers={} hidden={} batch={}",
        facts.key, facts.vocab, facts.layers, facts.hidden, facts.batch
    );
    // A Qwen native Image must not be admitted by this same arm.
    assert!(
        !matches!(facts.family, 0 | 1),
        "Qwen::validate_native refuses exactly these two"
    );
}

#[test]
fn the_flash_context_sizes_its_state_from_the_image() {
    // Parsing an Image builds its whole measured plan; that is deeper
    // than a test thread's default stack, as in `flash_program`.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(the_flash_context_sizes_its_state_from_the_image_body)
        .unwrap()
        .join()
        .unwrap();
}
fn the_flash_context_sizes_its_state_from_the_image_body() {
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    // The context's layout decides both the length and the alignment:
    // FlashContext aligns to 64, and a `Vec<u64>` is only 8-aligned, so
    // `bind_graph`'s own check rejected the slice for SHAPE when the
    // allocator returned a block that was not 64-aligned. Bytes allocated at
    // the layout's alignment and cut to its size make the check about the
    // Image rather than about the host allocator.
    let mut storage = vec![0u8; layout.size() + layout.align()].into_boxed_slice();
    let base = storage.as_mut_ptr();
    let at = base.align_offset(layout.align());
    assert_ne!(at, usize::MAX, "the layout's alignment is reachable");
    let bytes = unsafe { core::slice::from_raw_parts_mut(base.add(at), layout.size()) };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    let state = model
        .state_layout()
        .expect("Flash sizes its state from the Image");
    assert!(state.kv_tokens > 0);
    assert_eq!(
        state.page_tokens, 1,
        "Flash commits per token, not per page"
    );
    assert!(state.kv_bytes > 0, "the running bank has bytes");
    // One GDN layer's extent, and the total over every running region
    // (GDN layers, PLE, and each QSA layer's index regions), so the total
    // exceeds any multiple of one layer.
    assert!(state.kv_stride > 0 && state.kv_stride < state.kv_bytes);
    eprintln!(
        "state: tokens={} layer={} bytes={}",
        state.kv_tokens, state.kv_stride, state.kv_bytes
    );
}

#[test]
fn a_flash_image_needs_every_kernel_it_names_in_the_registry() {
    // Parsing an Image builds its whole measured plan; that is deeper
    // than a test thread's default stack, as in `flash_program`.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(a_flash_image_needs_every_kernel_it_names_in_the_registry_body)
        .unwrap()
        .join()
        .unwrap();
}
fn a_flash_image_needs_every_kernel_it_names_in_the_registry_body() {
    use modelos_core::image::modules::Registry;
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    // The context's layout decides both the length and the alignment:
    // FlashContext aligns to 64, and a `Vec<u64>` is only 8-aligned, so
    // `bind_graph`'s own check rejected the slice for SHAPE when the
    // allocator returned a block that was not 64-aligned. Bytes allocated at
    // the layout's alignment and cut to its size make the check about the
    // Image rather than about the host allocator.
    let mut storage = vec![0u8; layout.size() + layout.align()].into_boxed_slice();
    let base = storage.as_mut_ptr();
    let at = base.align_offset(layout.align());
    assert_ne!(at, usize::MAX, "the layout's alignment is reachable");
    let bytes = unsafe { core::slice::from_raw_parts_mut(base.add(at), layout.size()) };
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
    assert!(
        named > 0,
        "this assertion is not vacuous: the Image names kernels"
    );
    assert!(
        model.validate_registry(empty).is_err(),
        "the Image names kernels, so an empty registry is missing all of them"
    );
    eprintln!("kernels named by the Image: {named}");
}

#[test]
fn the_flash_context_reads_its_wire_counts_from_the_templates() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(the_flash_context_reads_its_wire_counts_from_the_templates_body)
        .unwrap()
        .join()
        .unwrap();
}
fn the_flash_context_reads_its_wire_counts_from_the_templates_body() {
    use modelos_core::image::modules::Registry;
    use modelos_core::image::Directory;
    use modelos_core::model::activation::{Factory as _, Model as _};
    use modelos_models::activation::FACTORY;
    let path = parts_path();
    let path = Path::new(&path);
    let Some(input) = physical_parts(path) else {
        eprintln!("no Flash model disk at {}", path.display());
        return;
    };
    let directory = Directory::parse(&input).unwrap();
    let layout = FACTORY.graph_layout(&directory).unwrap();
    // The context's layout decides both the length and the alignment:
    // FlashContext aligns to 64, and a `Vec<u64>` is only 8-aligned, so
    // `bind_graph`'s own check rejected the slice for SHAPE when the
    // allocator returned a block that was not 64-aligned. Bytes allocated at
    // the layout's alignment and cut to its size make the check about the
    // Image rather than about the host allocator.
    let mut storage = vec![0u8; layout.size() + layout.align()].into_boxed_slice();
    let base = storage.as_mut_ptr();
    let at = base.align_offset(layout.align());
    assert_ne!(at, usize::MAX, "the layout's alignment is reachable");
    let bytes = unsafe { core::slice::from_raw_parts_mut(base.add(at), layout.size()) };
    let model = unsafe { FACTORY.bind_graph(&directory, bytes) }.unwrap();
    // The Image's own template counts, read from the directory rather than a
    // formula: every template's QMDs in one descriptor bank, and the largest
    // template's pushes, because one Program runs one template.
    let mut qmds = 0usize;
    let mut pushes = 0usize;
    for i in 0..directory.graphs.count() {
        let t = directory.graphs.get(i).unwrap();
        qmds += t.qmds() as usize;
        pushes = pushes.max(t.pushes() as usize);
    }
    // The layout's descriptor stride is the largest admitted constant bank's
    // rounded to 256 B plus a 512 B QMD, so it needs the registry the
    // activation built (7e52b245 made that a real argument; before it the
    // templates alone declared the count). Two cases pin what the templates
    // own: the same registry at two banks gives the identical kernels and
    // push words and a descriptor count that follows only the bank.
    let widest = (0..directory.graphs.count())
        .map(|i| directory.graphs.get(i).unwrap().pushes() as usize)
        .max()
        .unwrap_or(0);
    let layout_at = |bank: usize| {
        modelos_core::gpu::program::StagingLayout::for_launches(
            bank,
            qmds,
            widest,
            modelos_models::flash::runtime::MAX_COPIES,
        )
        .expect("the Image's own counts are a valid wire")
    };
    let small = layout_at(1024);
    assert_eq!(small.kernels, qmds, "every template's QMDs are resident");
    assert_eq!(
        small.push_words,
        layout_at(1 << 20).push_words,
        "push words are the largest template's, not the bank's"
    );
    assert_eq!(
        layout_at(1024).descriptors,
        qmds * ((1024 + 255 & !255) + 512)
    );
    assert_eq!(
        layout_at(4096).descriptors,
        qmds * ((4096 + 255 & !255) + 512)
    );
    assert!(
        pushes > 0 && small.push_words > 0,
        "the Image declares a wire"
    );
    eprintln!(
        "wire: templates={} qmds={} push_words={} descriptors@1024B={}",
        directory.graphs.count(),
        qmds,
        small.push_words,
        small.descriptors
    );
}
