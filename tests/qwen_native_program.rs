// SPDX-License-Identifier: MIT
//! Actual 0.6B Image -> original SGLang calls/copies -> ONE Program/Step.
//! Full original CUBIN relocation is real CPU work; upload/execution are mock.
use modelos_core::gpu::page_tables::Mapping;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{
        self,
        channel::{Aliases, Channel, Pending},
        entry::DriverWindows,
        execution::{Flight, GpuDevice, Key},
        launch::LocalStorage,
    },
    image::{modules::Registry, MappedPart, NativeBinding, ProgramPayload},
    memory,
    model::{
        PreparationAlias, PreparationHandoff, PreparationLayout, PreparationRegion,
        PreparationSlot, PreparationSlotLayout, PreparationTemplate,
    },
    step::{Device, Status},
    Handle, Work,
};
use modelos_models::qwen3::{
    self,
    native::model::{Forward, ForwardConfig, Layer, Op},
    program::Storage,
};
use std::cell::UnsafeCell;
#[path = "support/model_modules.rs"]
mod model_modules;
#[path = "support/model_owner.rs"]
mod model_owner;
#[path = "support/native_commands.rs"]
mod native_commands;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
use support::{current, Owner};

#[test]
fn charged_preparation_handoff_becomes_two_movable_binding_slots() {
    use modelos_core::gpu::program::RelocationSlot;
    use modelos_core::memory::ObjectId;
    use modelos_core::model::{
        graph::Graph,
        program::{BindingDomain, BindingSlots},
        PreparationBinding, ProgramBindingIdentity,
    };
    use modelos_models::qwen3::execution::preparation::ProgramPreparation;

    const ROWS: u64 = 64;
    const DESCRIPTORS: u64 = 256;
    const PUSH: u64 = 512;
    const READBACK: u64 = 16;
    const SIGNAL: u64 = 4;
    const EXTRA: u64 = 32;
    const RELOCATIONS: u64 = (2 * core::mem::size_of::<RelocationSlot>()) as u64;
    let region = |bytes, alignment| PreparationRegion { bytes, alignment };
    let slot_layout = PreparationSlotLayout {
        rows: region(ROWS, 1),
        descriptor_source: region(DESCRIPTORS, 1),
        descriptors: region(DESCRIPTORS, 256),
        push: region(PUSH, 4),
        readback: region(READBACK, 8),
        signal: region(SIGNAL, 4),
        relocations: region(RELOCATIONS, core::mem::align_of::<RelocationSlot>() as u64),
        extra: region(EXTRA, 16),
    };
    let layout = PreparationLayout {
        template_descriptors: region(DESCRIPTORS, 1),
        template_push: region(PUSH, 4),
        template_relocations: region(RELOCATIONS, core::mem::align_of::<RelocationSlot>() as u64),
        slots: [Some(slot_layout), Some(slot_layout)],
    };

    struct SlotCpu {
        rows: Vec<UnsafeCell<u8>>,
        descriptor_source: Vec<u8>,
        push: Vec<u32>,
        readback: Vec<UnsafeCell<i64>>,
        signal: Vec<UnsafeCell<u32>>,
        relocations: Vec<RelocationSlot>,
        extra: Vec<UnsafeCell<u64>>,
    }
    impl SlotCpu {
        fn new() -> Self {
            Self {
                rows: (0..ROWS).map(|_| UnsafeCell::new(0)).collect(),
                descriptor_source: vec![0; DESCRIPTORS as usize],
                push: vec![0; (PUSH / 4) as usize],
                readback: (0..READBACK / 8).map(|_| UnsafeCell::new(0)).collect(),
                signal: (0..SIGNAL / 4).map(|_| UnsafeCell::new(0)).collect(),
                relocations: vec![RelocationSlot::EMPTY; 2],
                extra: (0..EXTRA / 8).map(|_| UnsafeCell::new(0)).collect(),
            }
        }
        unsafe fn bind<'a>(&'a mut self, map: &'a Mapping) -> PreparationSlot<'a> {
            let range = |offset, bytes| MappedRange::new(map, offset, bytes).unwrap();
            PreparationSlot::new(
                PreparationAlias::from_parts(Some(range(0, ROWS)), &mut self.rows).unwrap(),
                PreparationAlias::from_parts(
                    Some(range(64, DESCRIPTORS)),
                    &mut self.descriptor_source,
                )
                .unwrap(),
                Some(range(512, DESCRIPTORS)),
                PreparationAlias::from_parts(Some(range(768, PUSH)), &mut self.push).unwrap(),
                PreparationAlias::from_parts(Some(range(1280, READBACK)), &mut self.readback)
                    .unwrap(),
                PreparationAlias::from_parts(Some(range(1296, SIGNAL)), &mut self.signal).unwrap(),
                PreparationAlias::from_parts(Some(range(1312, RELOCATIONS)), &mut self.relocations)
                    .unwrap(),
                PreparationAlias::from_parts(Some(range(1536, EXTRA)), &mut self.extra).unwrap(),
            )
        }
    }

    let mut owner = Owner::new();
    let template_map = owner.map_in(memory::Tier::Ram, 0xe000000000, 4096);
    let slot_a_map = owner.map_in(memory::Tier::Ram, 0xe000200000, 4096);
    let slot_b_map = owner.map_in(memory::Tier::Ram, 0xe000400000, 4096);
    let mut template_descriptors = vec![0; DESCRIPTORS as usize];
    let mut template_push = vec![0u32; (PUSH / 4) as usize];
    let mut template_relocations = vec![RelocationSlot::EMPTY; 2];
    let range = |offset, bytes| MappedRange::new(&template_map, offset, bytes).unwrap();
    let template = PreparationTemplate::new(
        unsafe {
            PreparationAlias::from_parts(Some(range(0, DESCRIPTORS)), &mut template_descriptors)
                .unwrap()
        },
        unsafe {
            PreparationAlias::from_parts(Some(range(256, PUSH)), &mut template_push).unwrap()
        },
        unsafe {
            PreparationAlias::from_parts(Some(range(768, RELOCATIONS)), &mut template_relocations)
                .unwrap()
        },
    );
    let mut slot_a = SlotCpu::new();
    let mut slot_b = SlotCpu::new();
    let handoff = PreparationHandoff::new(
        layout,
        template,
        [
            Some(unsafe { slot_a.bind(&slot_a_map) }),
            Some(unsafe { slot_b.bind(&slot_b_map) }),
        ],
    )
    .unwrap();
    let image = ObjectId {
        namespace: 7,
        slot: 4,
        generation: 3,
    };
    let live = ObjectId {
        namespace: 8,
        slot: 5,
        generation: 2,
    };
    let domain = BindingDomain::new(41, live, live, live, live).unwrap();
    let identity = ProgramBindingIdentity::new(image, domain).unwrap();
    let preparation =
        ProgramPreparation::new(41, PreparationBinding::new(handoff, identity)).unwrap();
    assert_eq!(preparation.identity(), identity);
    let mut graph_bytes = [0; qwen3::arch::GRAPH_BYTES];
    let used = qwen3::arch::dense_decode(32, 4096, 11_008, 32, 8, 128, &mut graph_bytes).unwrap();
    let graph = Graph::parse(&graph_bytes[..used])
        .unwrap()
        .with_shape_classes(
            qwen3::arch::dense_shapes(),
            qwen3::arch::DENSE_GRAPH_VERSION,
            qwen3::arch::DENSE_VOCABULARY_ABI,
        )
        .unwrap();
    let template_key = preparation
        .template_key(&graph, qwen3::arch::DENSE_DECODE_CLASS)
        .unwrap();
    assert_eq!(template_key.image, image);
    let first = preparation.slots().reserve().unwrap().unwrap();
    let metadata_destination = MappedRange::new(&template_map, 2048, 64).unwrap();
    assert_eq!(
        preparation
            .binding_key(&first, metadata_destination)
            .unwrap()
            .domain,
        domain
    );
    let other_slots = BindingSlots::new(42, first.storage(), None).unwrap();
    let other = other_slots.reserve().unwrap().unwrap();
    assert!(matches!(
        preparation.binding_key(&other, metadata_destination),
        Err(modelos_core::Error::Stale)
    ));
    drop(other);
    let second = preparation.slots().reserve().unwrap().unwrap();
    assert_eq!(first.identity().owner(), 41);
    assert_eq!(second.identity().owner(), 41);
    assert_ne!(first.identity().index(), second.identity().index());
    assert!(preparation.slots().reserve().unwrap().is_none());
    drop((first, second));
    let first = preparation.slots().reserve().unwrap().unwrap();
    assert!(unsafe { preparation.slot_aliases(&first) }.is_ok());
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let local = LocalStorage {
        address: 0x6000000000,
        bytes: 1 << 20,
        bytes_per_thread: 16,
        tpc_slots: 512,
    };
    {
        let (storage, relocations) =
            unsafe { preparation.slot_recording_storage(&first, windows, local) }.unwrap();
        assert!(storage.descriptors.same_bytes(first.storage().descriptors));
        assert!(storage
            .descriptor_source
            .unwrap()
            .same_bytes(first.storage().descriptor_source));
        assert!(storage.push.same_bytes(first.storage().push));
        assert!(storage.signal.same_bytes(first.storage().signal));
        assert!(storage
            .timing
            .unwrap()
            .range()
            .same_bytes(first.storage().extra.unwrap()));
        assert_eq!(storage.value, 1);
        assert!(!storage.initialize_context);
        assert_eq!(relocations.len(), 2);
    }
    let (rows_range, rows) = unsafe { preparation.slot_rows(&first) }.unwrap();
    assert!(rows_range.same_bytes(first.storage().rows));
    assert_eq!(rows.len(), ROWS as usize);
    drop(first);
    let template_aliases = unsafe { preparation.take_template_aliases() }.unwrap();
    assert!(unsafe { preparation.take_template_aliases() }.is_err());
    unsafe { preparation.restore_template_aliases(template_aliases) }.unwrap();
    assert!(matches!(
        unsafe { preparation.retry_install() },
        Err(modelos_core::Error::State)
    ));
    let (returned_identity, template, slots, mut aliases, entries, pending) =
        preparation.into_parts();
    assert_eq!(returned_identity, identity);
    assert!(entries.into_iter().all(|entry| entry.is_none()));
    assert!(pending.is_none());
    let template = template.unwrap();
    let (template_descriptors, template_push, template_relocations) = template.into_parts();
    assert_eq!(template_descriptors.len(), DESCRIPTORS as usize);
    assert_eq!(template_push.len(), (PUSH / 4) as usize);
    assert_eq!(template_relocations.len(), 2);
    let (rows, descriptor_source, push, readback, signal, relocations, extra) =
        aliases[1].take().unwrap().into_parts();
    assert_eq!(rows.len(), ROWS as usize);
    assert_eq!(descriptor_source.len(), DESCRIPTORS as usize);
    assert_eq!(push.len(), (PUSH / 4) as usize);
    assert_eq!(readback.len(), (READBACK / 8) as usize);
    assert_eq!(signal.len(), (SIGNAL / 4) as usize);
    assert_eq!(relocations.len(), 2);
    assert_eq!(extra.len(), (EXTRA / 8) as usize);
    drop(slots);
}
struct Scratch {
    base: u64,
    used: u64,
    bytes: u64,
}
impl Scratch {
    fn take(&mut self, bytes: u64) -> u64 {
        let at = (self.used + 255) & !255;
        self.used = at + bytes;
        assert!(self.used <= self.bytes);
        self.base + at
    }
}
fn staging<'a>(
    frame: &'a Mapping,
    resident: &'a Mapping,
    stage: &'a mut [u8],
    push: &'a mut [u32],
    signal: &'a UnsafeCell<u32>,
    local: LocalStorage,
    timing: Option<modelos_core::gpu::program::Timing<'a>>,
) -> Storage<'a> {
    Storage {
        descriptors: MappedRange::new(resident, 0, 4 << 20).unwrap(),
        descriptor_source: Some(MappedRange::new(frame, 0, 4 << 20).unwrap()),
        descriptor_bytes: stage,
        push: MappedRange::new(frame, 4 << 20, 32768).unwrap(),
        push_words: push,
        signal: MappedRange::new(frame, (4 << 20) + 32768, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows: DriverWindows {
            shared: 0x5000000000,
            local: 0x5800000000,
        },
        local,
        timing,
        initialize_context: true,
    }
}

fn preparation_capacity(layout: PreparationLayout) -> u64 {
    let mut total = 0u64;
    let mut add = |region: PreparationRegion| {
        total = total
            .checked_add(region.bytes)
            .and_then(|bytes| bytes.checked_add(region.alignment.max(1)))
            .unwrap();
    };
    add(layout.template_descriptors);
    add(layout.template_push);
    add(layout.template_relocations);
    for slot in layout.slots.into_iter().flatten() {
        add(slot.rows);
        add(slot.descriptor_source);
        add(slot.descriptors);
        add(slot.push);
        add(slot.readback);
        add(slot.signal);
        add(slot.relocations);
        add(slot.extra);
    }
    total.max(4096)
}

fn preparation_alignment(layout: PreparationLayout) -> usize {
    let mut alignment = 1u64;
    let mut add = |region: PreparationRegion| alignment = alignment.max(region.alignment);
    add(layout.template_descriptors);
    add(layout.template_push);
    add(layout.template_relocations);
    for slot in layout.slots.into_iter().flatten() {
        add(slot.rows);
        add(slot.descriptor_source);
        add(slot.descriptors);
        add(slot.push);
        add(slot.readback);
        add(slot.signal);
        add(slot.relocations);
        add(slot.extra);
    }
    usize::try_from(alignment).unwrap()
}

unsafe fn preparation_alias<'a, T>(
    mapping: &'a Mapping,
    cpu: *mut u8,
    cursor: &mut u64,
    region: PreparationRegion,
) -> PreparationAlias<'a, T> {
    let alignment = region.alignment.max(core::mem::align_of::<T>() as u64);
    *cursor = cursor.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    let offset = *cursor;
    *cursor = cursor.checked_add(region.bytes).unwrap();
    assert_eq!(region.bytes % core::mem::size_of::<T>() as u64, 0);
    let range = if region.bytes == 0 {
        None
    } else {
        Some(MappedRange::new(mapping, offset, region.bytes).unwrap())
    };
    let values = core::slice::from_raw_parts_mut(
        cpu.add(offset as usize).cast::<T>(),
        region.bytes as usize / core::mem::size_of::<T>(),
    );
    PreparationAlias::from_parts(range, values).unwrap()
}

unsafe fn preparation_range<'a>(
    mapping: &'a Mapping,
    cursor: &mut u64,
    region: PreparationRegion,
) -> Option<MappedRange<'a>> {
    let alignment = region.alignment.max(1);
    *cursor = cursor.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    let offset = *cursor;
    *cursor = cursor.checked_add(region.bytes).unwrap();
    (region.bytes != 0).then(|| MappedRange::new(mapping, offset, region.bytes).unwrap())
}

unsafe fn preparation_binding<'a>(
    layout: PreparationLayout,
    mapping: &'a Mapping,
    cpu: &'a mut [u8],
    identity: modelos_core::model::ProgramBindingIdentity,
) -> modelos_core::model::PreparationBinding<'a> {
    use modelos_core::gpu::program::RelocationSlot;

    let alignment = preparation_alignment(layout);
    let address = cpu.as_mut_ptr() as usize;
    let aligned = address.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    assert!(aligned + mapping.bytes() as usize <= address + cpu.len());
    let pointer = aligned as *mut u8;
    let mut cursor = 0u64;
    let template = PreparationTemplate::new(
        preparation_alias::<u8>(mapping, pointer, &mut cursor, layout.template_descriptors),
        preparation_alias::<u32>(mapping, pointer, &mut cursor, layout.template_push),
        preparation_alias::<RelocationSlot>(
            mapping,
            pointer,
            &mut cursor,
            layout.template_relocations,
        ),
    );
    let mut slots = [None, None];
    for (out, slot) in slots.iter_mut().zip(layout.slots) {
        let Some(slot) = slot else { continue };
        *out = Some(PreparationSlot::new(
            preparation_alias::<UnsafeCell<u8>>(mapping, pointer, &mut cursor, slot.rows),
            preparation_alias::<u8>(mapping, pointer, &mut cursor, slot.descriptor_source),
            preparation_range(mapping, &mut cursor, slot.descriptors),
            preparation_alias::<u32>(mapping, pointer, &mut cursor, slot.push),
            preparation_alias::<UnsafeCell<i64>>(mapping, pointer, &mut cursor, slot.readback),
            preparation_alias::<UnsafeCell<u32>>(mapping, pointer, &mut cursor, slot.signal),
            preparation_alias::<RelocationSlot>(mapping, pointer, &mut cursor, slot.relocations),
            preparation_alias::<UnsafeCell<u64>>(mapping, pointer, &mut cursor, slot.extra),
        ));
    }
    assert!(cursor <= mapping.bytes());
    modelos_core::model::PreparationBinding::new(
        PreparationHandoff::new(layout, template, slots).unwrap(),
        identity,
    )
}
fn actual(counts: &[u32], sample: bool, automatic: bool, bridge: bool) {
    actual_image(
        &paths::present(paths::native_image("0.6b")),
        counts,
        sample,
        automatic,
        bridge,
    );
}
fn actual_image(path: &str, counts: &[u32], sample: bool, automatic: bool, bridge: bool) {
    actual_image_budget(path, counts, sample, automatic, bridge, 2);
}
fn actual_image_budget(
    path: &str,
    counts: &[u32],
    sample: bool,
    automatic: bool,
    bridge: bool,
    automatic_budget: u32,
) {
    actual_image_pool(
        path,
        counts,
        sample,
        automatic,
        bridge,
        automatic_budget,
        false,
        None,
    );
}
fn actual_image_pool(
    path: &str,
    counts: &[u32],
    sample: bool,
    automatic: bool,
    bridge: bool,
    automatic_budget: u32,
    retained_pool: bool,
    state_tokens: Option<u32>,
) {
    actual_image_projection(
        path,
        counts,
        sample,
        automatic,
        bridge,
        automatic_budget,
        retained_pool,
        state_tokens,
        false,
        None,
    )
}
fn actual_image_projection(
    path: &str,
    counts: &[u32],
    sample: bool,
    automatic: bool,
    bridge: bool,
    automatic_budget: u32,
    retained_pool: bool,
    state_tokens: Option<u32>,
    projection: bool,
    prefill_replays: Option<&[u32]>,
) {
    let (h, d, data) = current(path);
    let directory = h.bind(&d).unwrap();
    let mut owner = Owner::new();
    let weights = owner.map(0x100000000, h.weights().bytes);
    let rotary = owner.map(0x1000000000, h.rotary().bytes);
    let parts = [
        MappedPart {
            more: &[],
            source: h.weights(),
            mapping: &weights,
        },
        MappedPart {
            more: &[],
            source: h.rotary(),
            mapping: &rotary,
        },
    ];
    let selected =
        modelos_models::qwen3::Model::bind(NativeBinding::new(directory, &parts).unwrap()).unwrap();
    use modelos_core::model::activation::Factory;
    let context_layout = modelos_models::activation::FACTORY
        .native_layout(&directory)
        .unwrap();
    assert!(context_layout.align() <= std::mem::align_of::<u64>());
    let mut context_words = vec![0xa5a5_a5a5_a5a5_a5a5u64; context_layout.size().div_ceil(8)];
    let context_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            context_words.as_mut_ptr().cast::<u8>(),
            context_layout.size(),
        )
    };
    assert!(unsafe {
        modelos_models::activation::FACTORY.bind_native(
            NativeBinding::new(directory, &parts).unwrap(),
            &mut context_bytes[..context_layout.size() - 1],
        )
    }
    .is_err());
    assert!(context_bytes.iter().all(|b| *b == 0xa5));
    let os_model = unsafe {
        modelos_models::activation::FACTORY.bind_native(
            NativeBinding::new(directory, &parts).unwrap(),
            context_bytes,
        )
    }
    .unwrap();
    let model = &selected;
    let facts = model.facts();
    let payload = ProgramPayload::new(h.programs(), &data).unwrap();
    payload.validate(&directory).unwrap();
    let sources: Vec<_> = model.programs().map(Result::unwrap).collect();
    let mut code = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let mut va = 0x2000000000;
    // A module named by several programs is mapped once, by its first
    // program (`upload::owner`); the others name that same mapping.
    let programs = modelos_core::image::Programs::Native(directory);
    let mut slot = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        let module = gpu::Cubin::parse(payload.module(*s).unwrap()).unwrap();
        let bytes = if s.function_only {
            module
                .function_offset(std::str::from_utf8(s.entry).unwrap())
                .unwrap();
            0
        } else {
            let p = gpu::entry::requirements(module, std::str::from_utf8(s.entry).unwrap())
                .unwrap_or_else(|e| {
                    panic!(
                        "actual0.6 kernel {}: {e:?}",
                        String::from_utf8_lossy(s.role)
                    )
                });
            max_local = max_local.max(p.local_bytes.div_ceil(16) * 16);
            p.constant0_bytes
        };
        let first = modelos_core::image::modules::upload::owner(&programs, i).unwrap();
        if first == i {
            let mapping = owner.map(va, module.image_bytes().unwrap() as u64);
            va += (mapping.bytes() + ((2 << 20) - 1)) & !((2 << 20) - 1);
            slot.push(code.len());
            code.push(mapping);
        } else {
            slot.push(slot[first]);
        }
        templates.push(vec![0; bytes]);
    }
    let code_refs: Vec<_> = slot.iter().map(|&k| &code[k]).collect();
    let modules =
        modelos_core::image::modules::upload::Modules::new(programs, payload, &code_refs).unwrap();
    let uploaded = model_modules::upload(&mut owner, modules);
    let functions: Vec<_> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.function_only)
        .map(|(i, _)| uploaded.function(i).unwrap())
        .collect();
    let frame = owner.map_in(memory::Tier::Ram, 0x4000000000, (4 << 20) + 65536);
    let resident = owner.map(0x4100000000, 4 << 20);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let entries: Vec<_> = sources
        .iter()
        .zip(&mut templates)
        .enumerate()
        .filter(|(_, (s, _))| !s.function_only)
        .map(|(i, (_, template))| {
            uploaded
                .entry(i, template, frame.virtual_address(), &windows)
                .unwrap()
        })
        .collect();
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    let work_map = owner.map(0x9000000000, 4 << 30);
    let mut scratch = Scratch {
        base: work_map.virtual_address(),
        used: 0,
        bytes: work_map.bytes(),
    };
    let rows: u32 = counts.iter().sum();
    let outputs = counts.len() as u32;
    let hidden = u64::from(facts.hidden);
    let kv = u64::from(facts.kv_heads) * u64::from(facts.head_dim);
    let phase = u32::from(counts.iter().all(|&n| n == 1));
    let leading = if phase == 1 {
        0
    } else {
        counts.iter().take_while(|&&n| n == 1).count() as u32
    };
    let work: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(i, &count)| Work {
            handle: Handle {
                slot: i as u32,
                generation: 1,
            },
            request: i as u32 + 1,
            position: if !sample {
                13
            } else if phase == 1 || i < (leading as usize) {
                7
            } else {
                0
            },
            token: if sample && phase == 0 && i >= leading as usize {
                0
            } else {
                7
            },
            count,
        })
        .collect();
    let prompt_lengths: Vec<u32> = work
        .iter()
        .map(|w| model_owner::prompt_length(*w, !sample))
        .collect();
    let output_budget = if automatic { automatic_budget } else { 1 };
    let kv_slots = retained_pool
        .then(|| {
            let target = state_tokens.unwrap_or(
                modelos_models::qwen3::execution::activation::StateLayout::for_model(&selected)
                    .unwrap()
                    .kv_tokens,
            );
            let state =
                modelos_core::model::activation::Model::state_layout_for_tokens(os_model, target)
                    .unwrap();
            assert!(state.kv_tokens <= facts.kv_slots - 1);
            u64::from(state.kv_tokens) + 1
        })
        .unwrap_or_else(|| {
            if let Some(rows) = prefill_replays {
                // One physical pool serves every fresh replay, including
                // its largest shape; Requests release it between submissions.
                return 3 + u64::from(*rows.iter().max().unwrap() + output_budget);
            }
            3 + prompt_lengths
                .iter()
                .map(|n| u64::from(n + output_budget))
                .sum::<u64>()
        });
    let tensor_bytes = (kv_slots * kv * 2 + 255) & !255;
    let mut kv_pool = if state_tokens.is_some() {
        let backing = memory::KvBacking::reserve(
            &mut owner.memory,
            memory::Tier::Vram,
            (tensor_bytes * 2 * u64::from(facts.layers) + 4095) & !4095,
            2 << 20,
            (kv_slots - 1) as u32,
            1,
        )
        .unwrap();
        let charge = owner.memory.stats(memory::Tier::Vram).allocated_bytes;
        let pool = memory::KvPool::<1024>::from_backing(&owner.memory, backing)
            .ok()
            .unwrap();
        assert_eq!(
            owner.memory.stats(memory::Tier::Vram).allocated_bytes,
            charge
        );
        pool
    } else {
        memory::KvPool::<1024>::allocate(
            &mut owner.memory,
            memory::Tier::Vram,
            (tensor_bytes * 2 * u64::from(facts.layers) + 4095) & !4095,
            2 << 20,
            (kv_slots - 1) as u32,
            1,
        )
        .unwrap()
    };
    let kv_map = owner.map_object(kv_pool.object(), 0x9800000000);
    let mut kv_scratch = Scratch {
        base: kv_map.virtual_address(),
        bytes: kv_map.bytes(),
        used: 0,
    };
    let mut layers = Vec::new();
    for i in 0..facts.layers {
        let w = model.layer(i).unwrap();
        layers.push(Layer {
            input_norm: w.input_norm.address,
            qkv_weight: w.qkv.address,
            q_norm: w.query_norm.address,
            k_norm: w.key_norm.address,
            k: kv_scratch.take(kv_slots * kv * 2),
            v: kv_scratch.take(kv_slots * kv * 2),
            output_weight: w.output.address,
            post_norm: w.output_norm.address,
            gate_up_weight: w.gate_up.address,
            down_weight: w.down.address,
        });
    }
    let token_map = owner.map_in(memory::Tier::Ram, 0xb000000000, u64::from(facts.batch) * 8);
    let token_cells: Vec<_> = (0..facts.batch).map(|_| UnsafeCell::new(-1i64)).collect();
    let mut f = Forward {
        config: ForwardConfig {
            rows,
            outputs,
            down_splits: 1,
            device_cores: 170,
            max_sequences: facts.rows,
            metadata_shared: model.program(b"metadata").unwrap().dynamic_shared,
            epsilon_bits: facts.epsilon_bits,
            attention_maximum: facts.attention_maximum,
            phase,
            max_extend: *counts.iter().max().unwrap(),
            kv_slots,
            ids: scratch.take(u64::from(rows) * 8),
            positions: scratch.take(u64::from(rows) * 8),
            slots: scratch.take(u64::from(rows) * 8),
            lengths: scratch.take(u64::from(outputs) * 4),
            indptr: scratch.take(u64::from(outputs + 1) * 4),
            indices: scratch.take(kv_slots * 8),
            splits: scratch.take(u64::from(outputs) * 4),
            uneven: scratch.take(u64::from(outputs) * 4),
            residual: scratch.take(u64::from(rows) * hidden * 2),
            hidden: scratch.take(u64::from(rows) * hidden * 2),
            qkv: scratch.take(
                u64::from(rows)
                    * (u64::from(facts.query_heads) + 2 * u64::from(facts.kv_heads))
                    * u64::from(facts.head_dim)
                    * 2,
            ),
            attention: scratch.take(
                u64::from(rows) * u64::from(facts.query_heads) * u64::from(facts.head_dim) * 2,
            ),
            gate_up: scratch.take(u64::from(rows) * u64::from(facts.intermediate) * 4),
            activation: scratch.take(u64::from(rows) * u64::from(facts.intermediate) * 2),
            mid: scratch.take(
                u64::from(rows)
                    * u64::from(facts.query_heads)
                    * u64::from(facts.attention_maximum)
                    * u64::from(facts.head_dim)
                    * 4,
            ),
            lse: scratch.take(
                u64::from(rows)
                    * u64::from(facts.query_heads)
                    * u64::from(facts.attention_maximum)
                    * 4,
            ),
            partial: scratch.take(
                (u64::from(rows) * u64::from(facts.intermediate) * 4)
                    .max(u64::from(outputs) * u64::from(facts.vocab) * 4),
            ),
            selected: scratch.take(u64::from(outputs) * hidden * 2),
            logits: scratch.take(u64::from(outputs) * u64::from(facts.vocab) * 2),
            tokens: token_map.virtual_address(),
            embedding: model.embedding().unwrap().address,
            rope: model.rotary().unwrap().address,
            final_norm: model.final_norm().unwrap().address,
            head: model.head().unwrap().address,
            logits_f32: scratch.take(u64::from(outputs) * u64::from(facts.vocab) * 4),
            counters: scratch.take(u64::from(outputs) * 8),
            counter_zero: scratch.take(u64::from(outputs) * 8),
            qo: scratch.take(u64::from(outputs + 1) * 8),
            layer_count: facts.layers,
            hidden_size: facts.hidden,
            intermediate_size: facts.intermediate,
            query_heads: facts.query_heads,
            kv_heads: facts.kv_heads,
            head_dim: facts.head_dim,
            vocab_size: facts.vocab,
            decode_rows: leading,
            norm_abi: 1,
        },
        layers: &layers,
    };
    let mut end = 0;
    let last: Vec<_> = counts
        .iter()
        .map(|n| {
            end += n;
            end - 1
        })
        .collect();
    let contiguous = last.windows(2).all(|rows| rows[1] == rows[0] + 1);
    if contiguous {
        f.selected = f.hidden + u64::from(last[0]) * u64::from(facts.hidden) * 2;
    }
    let mut stage = vec![0; 4 << 20];
    let mut push = vec![0; 8192];
    let signal = UnsafeCell::new(0);
    #[repr(align(16))]
    struct Reports([UnsafeCell<u64>; 4]);
    let reports = Reports(std::array::from_fn(|_| UnsafeCell::new(0)));
    let timing = if bridge {
        Some(
            unsafe {
                modelos_core::gpu::program::Timing::after_mapping(
                    MappedRange::new(&frame, (4 << 20) + 32768 + 16, 32).unwrap(),
                    &reports.0,
                )
            }
            .unwrap(),
        )
    } else {
        None
    };
    let key = Key {
        program: 19,
        segment: 0,
        bindings: 7,
    };
    let operands = [&work_map, &token_map, &kv_map];
    let mut reference = Vec::new();
    f.build_reference(&last, None, None, sample, |op| {
        reference.push(native_commands::own(&op));
        Ok(())
    })
    .unwrap();
    let mut composed = Vec::new();
    let (mut kernels, mut copies) = (0, 0);
    let mut sink = |op: Op<'_>| {
        composed.push(native_commands::own(&op));
        match op {
            Op::Kernel(call) => {
                kernels += 1;
                let entry = entries
                    .iter()
                    .find(|e| e.source().role == call.role.name().as_bytes())
                    .unwrap();
                assert_eq!(
                    call.parameters.len(),
                    entry.resources().parameter_bytes as usize,
                    "actual {} argument ABI",
                    call.role.name()
                );
            }
            Op::Copy { .. } => copies += 1,
            Op::Write { .. } => panic!("unexpected write"),
        };
        Ok(())
    };
    if sample {
        f.build(&last, &mut sink).unwrap();
    } else {
        f.build_hidden(&last, &mut sink).unwrap();
    }
    assert_eq!(composed, reference, "dense graph and original command walk");
    macro_rules! compile {
        ($plan:expr,$last:expr,$registry:expr,$storage:expr,$work:expr,$operands:expr$(,)?) => {
            if sample {
                model.compile_native($plan, $last, $registry, $storage, key, $work, $operands)
            } else {
                model.compile_native_forward(
                    $plan, $last, $registry, $storage, key, $work, $operands,
                )
            }
        };
    }
    let registry = Registry {
        entries: &entries,
        functions: &functions,
    };
    let mut wrong_last = last.clone();
    wrong_last[0] = rows;
    assert!(compile!(
        &f,
        &wrong_last,
        registry,
        staging(&frame, &resident, &mut stage, &mut push, &signal, local, timing),
        &work,
        &operands
    )
    .is_err());
    if copies != 0 {
        assert!(compile!(
            &f,
            &last,
            registry,
            staging(&frame, &resident, &mut stage, &mut push, &signal, local, timing),
            &work,
            &[]
        )
        .is_err());
    }
    if phase == 0 && f.max_extend > 1 {
        let truncated = Forward {
            config: ForwardConfig {
                max_extend: 1,
                ..f.config
            },
            layers: &layers,
        };
        assert!(compile!(
            &truncated,
            &last,
            registry,
            staging(&frame, &resident, &mut stage, &mut push, &signal, local, timing),
            &work,
            &operands
        )
        .is_err());
    }
    let compiled = compile!(
        &f,
        &last,
        registry,
        staging(&frame, &resident, &mut stage, &mut push, &signal, local, timing),
        &work,
        &operands,
    )
    .unwrap();
    assert_eq!(compiled.kernel_count(), kernels);
    let capacity = model.native_staging_layout(registry).unwrap();
    assert!(compiled.kernel_count() as usize <= capacity.kernels);
    assert!(compiled.descriptor_bytes().len() <= capacity.descriptors);
    assert!(compiled.push_words().len() <= capacity.push_words);
    assert_eq!(compiled.copy_count(), copies + 1);
    if sample && contiguous {
        assert_eq!(
            compiled.root_count(),
            1,
            "original dependent forward stays one compute root"
        );
        assert!(
            copies <= 1,
            "only a required independent sampler-counter copy remains"
        );
    }
    if !sample {
        assert_eq!(copies, 0);
    }
    if sample && !contiguous {
        assert!(copies > 0);
    }
    assert_eq!(
        compiled.tokens_address(),
        if sample { Some(f.tokens) } else { None }
    );
    assert_eq!(
        compiled.push_words().len(),
        23 + ((compiled.root_count() - 1) as usize) * 16
            + (copies as usize + 1) * 23
            + if timing.is_some() {
                modelos_core::gpu::program::Timing::PUSH_WORDS
            } else {
                0
            }
    );
    if !sample {
        assert_eq!(
            compiled.product(),
            qwen3::program::Product::Hidden(f.hidden)
        );
    }
    let mut retained = vec![
        &weights, &rotary, &frame, &resident, &local_map, &work_map, &token_map, &kv_map,
    ];
    retained.extend(code.iter());
    let submissions = [unsafe { compiled.submission(&retained) }.unwrap()];
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut bell = [0u32; 37];
    let mut pending = [Pending::FREE; 3];
    let mut flights = [Flight::FREE; 3];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 4,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 3),
        )
    }
    .unwrap();
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = compiled.step(21, 0).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(userd[35], 1);
    assert_eq!(device.poll(), Ok(None));
    // Neither a compute-run release nor a CE intermediate release may retire
    // the only native ticket or make the owner's output ready.
    for intermediate in if sample { &[1, 2][..] } else { &[][..] } {
        unsafe { std::ptr::write_volatile(signal.get(), *intermediate) };
        assert_eq!(device.poll(), Ok(None));
        assert_eq!(step.status(), Status::Running);
    }
    unsafe {
        std::ptr::write_volatile(reports.0[1].get(), 100);
        std::ptr::write_volatile(reports.0[3].get(), 350);
        std::ptr::write_volatile(signal.get(), 91);
    }
    let completion = device.poll().unwrap().unwrap();
    assert_eq!(completion.busy_ns, if timing.is_some() { 250 } else { 0 });
    step.complete(0, completion).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert!(device.into_channel().is_ok());
    println!("actual native model key={} {counts:?}: {rows}rows/{outputs}Requests -> {} kernels/{} CE copies/{}roots/{}words, {}B workspace, one Step/post; CPU only",facts.key,kernels,copies,compiled.root_count(),compiled.push_words().len(),scratch.used);
    drop(submissions);
    drop(compiled);
    if sample {
        let alias = owner.alias(&work_map, 0xa000000000);
        let aliased = Forward {
            config: ForwardConfig {
                selected: alias.virtual_address()
                    + (f.hidden - work_map.virtual_address())
                    + u64::from(last[0]) * hidden * 2,
                ..f.config
            },
            layers: &layers,
        };
        let aliased_operands = [&work_map, &alias];
        assert!(compile!(
            &aliased,
            &last,
            registry,
            staging(&frame, &resident, &mut stage, &mut push, &signal, local, timing),
            &work,
            &aliased_operands
        )
        .is_err());
        owner.unmap(alias);
    }
    let mut fifo_for_owner = [0u64; 4];
    let mut userd_for_owner = [0u32; 36];
    let mut bell_for_owner = [0u32; 37];
    let mut pending_for_owner = [Pending::FREE; 3];
    let mut flights_for_owner = [Flight::FREE; 3];
    let mut channel_for_owner = || {
        unsafe {
            Channel::inherit_fenced(
                Aliases {
                    fifo: fifo_for_owner.as_mut_ptr(),
                    entries: 4,
                    userd: userd_for_owner.as_mut_ptr(),
                    userd_bytes: 144,
                    doorbell: bell_for_owner.as_mut_ptr(),
                    doorbell_bytes: 148,
                    token: 9,
                },
                memory::table::Table::from_raw_parts(pending_for_owner.as_mut_ptr(), 3),
            )
        }
        .unwrap()
    };
    let input_arena_layout =
        modelos_models::qwen3::execution::InputsLayout::new(facts.sequence, facts.batch as usize)
            .unwrap();
    let prompt_bytes = input_arena_layout.bytes;
    let prompt_map = owner.map_in(memory::Tier::Ram, 0xc000000000, prompt_bytes as u64);
    let mut prompt_cells = vec![0u64; prompt_bytes.div_ceil(8)];
    retained.push(&prompt_map);
    // Actual ObjectMemory allocation/pins and PTE mapping, but physical pool
    // initialization, its CPU alias and device/MMU visibility are EMULATED.
    let mut kv_source =
        unsafe { memory::PoolSource::after_pool_init(&mut owner.memory, &mut kv_pool) }.unwrap();
    let inputs = if bridge {
        unsafe {
            modelos_core::model::activation::Model::initialize_inputs(
                os_model,
                MappedRange::new(&prompt_map, 0, prompt_bytes as u64).unwrap(),
                &mut prompt_cells,
                &mut kv_source,
            )
        }
        .unwrap();
        None
    } else {
        Some(
            unsafe {
                modelos_models::qwen3::execution::Inputs::after_mapping(
                    MappedRange::new(&prompt_map, 0, prompt_bytes as u64).unwrap(),
                    &mut prompt_cells,
                    facts.sequence,
                    facts.batch as usize,
                    &mut kv_source,
                )
            }
            .unwrap(),
        )
    };

    let decode_rows = if phase == 1 {
        work.len() as u32
    } else {
        leading
    };
    let input_layout = qwen3::native::metadata::Layout::for_work(&work, decode_rows).unwrap();
    // Automatic successor shapes use the same Image/pool upper footprint as
    // activation, not just the first manual Work's serialized byte count.
    let input_bytes = if automatic {
        qwen3::native::metadata::Layout::capacity(facts.rows, facts.batch, (kv_slots - 1) as u32)
            .unwrap()
    } else {
        input_layout.bytes
    };
    let input_map = owner.map_in(memory::Tier::Ram, 0xd000000000, input_bytes);
    let metadata_map = owner.map(0xe000000000, input_bytes);
    let input_cells: Vec<_> = (0..input_bytes).map(|_| UnsafeCell::new(0xa5u8)).collect();
    // Expected logical IDs follow the SAME broker's admission order, including
    // its page granularity; these tables are observations, never reservations.
    let mut next_slot = 1u32;
    let slot_tables: Vec<Vec<u32>> = work
        .iter()
        .map(|w| {
            let demand = model_owner::prompt_length(*w, !sample) + 1;
            let start = next_slot;
            next_slot += demand.div_ceil(1) * 1;
            (start..start + demand).collect()
        })
        .collect();
    let alias = owner.alias(&input_map, 0xf000000000);
    assert!(
        unsafe {
            modelos_models::qwen3::execution::NativeInputs::after_mapping(
                MappedRange::new(&input_map, 0, input_bytes).unwrap(),
                &input_cells,
                MappedRange::new(&alias, 0, input_bytes).unwrap(),
                MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
            )
        }
        .is_err(),
        "different VA of the same physical source cannot become a copy target"
    );
    owner.unmap(alias);
    assert!(unsafe {
        modelos_models::qwen3::execution::NativeInputs::after_mapping(
            MappedRange::new(&input_map, 0, input_bytes).unwrap(),
            &input_cells,
            MappedRange::new(&metadata_map, 0, input_bytes - 1).unwrap(),
            MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
        )
    }
    .is_err());
    let metadata = unsafe {
        modelos_models::qwen3::execution::NativeInputs::after_mapping(
            MappedRange::new(&input_map, 0, input_bytes).unwrap(),
            &input_cells,
            MappedRange::new(&metadata_map, 0, input_bytes).unwrap(),
            MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
        )
    }
    .unwrap();
    let native_inputs = &metadata;
    retained.push(&input_map);
    retained.push(&metadata_map);
    let activation = model_owner::activation();
    let readback = if bridge {
        unsafe {
            modelos_core::model::activation::Model::initialize_metadata(
                os_model,
                MappedRange::new(&input_map, 0, input_bytes).unwrap(),
                &input_cells,
                MappedRange::new(&metadata_map, 0, input_bytes).unwrap(),
                MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
            )
        }
        .unwrap();
        unsafe {
            modelos_core::model::activation::Model::initialize_output(
                os_model,
                MappedRange::new(&token_map, 0, u64::from(facts.batch) * 8).unwrap(),
                &token_cells,
            )
        }
        .unwrap();
        None
    } else {
        Some(
            unsafe {
                modelos_models::qwen3::execution::Readback::after_mapping(
                    MappedRange::new(&token_map, 0, u64::from(facts.batch) * 8).unwrap(),
                    &token_cells,
                )
            }
            .unwrap(),
        )
    };

    let image = modelos_core::Image::native(&model.envelope().unwrap(), h.weights().bytes)
        .unwrap()
        .named(model.name().unwrap())
        .unwrap();
    let recipe = modelos_models::qwen3::execution::activation::ExecutionLayout::for_model(
        &selected, registry,
    )
    .unwrap();
    let state =
        modelos_models::qwen3::execution::activation::StateLayout::for_model(&selected).unwrap();
    assert_eq!(state.kv_tokens, facts.sequence.min(facts.kv_slots - 1));
    let limit = modelos_core::model::activation::Model::state_layout_for_tokens(os_model, u32::MAX)
        .unwrap();
    assert_eq!(limit.kv_tokens, facts.kv_slots - 1);
    assert!(limit.kv_bytes >= state.kv_bytes && limit.metadata_bytes >= state.metadata_bytes);
    assert!(modelos_core::model::activation::Model::state_layout_for_tokens(os_model, 0).is_err());
    assert_eq!(
        state.kv_bytes,
        state.kv_stride * 2 * u64::from(facts.layers)
    );
    assert_eq!(
        recipe.staging.descriptors,
        model.native_staging_layout(registry).unwrap().descriptors
    );
    assert!(recipe.frame.align() <= core::mem::align_of::<u64>());
    let mut argument_words = vec![0xa5a5_a5a5_a5a5_a5a5u64; recipe.frame.size().div_ceil(8)];
    let argument_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            argument_words.as_mut_ptr().cast::<u8>(),
            argument_words.len() * 8,
        )
    };
    // Refuse undersized CPU and KV extents before writing the caller's frame.
    assert!(unsafe {
        recipe.initialize(
            &selected,
            &mut argument_bytes[..recipe.frame.size() - 1],
            MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
            tensor_bytes,
        )
    }
    .is_err());
    assert!(unsafe {
        recipe.initialize(
            &selected,
            argument_bytes,
            MappedRange::new(&kv_map, 0, tensor_bytes).unwrap(),
            tensor_bytes,
        )
    }
    .is_err());
    assert!(argument_bytes.iter().all(|b| *b == 0xa5));
    let arguments = if bridge {
        unsafe {
            modelos_core::model::activation::Model::initialize_arguments(
                os_model,
                registry,
                argument_bytes,
                MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
                tensor_bytes,
            )
        }
        .unwrap();
        None
    } else {
        Some(
            unsafe {
                recipe.initialize(
                    &selected,
                    argument_bytes,
                    MappedRange::new(&kv_map, 0, kv_map.bytes()).unwrap(),
                    tensor_bytes,
                )
            }
            .unwrap(),
        )
    };
    let generated_forward = arguments.as_ref().map(|arguments| {
        assert_eq!(arguments.layers.len(), layers.len());
        for (actual, expected) in arguments.layers.iter().zip(&layers) {
            assert_eq!(
                (actual.k, actual.v, actual.down_weight),
                (expected.k, expected.v, expected.down_weight)
            );
        }
        arguments.forward
    });
    // Synthetic geometry exercises the owner port; this is not a live SM count.
    let simulated_compute_units = 11;
    let preparation_layout = modelos_core::model::activation::Model::preparation_layout(
        os_model,
        qwen3::arch::DENSE_DECODE_CLASS,
        registry,
        limit,
        simulated_compute_units,
    )
    .unwrap()
    .expect("dense Factory declares its fixed Program preparation");
    let preparation_mapping = owner.map_in(
        memory::Tier::Ram,
        0x1a000000000,
        preparation_capacity(preparation_layout),
    );
    let mut preparation_cpu = vec![
        0u8;
        preparation_mapping.bytes() as usize + preparation_alignment(preparation_layout)
    ];
    use modelos_core::model::{program::BindingDomain, ProgramBindingIdentity};
    let owner_id = modelos_core::ActivationStep::activation_id(&activation);
    let domain = BindingDomain::new(
        owner_id,
        prompt_map.object(),
        work_map.object(),
        frame.object(),
        resident.object(),
    )
    .unwrap();
    let identity = ProgramBindingIdentity::new(weights.object(), domain).unwrap();
    retained.push(&preparation_mapping);
    let preparation = unsafe {
        preparation_binding(
            preparation_layout,
            &preparation_mapping,
            &mut preparation_cpu,
            identity,
        )
    };
    let manual_preparation = if bridge {
        unsafe {
            modelos_core::model::activation::Model::initialize_program_preparation(
                os_model,
                owner_id,
                preparation,
            )
        }
        .unwrap();
        None
    } else {
        Some(
            modelos_models::qwen3::execution::preparation::ProgramPreparation::new(
                owner_id,
                preparation,
            )
            .unwrap(),
        )
    };
    let mut manual_runtime = std::mem::MaybeUninit::uninit();
    let binding = if bridge {
        unsafe {
            modelos_core::model::activation::Model::bind_execution(
                os_model,
                &activation,
                channel_for_owner(),
                37,
                &mut flights_for_owner,
                registry,
                staging(
                    &frame, &resident, &mut stage, &mut push, &signal, local, timing,
                ),
                &retained,
                MappedRange::new(&work_map, 0, work_map.bytes()).unwrap(),
                kv_slots as u32,
                simulated_compute_units,
            )
        }
        .ok()
        .unwrap()
    } else if automatic {
        let rounds = unsafe {
            arguments.unwrap().rounds(
                &selected,
                registry,
                MappedRange::new(&work_map, 0, work_map.bytes()).unwrap(),
                &metadata,
                kv_slots as u32,
                simulated_compute_units,
            )
        }
        .unwrap();
        let native = unsafe {
            qwen3::execution::Binding::after_activation(
                &activation,
                channel_for_owner(),
                37, // Synthetic fixture ID; production supplies the OS/runlist ID.
                &mut flights_for_owner,
                &selected,
                registry,
                staging(
                    &frame, &resident, &mut stage, &mut push, &signal, local, timing,
                ),
                &retained,
                readback.unwrap(),
                inputs.unwrap(),
                manual_preparation.as_ref().unwrap(),
            )
        }
        .ok()
        .unwrap()
        .with_native_rounds(rounds)
        .ok()
        .unwrap();
        manual_runtime
            .write(qwen3::execution::RuntimeSlot::new(native))
            .binding()
            .unwrap()
    } else {
        manual_runtime
            .write(qwen3::execution::RuntimeSlot::new(
                unsafe {
                    qwen3::execution::Binding::after_activation(
                        &activation,
                        channel_for_owner(),
                        37, // Synthetic fixture ID; production supplies the OS/runlist ID.
                        &mut flights_for_owner,
                        &selected,
                        registry,
                        staging(
                            &frame, &resident, &mut stage, &mut push, &signal, local, timing,
                        ),
                        &retained,
                        readback.unwrap(),
                        inputs.unwrap(),
                        manual_preparation.as_ref().unwrap(),
                    )
                }
                .ok()
                .unwrap(),
            ))
            .binding()
            .unwrap()
    };
    let round = modelos_models::qwen3::execution::Round {
        phase: if phase == 1 {
            modelos_core::Phase::Decode
        } else {
            modelos_core::Phase::Prefill
        },
        work: &work,
        plan: modelos_models::qwen3::execution::Plan {
            forward: &f,
            last_rows: &last,
            sample,
            inputs: &native_inputs,
        },
    };
    if automatic {
        if let Some(rows) = prefill_replays {
            model_owner::drive_prefill_replays(binding, image, round, &signal, &token_cells, rows);
        } else if projection {
            model_owner::drive_checkpoint(binding, image, round, kernels, &signal, &token_cells);
        } else if retained_pool {
            model_owner::drive_automatic_pressure(
                binding,
                image,
                round,
                &signal,
                &token_cells,
                output_budget,
                state_tokens.is_none(),
            );
        } else {
            model_owner::drive_automatic(
                binding,
                image,
                round,
                &signal,
                &token_cells,
                output_budget,
            );
        }
        if bridge {
            unsafe { os_model.retire() };
            assert_eq!(os_model.facts().key, facts.key);
            assert!(os_model.state_layout().is_err());
        }

        if work.len() == 1 && !projection && prefill_replays.is_none() {
            if let Some(generated_forward) = generated_forward {
                let f = unsafe { (&*generated_forward.get()).as_ref().unwrap() };
                assert_eq!(
                    (f.rows, f.outputs, f.phase, f.decode_rows, f.device_cores),
                    (1, 1, 1, 0, simulated_compute_units)
                );
                assert_eq!(f.down_splits, qwen3::native::workspace::DOWN_SPLITS);
                assert_eq!(
                    f.selected, f.hidden,
                    "automatic decode head reads the actual normalized row view"
                );
                assert_eq!(f.layers.len(), facts.layers as usize);
            }
            // The actual serializer consumed generated token17 at position128,
            // while the prior canonical Commit had consumed only the known prompt.
            let layout = qwen3::native::metadata::Layout::for_work(
                &[Work {
                    position: 128,
                    count: 1,
                    token: 17,
                    ..work[0]
                }],
                1,
            )
            .unwrap();
            let wide = |offset: u64| {
                u64::from_le_bytes(
                    (0..8)
                        .map(|i| unsafe { *input_cells[(offset + i) as usize].get() })
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap(),
                )
            };
            assert_eq!(
                (wide(layout.ids), wide(layout.positions), wide(layout.slots)),
                (17, 128, 129)
            );
        }
    } else {
        model_owner::drive(binding, image, round, kernels, &signal, &token_cells);
    }
    if !automatic {
        // The first active CB0 belongs to the original embedding (bank offset0).
        // Decode its REAL Image parameter base, rather than searching stale padding
        // for an address. Its TensorInfo input must name the newly prepared buffer.
        let embedding = entries
            .iter()
            .find(|entry| entry.source().role == b"embedding")
            .unwrap();
        let parameter = embedding.resources().parameter_base as usize + 432;
        assert_eq!(
            u64::from_le_bytes(stage[parameter..parameter + 8].try_into().unwrap()),
            metadata_map.virtual_address() + input_layout.ids
        );
        assert_ne!(metadata_map.virtual_address() + input_layout.ids, f.ids);
        // Inspect the input bytes the actual Engine prepared from reserve-owned
        // prompts, not the fixture's old scratch metadata or initial token=0.
        let bytes: Vec<_> = input_cells
            .iter()
            .map(|c| unsafe { std::ptr::read_volatile(c.get()) })
            .collect();
        let wide =
            |at: u64| u64::from_le_bytes(bytes[at as usize..at as usize + 8].try_into().unwrap());
        let mut row = 0;
        for (i, w) in work.iter().enumerate() {
            for p in w.position..w.position + w.count {
                assert_eq!(
                    wide(input_layout.ids + row * 8),
                    if i < (decode_rows as usize) {
                        w.token as u64
                    } else {
                        ((p + 7) % facts.vocab) as u64
                    }
                );
                assert_eq!(wide(input_layout.positions + row * 8), p as u64);
                assert_eq!(
                    wide(input_layout.slots + row * 8),
                    slot_tables[i][p as usize] as u64
                );
                row += 1;
            }
        }
        assert!(bytes
            [input_layout.counter_zero as usize..input_layout.counter_zero as usize + 4096]
            .iter()
            .all(|&b| b == 0));
        drop(native_inputs);
        drop(kv_source);
        assert_eq!(kv_pool.token_stats().allocated_bytes, 0);
        owner.unmap(kv_map);
        kv_pool.retire(&mut owner.memory).ok().unwrap();
        owner.retire(input_map);
        owner.retire(metadata_map);
        owner.retire(token_map);
    }
    owner.retire(prompt_map);
    drop(entries);
    drop(functions);
    drop(uploaded);
    drop(code_refs);
    drop(selected);
    for m in code {
        owner.retire(m);
    }
    owner.retire(weights);
    owner.retire(rotary);
    owner.retire(frame);
    owner.retire(resident);
    owner.retire(local_map);
    owner.retire(work_map);
}
fn run(counts: Vec<u32>, sample: bool) {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || actual(&counts, sample, false, false))
        .unwrap()
        .join()
        .unwrap();
}
#[test]
fn actual_native_decode5() {
    run(vec![1; 5], true);
}
#[test]
fn actual_native_prefill257() {
    run(vec![257], true);
}
#[test]
fn actual_native_mixed() {
    run(vec![1, 1, 1, 17, 65], true);
}
#[test]
fn actual_native_batched_prefill() {
    run(vec![64; 4], true);
}

#[test]
fn actual_native_continuation4097() {
    run(vec![4097], false);
}

#[test]
fn actual_native_single_prefill128() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| actual(&[128], true, true, false))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_factory_context_prefill128_decode1() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| actual(&[128], true, true, true))
        .unwrap()
        .join()
        .unwrap();
}

/// The same original factory, compiler and owner fixture on the sole 8B Image.
/// This is command/metadata and simulated-release coverage, not GPU arithmetic.
#[test]
fn actual_image_8b_factory_context_prefill128_decode1() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image(
                &paths::present(paths::native_image("8b")),
                &[128],
                true,
                true,
                true,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Real 8B Image/schema/module ABI and one owner Step; device math is emulated.
#[test]
fn actual_image_8b_batch16_decode() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image(
                &paths::present(paths::native_image("8b")),
                &[1; 16],
                true,
                false,
                false,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_8b_batch16_prefill_rows128() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image(
                &paths::present(paths::native_image("8b")),
                &[8; 16],
                true,
                false,
                false,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_8b_automatic_late_prefill_with_decode() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image(
                &paths::present(paths::native_image("8b")),
                &[8; 16],
                true,
                true,
                true,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A caller-sized owner event arena handles the actual 0.6B Image's B128.
/// Activation visibility, kernel math and release signals remain emulated.
#[test]
fn actual_image_06b_automatic_batch128_late_prefill_with_decode() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image(
                &paths::present(paths::native_image("0.6b")),
                &[2; 128],
                true,
                true,
                true,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Unequal functional prompts and a 32-token completion budget fit the same
/// private KV reservation demand as the first physical short-shape cohort.
#[test]
fn actual_image_06b_automatic_batch128_unequal_short_prompts() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let lengths = [1, 2, 3, 7, 17, 31, 32];
            let counts: Vec<_> = (0..128).map(|i| lengths[i % lengths.len()]).collect();
            actual_image_budget(
                &paths::present(paths::native_image("0.6b")),
                &counts,
                true,
                true,
                true,
                32,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Original 128/128 admission geometry over the actual Image's initial KV
/// footprint. The original owner/compiler and Memory release all reservations;
/// HTTP decoding is binary here and GPU math/MMU remain emulated.
#[test]
fn actual_image_06b_http128_waits_for_the_original_kv_pool() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image_pool(
                &paths::present(paths::native_image("0.6b")),
                &[128; 32],
                true,
                true,
                true,
                128,
                true,
                None,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Owner-selected physical capacity covers all original-length reservations.
/// Initial template rows obey the same Image bound; actual successors are
/// chunked by the automatic owner. Math/MMU/releases remain CPU-emulated.
#[test]
fn actual_image_06b_http128_uses_owner_selected_state_capacity() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            actual_image_pool(
                &paths::present(paths::native_image("0.6b")),
                &[128; 64],
                true,
                true,
                true,
                128,
                true,
                Some(128 * (128 + 128)),
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_06b_checkpoint_uses_the_bound_runtime_state_codec() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            actual_image_projection(
                &paths::present(paths::native_image("0.6b")),
                &[128],
                false,
                true,
                true,
                1,
                false,
                None,
                true,
                None,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_06b_full64_prompt_keeps_a_shorter_prefix_after_one_round() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            actual_image_projection(
                &paths::present(paths::native_image("0.6b")),
                &[64],
                false,
                true,
                true,
                1,
                false,
                None,
                true,
                None,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn actual_image_06b_reuses_drained_single_prefills_across_new_requests() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            actual_image_projection(
                &paths::present(paths::native_image("0.6b")),
                &[64],
                true,
                true,
                true,
                1,
                false,
                None,
                false,
                Some(&[64, 64, 64, 128, 128, 64, 64]),
            );
        })
        .unwrap()
        .join()
        .unwrap();
}
