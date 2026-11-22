// SPDX-License-Identifier: MIT
//! Original bootstrap metadata + actual ObjectMemory/PTE/Channel protocol.
//! CPU aliases/MMU/bootstrap/device DMA/release are explicitly simulated.
use modelos_core::{
    gpu::{
        bootstrap::{Context, Contexts, Doorbell, PendingStorage, Ram, Role},
        channel::Pending,
        execution::{Flight, GpuDevice, Key, Submission},
    },
    memory::{self, Kind, Tier},
    step::{Device, Node, Op, Step},
};
use std::cell::UnsafeCell;
#[path = "support/paths.rs"]
mod paths;
#[path = "support/gpu_program.rs"]
mod support;
/// The boot base's compiled plan, from `paths.toml`.
fn plan() -> String {
    paths::present(paths::boot_asset("compiled/plan.bin"))
}
fn first(tape: &[u8]) -> Vec<u8> {
    let mut at = 0;
    while at < tape.len() {
        let k = u32::from_le_bytes(tape[at..at + 4].try_into().unwrap());
        let n = u32::from_le_bytes(tape[at + 4..at + 8].try_into().unwrap()) as usize;
        if k == 30 {
            return tape[at + 24..at + 24 + n].to_vec();
        }
        at += 24 + n;
    }
    panic!("original bootstrap has no native context")
}
fn set(w: &mut [u8], i: usize, n: u64) {
    w[i * 8..i * 8 + 8].copy_from_slice(&n.to_le_bytes());
}
#[test]
fn original_bootstrap_records_and_native_identity_rejections() {
    let tape = std::fs::read(plan()).unwrap();
    let views = Contexts::parse(&tape).unwrap();
    assert!(!views.is_empty());
    assert_eq!(views.get(0).unwrap().role(), Role::Compute);
    let mut channels = Vec::new();
    for i in 0..views.len() {
        let c = views.get(i).unwrap();
        assert!(!channels.contains(&c.channel()));
        channels.push(c.channel());
        assert!(c.page(16).is_err());
        assert!(c.page(usize::MAX).is_err());
        assert_eq!(c.arena().bytes, 65536);
    }
    let wire = first(&tape);
    for (i, n) in [
        (0, 1),
        (7, 0),
        (8, u64::MAX - 4095),
        (10, 0),
        (31, u64::MAX - 4095),
        (34, 0),
        (35, 0),
    ] {
        let mut bad = wire.clone();
        set(&mut bad, i, n);
        assert!(Context::parse(&bad).is_err(), "wire field{i}");
    }
    let mut bad = wire.clone();
    let p = u64::from_le_bytes(bad[80..88].try_into().unwrap());
    set(&mut bad, 11, p);
    assert!(Context::parse(&bad).is_err());
    assert!(Context::parse(&wire[..287]).is_err());
    let mut duplicated = tape.clone();
    duplicated.extend_from_slice(&30u32.to_le_bytes());
    duplicated.extend_from_slice(&288u32.to_le_bytes());
    duplicated.extend_from_slice(&[0; 16]);
    duplicated.extend_from_slice(&wire);
    assert!(Contexts::parse(&duplicated).is_err());
    assert!(Contexts::parse(&tape[..tape.len() - 1]).is_err());
    println!(
        "actual original bootstrap {} bytes/{} context records; metadata only",
        tape.len(),
        views.len()
    );
}
unsafe fn bytes(words: &[UnsafeCell<u64>]) -> &[UnsafeCell<u8>] {
    std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8)
}
#[test]
fn same_memory_pins_reach_existing_channel_and_device_with_original_ce_packet() {
    let tape = std::fs::read(plan()).unwrap();
    let mut at = 0;
    let mut wire = loop {
        let kind = u32::from_le_bytes(tape[at..at + 4].try_into().unwrap());
        let n = u32::from_le_bytes(tape[at + 4..at + 8].try_into().unwrap()) as usize;
        let payload = &tape[at + 24..at + 24 + n];
        if kind == 30 && Context::parse(payload).unwrap().role() == Role::Copy {
            break payload.to_vec();
        }
        at += 24 + n;
    };
    let mut owner = support::Owner::new();
    let arena = owner
        .memory
        .allocate(Kind::Program, Tier::Ram, 65536, 4096)
        .unwrap();
    let error = owner
        .memory
        .allocate(Kind::Program, Tier::Ram, 4096, 4096)
        .unwrap();
    let physical = owner.memory.get(arena).unwrap().location.address;
    let error_pa = owner.memory.get(error).unwrap().location.address;
    for i in 0..16 {
        set(&mut wire, 10 + i, physical + i as u64 * 4096);
    }
    set(&mut wire, 31, error_pa);
    let context = Context::parse(&wire).unwrap();
    let arena_map = owner.map_object(arena, context.arena().address);
    let arena_lease = owner.memory.pin(arena).unwrap();
    let error_lease = owner.memory.pin(error).unwrap();
    let pending_object = owner
        .memory
        .allocate(
            Kind::Program,
            Tier::Ram,
            (1023 * std::mem::size_of::<Pending>()) as u64,
            64,
        )
        .unwrap();
    let pending_lease = owner.memory.pin(pending_object).unwrap();
    let arena_cpu: Vec<_> = (0..8192).map(|_| UnsafeCell::new(0u64)).collect();
    let error_cpu: Vec<_> = (0..512).map(|_| UnsafeCell::new(0u64)).collect();
    let arena_bytes = unsafe { bytes(&arena_cpu) };
    let error_bytes = unsafe { bytes(&error_cpu) };
    // Exact actual Memory leases; physical aliases and all initialization/MMU
    // fences are SIMULATED, as for the existing native module/Image fixtures.
    let arena_ram =
        unsafe { Ram::after_mapping(&owner.memory, &arena_lease, arena_bytes) }.unwrap();
    let error_ram =
        unsafe { Ram::after_mapping(&owner.memory, &error_lease, error_bytes) }.unwrap();
    assert_eq!(arena_ram.object(), arena);
    let mut pending = vec![Pending::FREE; 1023];
    pending[0].ticket = 55;
    let mut bell = vec![0u32; 16384];
    let doorbell =
        unsafe { Doorbell::after_mapping(context.doorbell().address, &mut bell) }.unwrap();
    let table =
        unsafe { PendingStorage::after_mapping(&owner.memory, &pending_lease, &mut pending) }
            .unwrap();
    let missing = [arena_ram];
    let (error_code, doorbell, table) = unsafe { context.inherit(&missing, doorbell, table) }
        .err()
        .unwrap();
    assert_eq!(error_code, modelos_core::gpu::Error::Missing);
    assert_eq!(table.entries()[0].ticket, 55);
    drop(missing);
    let ram = [
        unsafe { Ram::after_mapping(&owner.memory, &arena_lease, arena_bytes) }.unwrap(),
        error_ram,
    ];
    let userd = unsafe {
        arena_bytes
            .as_ptr()
            .cast::<u8>()
            .add(8192)
            .cast::<u32>()
            .cast_mut()
    };
    unsafe { std::ptr::write_volatile(userd.add(35), 1) };
    let (error_code, doorbell, table) = unsafe { context.inherit(&ram, doorbell, table) }
        .err()
        .unwrap();
    assert_eq!(error_code, modelos_core::gpu::Error::Busy);
    assert_eq!(table.entries()[0].ticket, 55);
    unsafe { std::ptr::write_volatile(userd.add(35), 0) };
    let channel = unsafe { context.inherit(&ram, doorbell, table) }
        .ok()
        .unwrap();
    assert_eq!(channel.depth(), 1023);
    assert_eq!(channel.engine(), Role::Copy);
    let release = unsafe {
        &*arena_bytes
            .as_ptr()
            .cast::<u8>()
            .add(16384)
            .cast::<UnsafeCell<u32>>()
    };
    let packet = modelos_core::gpu::dma::DmaCopy {
        source: context.arena().address + 20480,
        destination: context.arena().address + 24576,
        bytes: 4,
        release: context.arena().address + 16384,
        value: 17,
    }
    .build()
    .unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(
            packet.as_ptr(),
            arena_bytes
                .as_ptr()
                .cast::<u8>()
                .add(12288)
                .cast::<u32>()
                .cast_mut(),
            packet.len(),
        );
    }
    let mappings = [&arena_map];
    let key = Key {
        program: 91,
        segment: 19,
        bindings: 7,
    };
    let ordinary = [unsafe {
        Submission::new(
            key,
            context.arena().address + 12288,
            packet.len() as u32,
            release,
            17,
            &mappings,
        )
    }
    .unwrap()];
    let mut flights = vec![Flight::FREE; 1023];
    let (refusal, channel) = GpuDevice::new(channel, &ordinary, &mut flights)
        .err()
        .unwrap();
    assert_eq!(refusal, modelos_core::Error::Invalid);
    assert_eq!(channel.engine(), Role::Copy);
    assert_eq!(unsafe { std::ptr::read_volatile(userd.add(35)) }, 0);
    let submissions = [unsafe {
        Submission::copy(
            key,
            context.arena().address + 12288,
            packet.len() as u32,
            release,
            17,
            &mappings,
        )
    }
    .unwrap()];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    assert_eq!(
        device.prepare(
            unsafe {
                Submission::new(
                    key,
                    context.arena().address + 12288,
                    packet.len() as u32,
                    release,
                    17,
                    &mappings,
                )
            }
            .unwrap()
        ),
        Err(modelos_core::Error::Invalid)
    );
    let mut step = Step::<1>::new(
        7,
        &[Node {
            device: 0,
            op: Op::Gpu {
                program: 91,
                segment: 19,
                bindings: 7,
            },
            after: &[],
        }],
        &[],
    )
    .unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(owner.memory.free(arena), Err(memory::Error::Busy));
    assert_eq!(owner.memory.free(pending_object), Err(memory::Error::Busy));
    unsafe { std::ptr::write_volatile(release.get(), 17) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), modelos_core::step::Status::Complete);
    let channel = device.into_channel().ok().unwrap();
    assert_eq!(channel.put(), 1);
    assert_eq!(channel.count(), 0);
    // Reuse the same actual retained Mapping, FIFO and release pin for the
    // original HOST-only counter clear. Only the final release completes it.
    let clear =
        modelos_core::gpu::access::clear_program(context.arena().address + 16384, 23).unwrap();
    unsafe {
        std::ptr::write_volatile(release.get(), 0);
        std::ptr::copy_nonoverlapping(
            clear.as_ptr(),
            arena_bytes
                .as_ptr()
                .cast::<u8>()
                .add(12288)
                .cast::<u32>()
                .cast_mut(),
            clear.len(),
        );
    }
    let mut clear_flights = vec![Flight::FREE; 1023];
    let mut clear_device = GpuDevice::new(channel, &[], &mut clear_flights)
        .ok()
        .unwrap();
    clear_device
        .prepare(
            unsafe {
                Submission::copy(
                    key,
                    context.arena().address + 12288,
                    clear.len() as u32,
                    release,
                    23,
                    &mappings,
                )
            }
            .unwrap(),
        )
        .unwrap();
    let mut clear_step = Step::<1>::new(
        8,
        &[Node {
            device: 0,
            op: Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: &[],
        }],
        &[],
    )
    .unwrap();
    assert_eq!(clear_step.post_ready(&mut [&mut clear_device]), Ok(1));
    assert_eq!(clear_device.poll(), Ok(None));
    assert!(clear_device.clear_prepared().is_err());
    assert_eq!(owner.memory.free(arena), Err(memory::Error::Busy));
    clear_step.cancel();
    assert!(!clear_step.is_drained());
    unsafe { std::ptr::write_volatile(release.get(), 23) };
    clear_step
        .complete(0, clear_device.poll().unwrap().unwrap())
        .unwrap();
    assert!(clear_step.is_drained());
    assert_eq!(clear_step.status(), modelos_core::step::Status::Cancelled);
    clear_device.clear_prepared().unwrap();
    drop(clear_device.into_channel().ok().unwrap());
    drop(submissions);
    drop(ram);
    owner.memory.unpin(arena_lease).unwrap();
    owner.memory.unpin(error_lease).unwrap();
    owner.memory.unpin(pending_lease).unwrap();
    owner.unmap(arena_map);
    owner.memory.free(arena).unwrap();
    owner.memory.free(error).unwrap();
    owner.memory.free(pending_object).unwrap();
    println!("native handoff actual Object/pin/Channel/GpuDevice: original1024 FIFO/1023 charged pending/one CAB5 post; simulated bootstrap/MMU/DMA/final SYS release");
}
