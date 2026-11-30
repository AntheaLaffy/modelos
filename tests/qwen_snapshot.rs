// SPDX-License-Identifier: MIT
//! Real Memory reservations/Mapping owners and native copy command planning.
//! Payload bytes, completion and MMU are CPU-emulated: no guest or GPU math.
use modelos_core::memory::state::KvDemand;
use modelos_core::memory::state::transfer::{CopyPlan, Direction, MappedRange};
use modelos_core::{
    gpu::dma::DmaCopy,
    memory::{
        self,
        state::prefix::snapshot::{RetiredTransfer, Snapshot},
        state::{kv::{KvBacking, KvPool}, Region},
        Tier,
    },
    model::{CheckpointLayout, StateCopy},
    resources::{Completion, Handle, Ticket},
};
use modelos_models::qwen3::{checkpoint::KvCheckpoint, native::model::Layer};
#[path = "support/gpu_program.rs"]
mod support;
fn layers(base: u64, stride: u64) -> [Layer; 2] {
    core::array::from_fn(|i| Layer {
        input_norm: 0,
        qkv_weight: 0,
        q_norm: 0,
        k_norm: 0,
        k: base + i as u64 * 2 * stride,
        v: base + (i as u64 * 2 + 1) * stride,
        output_weight: 0,
        post_norm: 0,
        gate_up_weight: 0,
        down_weight: 0,
    })
}
fn handle(slot: u32) -> Handle {
    Handle {
        slot,
        generation: 1,
    }
}
fn freeze(r: &memory::KvReservation) {
    unsafe {
        r.initialize_after_fence().unwrap();
        r.begin_write(41, 0, 128).unwrap();
        r.commit_after_fence(41, &[7i32; 128], 128).unwrap();
    }
}
fn header(view: &KvCheckpoint<'_>) -> (CheckpointLayout, [u8; 32], [Region; 4]) {
    let mut schema = [0; 32];
    let mut regions = [Region::default(); 4];
    let layout = view.encode(&mut schema, &mut regions).unwrap();
    (layout, schema, regions)
}
#[test]
fn committed_private_kv_round_trips_through_the_existing_snapshot_and_copy_plan() {
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, 16384, 4096, 512, 1).unwrap();
    let mut pool = KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
    let source = pool
        .reserve(&mut owner.memory, handle(0), KvDemand::new(11, 128, 16).unwrap())
        .unwrap();
    let target = pool
        .reserve(&mut owner.memory, handle(1), KvDemand::new(12, 256, 16).unwrap())
        .unwrap();
    let mapped = owner.map_object(pool.object(), 0x100000000);
    let range = MappedRange::new(&mapped, 0, mapped.bytes()).unwrap();
    let layers = layers(range.address(), 2304);
    freeze(&source);
    unsafe {
        target.initialize_after_fence().unwrap();
    }
    let view =
        KvCheckpoint::new(range, &layers, 1, 2, &source, StateCopy::Save, &[7; 128]).unwrap();
    let (layout, schema, regions) = header(&view);
    let version = layout.version;
    assert_eq!(
        (
            layout.space.region_capacity,
            layout.space.map_bytes,
            layout.space.payload_bytes
        ),
        (4, 0, 2048)
    );
    assert_eq!(regions[0].address, layers[0].k + 4);
    assert_eq!(regions[3].address, layers[1].v + 4);
    let frame = modelos_core::memory::state::transfer::frame_layout(layout.space).unwrap();
    let frame_map = owner.map_in(Tier::Ram, 0x200000000, frame.bytes);
    let ticket = Ticket { step: 51, op: 0 };
    let mut prefix = vec![0u8; 32];
    let save = unsafe {
        Snapshot::prepare_save(
            &mut owner.memory,
            frame_map.object(),
            pool.object(),
            version,
            version,
            &schema,
            frame,
            &mut prefix,
            ticket,
        )
    }
    .unwrap();
    let payload = MappedRange::new(&frame_map, frame.payload, layout.space.payload_bytes).unwrap();
    let release = MappedRange::new(&frame_map, frame.release, 4).unwrap();
    let live = [&mapped];
    let plan = CopyPlan::new(&regions, &live, payload, Direction::Save).unwrap();
    let mut copies = (0..plan.copy_count())
        .map(|_| DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        })
        .collect::<Vec<_>>();
    let mut commands = vec![0; plan.word_count()];
    let words = plan
        .encode(&mut copies, &mut commands, release, 99)
        .unwrap();
    assert_eq!(words, commands.len());
    assert_eq!(
        (
            plan.payload_bytes(),
            plan.transfer_bytes(),
            plan.copy_count()
        ),
        (2048, 2048, 4)
    );
    let source_bytes: Vec<u8> = (0..mapped.bytes())
        .map(|i| (i.wrapping_mul(13) % 251) as u8)
        .collect();
    let mut frame_bytes = vec![0; frame.bytes as usize];
    for c in copies {
        let at = (c.source - range.address()) as usize;
        let dest = (c.destination - frame_map.virtual_address()) as usize;
        frame_bytes[dest..dest + c.bytes as usize]
            .copy_from_slice(&source_bytes[at..at + c.bytes as usize]);
    }
    // A wrong completion does not publish the frame or drop its pin.
    let (error, save) = save
        .finish(
            &mut owner.memory,
            Completion {
                ticket: Ticket { step: 52, ..ticket },
                result: Ok(()),
                busy_ns: 0,
            },
            version,
            Some(version),
        )
        .err()
        .unwrap();
    assert_eq!(error, memory::state::prefix::snapshot::Error::Stale);
    assert_eq!(
        owner.memory.free(frame_map.object()),
        Err(memory::Error::Busy)
    );
    let RetiredTransfer::Copied(snapshot) = save
        .finish(
            &mut owner.memory,
            Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            },
            version,
            Some(version),
        )
        .ok()
        .unwrap()
    else {
        panic!("the original copy must retire successfully");
    };
    let target_view = KvCheckpoint::new(
        range,
        &layers,
        1,
        2,
        &target,
        StateCopy::Restore(version),
        &[7; 256],
    )
    .unwrap();
    let (target_layout, target_schema, target_regions) = header(&target_view);
    assert_eq!(schema, target_schema);
    assert_eq!(layout.version, target_layout.version);
    assert_eq!(layout.space, target_layout.space);
    assert_ne!(target_regions[0].address, regions[0].address);
    let restore = unsafe {
        snapshot.prepare_restore(
            &mut owner.memory,
            pool.object(),
            &target_schema,
            &prefix,
            ticket,
        )
    }
    .ok()
    .unwrap();
    let plan = CopyPlan::new(&target_regions, &live, payload, Direction::Restore).unwrap();
    let mut copies = (0..plan.copy_count())
        .map(|_| DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        })
        .collect::<Vec<_>>();
    let mut commands = vec![0; plan.word_count()];
    plan.encode(&mut copies, &mut commands, release, 100)
        .unwrap();
    let mut restored = vec![0u8; mapped.bytes() as usize];
    for c in copies {
        let at = (c.source - frame_map.virtual_address()) as usize;
        let dest = (c.destination - range.address()) as usize;
        restored[dest..dest + c.bytes as usize]
            .copy_from_slice(&frame_bytes[at..at + c.bytes as usize]);
    }
    for (s, t) in regions.iter().zip(target_regions) {
        assert_eq!(
            source_bytes[(s.address - range.address()) as usize..][..s.bytes as usize],
            restored[(t.address - range.address()) as usize..][..t.bytes as usize]
        );
    }
    assert_eq!(
        target.version().position,
        0,
        "bytes alone publish no consumed-input Version"
    );
    let (step, completion) = support::snapshot_copy_step(ticket);
    let RetiredTransfer::Copied(snapshot) = restore
        .finish(&mut owner.memory, completion, version, None)
        .ok()
        .unwrap()
    else {
        panic!("the original copy must retire successfully");
    };
    let empty = modelos_core::step::Step::<1>::new(ticket.step, &[], &[]).unwrap();
    let empty = unsafe { empty.retirement() }.unwrap().ok().unwrap();
    assert_eq!(
        unsafe { target.restore_after_fence(&empty, &snapshot.version()) },
        Err(memory::Error::Invalid)
    );
    let done = unsafe { step.retirement() }.unwrap().ok().unwrap();
    unsafe { target.restore_after_fence(&done, &snapshot.version()) }.unwrap();
    assert_eq!(target.version().position, 128);
    assert_eq!(target.version().history, [7, 7]);
    drop(target_view);
    drop(view);
    owner.retire(frame_map);
    owner.unmap(mapped);
    pool.release(&mut owner.memory, source).ok().unwrap();
    pool.release(&mut owner.memory, target).ok().unwrap();
    pool.retire(&mut owner.memory).ok().unwrap();
}
#[test]
fn pending_writer_foreign_mapping_aliases_and_short_buffers_cannot_project_state() {
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, 16384, 4096, 512, 1).unwrap();
    let mut pool = KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
    let source = pool
        .reserve(&mut owner.memory, handle(0), KvDemand::new(11, 128, 16).unwrap())
        .unwrap();
    freeze(&source);
    let mapped = owner.map_object(pool.object(), 0x100000000);
    let range = MappedRange::new(&mapped, 0, mapped.bytes()).unwrap();
    let mut layers = layers(range.address(), 2304);
    source.begin_write(42, 128, 1).unwrap();
    assert!(KvCheckpoint::new(range, &layers, 1, 2, &source, StateCopy::Save, &[7; 128]).is_err());
    unsafe {
        source.release_writer_after_fence(42).unwrap();
    }
    let foreign = owner.map(0x300000000, 16384);
    let wrong = MappedRange::new(&foreign, 0, foreign.bytes()).unwrap();
    assert!(KvCheckpoint::new(wrong, &layers, 1, 2, &source, StateCopy::Save, &[7; 128]).is_err());
    layers[1].v = layers[0].k;
    assert!(KvCheckpoint::new(range, &layers, 1, 2, &source, StateCopy::Save, &[7; 128]).is_err());
    layers[1].v = range.address() + 3 * 2304;
    let view =
        KvCheckpoint::new(range, &layers, 1, 2, &source, StateCopy::Save, &[7; 128]).unwrap();
    let mut schema = [0xa5; 32];
    let region = Region {
        address: 77,
        ..Region::default()
    };
    let mut regions = [region; 4];
    assert!(view.encode(&mut schema[..31], &mut regions).is_err());
    assert_eq!(schema, [0xa5; 32]);
    assert_eq!(regions, [region; 4]);
    assert!(view.encode(&mut schema, &mut regions[..3]).is_err());
    assert_eq!(schema, [0xa5; 32]);
    assert_eq!(regions, [region; 4]);
    assert!(KvCheckpoint::new(
        range,
        &layers,
        1,
        2,
        &source,
        StateCopy::Restore(source.version()),
        &[7; 128]
    )
    .is_err());
    drop(view);
    owner.retire(foreign);
    owner.unmap(mapped);
    pool.release(&mut owner.memory, source).ok().unwrap();
    pool.retire(&mut owner.memory).ok().unwrap();
}

#[test]
fn an_append_selection_freezes_the_source_but_saves_only_the_reusable_prefix() {
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, 16384, 4096, 512, 1).unwrap();
    let mut pool = KvPool::<16>::from_backing(&owner.memory, pool_backing).unwrap();
    let source = pool
        .reserve(&mut owner.memory, handle(0), KvDemand::new(11, 128, 16).unwrap())
        .unwrap();
    freeze(&source);
    let mapped = owner.map_object(pool.object(), 0x100000000);
    let range = MappedRange::new(&mapped, 0, mapped.bytes()).unwrap();
    let layers = layers(range.address(), 2304);
    let view = KvCheckpoint::new(
        range,
        &layers,
        1,
        2,
        &source,
        StateCopy::SavePrefix(127),
        &[7; 128],
    )
    .unwrap();
    let (layout, schema, _) = header(&view);
    assert_eq!(
        (layout.version.position, layout.frozen.position),
        (127, 128)
    );
    let frame = modelos_core::memory::state::transfer::frame_layout(layout.space).unwrap();
    let object = owner
        .memory
        .allocate(memory::Kind::Program, Tier::Ram, frame.bytes, 4096)
        .unwrap();
    let mut prefix = [0; 32];
    let ticket = Ticket { step: 71, op: 0 };
    let save = unsafe {
        Snapshot::prepare_save(
            &mut owner.memory,
            object,
            pool.object(),
            layout.version,
            layout.frozen,
            &schema,
            frame,
            &mut prefix,
            ticket,
        )
    }
    .unwrap();
    let RetiredTransfer::Copied(snapshot) = save
        .finish(
            &mut owner.memory,
            Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            },
            layout.version,
            Some(source.version()),
        )
        .ok()
        .unwrap()
    else {
        panic!("the original copy must retire successfully");
    };
    assert_eq!(snapshot.version().position, 127);
    owner.memory.free(snapshot.into_object()).unwrap();
    drop(view);
    owner.unmap(mapped);
    pool.release(&mut owner.memory, source).ok().unwrap();
    pool.retire(&mut owner.memory).ok().unwrap();
}
