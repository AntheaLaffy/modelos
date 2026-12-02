// SPDX-License-Identifier: MIT
extern crate std;
#[path = "support/paths.rs"]
mod paths;
use modelos_core::memory::state::prefix::snapshot::*;
use modelos_core::memory::{Kind, Range, Tier};
use modelos_core::{
    memory::{state::Version, Error as MemoryError, ObjectId, ObjectMemory},
    step::{Completion, Ticket},
};
use modelos_models::flash;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    vec,
    vec::Vec,
};
fn schema() -> Vec<u64> {
    // Read just the immutable schema from the sole original cold-parts disk:
    // `MODELOS_FLASH_PARTS` when set, else the one `paths.toml` names.
    let path = paths::flash_parts();
    let mut f = File::open(path).unwrap();
    let mut h = [0u8; 512];
    f.read_exact(&mut h).unwrap();
    let n = |h: &[u8], at| u64::from_le_bytes(h[at..at + 8].try_into().unwrap());
    let base = n(&h, 48);
    let bytes = n(&h, 56);
    let mut loc = [0u8; 32];
    f.seek(SeekFrom::Start(base + bytes - 32)).unwrap();
    f.read_exact(&mut loc).unwrap();
    assert_eq!(&loc[..8], b"MOSFLEND");
    let root = base + n(&loc, 8);
    let mut directory = [0u8; 112];
    f.seek(SeekFrom::Start(root)).unwrap();
    f.read_exact(&mut directory).unwrap();
    let at = u32::from_le_bytes(directory[84..88].try_into().unwrap());
    let mut span = [0u8; 16];
    f.seek(SeekFrom::Start(root + u64::from(at))).unwrap();
    f.read_exact(&mut span).unwrap();
    let count = n(&span, 8) as usize;
    assert_eq!(count % 8, 0);
    let mut data = vec![0u64; count / 8];
    f.seek(SeekFrom::Start(base + n(&span, 0))).unwrap();
    let raw = unsafe { core::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), count) };
    f.read_exact(raw).unwrap();
    data
}
fn raw(s: &[u64]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), s.len() * 8) }
}
// Model decoding and backend command sizing belong to this caller. Memory
// retains the resulting opaque layout rather than importing a GPU encoder.
fn frame(schema: &[u64], position: u64) -> modelos_core::memory::state::abi::FrameLayout {
    let (count, payload_bytes) = flash::state::Shape::parse(raw(schema)).unwrap().checkpoint_regions(position, &mut []).unwrap();
    modelos_core::memory::state::transfer::frame_layout(modelos_core::memory::SchemaWorkspace {
        bytes: u64::from(count) * std::mem::size_of::<modelos_core::memory::Region>() as u64,
        region_capacity: count,
        payload_bytes,
        ..Default::default()
    })
    .unwrap()
}
fn setup() -> (
    ObjectMemory<8, 8>,
    ObjectId,
    ObjectId,
    Version,
    Vec<u64>,
    Vec<u8>,
    Ticket,
) {
    let schema = schema();
    let version = Version {

        position: 3,
        history: [17, 18],
        valid: 1,
        ..Version::default()
    };
    let bytes = frame(&schema, version.position).bytes;
    let mut memory = ObjectMemory::new(95);
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 0x100000,
                bytes: 1 << 30,
            },
        )
        .unwrap();
    let object = memory
        .allocate(Kind::Program, Tier::Ram, bytes, 4096)
        .unwrap();
    let owner = ObjectId {
        namespace: 31,
        slot: 7,
    };
    let prefix = vec![0; schema.len() * 8];
    (
        memory,
        object,
        owner,
        version,
        schema,
        prefix,
        Ticket { step: 7, op: 0 },
    )
}
fn completion(ticket: Ticket) -> Completion {
    Completion {
        ticket,
        result: Ok(()),
        busy_ns: 0,
    }
}
#[test]
fn model_schema_and_exact_step_completion_preserve_save_and_restore() {
    unsafe {
        let (mut m, id, owner, v, schema, mut prefix, ticket) = setup();
        let save = Snapshot::prepare_save(&mut m, id, v, raw(&schema), frame(&schema, v.position), &mut prefix)
        .unwrap();
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        assert_eq!(prefix, raw(&schema));
        let RetiredTransfer::Copied(snapshot) = save
            .finish(&mut m, completion(ticket))
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        let restore = snapshot
            .prepare_restore(&mut m)
            .ok()
            .unwrap();
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        let RetiredTransfer::Copied(snapshot) = restore
            .finish(&mut m, completion(ticket))
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        assert_eq!(snapshot.version(), v);
        assert_eq!(snapshot.payload_bytes(), frame(&schema, v.position).space.payload_bytes);
        m.free(snapshot.object()).unwrap();
    }
}
#[test]
fn device_failure_preserves_the_snapshot_through_disk_placement() {
    unsafe {
        let (mut m, id, owner, v, schema, mut prefix, ticket) = setup();
        let save = Snapshot::prepare_save(&mut m, id, v, raw(&schema), frame(&schema, v.position), &mut prefix)
        .unwrap();
        let RetiredTransfer::Copied(snapshot) = save
            .finish(&mut m, completion(ticket))
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        let restore = snapshot
            .prepare_restore(&mut m)
            .ok()
            .unwrap();
        let failed = Completion {
            result: Err(modelos_core::Error::Engine),
            ..completion(ticket)
        };
        let RetiredTransfer::RestoreFailed(snapshot, Error::Device(modelos_core::Error::Engine)) =
            restore.finish(&mut m, failed).ok().unwrap()
        else {
            panic!("a failed restore must return its original source");
        };
        assert_eq!(snapshot.version(), v);
        assert_eq!(snapshot.payload_bytes(), frame(&schema, v.position).space.payload_bytes);
        m.add_range(
            Tier::Disk,
            Range {
                address: 0x40000000,
                bytes: 1 << 30,
            },
        )
        .unwrap();
        let plan = m.begin_move(id, Tier::Disk, 4096).unwrap();
        m.commit_move(plan).unwrap();
        m.free(snapshot.object()).unwrap();
    }
}
