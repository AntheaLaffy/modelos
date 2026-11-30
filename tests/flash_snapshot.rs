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
use modelos_models::flash::state::schema_workspace;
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
    modelos_core::memory::state::transfer::frame_layout(
        schema_workspace(raw(schema), schema.len() as u64 * 8, position).unwrap(),
    )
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
        epoch: 5,
        position: 0,
        history: [-1, -1],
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
        generation: 2,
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
        let save = Snapshot::prepare_save(
            &mut m,
            id,
            owner,
            v,
            v,
            raw(&schema),
            frame(&schema, v.position),
            &mut prefix,
            ticket,
        )
        .unwrap();
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        assert_eq!(prefix, raw(&schema));
        let (error, save) = save
            .finish(&mut m, completion(Ticket { step: 8, ..ticket }), v, Some(v))
            .err()
            .unwrap();
        assert_eq!(error, Error::Stale);
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        let RetiredTransfer::Copied(snapshot) = save
            .finish(&mut m, completion(ticket), v, Some(v))
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        let bad_owner = ObjectId {
            generation: 3,
            ..owner
        };
        let (error, snapshot) = snapshot
            .prepare_restore(&mut m, bad_owner, raw(&schema), &prefix, ticket)
            .err()
            .unwrap();
        assert_eq!(error, Error::Stale);
        let restore = snapshot
            .prepare_restore(&mut m, owner, raw(&schema), &prefix, ticket)
            .ok()
            .unwrap();
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        let RetiredTransfer::Copied(snapshot) = restore
            .finish(&mut m, completion(ticket), v, None)
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        assert_eq!(snapshot.version(), v);
        m.free(snapshot.into_object()).unwrap();
    }
}
#[test]
fn fenced_save_releases_its_pin_without_overwriting_a_terminal_mismatch() {
    unsafe {
        let (mut m, id, owner, v, schema, mut prefix, ticket) = setup();
        let save = Snapshot::prepare_save(
            &mut m,
            id,
            owner,
            v,
            v,
            raw(&schema),
            frame(&schema, v.position),
            &mut prefix,
            ticket,
        )
        .unwrap();
        let mut foreign = ObjectMemory::<8, 16>::new(99);
        let (error, save) = save
            .finish(&mut foreign, completion(ticket), v, Some(Version { epoch: 6, ..v }))
            .err()
            .unwrap();
        assert_eq!(error, Error::Storage(MemoryError::Stale));
        assert_eq!(m.free(id), Err(MemoryError::Busy));
        let retired = save
            .finish(&mut m, completion(ticket), v, Some(v))
            .ok()
            .unwrap();
        assert!(matches!(retired, RetiredTransfer::SaveFailed(object, Error::Stale) if object == id));
        m.free(id).unwrap();
    }
}
#[test]
fn schema_mismatch_and_disk_frame_cannot_start_a_restore_or_lose_ownership() {
    unsafe {
        let (mut m, id, owner, v, schema, mut prefix, ticket) = setup();
        let save = Snapshot::prepare_save(
            &mut m,
            id,
            owner,
            v,
            v,
            raw(&schema),
            frame(&schema, v.position),
            &mut prefix,
            ticket,
        )
        .unwrap();
        let RetiredTransfer::Copied(snapshot) = save
            .finish(&mut m, completion(ticket), v, Some(v))
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        prefix[8] ^= 1;
        let (error, snapshot) = snapshot
            .prepare_restore(&mut m, owner, raw(&schema), &prefix, ticket)
            .err()
            .unwrap();
        assert_eq!(error, Error::Stale);
        prefix[8] ^= 1;
        let restore = snapshot
            .prepare_restore(&mut m, owner, raw(&schema), &prefix, ticket)
            .ok()
            .unwrap();
        let failed = Completion {
            result: Err(modelos_core::Error::Engine),
            ..completion(ticket)
        };
        let RetiredTransfer::RestoreFailed(snapshot, Error::Device(modelos_core::Error::Engine)) =
            restore.finish(&mut m, failed, v, None).ok().unwrap()
        else {
            panic!("a failed restore must return its original source");
        };
        assert_eq!(snapshot.version(), v);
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
        let (error, snapshot) = snapshot
            .prepare_restore(&mut m, owner, raw(&schema), &prefix, ticket)
            .err()
            .unwrap();
        assert_eq!(error, Error::Invalid);
        m.free(snapshot.into_object()).unwrap();
    }
}

#[test]
fn invalid_commit_lineage_is_refused_before_frame_publication_or_pin() {
    unsafe {
        let (mut memory, id, owner, valid, schema, mut prefix, ticket) = setup();
        for version in [
            Version { epoch: 0, ..valid },
            Version { valid: 0, ..valid },
            Version {
                history: [0, 0],
                ..valid
            },
            Version {
                position: 1,
                history: [-1, -1],
                ..valid
            },
            Version {
                position: 2,
                history: [-1, 5],
                ..valid
            },
            Version {
                reserved: 1,
                ..valid
            },
        ] {
            assert!(Snapshot::prepare_save(
                &mut memory,
                id,
                owner,
                version,
                version,
                raw(&schema),
                frame(&schema, version.position),
                &mut prefix,
                ticket
            )
            .is_err());
            assert!(prefix.iter().all(|&b| b == 0));
        }
        memory.free(id).unwrap();
    }
}

#[test]
fn caller_frame_sizing_reports_typed_backend_errors() {
    use modelos_core::{gpu::Error as GpuError, memory::state::transfer::frame_layout};
    let schema = schema();
    let space = schema_workspace(raw(&schema), schema.len() as u64 * 8, 0).unwrap();
    assert_eq!(
        frame_layout(modelos_core::memory::SchemaWorkspace {
            records: space.records | 1,
            ..space
        }),
        Err(GpuError::Invalid)
    );
    assert_eq!(
        frame_layout(modelos_core::memory::SchemaWorkspace {
            payload_bytes: u64::MAX & !3,
            ..space
        }),
        Err(GpuError::Bounds)
    );
}
