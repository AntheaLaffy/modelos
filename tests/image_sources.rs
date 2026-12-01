// SPDX-License-Identifier: MIT
//! Source wire admission and the EXISTING read-only disk extent transport.
use modelos_core::{
    disk::{BlockQueue, ExtentQueue},
    image::Sources,
    resources::SourceExtent,
    step::Posted,
};
fn word(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
fn dword(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn catalogue(extents: &[SourceExtent], logical: u64, capacity: u64) -> Vec<u8> {
    let objects = 128 + extents.len() * 24;
    let mut out = vec![0u8; objects + 160];
    let bytes = out.len() as u64;
    out[..8].copy_from_slice(b"MOSCAT02");
    dword(&mut out, 8, 2);
    dword(&mut out, 12, 128);
    word(&mut out, 16, bytes);
    word(&mut out, 24, capacity);
    word(&mut out, 32, logical);
    dword(&mut out, 40, extents.len() as u32);
    dword(&mut out, 44, 2);
    word(&mut out, 48, 128);
    word(&mut out, 56, objects as u64);
    for (i, e) in extents.iter().enumerate() {
        let at = 128 + i * 24;
        word(&mut out, at, e.logical);
        word(&mut out, at + 8, e.physical);
        word(&mut out, at + 16, e.bytes);
    }
    out[objects] = 1;
    word(&mut out, objects + 16, logical / 4);
    word(&mut out, objects + 24, logical / 2);
    word(&mut out, objects + 32, logical / 8);
    word(&mut out, objects + 40, 1);
    dword(&mut out, objects + 64, 0);
    dword(&mut out, objects + 68, 1);
    dword(&mut out, objects + 72, 1);
    let at = objects + 80;
    out[at] = 2;
    word(&mut out, at + 24, 128);
    word(&mut out, at + 32, 128);
    dword(&mut out, at + 64, u32::MAX);
    dword(&mut out, at + 68, 2);
    dword(&mut out, at + 72, 1);
    out
}
fn normal() -> Vec<u8> {
    catalogue(
        &[
            SourceExtent {
                logical: 0,
                physical: 0x9000,
                bytes: 4096,
            },
            SourceExtent {
                logical: 4096,
                physical: 0x1000,
                bytes: 4096,
            },
        ],
        8192,
        65536,
    )
}
fn ram(address: u64) -> modelos_core::memory::Location {
    modelos_core::memory::Location {
        tier: modelos_core::memory::Tier::Ram,
        address,
    }
}
struct Queue {
    reads: std::rc::Rc<std::cell::RefCell<Vec<(u64, u64, u32)>>>,
    flight: bool,
}
impl BlockQueue for Queue {
    fn post(&mut self, source: u64, destination: modelos_core::memory::Location, bytes: u32) -> modelos_core::Result<Posted> {
        if self.flight {
            return Ok(Posted::Busy);
        }
        self.reads.borrow_mut().push((source, destination.address, bytes));
        self.flight = true;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> modelos_core::Result<Option<modelos_core::Result<()>>> {
        Ok(if std::mem::replace(&mut self.flight, false) {
            Some(Ok(()))
        } else {
            None
        })
    }
}
#[test]
fn catalogue_find_and_existing_queue_translate_fragmented_logical_read() {
    let raw = normal();
    let sources = Sources::parse(&raw).unwrap();
    assert_eq!(
        (
            sources.capacity(),
            sources.logical_bytes(),
            sources.extent_count(),
            sources.object_count()
        ),
        (65536, 8192, 2, 2)
    );
    let first = sources.object(0).unwrap();
    assert_eq!(sources.find(&first.key).unwrap(), Some(first));
    assert_eq!(sources.find(&[3; 16]).unwrap(), None);
    first.validate_tensor(1, 4).unwrap();
    assert!(first.validate_tensor(3, 4).is_err());
    let mut extents = vec![
        SourceExtent {
            logical: 0,
            physical: 0,
            bytes: 0
        };
        2
    ];
    sources.copy_extents(&mut extents).unwrap();
    let mut untouched = [SourceExtent {
        logical: 71,
        physical: 19,
        bytes: 3,
    }; 1];
    assert!(sources.copy_extents(&mut untouched).is_err());
    assert_eq!(untouched[0].logical, 71);
    let reads = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let queue = Queue {
        reads: reads.clone(),
        flight: false,
    };
    let mut queue = ExtentQueue::new(queue, &extents, sources.capacity()).unwrap();
    assert_eq!(queue.post(2048, ram(0x20000), 4096), Ok(Posted::Accepted));
    assert_eq!(
        queue.validate_write(2048, 4096),
        Err(modelos_core::Error::Invalid)
    );
    assert_eq!(queue.poll(), Ok(None));
    assert_eq!(queue.poll(), Ok(Some(Ok(()))));
    drop(queue);
    assert_eq!(
        reads.borrow().as_slice(),
        [(0x9800, 0x20000, 2048), (0x1000, 0x20800, 2048)]
    );
}
#[test]
fn invalid_catalogues_and_tensor_overflow_are_refused_without_output_mutation() {
    let raw = normal();
    let objects = 176usize;
    for (at, value, width) in [
        (48, 136, 8),
        (56, 184, 8),
        (64, 1, 8),
        (128, 1, 8),
        (136, 65536, 8),
        (152, 8191, 8),
        (168, u64::MAX, 8),
        (objects, 0, 8),
        (objects + 72, 0, 4),
        (objects + 76, 1, 4),
        (objects + 80, 1, 8),
        (objects + 80 + 64, 0, 4),
        (objects + 80 + 40, 1, 8),
    ] {
        let mut bad = raw.clone();
        if width == 8 {
            word(&mut bad, at, value);
        } else {
            dword(&mut bad, at, value as u32);
        }
        assert!(Sources::parse(&bad).is_err(), "offset{at}");
    }
    for len in [0, 127, raw.len() - 1] {
        assert!(Sources::parse(&raw[..len]).is_err());
    }
    let mut bad = raw.clone();
    word(&mut bad, objects + 32, u64::MAX);
    let sources = Sources::parse(&bad).unwrap();
    assert!(sources.object(0).unwrap().validate_tensor(1, 4).is_err());
}
#[test]
fn extent_storage_size_comes_from_the_actual_image_count() {
    let extents: Vec<_> = (0..8193)
        .map(|i| SourceExtent {
            logical: i * 8,
            physical: i * 16,
            bytes: 8,
        })
        .collect();
    let raw = catalogue(&extents, 8193 * 8, 8193 * 16);
    let sources = Sources::parse(&raw).unwrap();
    let mut copied = vec![
        SourceExtent {
            logical: 0,
            physical: 0,
            bytes: 0
        };
        sources.extent_count() as usize
    ];
    sources.copy_extents(&mut copied).unwrap();
    assert_eq!(copied, extents);
}
