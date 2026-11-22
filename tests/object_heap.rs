// SPDX-License-Identifier: MIT
//! Allocation reuse through the runtime's public heap, without a second allocator.
use modelos_core::memory::heap::Heap;
use std::alloc::Layout;

#[repr(align(4096))]
struct Region([u8; 16 * 1024]);

fn allocate(heap: &mut Heap, bytes: usize, align: usize, value: u8) -> *mut u8 {
    let pointer = heap.allocate(Layout::from_size_align(bytes, align).unwrap());
    assert!(!pointer.is_null());
    assert_eq!(pointer as usize % align, 0);
    unsafe {
        pointer.write_bytes(value, bytes);
    }
    pointer
}
fn disjoint(a: *mut u8, an: usize, b: *mut u8, bn: usize) -> bool {
    a as usize + an <= b as usize || b as usize + bn <= a as usize
}
unsafe fn unchanged(pointer: *mut u8, bytes: usize, value: u8) {
    assert!(std::slice::from_raw_parts(pointer, bytes)
        .iter()
        .all(|x| *x == value));
}

#[test]
fn reusing_an_interior_free_block_keeps_both_live_neighbours() {
    let mut ram = Box::new(Region([0; 16 * 1024]));
    let mut heap = Heap::new();
    unsafe {
        heap.add_region(&mut ram.0).unwrap();
    }
    let baseline = heap.stats();
    let a = allocate(&mut heap, 128, 16, 0xa1);
    let middle = allocate(&mut heap, 128, 16, 0xb2);
    let c = allocate(&mut heap, 128, 16, 0xc3);
    unsafe {
        heap.release(middle);
    }
    let small = allocate(&mut heap, 64, 16, 0xd4);
    let later = heap.allocate(Layout::from_size_align(128, 16).unwrap());
    assert!(!later.is_null());
    // The next allocation must use genuinely free bytes, not the remainder
    // between an interior free block and the entire RAM region's end.
    for (live, bytes) in [(a, 128), (c, 128), (small, 64)] {
        assert!(disjoint(later, 128, live, bytes));
    }
    unsafe {
        later.write_bytes(0xe5, 128);
        unchanged(a, 128, 0xa1);
        unchanged(c, 128, 0xc3);
        unchanged(small, 64, 0xd4);
        heap.release(a);
        heap.release(later);
        heap.release(small);
        heap.release(c);
    }
    assert_eq!(heap.stats(), baseline);
}

#[test]
fn growing_into_a_free_neighbour_stops_before_the_next_live_block() {
    let mut ram = Box::new(Region([0; 16 * 1024]));
    let mut heap = Heap::new();
    unsafe {
        heap.add_region(&mut ram.0).unwrap();
    }
    let baseline = heap.stats();
    let a = allocate(&mut heap, 128, 16, 0x31);
    let b = allocate(&mut heap, 128, 16, 0x42);
    let c = allocate(&mut heap, 128, 16, 0x53);
    unsafe {
        heap.release(b);
        assert!(heap.grow(a, 240));
        unchanged(a, 128, 0x31);
        a.write_bytes(0x64, 240);
        unchanged(c, 128, 0x53);
        assert!(!heap.grow(a, 1024));
        unchanged(c, 128, 0x53);
        heap.release(c);
        heap.release(a);
    }
    assert_eq!(heap.stats(), baseline);
}
