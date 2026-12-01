use super::*;
extern crate std;

fn live(ranges: u32) -> std::vec::Vec<u8> {
    let mut l: Live = unsafe { core::mem::zeroed() };
    l.magic = *b"MOSLIV01";
    l.version = 4;
    l.header = 32;
    l.top_k = 1;
    l.max_tokens = 1;
    l.bytes = size_of::<Live>() as u64;
    l.slots.count = 1;
    l.slots.ranges = ranges;
    l.slots.rows = size_of::<Live>() as u32;
    let mut data = std::vec![0u8; size_of::<Live>()];
    unsafe { data.as_mut_ptr().cast::<Live>().write_unaligned(l) };
    data
}

#[test]
fn a_slot_table_past_the_part_is_rejected_at_parse() {
    assert!(Live::parse(&live(0)).is_ok());
    assert!(matches!(Live::parse(&live(1)), Err(Error::Invalid)));
}
