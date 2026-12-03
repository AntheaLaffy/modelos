use super::*;
extern crate std;

fn live(ranges: u32) -> std::vec::Vec<u8> {
    let mut l: Live = unsafe { core::mem::zeroed() };
    l.magic = *b"MOSLIV01";
    l.version = 8;
    l.header = 32;
    l.top_k = 1;
    l.max_tokens = 1;
    l.bytes = (core::mem::size_of::<Live>() + core::mem::size_of::<Role>() + 16) as u64;
    l.slots.count = 1;
    l.slots.ranges = ranges;
    l.slots.rows = core::mem::size_of::<Live>() as u32;
    let mut data = std::vec![0u8; l.bytes as usize];
    unsafe { data.as_mut_ptr().cast::<Live>().write_unaligned(l) };
    data
}

#[test]
fn a_slot_table_past_the_part_is_rejected_at_parse() {
    assert!(matches!(Live::parse(&live(0)), Ok((_, _, 0, None, appends)) if appends.is_empty()));
    assert!(matches!(Live::parse(&live(1)), Err(Error::Invalid)));
}
