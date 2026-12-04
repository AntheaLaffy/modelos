// SPDX-License-Identifier: MIT
extern crate std;
use super::schema::Header;
use super::*;
use crate::{Error, Result};
use core::cell::RefCell;
use core::mem::size_of;
use std::string::{String, ToString};
use std::vec::Vec;

fn finish<const F: usize, const B: usize, const S: usize, const N: usize>(
    writer: Writer<F, B, S, N>,
) -> Vec<u8> {
    let mut bytes = std::vec![0; 1024];
    let used = writer.finish(&mut bytes).unwrap();
    bytes.truncate(used);
    bytes
}

const fn buffer(index: u32) -> Operand {
    Operand {
        kind: Operand::BUFFER,
        index,
    }
}
/// A toy architecture of four layers: an embedding once, a norm every layer,
/// a recurrence on three layers of four and attention on the fourth, the
/// pattern Flash's GDN and QSA layers follow.
fn toy() -> Vec<u8> {
    let mut graph = Writer::<2, 2, 4, 64>::new([4, 8]);
    let dims = [Term::rows(), Term::fact(1), Term::constant(1)];
    graph.buffer(0, "residual", 4, dims).unwrap();
    graph.buffer(1, "normalized", 2, dims).unwrap();
    graph.stage("embed", 0, 0, 0, 0, 0, &[Operand::live(0), buffer(0)]).unwrap();
    graph.stage("norm", 0, 3, 1, 1, 0, &[buffer(0), buffer(1), Operand::weight(0)]).unwrap();
    graph.stage("recurrence", 0, 3, 4, 0b0111, 0, &[buffer(1), buffer(0)]).unwrap();
    graph.stage("attention", 0, 3, 4, 0b1000, 0, &[buffer(1), buffer(0), Operand::weight(1)]).unwrap();
    finish(graph)
}

struct Record(RefCell<Vec<(String, u32, Vec<Resolved>)>>);
impl Record {
    fn emit(&self, op: &str, layer: u32, _rows: u32, operands: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.to_string(), layer, operands.to_vec()));
        Ok(())
    }
}
struct Fixed;
impl Places for Fixed {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0x1000_0000 + u64::from(layer) * 0x100 + u64::from(role), 64))
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        match group {
            7 => Ok((0x3000_0000, 128)),
            _ => Err(Error::Invalid),
        }
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0x2000_0000 + u64::from(layer) * 0x100 + u64::from(role), 4))
    }
}

#[test]
fn buffer_spans_follow_the_layout_and_fit_the_arena_address_space() {
    let mut writer = Writer::<0, 2, 1, 32>::new([]);
    let dims = [Term::rows(), Term::constant(1), Term::constant(1)];
    let second = 1;
    writer.buffer(0, "first", 8, dims).unwrap();
    writer.buffer(second, "second", 4, dims).unwrap();
    writer.stage("use", 0, 0, 0, 0, 0, &[buffer(second)]).unwrap();
    let bytes = finish(writer);
    let graph = Graph::parse(&bytes).unwrap();
    let mut offsets = [0; MAX_BUFFERS];
    assert_eq!(graph.layout(2, &mut offsets), Ok(264));
    assert_eq!(offsets[second as usize], 256);
    assert_eq!(graph.layout(33, &mut offsets), Ok(644));
    assert_eq!(offsets[second as usize], 512);

    graph.layout(2, &mut offsets).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    let emit_at = |arena, segments| {
        compose(
            &graph,
            &Fixed,
            0..1,
            segments,
            2,
            (arena, &offsets),
            core::convert::identity,
            |op, layer, rows, operands| record.emit(op, layer, rows, operands),
        )
    };
    assert_eq!(emit_at(u64::MAX - 264, 0), Ok(0));
    assert!(record.0.borrow().is_empty());
    assert_eq!(emit_at(u64::MAX - 264, 1), Ok(1));
    assert_eq!((record.0.borrow()[0].2[0].value, record.0.borrow()[0].2[0].bytes),
        (u64::MAX - 8, 8));
}

#[test]
fn a_malformed_graph_is_refused() {
    let mut data = toy();
    for len in 0..data.len() {
        assert!(Graph::parse(&data[..len]).is_err(), "truncated to {len} bytes");
    }
    data[0] = b'X';
    assert!(Graph::parse(&data).is_err(), "magic");
    let mut b = Writer::<1, 1, 0, 8>::new([4]);
    b.buffer(0, "x", 4, [Term::fact(3), Term::rows(), Term::constant(1)])
        .unwrap();
    assert!(
        Graph::parse(&finish(b)).is_ok(),
        "parsing does not cross-check a term against another record table"
    );
    let mut b = Writer::<0, 0, 1, 8>::new([]);
    b.stage("op", 0, 1, 1, 1, 0, &[buffer(0)]).unwrap();
    assert!(
        Graph::parse(&finish(b)).is_ok(),
        "parsing does not cross-check an operand against another record table"
    );
    let mut b = Writer::<0, 0, 1, 8>::new([]);
    b.stage("op", 0, 3, 4, 0, 0, &[]).unwrap();
    assert!(
        Graph::parse(&finish(b)).is_ok(),
        "stage scheduling semantics are not parse boundaries"
    );
}

#[test]
fn graph_names_round_trip_without_truncation() {
    let mut writer = Writer::<0, 1, 1, 32>::new([]);
    let dims = [Term::rows(), Term::constant(1), Term::constant(1)];
    writer.buffer(0, "résidual", 4, dims).unwrap();
    writer.stage("copy", 0, 0, 0, 0, 0, &[buffer(0); 40]).unwrap();

    let mut bytes = [0; 512];
    let used = writer.finish(&mut bytes).unwrap();
    let suffix = b"next\0";
    bytes[used..used + suffix.len()].copy_from_slice(suffix);
    let graph = Graph::parse(&bytes[..used + suffix.len()]).unwrap();
    assert_eq!(graph.name(graph.buffer(0).unwrap().name), "résidual");
    assert_eq!(graph.name(graph.stage(0).unwrap().op), "copy");
    assert!(Graph::parse(&bytes[..used - 1]).is_err());
    let mut non_utf8 = bytes;
    non_utf8[used - 4] = 0xff;
    assert!(Graph::parse(&non_utf8[..used]).is_err());
    bytes[size_of::<Header>()..size_of::<Header>() + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Graph::parse(&bytes[..used]).is_err());
}

#[test]
fn declared_pass_selects_the_expected_stage_and_resolves_its_operands() {
    let mut writer = Writer::<0, 0, 2, 16>::new([]);
    writer.stage("fixed", 0, 1, 1, 1, 0, &[Operand::weight(9)]).unwrap();
    writer.stage(
        "joined",
        0,
        1,
        1,
        1,
        1,
        &[
            Operand::live(4),
            Operand {
                kind: Operand::STATE,
                index: 7,
            },
        ],
    ).unwrap();
    let class = ShapeClassId(12);
    let staging = crate::gpu::program::StagingLayout::for_launches(0, 2, 2, 1).unwrap();
    writer.shape(class, 4, 1, staging, &[PassShape { id: 6, rows: 4, segments: 1 << 1 }]).unwrap();
    let bytes = finish(writer);
    let graph = Graph::parse(&bytes).unwrap();
    let shape = graph.shape_class(class).unwrap();
    assert_eq!((shape.staging_layout(512).descriptors, graph.program_capacity()), (staging.descriptors + 1024, (1, 1)));
    assert!(Graph::parse(&bytes[..bytes.len()-1]).is_err());
    let pass = shape.passes().next().unwrap();
    let record = Record(RefCell::new(Vec::new()));
    assert_eq!(
        compose(
            &graph,
            &Fixed,
            1..2,
            pass.segments,
            pass.rows,
            (0, &[]),
            core::convert::identity,
            |op, layer, rows, operands| record.emit(op, layer, rows, operands),
        ),
        Ok(1)
    );
    let emitted = record.0.borrow();
    assert_eq!((emitted[0].0.as_str(), emitted[0].1), ("joined", 1));
    assert_eq!(
        emitted[0].2,
        [
            Resolved { kind: Operand::LIVE, value: 0x2000_0104, bytes: 4 },
            Resolved { kind: Operand::STATE, value: 0x3000_0000, bytes: 128 },
        ],
    );
}

#[test]
fn with_facts_replaces_values_but_not_structure() {
    let mut writer = Writer::<2, 0, 1, 16>::new([1, 2]);
    writer.stage("a", 0, 0, 0, 0, 0, &[]).unwrap();
    let bytes = finish(writer);
    let graph = Graph::parse(&bytes).unwrap();
    let facts = [[7, 0, 0, 0], [8, 0, 0, 0]];
    let changed = graph.with_facts(&facts);
    assert_eq!((changed.fact(0).unwrap(), changed.fact(1).unwrap()), (7, 8));
    assert_eq!(changed.stages(), graph.stages());
    assert_eq!(graph.layout(1, &mut [0; MAX_BUFFERS]), Ok(0));
}

#[test]
fn a_buffer_is_the_product_of_its_element_and_three_terms() {
    let mut writer = Writer::<1, 3, 1, 32>::new([5]);
    writer.buffer(0, "blocks", 2, [Term::blocks(4), Term::fact(0), Term::constant(3)]).unwrap();
    writer.buffer(1, "rows", 8, [Term::rows(), Term::constant(1), Term::constant(1)]).unwrap();
    writer.buffer(2, "huge", 8, [Term::fact(0), Term::rows(), Term::rows()]).unwrap();
    writer.stage("use", 0, 0, 0, 0, 0, &[buffer(0)]).unwrap();
    let bytes = finish(writer);
    let graph = Graph::parse(&bytes).unwrap();
    // Rows are counted in blocks of four, rounded up: 9 rows are 3 blocks.
    assert_eq!(graph.buffer_bytes(0, 9), Ok(2 * 3 * 5 * 3));
    assert_eq!(graph.buffer_bytes(0, 8), Ok(2 * 2 * 5 * 3));
    assert_eq!(graph.buffer_bytes(1, 7), Ok(56));
    assert_eq!(graph.buffer_bytes(2, u32::MAX), Err(Error::Capacity));
    assert_eq!(graph.layout(u32::MAX, &mut [0; MAX_BUFFERS]), Err(Error::Capacity));
    assert_eq!(graph.buffer_bytes(3, 1), Err(Error::Invalid));
    // A zero block size has no meaning and is refused when the graph is read.
    let mut zero = Writer::<0, 1, 0, 8>::new([]);
    zero.buffer(0, "x", 1, [Term::blocks(0), Term::constant(1), Term::constant(1)]).unwrap();
    assert!(Graph::parse(&finish(zero)).is_err());
}

#[test]
fn the_arena_reports_alignment_and_end_overflow() {
    let mut offsets = [0; MAX_BUFFERS];
    // u32::MAX * 641 * 6700417 is exactly u64::MAX.
    for (elements, result) in [
        ([0, u32::MAX], Ok(u64::MAX)),
        ([1, u32::MAX], Err(Error::Capacity)),
        ([u32::MAX, 0], Err(Error::Capacity)),
    ] {
        let mut writer = Writer::<0, 2, 0, 8>::new([]);
        for (index, element) in elements.into_iter().enumerate() {
            writer.buffer(index as u32, "", element,
                [Term::constant(641), Term::constant(6700417), Term::constant(1)]).unwrap();
        }
        let bytes = finish(writer);
        assert_eq!(Graph::parse(&bytes).unwrap().layout(1, &mut offsets), result);
    }
}

#[test]
fn the_reader_refuses_each_unsupported_header_and_record_field() {
    // The header's version, buffer count and names length are read from the file.
    let good = toy();
    let mut data = good.clone();
    data[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert!(Graph::parse(&data).is_err(), "a version this reader does not know");
    let mut data = good.clone();
    data[16..20].copy_from_slice(&(MAX_BUFFERS as u32 + 1).to_le_bytes());
    assert!(Graph::parse(&data).is_err(), "more buffers than the arena has slots");
    let mut data = good.clone();
    data[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Graph::parse(&data).is_err(), "names longer than the file");

    let mut data = good.clone();
    let count_at = size_of::<Header>() + 2 * size_of::<u32>()
        + 2 * size_of::<BufferSpec>() + core::mem::offset_of!(StageSpec, count);
    data[count_at..count_at + 4].copy_from_slice(&(OPERANDS as u32 + 1).to_le_bytes());
    assert!(Graph::parse(&data).is_err(), "an operand count beyond the fixed record array");

    let refused = |first, last, every, residues, segment, operands: &[Operand]| {
        let mut b = Writer::<1, 1, 1, 16>::new([1]);
        b.buffer(0, "x", 4, [Term::rows(), Term::constant(1), Term::constant(1)]).unwrap();
        b.stage("op", first, last, every, residues, segment, operands).unwrap();
        Graph::parse(&finish(b)).is_err()
    };
    assert!(!refused(0, 3, 4, 1, 0, &[buffer(0)]), "the baseline stage is accepted");
    assert!(!refused(3, 2, 1, 1, 0, &[]), "stage ranges are execution semantics");
    assert!(!refused(0, 3, 33, 1, 0, &[]), "stage periods are execution semantics");
    assert!(!refused(0, 3, 1, 1, 32, &[]), "stage segments are execution semantics");
    assert!(refused(0, 0, 0, 0, 0, &[Operand { kind: 9, index: 0 }]), "an unknown operand kind");
    assert!(!refused(0, 0, 0, 0, 0, &[Operand::fact(1)]), "fact operands are not cross-checked against other records");
    assert!(!refused(0, 0, 0, 0, 0, &[Operand::fact(0), Operand::weight(99), Operand::live(99)]));
    assert!(!refused(0, 0, 0, 0, 0, &[Operand { kind: Operand::CONSTANT, index: u32::MAX }]));

    let mut b = Writer::<0, 1, 0, 8>::new([]);
    b.buffer(0, "x", 1, [Term { kind: 9, value: 0 }, Term::rows(), Term::rows()]).unwrap();
    assert!(Graph::parse(&finish(b)).is_err(), "an unknown term kind");
}

#[test]
fn a_name_is_one_terminated_string_inside_the_names() {
    let mut b = Writer::<0, 1, 1, 16>::new([]);
    b.buffer(0, "x", 1, [Term::rows(), Term::constant(1), Term::constant(1)]).unwrap();
    b.stage("op", 0, 0, 0, 0, 0, &[]).unwrap();
    let bytes = finish(b);
    let graph = Graph::parse(&bytes).unwrap();
    assert_eq!(graph.name(0), "x");
    assert_eq!(graph.name(2), "op");
    assert_eq!(graph.name(4), "", "the padding up to a four-byte multiple is empty names");
    // Chop the last terminator off the names: the final name has no end.
    let mut open = bytes.clone();
    let last = open.iter().rposition(|&b| b == b'p').unwrap();
    open.truncate(last + 1);
    let mut header = [0u8; 4];
    header.copy_from_slice(&open[24..28]);
    open[24..28].copy_from_slice(&(u32::from_le_bytes(header) - 1).to_le_bytes());
    assert!(Graph::parse(&open).is_err());
}

#[test]
fn the_writer_refuses_what_the_format_cannot_hold() {
    let dims = [Term::rows(), Term::constant(1), Term::constant(1)];
    let mut b = Writer::<0, 2, 1, 8>::new([]);
    assert_eq!(b.buffer(0, "abcdefgh", 1, dims), Err(Error::Capacity), "a name past the names");
    b.buffer(0, "a", 1, dims).unwrap();
    b.buffer(1, "b", 1, dims).unwrap();
    assert_eq!(b.buffer(2, "c", 1, dims), Err(Error::Capacity), "a third buffer in two slots");
    b.once("op", 0, 0, &[buffer(0)]).unwrap();
    assert_eq!(b.once("op2", 0, 0, &[]), Err(Error::Capacity), "a second stage in one slot");
    let mut short = [0xa5; 8];
    assert_eq!(b.finish(&mut short), Err(Error::Capacity), "a destination too small for the records");
    assert!(short.iter().all(|&byte| byte == 0xa5));
}

#[test]
fn facts_and_records_are_read_by_index_and_the_sizes_of_the_layout_follow_the_round() {
    let mut b = Writer::<2, 2, 1, 16>::new([3, 9]);
    b.buffer(0, "a", 4, [Term::rows(), Term::fact(0), Term::constant(1)]).unwrap();
    b.buffer(1, "b", 1, [Term::constant(10), Term::constant(1), Term::constant(1)]).unwrap();
    b.once("op", 0, 0, &[buffer(0), buffer(1)]).unwrap();
    let bytes = finish(b);
    let graph = Graph::parse(&bytes).unwrap();
    assert_eq!((graph.facts(), graph.buffers(), graph.stages()), (2, 2, 1));
    assert_eq!((graph.fact(0), graph.fact(1)), (Ok(3), Ok(9)));
    assert_eq!(graph.fact(2), Err(Error::Invalid));
    assert_eq!(graph.buffer(2), Err(Error::Invalid));
    assert_eq!(graph.stage(1), Err(Error::Invalid));
    assert_eq!(graph.stage(0).unwrap().count, 2);
    let mut offsets = [0; MAX_BUFFERS];
    // 5 rows * 3 facts * 4 bytes = 60, then the next buffer starts at 256.
    assert_eq!(graph.layout(5, &mut offsets), Ok(256 + 10));
    assert_eq!(&offsets[..2], &[0, 256]);
    assert_eq!(graph.layout(0, &mut offsets), Ok(10), "an empty first buffer leaves the next at 0");
}
