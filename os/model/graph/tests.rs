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
const fn weight(role: u32) -> Operand {
    Operand {
        kind: Operand::WEIGHT,
        index: role,
    }
}
const fn live(role: u32) -> Operand {
    Operand {
        kind: Operand::LIVE,
        index: role,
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
    graph.stage("embed", 0, 0, 0, 0, 0, &[live(0), buffer(0)]).unwrap();
    graph.stage("norm", 0, 3, 1, 1, 0, &[buffer(0), buffer(1), weight(0)]).unwrap();
    graph.stage("recurrence", 0, 3, 4, 0b0111, 0, &[buffer(1), buffer(0)]).unwrap();
    graph.stage("attention", 0, 3, 4, 0b1000, 0, &[buffer(1), buffer(0), weight(1)]).unwrap();
    finish(graph)
}

struct Record(RefCell<Vec<(String, u32, Vec<Resolved>)>>);
impl Record {
    fn emit(&self, op: &str, layer: u32, _rows: u32, operands: &[Resolved]) -> Result<()> {
        self.0
            .borrow_mut()
            .push((op.to_string(), layer, operands.to_vec()));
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

    let record = Record(RefCell::new(Vec::new()));
    let emit_at = |arena, segments| {
        compose(
            &graph,
            &Fixed,
            0..1,
            segments,
            2,
            arena,
            core::convert::identity,
            |op, layer, rows, operands| record.emit(op, layer, rows, operands),
        )
    };
    assert_eq!(emit_at(u64::MAX - 260, 0), Ok(0));
    assert_eq!(emit_at(u64::MAX - 260, 1), Err(Error::Capacity));
    assert!(record.0.borrow().is_empty());
    assert_eq!(emit_at(u64::MAX - 264, 1), Ok(1));
    assert_eq!(record.0.borrow()[0].2[0].bytes, 8);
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
fn appended_graph_ports_connect_without_changing_facts_or_layer_segments() {
    let mut fragment = Writer::<1, 2, 1, 64>::new([8]);
    for (index, name) in [(0, "input"), (1, "output")] {
        fragment
            .buffer(
                index,
                name,
                4,
                [Term::rows(), Term::fact(0), Term::constant(1)],
            )
            .unwrap();
    }
    fragment
        .stage(
            "consume",
            2,
            5,
            2,
            1,
            3,
            &[
                buffer(0),
                buffer(1),
                live(7),
                Operand {
                    kind: Operand::FACT,
                    index: 0,
                },
            ],
        )
        .unwrap();
    let mut raw = [0; 1024];
    let n = fragment.finish(&mut raw).unwrap();
    let fragment = Graph::parse(&raw[..n]).unwrap();
    let mut writer = Writer::<0, 3, 2, 128>::new([]);
    writer
        .buffer(
            0,
            "root",
            4,
            [Term::rows(), Term::constant(8), Term::constant(1)],
        )
        .unwrap();
    let mut first = [Operand::default(); 2];
    let mut second = first;
    writer
        .append(
            &fragment,
            &[(buffer(0), buffer(0)), (live(7), buffer(0))],
            &mut first,
        )
        .unwrap();
    writer
        .append(
            &fragment,
            &[(buffer(0), first[1]), (live(7), first[1])],
            &mut second,
        )
        .unwrap();
    assert_eq!(first, [buffer(0), buffer(1)]);
    assert_eq!(second, [buffer(1), buffer(2)]);
    let mut out = [0; 2048];
    let n = writer.finish(&mut out).unwrap();
    let graph = Graph::parse(&out[..n]).unwrap();
    assert_eq!(graph.facts(), 0);
    assert_eq!(graph.buffers(), 3);
    for rows in [1, 3, 8] {
        let mut offsets = [0; MAX_BUFFERS];
        graph.layout(rows, &mut offsets).unwrap();
        let record = Record(RefCell::new(Vec::new()));
        assert_eq!(
            compose(
                &graph,
                &Fixed,
                2..5,
                1 << 3,
                rows,
                0x100000,
                core::convert::identity,
                |op, layer, rows, operands| record.emit(op, layer, rows, operands),
            ),
            Ok(4)
        );
        let calls = record.0.into_inner();
        for pair in calls.chunks_exact(2) {
            assert_eq!(pair[0].2[1].value, pair[1].2[0].value);
            assert_eq!(pair[0].2[1].value, pair[1].2[2].value);
            assert_eq!(pair[0].2[0].value, 0x100000);
            assert_eq!(pair[1].2[1].value, 0x100000 + offsets[2]);
            assert_eq!(pair[0].2[3].value, 8);
            assert_eq!(pair[1].2[3].value, 8);
            assert_eq!(pair[0].2[0].bytes, u64::from(rows) * 8 * 4);
        }
        let none = Record(RefCell::new(Vec::new()));
        assert_eq!(
            compose(
                &graph,
                &Fixed,
                2..5,
                1,
                rows,
                0x100000,
                core::convert::identity,
                |op, layer, rows, operands| none.emit(op, layer, rows, operands),
            ),
            Ok(0)
        );
    }
    assert_eq!(
        Writer::<0, 1, 1, 64>::new([]).append(&fragment, &[], &mut [Operand::default(); 1]),
        Err(Error::Capacity)
    );

    let mut constrained = Writer::<0, 2, 1, 16>::new([]);
    let mut original = [0; 1024];
    let original_bytes = constrained.finish(&mut original).unwrap();
    let mut remapped = [Operand::default(); 2];
    // The two buffer names fit before the stage name exhausts the arena.
    assert_eq!(
        constrained.append(&fragment, &[], &mut remapped),
        Err(Error::Capacity)
    );
    let mut retried = [0; 1024];
    let refused_bytes = constrained.finish(&mut retried).unwrap();
    assert_eq!(&retried[..refused_bytes], &original[..original_bytes]);

    constrained
        .append(&fragment, &[(buffer(0), live(9))], &mut remapped)
        .unwrap();
    let used = constrained.finish(&mut retried).unwrap();
    let graph = Graph::parse(&retried[..used]).unwrap();
    assert_eq!(remapped, [live(9), buffer(0)]);
    assert_eq!((graph.buffers(), graph.stages()), (1, 1));
    assert_eq!(graph.stage(0).unwrap().operands[..2], remapped);

    let mut short = [0xa5; 1024];
    assert_eq!(
        constrained.finish(&mut short[..used - 1]),
        Err(Error::Capacity)
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));
}

#[test]
fn graph_names_round_trip_without_truncation() {
    let mut writer = Writer::<0, 1, 1, 32>::new([]);
    let dims = [Term::rows(), Term::constant(1), Term::constant(1)];
    assert_eq!(
        writer.buffer(0, "hidden\0scratch", 4, dims),
        Err(Error::Invalid)
    );
    writer.buffer(0, "résidual", 4, dims).unwrap();
    assert_eq!(
        writer.stage("copy\0other", 0, 0, 0, 0, 0, &[buffer(0)]),
        Err(Error::Invalid)
    );
    writer.stage("copy", 0, 0, 0, 0, 0, &[buffer(0)]).unwrap();

    let mut bytes = [0; 512];
    let used = writer.finish(&mut bytes).unwrap();
    let suffix = b"next\0";
    bytes[used..used + suffix.len()].copy_from_slice(suffix);
    let graph = Graph::parse(&bytes[..used + suffix.len()]).unwrap();
    assert_eq!(graph.name(graph.buffer(0).unwrap().name), Ok("résidual"));
    assert_eq!(graph.name(graph.stage(0).unwrap().op), Ok("copy"));
    let names_bytes =
        used - size_of::<Header>() - size_of::<BufferSpec>() - size_of::<StageSpec>();
    assert_eq!(graph.name(names_bytes as u32), Err(Error::Invalid));
    assert!(Graph::parse(&bytes[..used - 1]).is_err());
}

#[test]
fn declared_pass_selects_the_expected_stage_and_resolves_its_operands() {
    let mut writer = Writer::<0, 0, 2, 16>::new([]);
    writer.stage("fixed", 0, 1, 1, 1, 0, &[weight(9)]).unwrap();
    writer.stage(
        "joined",
        0,
        1,
        1,
        1,
        1,
        &[
            live(4),
            Operand {
                kind: Operand::STATE,
                index: 7,
            },
        ],
    ).unwrap();
    let bytes = finish(writer);
    let class = ShapeClassId(12);
    let declarations = [ShapeClass {
        id: class,
        passes: &[PassShape {
            id: 6,
            rows: 4,
            segments: 1 << 1,
        }],
    }];
    let graph = Graph::parse(&bytes)
        .unwrap()
        .with_shape_classes(&declarations);
    let pass = graph.shape_class(class).unwrap().passes[0];
    let record = Record(RefCell::new(Vec::new()));
    assert_eq!(
        compose(
            &graph,
            &Fixed,
            1..2,
            pass.segments,
            pass.rows,
            0,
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
    let changed = graph.with_facts(&facts).unwrap();
    assert_eq!((changed.fact(0).unwrap(), changed.fact(1).unwrap()), (7, 8));
    assert_eq!(changed.stages(), graph.stages());
    assert!(graph.with_facts(&facts[..1]).is_err());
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
    assert_eq!(graph.buffer_bytes(3, 1), Err(Error::Invalid));
    // A zero block size has no meaning and is refused when the graph is read.
    let mut zero = Writer::<0, 1, 0, 8>::new([]);
    zero.buffer(0, "x", 1, [Term::blocks(0), Term::constant(1), Term::constant(1)]).unwrap();
    assert!(Graph::parse(&finish(zero)).is_err());
}

#[test]
fn the_arena_places_buffers_in_order_on_256_byte_boundaries() {
    let mut spans = Vec::new();
    assert_eq!(place(&[1, 256, 0, 5], |i, s| spans.push((i, s))), Ok(517));
    assert_eq!(spans, [(0, 0..1), (1, 256..512), (2, 512..512), (3, 512..517)]);
    assert_eq!(place(&[], |_, _| {}), Ok(0));
    assert_eq!(place(&[u64::MAX], |_, _| {}), Ok(u64::MAX));
    assert_eq!(place(&[1, u64::MAX], |_, _| {}), Err(Error::Capacity));
    assert_eq!(place(&[1, u64::MAX - 255], |_, _| {}), Err(Error::Capacity));
}

#[test]
fn a_template_key_names_only_a_declared_shape_and_pass() {
    let mut writer = Writer::<0, 0, 1, 8>::new([]);
    writer.stage("a", 0, 0, 0, 0, 0, &[]).unwrap();
    let bytes = finish(writer);
    let passes = [
        PassShape { id: 3, rows: 8, segments: 2 },
        PassShape { id: 5, rows: 16, segments: 1 },
    ];
    let shapes = [ShapeClass { id: ShapeClassId(7), passes: &passes }];
    let graph = Graph::parse(&bytes).unwrap().with_shape_classes(&shapes);
    let image = crate::resources::ObjectId { namespace: 1, slot: 2 };
    assert_eq!(graph.shape_class(ShapeClassId(7)).unwrap().passes, &passes);
    assert_eq!(graph.shape_class(ShapeClassId(8)), Err(Error::Invalid));
    assert_eq!(
        graph.template_key(image, ShapeClassId(7), None, 0b11),
        Some(TemplateKey { image, shape: ShapeClassId(7), pass: None, mask: 0b11 })
    );
    assert_eq!(
        graph.template_key(image, ShapeClassId(7), Some(5), 1).map(|k| k.pass),
        Some(Some(5))
    );
    assert_eq!(graph.template_key(image, ShapeClassId(7), Some(4), 1), None);
    assert_eq!(graph.template_key(image, ShapeClassId(8), None, 1), None);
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
    assert!(!refused(0, 0, 0, 0, 0, &[Operand::fact(0), weight(99), live(99)]));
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
    assert_eq!(graph.name(0), Ok("x"));
    assert_eq!(graph.name(2), Ok("op"));
    assert_eq!(graph.name(4), Ok(""), "the padding up to a four-byte multiple is empty names");
    assert_eq!(graph.name(8), Err(Error::Invalid), "an offset past the names");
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
    assert_eq!(b.buffer(1, "x", 1, dims), Err(Error::Invalid), "indexes come in order");
    assert_eq!(b.buffer(0, "a\0b", 1, dims), Err(Error::Invalid), "a name with a terminator inside");
    assert_eq!(b.buffer(0, "abcdefgh", 1, dims), Err(Error::Capacity), "a name past the names");
    b.buffer(0, "a", 1, dims).unwrap();
    b.buffer(1, "b", 1, dims).unwrap();
    assert_eq!(b.buffer(2, "c", 1, dims), Err(Error::Invalid), "a third buffer in two slots");
    let many = [buffer(0); OPERANDS + 1];
    assert_eq!(b.once("op", 0, 0, &many), Err(Error::Capacity), "more operands than a stage holds");
    b.once("op", 0, 0, &[buffer(0)]).unwrap();
    assert_eq!(b.once("op2", 0, 0, &[]), Err(Error::Capacity), "a second stage in one slot");
    assert_eq!(b.finish(&mut [0; 8]), Err(Error::Capacity), "a destination too small for the records");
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
