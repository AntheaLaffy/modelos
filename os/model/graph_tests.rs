// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::{Error, Result};
use core::cell::RefCell;
use core::mem::size_of;
use std::string::{String, ToString};
use std::vec::Vec;

fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    // Safety: a plain repr(C) record viewed as its own bytes.
    unsafe { core::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

#[derive(Default)]
struct Builder {
    facts: Vec<u32>,
    buffers: Vec<BufferSpec>,
    stages: Vec<StageSpec>,
    names: Vec<u8>,
}
impl Builder {
    fn name(&mut self, s: &str) -> u32 {
        let at = self.names.len() as u32;
        self.names.extend_from_slice(s.as_bytes());
        self.names.push(0);
        at
    }
    fn buffer(&mut self, name: &str, element: u32, dims: [Term; 3]) -> u32 {
        let name = self.name(name);
        self.buffers.push(BufferSpec {
            name,
            element,
            dims,
        });
        self.buffers.len() as u32 - 1
    }
    fn stage(
        &mut self,
        op: &str,
        first: u32,
        last: u32,
        every: u32,
        residues: u32,
        ops: &[Operand],
    ) {
        let op = self.name(op);
        let mut operands = [Operand::default(); OPERANDS];
        operands[..ops.len()].copy_from_slice(ops);
        self.stages.push(StageSpec {
            op,
            first,
            last,
            every,
            residues,
            segment: 0,
            count: ops.len() as u32,
            operands,
        });
    }
    fn finish(&self) -> Vec<u8> {
        let mut names = self.names.clone();
        while names.len() % 4 != 0 {
            names.push(0);
        }
        let header = Header {
            magic: MAGIC,
            version: 1,
            facts: self.facts.len() as u32,
            buffers: self.buffers.len() as u32,
            stages: self.stages.len() as u32,
            names_bytes: names.len() as u32,
            reserved: 0,
        };
        let mut out = bytes_of(&header).to_vec();
        for f in &self.facts {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for b in &self.buffers {
            out.extend_from_slice(bytes_of(b));
        }
        for s in &self.stages {
            out.extend_from_slice(bytes_of(s));
        }
        out.extend_from_slice(&names);
        out
    }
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
    let mut b = Builder::default();
    b.facts = std::vec![4, 8]; // layers, hidden
    let residual = b.buffer(
        "residual",
        4,
        [Term::rows(), Term::fact(1), Term::constant(1)],
    );
    let normalized = b.buffer(
        "normalized",
        2,
        [Term::rows(), Term::fact(1), Term::constant(1)],
    );
    b.stage("embed", 0, 0, 0, 0, &[live(0), buffer(residual)]);
    b.stage(
        "norm",
        0,
        3,
        1,
        1,
        &[buffer(residual), buffer(normalized), weight(0)],
    );
    b.stage(
        "recurrence",
        0,
        3,
        4,
        0b0111,
        &[buffer(normalized), buffer(residual)],
    );
    b.stage(
        "attention",
        0,
        3,
        4,
        0b1000,
        &[buffer(normalized), buffer(residual), weight(1)],
    );
    b.finish()
}

struct Record(RefCell<Vec<(String, u32, Vec<Resolved>)>>);
impl Vocabulary for Record {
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
    fn state(&self, _group: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0x2000_0000 + u64::from(layer) * 0x100 + u64::from(role), 4))
    }
}

struct Groups;
impl Places for Groups {
    fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        Fixed.weight(layer, role)
    }
    fn state(&self, group: u32) -> Result<(u64, u64)> {
        Fixed.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        Fixed.live(layer, role)
    }
    fn live_nth(&self, layer: u32, role: u32, index: u32) -> Result<(u64, u64)> {
        let (base, bytes) = self.live(layer, role)?;
        Ok((base + 16 * u64::from(index), bytes))
    }
}

#[test]
fn an_explicit_live_binding_index_applies_to_every_stage_in_a_region() {
    let mut writer = Builder::default();
    writer.stage("begin", 0, 0, 0, 0, &[live(4), live(12), weight(9)]);
    writer.stage("end", 0, 0, 0, 0, &[live(4)]);
    let bytes = writer.finish();
    let graph = Graph::parse(&bytes).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    for index in 0..3 {
        assert_eq!(
            compose_at(&graph, &record, &Groups, index, 0..1, 1, 8, 0),
            Ok(2),
        );
    }
    let recorded = record.0.borrow();
    for (index, pair) in recorded.chunks_exact(2).enumerate() {
        let offset = 16 * index as u64;
        assert_eq!(pair[0].0, "begin");
        assert_eq!(pair[1].0, "end");
        assert_eq!(pair[0].2[0].value, 0x2000_0004 + offset);
        assert_eq!(pair[0].2[1].value, 0x2000_000c + offset);
        assert_eq!(pair[0].2[2].value, 0x1000_0009);
        assert_eq!(pair[1].2[0], pair[0].2[0]);
    }
    let ordinary = Record(RefCell::new(Vec::new()));
    compose_at(&graph, &ordinary, &Fixed, 2, 0..1, 1, 8, 0).unwrap();
    assert_eq!(&ordinary.0.into_inner()[..], &recorded[..2]);
}

#[test]
fn the_layout_sizes_every_buffer_by_the_rounds_rows() {
    let data = toy();
    let g = Graph::parse(&data).unwrap();
    let mut offsets = [0u64; MAX_BUFFERS];
    assert_eq!(g.buffer_bytes(0, 3), Ok(3 * 8 * 4));
    let total = g.layout(3, &mut offsets).unwrap();
    assert_eq!(
        (offsets[0], offsets[1]),
        (0, 256),
        "each buffer 256-byte aligned"
    );
    assert_eq!(total, 256 + 3 * 8 * 2);
}

#[test]
fn stages_apply_to_the_layers_their_residues_name() {
    let data = toy();
    let g = Graph::parse(&data).unwrap();
    let at = |i: u32| {
        (0..4)
            .filter(|&l| g.stage(i).unwrap().applies(l))
            .collect::<Vec<_>>()
    };
    assert_eq!(at(0), std::vec![0], "a layer-free stage runs once");
    assert_eq!(at(1), std::vec![0, 1, 2, 3]);
    assert_eq!(at(2), std::vec![0, 1, 2]);
    assert_eq!(at(3), std::vec![3]);
}

#[test]
fn compose_emits_every_stage_in_layer_order_with_resolved_operands() {
    let data = toy();
    let g = Graph::parse(&data).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    let arena = 0x4000_0000u64;
    assert_eq!(
        compose(&g, &record, &Fixed, 0..4, u32::MAX, 2, arena),
        Ok(9)
    );
    let got = record.0.into_inner();
    let order: Vec<(&str, u32)> = got.iter().map(|(op, l, _)| (op.as_str(), *l)).collect();
    assert_eq!(
        order,
        std::vec![
            ("embed", 0),
            ("norm", 0),
            ("recurrence", 0),
            ("norm", 1),
            ("recurrence", 1),
            ("norm", 2),
            ("recurrence", 2),
            ("norm", 3),
            ("attention", 3),
        ]
    );
    let attention = &got[8].2;
    assert_eq!(
        attention[0].value,
        arena + 256,
        "normalized, after residual"
    );
    assert_eq!(attention[0].bytes, 2 * 8 * 2);
    assert_eq!(
        attention[2].value,
        0x1000_0000 + 3 * 0x100 + 1,
        "layer 3's weight role 1"
    );
    assert_eq!(got[0].2[0].value, 0x2000_0000, "the Live port");
}

#[test]
fn a_malformed_graph_is_refused() {
    let mut data = toy();
    data[0] = b'X';
    assert!(Graph::parse(&data).is_err(), "magic");
    let mut b = Builder::default();
    b.facts = std::vec![4];
    b.buffer("x", 4, [Term::fact(3), Term::rows(), Term::constant(1)]);
    assert!(
        Graph::parse(&b.finish()).is_err(),
        "a term names a fact that does not exist"
    );
    let mut b = Builder::default();
    b.stage("op", 0, 1, 1, 1, &[buffer(0)]);
    assert!(
        Graph::parse(&b.finish()).is_err(),
        "an operand names a buffer that does not exist"
    );
    let mut b = Builder::default();
    b.stage("op", 0, 3, 4, 0, &[]);
    assert!(
        Graph::parse(&b.finish()).is_err(),
        "a repeating stage with no residue"
    );
}

#[test]
fn compose_runs_only_the_layers_it_is_given() {
    let data = toy();
    let g = Graph::parse(&data).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    assert_eq!(
        compose(&g, &record, &Fixed, 3..4, u32::MAX, 2, 0x4000_0000),
        Ok(2)
    );
    let got = record.0.into_inner();
    let order: Vec<(&str, u32)> = got.iter().map(|(op, l, _)| (op.as_str(), *l)).collect();
    assert_eq!(order, std::vec![("norm", 3), ("attention", 3)]);
    let empty = Record(RefCell::new(Vec::new()));
    assert_eq!(
        compose(&g, &empty, &Fixed, 2..2, u32::MAX, 2, 0),
        Err(Error::Invalid),
        "no layers"
    );
}

#[test]
fn compose_runs_only_the_segments_it_is_given() {
    let mut b = Builder::default();
    b.facts = std::vec![4, 8];
    let residual = b.buffer(
        "residual",
        4,
        [Term::rows(), Term::fact(1), Term::constant(1)],
    );
    b.stage("before", 0, 3, 1, 1, &[buffer(residual)]);
    b.stage("after", 0, 3, 1, 1, &[buffer(residual)]);
    b.stages[1].segment = 1;
    let data = b.finish();
    let g = Graph::parse(&data).unwrap();
    let ops = |segments: u32| {
        let record = Record(RefCell::new(Vec::new()));
        compose(&g, &record, &Fixed, 0..1, segments, 2, 0).unwrap();
        record
            .0
            .into_inner()
            .into_iter()
            .map(|(op, _, _)| op)
            .collect::<Vec<_>>()
    };
    assert_eq!(ops(0b01), std::vec!["before".to_string()]);
    assert_eq!(ops(0b10), std::vec!["after".to_string()]);
    assert_eq!(
        ops(0b11),
        std::vec!["before".to_string(), "after".to_string()]
    );
}

#[test]
fn a_live_plan_is_resolved_for_its_own_layer() {
    let mut b = Builder::default();
    b.stage("groups", 0, 3, 1, 1, &[live(7)]);
    let bytes = b.finish();
    let graph = Graph::parse(&bytes).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    assert_eq!(compose(&graph, &record, &Fixed, 2..4, 1, 1, 0), Ok(2));
    let got = record.0.into_inner();
    assert_eq!(got[0].2[0].value, 0x2000_0207);
    assert_eq!(got[1].2[0].value, 0x2000_0307);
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
            compose(&graph, &record, &Fixed, 2..5, 1 << 3, rows, 0x100000),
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
            compose(&graph, &none, &Fixed, 2..5, 1, rows, 0x100000),
            Ok(0)
        );
    }
    assert_eq!(
        Writer::<0, 1, 1, 64>::new([]).append(&fragment, &[], &mut [Operand::default(); 1]),
        Err(Error::Capacity)
    );
}

#[test]
fn shape_classes_keep_the_pass_geometry_separate_from_legacy_graph_bytes() {
    let data = toy();
    let graph = Graph::parse(&data).unwrap();
    let passes = [
        PassShape {
            id: 0,
            rows: 2048,
            segments: 1,
        },
        PassShape {
            id: 1,
            rows: 16,
            segments: 1,
        },
    ];
    let shape = ShapeClass {
        id: ShapeClassId(7),
        passes: &passes,
    };
    let declared = [shape];
    let ambiguous = [shape, shape];
    let bound = graph.with_shape_classes(&declared).unwrap();

    assert_eq!(bound.shape_class(shape.id), Ok(shape));
    assert_eq!(bound.shape_class(ShapeClassId(8)), Err(Error::Invalid));
    assert_eq!(graph.shape_class(shape.id), Err(Error::Invalid));
    assert_eq!(bound.buffer_bytes(0, 3), graph.buffer_bytes(0, 3));

    let image = crate::resources::ObjectId {
        namespace: 17,
        slot: 6,
        generation: 3,
    };
    assert_eq!(bound.template_key(image, shape.id), None);
    assert!(matches!(
        bound.with_template_revision(0, 9),
        Err(Error::Invalid)
    ));
    assert!(matches!(
        bound.with_template_revision(5, 0),
        Err(Error::Invalid)
    ));
    let versioned = bound.with_template_revision(5, 9).unwrap();
    let key = versioned.template_key(image, shape.id).unwrap();
    assert_eq!(
        key,
        TemplateKey {
            image,
            graph_version: 5,
            shape: shape.id,
            vocabulary_abi: 9
        }
    );
    assert_eq!(versioned.template_key(image, ShapeClassId(8)), None);
    assert_ne!(
        versioned.template_key(
            crate::resources::ObjectId {
                generation: 4,
                ..image
            },
            shape.id
        ),
        Some(key),
    );
    assert_ne!(
        bound
            .with_template_revision(6, 9)
            .unwrap()
            .template_key(image, shape.id),
        Some(key)
    );
    assert_ne!(
        bound
            .with_template_revision(5, 10)
            .unwrap()
            .template_key(image, shape.id),
        Some(key)
    );
    assert!(matches!(
        graph.with_shape_classes(&ambiguous),
        Err(Error::Invalid)
    ));
}

#[test]
fn a_declared_pass_controls_the_composers_rows_and_segments() {
    let op = "wide";
    let mut writer = Builder::default();
    let dims = [Term::rows(), Term::constant(1), Term::constant(1)];
    let data_buffer = writer.buffer("rows", 4, dims);
    writer.stage("other", 0, 0, 0, 0, &[]);
    writer.stage(op, 0, 0, 0, 0, &[buffer(data_buffer)]);
    writer.stages.last_mut().unwrap().segment = 1;
    let bytes = writer.finish();
    let graph = Graph::parse(&bytes).unwrap();
    let classes = [ShapeClass {
        id: ShapeClassId(3),
        passes: &[PassShape {
            id: 9,
            rows: 4,
            segments: 1 << 1,
        }],
    }];
    let graph = graph.with_shape_classes(&classes).unwrap();
    let record = Record(RefCell::new(Vec::new()));
    assert_eq!(
        compose_pass(
            &graph,
            ShapeClassId(3),
            0,
            &record,
            &Fixed,
            0..1,
            0x4000_0000
        ),
        Err(Error::Invalid),
    );
    assert!(record.0.borrow().is_empty());
    assert_eq!(
        compose_pass(
            &graph,
            ShapeClassId(3),
            9,
            &record,
            &Fixed,
            0..1,
            0x4000_0000
        ),
        Ok(1),
    );
    let emitted = record.0.into_inner();
    assert_eq!(emitted[0].0, op);
    assert_eq!(emitted[0].2[0].bytes, 4 * 4);
}

#[test]
fn graph_composition_returns_the_original_recorders_complete_program() {
    use crate::gpu::{
        self, dma::DmaCopy, entry::DriverWindows, launch::LocalStorage, program::Sequence,
    };

    let mut writer = Builder::default();
    let bytes = writer.buffer(
        "rows",
        4,
        [Term::rows(), Term::constant(1), Term::constant(1)],
    );
    writer.stage("copy", 0, 0, 0, 0, &[buffer(bytes)]);
    let data = writer.finish();
    let class = ShapeClassId(11);
    let classes = [ShapeClass {
        id: class,
        passes: &[PassShape {
            id: 4,
            rows: 8,
            segments: 1,
        }],
    }];
    let graph = Graph::parse(&data)
        .unwrap()
        .with_shape_classes(&classes)
        .unwrap();
    let windows = DriverWindows {
        local: 0x5000000000,
        shared: 0x6000000000,
    };
    let local = LocalStorage {
        address: 0x700000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    };
    let arena = 0x400000000;
    let descriptor = 0x500000000;
    let release = 0x60000a000;
    let sink = 0x710000000;
    let mut desc = [0; 256];
    let mut push = [0; 128];
    let sequence = Sequence::new(
        &mut desc, descriptor, &mut push, &windows, &local, release, 91, false,
    )
    .unwrap();
    let (program, relocation) = compose_recorded_pass(
        &graph,
        class,
        4,
        &Fixed,
        0..1,
        arena,
        sequence,
        |sequence, op, _, _, resolved| {
            assert_eq!(op, "copy");
            sequence.copy(resolved[0].value, sink, resolved[0].bytes as u32)
        },
    )
    .unwrap();
    assert!(relocation.is_none());
    let first = DmaCopy {
        source: arena,
        destination: sink,
        release,
        bytes: 32,
        value: 1,
    }
    .build()
    .unwrap();
    assert_eq!(&program.push_words()[..first.len()], &first);
    assert_eq!(
        (program.recording().copies, program.recording().words),
        (1, 31)
    );

    let sequence = Sequence::new(
        &mut desc, descriptor, &mut push, &windows, &local, release, 91, false,
    )
    .unwrap();
    assert!(matches!(
        compose_recorded_pass(
            &graph,
            class,
            4,
            &Fixed,
            0..1,
            arena,
            sequence,
            |sequence, _, _, _, _| {
                sequence.copy(arena, sink, 32)?;
                Err(gpu::Error::Unsupported)
            },
        ),
        Err(gpu::Error::Unsupported)
    ));

    let mut sequence = Sequence::new(
        &mut desc, descriptor, &mut push, &windows, &local, release, 91, false,
    )
    .unwrap();
    sequence.copy(arena, sink, 32).unwrap();
    // Layer 1 has no operations in this declared shape. The existing
    // prelude copy cannot stand in for a Program recorded from the graph.
    assert!(matches!(
        compose_recorded_pass(
            &graph,
            class,
            4,
            &Fixed,
            1..2,
            arena,
            sequence,
            |_, _, _, _, _| unreachable!(),
        ),
        Err(gpu::Error::Missing)
    ));

    let mut sequence = Sequence::new(
        &mut desc, descriptor, &mut push, &windows, &local, release, 91, false,
    )
    .unwrap();
    sequence.copy(arena, sink, 32).unwrap();
    // A selected stage can legitimately be a no-op when fused into another
    // operation. A pass containing only such a stage still emits no work.
    let mut visited = false;
    assert!(matches!(
        compose_recorded_pass(
            &graph,
            class,
            4,
            &Fixed,
            0..1,
            arena,
            sequence,
            |_, _, _, _, _| {
                visited = true;
                Ok(())
            },
        ),
        Err(gpu::Error::Missing)
    ));
    assert!(visited);
}

#[test]
fn indexed_regions_append_to_one_program_and_a_failed_region_cannot_seal() {
    use crate::gpu::{self, entry::DriverWindows, launch::LocalStorage, program::Sequence};

    let mut writer = Builder::default();
    writer.stage("group", 0, 0, 0, 0, &[live(4)]);
    writer.stage("tail", 0, 0, 0, 0, &[live(12)]);
    writer.stages.last_mut().unwrap().segment = 1;
    let bytes = writer.finish();
    let graph = Graph::parse(&bytes).unwrap();
    let windows = DriverWindows {
        local: 0x5000000000,
        shared: 0x6000000000,
    };
    let local = LocalStorage {
        address: 0x700000000,
        bytes: LocalStorage::requirements(256, 512).unwrap().1,
        bytes_per_thread: 256,
        tpc_slots: 512,
    };
    let start = |desc, push| {
        Sequence::new(
            desc,
            0x500000000,
            push,
            &windows,
            &local,
            0x60000a000,
            91,
            false,
        )
        .unwrap()
    };
    let mut desc = [0; 256];
    let mut push = [0; 128];
    let mut sequence = start(&mut desc, &mut push);
    let mut direct_desc = [0; 256];
    let mut direct_push = [0; 128];
    let mut direct = start(&mut direct_desc, &mut direct_push);
    let sink = 0x710000000;
    let emit = |sequence: &mut Sequence<'_>, _op: &str, _, _, operands: &[Resolved]| {
        let operand = operands[0];
        sequence.copy(operand.value, sink, operand.bytes as u32)
    };
    for (index, segment) in [(Some(0), 1), (Some(2), 1), (None, 2)] {
        assert_eq!(
            append_recorded_region(
                &mut sequence,
                &graph,
                &Groups,
                index,
                0..1,
                segment,
                8,
                0,
                emit
            ),
            Ok(1)
        );
    }
    for source in [0x2000_0004, 0x2000_0024, 0x2000_000c] {
        direct.copy(source, sink, 4).unwrap();
    }
    let program = sequence.finish_image().unwrap();
    let original = direct.finish_image().unwrap();
    assert_eq!(program.recording().copies, 3);
    assert_eq!(program.push_words(), original.push_words());

    let mut failed_desc = [0; 256];
    let mut failed_push = [0; 128];
    let mut sequence = start(&mut failed_desc, &mut failed_push);
    sequence.copy(0x2000_0004, sink, 4).unwrap();
    assert_eq!(
        append_recorded_region(
            &mut sequence,
            &graph,
            &Groups,
            Some(2),
            0..1,
            1,
            8,
            0,
            |sequence, _, _, _, operands| {
                sequence.copy(operands[0].value, sink, 4)?;
                Err(gpu::Error::Unsupported)
            },
        ),
        Err(gpu::Error::Unsupported)
    );
    assert!(matches!(sequence.finish_image(), Err(gpu::Error::Invalid)));
}

#[test]
fn declared_ports_follow_the_same_shape_layer_and_segment_selection() {
    let mut writer = Builder::default();
    writer.stage("fixed", 0, 1, 1, 1, &[weight(9)]);
    writer.stage(
        "joined",
        0,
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
    );
    writer.stages.last_mut().unwrap().segment = 1;
    let bytes = writer.finish();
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
        .with_shape_classes(&declarations)
        .unwrap();
    let mut ports = Vec::new();
    visit_declared_ports(&graph, class, 6, 1..2, |layer, role| {
        ports.push((layer, role));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        ports,
        [
            (1, live(4)),
            (
                1,
                Operand {
                    kind: Operand::STATE,
                    index: 7
                }
            ),
        ]
    );
}
