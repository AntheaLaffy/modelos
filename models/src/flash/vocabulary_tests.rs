// SPDX-License-Identifier: MIT
//! The MTP record staging and row selection the vocabulary exposes.
extern crate std;
use super::*;

#[test]
fn record_batches_leave_each_others_cells_and_padding_untouched() {
    let mut out = [-99; 32];
    write_mtp_records(&mut out[4..20], &[1, 2], 7, 3);
    assert_eq!(&out[4..20], &[1, 2, 7, 8, 2, 8, 8, 9, 2, 9, 7, 7, 7, 8, 8, 8]);
    let prior = out[4..20].to_vec();
    write_mtp_records(&mut out[20..28], &[3], 19, 3);
    assert_eq!(&out[20..28], &[3, 19, 20, 5, 20, 19, 19, 19]);
    assert_eq!(&out[4..20], prior);
    assert_eq!(&out[..4], &[-99; 4]);
    assert_eq!(&out[28..], &[-99; 4]);
}

/// Leaf ABI comparisons use the public fragment composer and production bindings.
pub(crate) fn record_graph<'a, 'p, 'image: 'p>(
    model: &'a Model<'image>,
    parts: impl IntoIterator<Item = &'p (core::ops::Range<u32>, u32,
        modelos_core::model::graph::Fragment<'p, PlanPlaces<'p, 'p, 'p>, BankGroups<'p, 'a>>)>,
    plans: &'p [GroupPlan<'p, 'a, 'image>], positions: Option<PositionRows<'a>>,
    registry: Registry<'a>, sequence: &mut Sequence<'_>, operands: &'a [&'a Mapping],
    copied: Option<&gpu::program::CoherentFlag<'_>>,
) -> gpu::Result<Vec<CopySlot>> where 'a: 'p {
    use modelos_core::model::graph::compose;
    if let Some(flag) = copied { sequence.wait_external(flag)?; }
    let mut copies = Vec::new();
    for (layers, segments, fragment) in parts {
        let places = PlanPlaces { plans, ..fragment.places };
        let mut banks = fragment.context;
        if let Some((window, super::super::runtime::Stage::Commit { banked: true })) = places.window {
            banks.commit_stride = Some(window.layout().capacity + 2);
        }
        sequence.append(|sequence| compose(fragment.graph.as_ref().unwrap(), &places,
            layers.clone(), *segments, fragment.rows, fragment.arena, gpu::Error::from,
            |op, layer, rows, resolved| Vocabulary { model, banks, operands, registry, plans, positions, input: None, patch_copies: true }
                .emit(sequence, op, layer, rows, resolved, &mut copies)))?;
        if let Some((window, super::super::runtime::Stage::Head)) = places.window {
            window.record_acceptance(model, registry, sequence)?;
        }
    }
    Ok(copies)
}

/// Observe real vocabulary launches after native descriptor encoding.
pub(crate) fn observe(
    vocabulary: &Vocabulary<'_, '_, '_>, op: &str, layer: u32, rows: u32,
    operands: &[Resolved], key: u32,
) -> Vec<super::super::runtime::tests::ObservedCall> {
    use gpu::{entry::DriverWindows, launch::LocalStorage, program::RelocationSlot};
    let entry = vocabulary.model.entry(vocabulary.registry, key).unwrap().resources();
    let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
    let local = LocalStorage { address: 0x6000000000, bytes: 1 << 30, bytes_per_thread: 1 << 20, tpc_slots: 512 };
    let mut bytes = std::vec![0; 1 << 20];
    let mut push = [0; 1024];
    let mut slots = [core::mem::MaybeUninit::uninit(); 128];
    let mut sequence = Sequence::new(&mut bytes, 0x4000000000, &mut push, &windows, &local,
        0x4100000000, 1, false, RelocationSlot::initialize(&mut slots), &[], None, None);
    vocabulary.emit(&mut sequence, op, layer, rows, operands, &mut Vec::new()).unwrap();
    let program = sequence.finish_template().unwrap();
    let mut end: usize = 0;
    (0..program.recording.kernels).map(|_| {
        let bank = end.next_multiple_of(256);
        let qmd = (bank + entry.constant0_bytes).next_multiple_of(256);
        let word = |i: usize| u32::from_le_bytes(program.descriptors[qmd + i * 4..qmd + i * 4 + 4].try_into().unwrap());
        assert_eq!((u64::from(word(32)) << 4) | (u64::from(word(33) & 0x1fffff) << 36), entry.program);
        end = qmd + 384;
        let start = bank + entry.parameter_base as usize;
        let cluster = (((word(4) >> 23) & 7) == 3).then(|| gpu::launch::Cluster {
            dimensions: core::array::from_fn(|axis| (word(64) >> (axis * 8)) & 63),
        });
        super::super::runtime::tests::ObservedCall {
            role: key, bytes: program.descriptors[start..start + entry.parameter_bytes as usize].to_vec(),
            grid: core::array::from_fn(|axis| [word(39), word(40) & 0xffff, word(41) & 0xffff][axis]
                * cluster.map_or(1, |c| c.dimensions[axis])),
            block: [word(34) & 0xffff, word(34) >> 16, word(35) & 0xff], shared: 0, cluster,
        }
    }).collect()
}
