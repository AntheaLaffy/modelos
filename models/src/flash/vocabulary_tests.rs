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
            |op, layer, rows, resolved| Vocabulary { model, banks, operands, registry, plans, positions, input: None }
                .emit(sequence, op, layer, rows, resolved, &mut copies)))?;
        if let Some((window, super::super::runtime::Stage::Head)) = places.window {
            window.record_acceptance(model, registry, sequence)?;
        }
    }
    Ok(copies)
}
