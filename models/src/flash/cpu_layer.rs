// SPDX-License-Identifier: MIT
//! CPU half of a Flash MoE layer, after the original router's fence.
//!
//! The walk's CPU share runs each missed Expert through `routed`, using
//! its original tensor rows and the production kernel pointer tables.
//!
//! Original IDs and weights retain token/rank order; the owner registers
//! exclusive per-Expert output/scratch and retains all
//! original Object leases through exact completion. This module neither
//! recomputes routing nor combines arithmetic.
/// One Expert for every routed pair, into each
/// pair's `ymiss` row, unweighted. Quantization reads the routed input rows
/// directly; the down projection writes the original destination rows.
///
/// # Safety
/// `rows` names this Expert's input/output rows in retained `x`/`ymiss`.
/// The format/layout were admitted at startup, CPU kernels are available,
/// and scratch holds MAX_ROWS of that layout. Inputs and outputs are disjoint.
#[cfg(any(all(feature = "kernel", target_os = "none"), feature = "linux-vendor"))]
pub(crate) unsafe fn routed(
    format: modelos_core::engine::cpu::Format,
    layout: modelos_core::engine::cpu::Layout,
    blob: &[u8],
    mut rows: impl ExactSizeIterator<Item = (usize, usize)>,
    x: *const f32,
    ymiss: *mut f32,
    scratch: &mut super::walk::Scratch,
) {
    use super::walk::MAX_ROWS;
    use modelos_core::engine::cpu::Expert;
    let singleton = rows.len() == 1;
    let mut batch = [(0usize, 0usize); MAX_ROWS];
    loop {
        let mut k = 0;
        for (token, output) in rows.by_ref().take(MAX_ROWS) {
            batch[k] = (token, output);
            k += 1;
        }
        if k == 0 { break; }
        Expert::new(
            format,
            layout,
            blob,
            x,
            ymiss,
            &batch[..k],
            singleton,
            &mut scratch.activation,
            &mut scratch.quantized,
            &mut scratch.hidden,
        ).run();
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use crate::flash::walk::Share;
    #[test]
    fn prompt_cpu_batches_use_grouped_slots_and_full_expert_cardinality() {
        use crate::flash::walk::{
            prompt::Tables,
            MAX_ROWS,
        };
        for tokens in [1, 8, 9, 17, 64, 65, 127, 128, 512] {
            // Expert 2 serves every token, and Expert 0 stays on the GPU.
            let ids: std::vec::Vec<_> = (0..tokens).flat_map(|_| [2, 0]).collect();
            let mut counts = [0; 3];
            let mut offsets = [0; 4];
            let mut order = [0; 3];
            let mut slots = std::vec![0; ids.len()];
            let mut source = std::vec![0; ids.len()];
            let mut identity = std::vec![0; ids.len()];
            let mut tables = Tables {
                counts: &mut counts,
                offsets: &mut offsets,
                order: &mut order,
                slots: &mut slots,
                source: &mut source,
                identity: &mut identity,
            };
            let table = modelos_core::model::join::Table::from_policy(
                modelos_core::model::join::Strategy::Probe,
                &[modelos_core::model::join::Target::Resident, modelos_core::model::join::Target::Probe, modelos_core::model::join::Target::Cpu], 256, 4);
            for captured in [false, true] {
                let summary = tables.build(&ids, 2, table, captured).unwrap();
                assert_eq!(
                    (summary.gpu_rows, summary.cpu_rows),
                    (tokens as u32, tokens as u32)
                );
                let share = Share {
                    source: tables.source.as_ptr(), offsets: tables.offsets.as_ptr(),
                    counts: tables.counts.as_ptr(), destinations: tables.identity.as_ptr(),
                    x: core::ptr::null(), ymiss: core::ptr::null_mut(),
                };
                let mut r = unsafe { share.rows(2) };
                let singleton = r.len() == 1;
                assert_eq!(r.len(), tokens);
                assert_eq!(unsafe { share.rows(1) }.len(), 0);
                assert_eq!(singleton, tokens == 1);
                let mut input = [usize::MAX; MAX_ROWS];
                let mut output = [usize::MAX; MAX_ROWS];
                let mut seen = 0;
                let mut batches = 0;
                loop {
                    let mut n = 0;
                    for (token, slot) in r.by_ref().take(MAX_ROWS) {
                        input[n] = token; output[n] = slot; n += 1;
                    }
                    if n == 0 {
                        break;
                    }
                    assert_eq!(n, (tokens - seen).min(MAX_ROWS));
                    for i in 0..n {
                        assert_eq!(input[i], seen + i);
                        assert_eq!(
                            output[i],
                            if captured { (seen + i) * 2 } else { tokens + seen + i }
                        );
                    }
                    // In particular the one-row tail after 8/16/64/128
                    // rows must not select the original singleton kernel.
                    assert_eq!(singleton, tokens == 1);
                    seen += n;
                    batches += 1;
                }
                assert_eq!(seen, tokens);
                assert_eq!(batches, tokens.div_ceil(MAX_ROWS));
            }
        }
    }
}
