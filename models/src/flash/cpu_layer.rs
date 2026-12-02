// SPDX-License-Identifier: MIT
//! CPU half of a Flash MoE layer, after the original router's fence.
//!
//! The walk's CPU share runs each missed Expert through `gathered`: its
//! routed tokens in consecutive rows, one kernel call for all of them.
//!
//! Original IDs and weights retain token/rank order; the owner registers
//! exclusive per-Expert output/scratch and retains all
//! original Object leases through exact completion. This module neither
//! recomputes routing nor combines arithmetic.
#[cfg(all(feature = "kernel", target_os = "none"))]
use modelos_core::{engine::cpu::Kernel, step::Rows};
#[cfg(all(feature = "kernel", target_os = "none"))]
use modelos_core::Result;

/// One Expert for every routed pair, into each
/// pair's `ymiss` row, unweighted. The pairs' token inputs are gathered
/// into consecutive rows so the production kernels read the blob once for
/// all of them, as Strata's CPU worker gathers its routed tokens (one
/// token a call read the 2.66 MB blob once a token).
///
/// # Safety
/// `rows` names this Expert's input/output rows in retained `x`/`ymiss`.
/// The format/layout were admitted at startup, CPU kernels are available,
/// and scratch holds MAX_ROWS of that layout. Inputs and outputs are disjoint.
#[cfg(all(feature = "kernel", target_os = "none"))]
pub(crate) unsafe fn gathered(
    format: modelos_core::engine::cpu::Format,
    layout: modelos_core::engine::cpu::Layout,
    blob: &[u8],
    mut rows: impl Iterator<Item = (usize, usize)> + Clone,
    x: *const f32,
    ymiss: *mut f32,
    scratch: &mut super::walk::Scratch,
) -> Result<()> {
    use super::walk::MAX_ROWS;
    use modelos_core::engine::{cpu::Expert, CpuKernels};
    let singleton = rows.clone().nth(1).is_none();
    let mut outputs = [0usize; MAX_ROWS];
    loop {
        let mut k = 0;
        for (token, output) in rows.by_ref().take(MAX_ROWS) {
            core::ptr::copy_nonoverlapping(
                x.add(token * format.input),
                scratch.input.as_mut_ptr().add(k * format.input),
                format.input,
            );
            outputs[k] = output;
            k += 1;
        }
        if k == 0 { break; }
        let mut job = Expert::new(
            format,
            layout,
            blob,
            &scratch.input[..k * format.input],
            &mut scratch.output,
            &mut scratch.activation,
            &mut scratch.quantized,
            &mut scratch.hidden,
        );
        if singleton { job.set_routed_tokens(1); }
        let mut jobs = [job];
        let core::task::Poll::Ready(result) = jobs.run(
            Kernel::Expert as u64, 0, Rows { first: 0, count: k as u32 },
        ) else { return Err(modelos_core::Error::State); };
        result?;
        for (r, &output) in outputs[..k].iter().enumerate() {
            core::ptr::copy_nonoverlapping(
                jobs[0].output().as_ptr().add(r * format.input),
                ymiss.add(output * format.input),
                format.input,
            );
        }
    }
    Ok(())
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
            let summary = tables.build(&ids, 2, &[false, false, true]).unwrap();
            assert_eq!(
                (summary.gpu_rows, summary.cpu_rows),
                (tokens as u32, tokens as u32)
            );
            for grouped in [false, true] {
                let share = Share {
                    ids: ids.as_ptr(),
                    grouped: grouped.then_some((tables.source.as_ptr(), tables.offsets.as_ptr(), tables.counts.as_ptr())),
                    x: core::ptr::null(), ymiss: core::ptr::null_mut(), pairs: ids.len(),
                };
                let mut r = unsafe { share.rows(2, 2) };
                let singleton = r.clone().nth(1).is_none();
                assert_eq!(r.clone().count(), tokens);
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
                            if grouped {
                                tokens + seen + i
                            } else {
                                (seen + i) * 2
                            }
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
            let share = Share {
                ids: ids.as_ptr(),
                grouped: Some((tables.source.as_ptr(), tables.offsets.as_ptr(), tables.counts.as_ptr())),
                x: core::ptr::null(), ymiss: core::ptr::null_mut(), pairs: ids.len(),
            };
            assert_eq!(unsafe { share.rows(1, 2) }.count(), 0);
        }
    }
}
