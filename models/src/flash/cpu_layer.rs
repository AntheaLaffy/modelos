// SPDX-License-Identifier: MIT
//! CPU half of a Flash MoE layer, after the original router's fence.
//!
//! The walk's CPU share runs each missed Expert through `gathered`: its
//! routed tokens in consecutive rows, one kernel call for all of them.
//!
//! Original IDs and weights retain token/rank order; the owner registers
//! exclusive per-Expert output/scratch with ProductionKernels and retains all
//! original Object leases through exact completion. This module neither
//! recomputes routing nor combines arithmetic.
#[cfg(all(feature = "kernel", target_os = "none"))]
use modelos_core::{engine::cpu::Kernel, step::Rows};
use modelos_core::{Error, Result};

/// A CPU Expert's routing, in original token/rank order. The optional inverse
/// slots scatter its result into the composed prompt's grouped output rows.
/// This is host grouping only; the production kernels still compute each row.
pub(crate) struct ExpertRows<'a> {
    ids: &'a [i32],
    slots: Option<&'a [i32]>,
    top_k: usize,
    expert: i32,
    cursor: usize,
    total: usize,
}
impl<'a> ExpertRows<'a> {
    pub fn new(
        ids: &'a [i32],
        slots: Option<&'a [i32]>,
        top_k: usize,
        tokens: usize,
        expert: i32,
    ) -> Result<Self> {
        if top_k == 0 || tokens.checked_mul(top_k) != Some(ids.len()) || expert < 0 {
            return Err(Error::Invalid);
        }
        if let Some(slots) = slots {
            if slots.len() != ids.len() || slots.iter().any(|&s| s < 0 || s as usize >= ids.len()) {
                return Err(Error::Invalid);
            }
        }
        Ok(Self {
            ids,
            slots,
            top_k,
            expert,
            cursor: 0,
            total: ids.iter().filter(|&&e| e == expert).count(),
        })
    }
    pub fn next(
        &mut self,
        input: &mut [usize; super::walk::MAX_ROWS],
        output: &mut [usize; super::walk::MAX_ROWS],
    ) -> usize {
        let mut count = 0;
        while self.cursor < self.ids.len() && count < input.len() {
            let pair = self.cursor;
            self.cursor += 1;
            if self.ids[pair] != self.expert {
                continue;
            }
            input[count] = pair / self.top_k;
            output[count] = self.slots.map_or(pair, |slots| slots[pair] as usize);
            count += 1;
        }
        count
    }
    /// The original IQ4 down kernel uses its singleton entry only when the
    /// entire Expert group has one row. A final one-row scratch batch of a
    /// wider group keeps the multi-token entry.
    pub fn singleton(&self) -> bool {
        self.total == 1
    }
}

/// The step the walk computes: its routing, the token inputs it reads and
/// the `ymiss` rows it writes, as the Live ports hold them.
#[cfg(all(feature = "kernel", target_os = "none"))]
pub(crate) struct Window {
    pub ids: *const i32,
    pub top_k: usize,
    pub pairs: usize,
    pub tokens: usize,
    pub width: usize,
    pub x: *const f32,
    pub ymiss: *mut f32,
    pub slots: Option<*const i32>,
}

/// One Expert for every pair of `window` that routes to it, into each
/// pair's `ymiss` row, unweighted. The pairs' token inputs are gathered
/// into consecutive rows so the production kernels read the blob once for
/// all of them, as Strata's CPU worker gathers its routed tokens (one
/// token a call read the 2.66 MB blob once a token).
///
/// # Safety
/// `window.ids` holds `pairs` entries, `x` `tokens` rows of `width` and
/// `ymiss` `pairs` rows of `width`. Optional `slots` has `pairs` initialized
/// inverse slots, distinct for every pair. Nothing modifies the routing/input
/// or writes this Expert's output rows while it runs.
#[cfg(all(feature = "kernel", target_os = "none"))]
pub(crate) unsafe fn gathered(
    format: modelos_core::engine::cpu::Format,
    blob: &[u8],
    expert: i32,
    window: &Window,
    scratch: &mut super::walk::Scratch,
) -> Result<()> {
    use super::walk::MAX_ROWS;
    use modelos_core::engine::{
        cpu::{Expert, ProductionKernels},
        CpuKernels,
    };
    if window.width > 4096 || window.width != format.input || window.top_k == 0 {
        return Err(Error::Invalid);
    }
    let ids = core::slice::from_raw_parts(window.ids, window.pairs);
    let slots = window
        .slots
        .map(|p| core::slice::from_raw_parts(p, window.pairs));
    let mut rows = ExpertRows::new(ids, slots, window.top_k, window.tokens, expert)?;
    let mut inputs = [0usize; MAX_ROWS];
    let mut outputs = [0usize; MAX_ROWS];
    loop {
        let k = rows.next(&mut inputs, &mut outputs);
        if k == 0 {
            break;
        }
        for (r, &token) in inputs[..k].iter().enumerate() {
            core::ptr::copy_nonoverlapping(
                window.x.add(token * window.width),
                scratch.input.as_mut_ptr().add(r * window.width),
                window.width,
            );
        }
        let mut job = Expert::new(
            format,
            blob,
            &scratch.input[..k * window.width],
            &mut scratch.output,
            &mut scratch.activation,
            &mut scratch.quantized,
            &mut scratch.hidden,
        )?;
        if rows.singleton() {
            job.set_routed_tokens(1)?;
        }
        let mut jobs = [job];
        let core::task::Poll::Ready(result) = ProductionKernels::new(&mut jobs).run(
            Kernel::Expert as u64,
            0,
            Rows {
                first: 0,
                count: k as u32,
            },
        ) else {
            return Err(Error::State);
        };
        result?;
        for (r, &output) in outputs[..k].iter().enumerate() {
            core::ptr::copy_nonoverlapping(
                jobs[0].output().as_ptr().add(r * window.width),
                window.ymiss.add(output * window.width),
                window.width,
            );
        }
    }
    Ok(())
}

impl super::Model<'_> {
    /// CPU geometry belongs to this Image. The backend must agree on every
    /// packed span before a source blob can be registered with its queue.
    pub fn cpu_format(&self, layer: u32) -> Result<modelos_core::engine::cpu::Format> {
        let f = self.experts().format(layer).map_err(|_| Error::Invalid)?;
        let format = modelos_core::engine::cpu::Format {
            input: f.n as usize,
            hidden: f.ff as usize,
            gate_up: f.gu_type,
            down: f.down_type,
        };
        let layout = format.layout()?;
        if f.hadamard != 0 {
            return Err(Error::Engine);
        }
        if f.gu_row != layout.gate_up_row_bytes as u64
            || f.down_row != layout.down_row_bytes as u64
            || f.bytes != layout.blob_bytes as u64
            || f.act != layout.activation_bytes as u64
        {
            return Err(Error::Invalid);
        }
        // The catalogue's hidden activation is the generic native row.
        // The optimized Q2 backend instead uses its original ActQ scratch
        // (7424 bytes, versus the captured 680-byte Q8_0 row). Its layout
        // sizes the CPU buffers, which Expert::new checks before dispatch;
        // that scratch representation does not change the packed weights.
        Ok(format)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn prompt_cpu_batches_use_grouped_slots_and_full_expert_cardinality() {
        use crate::flash::walk::{
            prompt::{bounds_words, Tables},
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
            let mut bounds = std::vec![0; bounds_words(3).unwrap()];
            let mut tables = Tables {
                counts: &mut counts,
                offsets: &mut offsets,
                order: &mut order,
                slots: &mut slots,
                source: &mut source,
                bounds: &mut bounds,
                identity: &mut identity,
            };
            let summary = tables.build(&ids, 2, &[false, false, true]).unwrap();
            assert_eq!(
                (summary.gpu_rows, summary.cpu_rows),
                (tokens as u32, tokens as u32)
            );
            for grouped in [false, true] {
                let mut r =
                    ExpertRows::new(&ids, grouped.then_some(&*tables.slots), 2, tokens, 2).unwrap();
                assert_eq!(r.total, tokens);
                assert_eq!(r.singleton(), tokens == 1);
                let mut input = [usize::MAX; MAX_ROWS];
                let mut output = [usize::MAX; MAX_ROWS];
                let mut seen = 0;
                let mut batches = 0;
                loop {
                    let n = r.next(&mut input, &mut output);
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
                    assert_eq!(r.singleton(), tokens == 1);
                    seen += n;
                    batches += 1;
                }
                assert_eq!(seen, tokens);
                assert_eq!(batches, tokens.div_ceil(MAX_ROWS));
            }
            let mut absent = ExpertRows::new(&ids, None, 2, tokens, 1).unwrap();
            assert_eq!(absent.total, 0);
            assert_eq!(absent.next(&mut [0; MAX_ROWS], &mut [0; MAX_ROWS]), 0);
        }
        assert!(ExpertRows::new(&[1], Some(&[-1]), 1, 1, 1).is_err());
        assert!(ExpertRows::new(&[1], Some(&[1]), 1, 1, 1).is_err());
        assert!(ExpertRows::new(&[1], Some(&[]), 1, 1, 1).is_err());
        assert!(ExpertRows::new(&[1], None, 0, 1, 1).is_err());
        assert!(ExpertRows::new(&[1], None, 1, 2, 1).is_err());
    }
}
