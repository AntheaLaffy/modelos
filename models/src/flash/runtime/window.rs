// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
pub(super) struct NativeTail<'a> {
    pub(super) parts: [Option<NativeMtpFrame<'a>>; MAX_WINDOW],
    pub(super) keep: u32,
    pub(super) generated: u32,
    pub(super) known: bool,
    pub(super) lookup: Option<usize>,
    pub(super) started: u64,
}
impl<'a> FlashSlot<'a> {
    /// Prompt and window rounds use the same retained helper queues and fence.
    pub(super) fn assist(&self, step: &mut Step<'a>, args: u64) -> Result<()> {
        use modelos_core::resources::{Producer, Release, Rows};
        for j in 0..self.cpu.as_ref().map_or(0, CpuRings::helpers) {
            step.append(Node {
                device: 1,
                op: Op::Cpu {
                    kernel: crate::flash::walk::ASSIST,
                    args: (j as u64) << 48 | args,
                    rows: Rows { first: 0, count: 1 },
                    producer: Producer::NONE,
                    release: Release::NONE,
                },
                after: 0,
            })?;
        }
        Ok(())
    }
}
