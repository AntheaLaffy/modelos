// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
pub(in crate::flash::runtime) struct NativeTail<'a> {
    pub(super) parts: [Option<NativeMtpFrame<'a>>; MAX_WINDOW],
    pub(in crate::flash::runtime) keep: u32,
    pub(in crate::flash::runtime) generated: u32,
    pub(in crate::flash::runtime) known: bool,
    pub(in crate::flash::runtime) lookup: Option<usize>,
    pub(in crate::flash::runtime) started: u64,
}
impl<'a> FlashSlot<'a> {
    /// Prompt and window rounds use the same retained helper queues and fence.
    pub(super) fn assist(&self, step: &mut Step<'a>) -> Result<()> {
        use modelos_core::resources::{Producer, Release, Rows};
        for j in 0..self.cpu.as_ref().map_or(0, CpuRings::helpers) {
            step.append(Node {
                device: 1,
                op: Op::Cpu {
                    kernel: crate::flash::walk::ASSIST,
                    args: step.id(),
                    rows: Rows { first: j as u32, count: 1 },
                    producer: Producer::NONE,
                    release: Release::NONE,
                },
                after: 0,
            })?;
        }
        Ok(())
    }
}
