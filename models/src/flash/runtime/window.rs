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
    /// The window's body as one Program beside the walk (docs/design.md §5,
    /// "Flash expert dependencies"): each layer publishes its routing and
    /// expert input on `seq`, its groups wait on `flag_a` for the walk's
    /// tables and its combine on `flag` for the CPU share, each at the
    /// layer's step + 1. The walk is one Op for every layer and each helper
    /// one Op, as in a captured window.
    pub(super) fn native_body(
        &mut self,
        r: &mut PromptRound<'a>,
        step: &mut Step<'a>,
        layers: usize,
        seq: &'a core::sync::atomic::AtomicU32,
        flag: &'a core::sync::atomic::AtomicU32,
    ) -> Result<()> {
        use crate::flash::walk::ROUND;
        use modelos_core::{
            resources::{Producer, Release, Rows},
        };
        // The walk's Op waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let rows = Rows { first: 0, count: r.inputs.rows() };
        let producer = if r.device_plan { Producer::NONE } else {
            unsafe { Producer::after_prepare(seq, 1) }
        };
        let release = unsafe {
            Release::after_prepare(flag, if r.device_plan { 1 } else { layers as u32 })
        };
        self.walk_round = self.walk_round.wrapping_add(1);
        let args = u64::from(self.walk_round) << 16 | if r.device_plan { 0 } else { layers as u64 };
        step.append(Node {
            device: 1,
            op: Op::Cpu { kernel: ROUND, args, rows, producer, release },
            after: 0,
        })?;
        if !r.device_plan { self.assist(step, args)?; }
        Ok(())
    }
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
