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
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        use crate::flash::walk::{ASSIST, MAX_LAYERS, ROUND};
        use core::sync::atomic::{AtomicU32, Ordering};
        use modelos_core::{
            resources::{Producer, Release, Rows},
        };
        let model = self.model();
        let layers = model.experts().layers() as usize;
        r.device_plan = self.filler.is_some_and(|filler|
            filler.resident.get() == layers as u32 * model.experts().experts())
            && (0..layers as u32).all(|layer| unsafe {
                self.composition.unwrap().join_bank().layer(layer).strategy
                    == modelos_core::model::join::Strategy::Resident
            });
        let helpers = if r.device_plan { 0 } else { self.cpu.as_ref().map_or(0, CpuRings::helpers) };
        if layers == 0 || layers > MAX_LAYERS {
            return Err(Error::Capacity);
        }
        let roles = model.live().roles;
        let mappings = self.mappings;
        let word = |va| -> Result<&'a AtomicU32> {
            Ok(unsafe { &*ram_view(mappings, va, 4)?.cast::<AtomicU32>() })
        };
        self.uploaded.set(true);
        // Every reader of the last body fenced; the walk counts from zero.
        for va in [roles.seq.va, roles.flag.va, roles.flag_a.va, roles.flag_b.va] {
            word(va)?.store(0, Ordering::Release);
        }
        let window = r.window.ok_or(Error::State)?;
        let known = r.native_tail.as_ref().map(|tail| tail.known);
        let seeds = core::array::from_fn(|row| r.fronts[row].as_ref().map(|front| (front.1.token, front.3)));
        unsafe { window.prepare_acceptance(known, seeds) };
        if let Some(tail) = &r.native_tail {
            unsafe { window.prepare_tail(&tail.parts) }?;
        }
        r.phase = Phase::Body;
        let mut stage = self.prompt_program(
            r,
            (1 << S::PRELUDE)
                | (1 << S::ATTENTION)
                | (1 << S::ROUTE)
                | (1 << S::SHARED)
                | (1 << S::GROUPS)
                | (1 << S::EXPERTS),
            nodes,
        )?;
        // The walk's Op waits for layer 0's doorbell and its release is the
        // last layer's `flag`; it raises each layer's `flag` itself.
        let rows = Rows { first: 0, count: r.rows };
        let producer = if r.device_plan { Producer::NONE } else {
            unsafe { Producer::after_prepare(word(roles.seq.va)?, 1) }?
        };
        let release = unsafe {
            Release::after_prepare(word(roles.flag.va)?, if r.device_plan { 1 } else { layers as u32 })
        }?;
        self.walk_round = self.walk_round.wrapping_add(1);
        let args = u64::from(self.walk_round) << 16 | if r.device_plan { 0 } else { layers as u64 };
        let cpu_at = stage.nodes;
        nodes[cpu_at] = Node {
            device: 1,
            op: Op::Cpu { kernel: ROUND, args, rows, producer, release },
            after: 0,
        };
        for (j, node) in nodes[cpu_at + 1..cpu_at + 1 + helpers].iter_mut().enumerate() {
            *node = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: ASSIST,
                    args: (j as u64) << 48 | args,
                    rows: Rows { first: 0, count: 1 },
                    producer: Producer::NONE,
                    release: Release::NONE,
                },
                after: 0,
            };
        }
        stage.nodes = cpu_at + 1 + helpers;
        Ok(stage)
    }
}
