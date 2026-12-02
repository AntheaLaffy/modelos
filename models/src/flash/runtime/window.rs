// SPDX-License-Identifier: MIT
//! Native body adapter for the existing composed-round controller. Sources,
//! Join, CPU Ops, recording storage and drainage stay on the same open Step.
use super::*;
pub(super) struct NativeTail<'a> {
    pub(super) frame: Option<NativeMtpFrame<'a>>,
    pub(super) input: Option<NativeMtpInput<'a>>,
    pub(super) drafts: u32,
    pub(super) keep: u32,
    pub(super) caught: u32,
    pub(super) generated: u32,
    pub(super) known: bool,
    pub(super) lookup: Option<usize>,
    pub(super) started: u64,
}
impl<'a> FlashSlot<'a> {
    pub(super) fn native_next_mtp(
        &mut self,
        r: &mut PromptRound<'a>,
        nodes: &mut [Node<'static>],
    ) -> Result<RoundStage> {
        let window = r.window.ok_or(Error::State)?;
        let tail = r.native_tail.as_mut().ok_or(Error::State)?;
        let fronts = if tail.drafts == 0 {
            tail.keep
        } else {
            tail.keep - 1
        };
        if tail.frame.is_none() || tail.caught >= fronts && tail.generated >= tail.drafts {
            r.phase = Phase::NativeComplete;
            return Ok(RoundStage::COMPLETE);
        }
        let front = tail.caught < fronts;
        let row = if front { tail.caught } else { tail.keep - 1 };
        let mut frame = tail.frame.take().ok_or(Error::State)?;
        let (position, input) = if front || tail.generated == 0 {
            NativeMtpInput::from_target(&window, row)?
        } else {
            (
                r.position
                    .checked_add(tail.keep - 1)
                    .and_then(|p| p.checked_add(tail.generated))
                    .ok_or(Error::Capacity)?,
                frame.chain_input()?,
            )
        };
        // Work.token is admission metadata. The explicit GPU target/chain
        // token view is authoritative for the original embedding branch.
        let request = self.requests[r.request].as_ref().ok_or(Error::State)?;
        let next = r
            .position
            .checked_add(row)
            .and_then(|p| p.checked_add(1))
            .ok_or(Error::Capacity)?;
        let known_next =
            (tail.known && (front || tail.generated == 0) && (next as usize) < request.count)
                .then(|| request.prompt[next as usize]);
        let token = match known_next {
            Some(token) => token,
            None => unsafe { window.target_tokens(self.model().image().description().vocab) }?
                [row as usize],
        };
        let work = Work {
            position,
            token,
            count: 1,
            ..r.batch[0]
        };
        frame = unsafe { frame.advance(work) }?;
        tail.input = Some(if known_next.is_some() {
            frame.seed_input(input.residual)?
        } else {
            input
        });
        tail.frame = Some(frame);
        r.phase = if front {
            Phase::NativeFront
        } else {
            Phase::NativeDraft
        };
        self.prompt_program(r, u32::MAX, nodes)
    }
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
        r.device_plan = self.resident.as_ref().is_some_and(|cache| cache.complete())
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
        if r.banked.is_none() {
            let tail = r.native_tail.as_mut().ok_or(Error::State)?;
            tail.keep = r.rows;
        }
        let verdict = !window.self_commits() || r.fronts.iter().any(Option::is_some);
        if verdict {
            let known = r.native_tail.as_ref().map(|tail| tail.known);
            let seeds = core::array::from_fn(|row| r.fronts[row].as_ref().and_then(|front| front.3));
            unsafe { window.prepare_verdict(known, model.image().description().vocab, seeds) };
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
        nodes[1] = Node {
            device: 1,
            op: Op::Cpu { kernel: ROUND, args, rows, producer, release },
            after: 0,
        };
        for (j, node) in nodes[2..2 + helpers].iter_mut().enumerate() {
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
        stage.nodes = 2 + helpers;
        if verdict {
            let [head, _] = unsafe { window.verdict_flags() }.map_err(|_| Error::Invalid)?;
            nodes[stage.nodes] = Node {
                device: 1,
                op: Op::Cpu {
                    kernel: crate::flash::walk::VERDICT, args: window.verdict_args(), rows,
                    producer: unsafe { head.cpu_producer() }?,
                    release: Release::NONE,
                },
                after: 0,
            };
            stage.nodes += 1;
        }
        Ok(stage)
    }
}
