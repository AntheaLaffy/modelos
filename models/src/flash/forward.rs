// SPDX-License-Identifier: MIT
//! One Flash forward: the stages a prompt or decode round places, emitted as
//! the Ops the owner appends to its open Step.
//!
//! This is the composition the model was missing. The builders recorded
//! each mechanism on its own (`flash::program`, `flash::linear`,
//! `flash::gdn`); nothing walked a layer and
//! emitted its Ops in order. `Forward::build` does that, and it takes its
//! order from `prompt_step::stages`, which is the engine's own placement, so
//! the plan a model follows and the nodes the engine posts are one list.
use super::prompt_step::{self, Layer, Stage};
use super::weights::Geometry;
use modelos_core::resources::{Op, Producer, Release, Rows};
use modelos_core::{Error, Result};

/// Which phase a round is: a prompt pass fills the KV from many rows, a
/// decode round advances one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Prefill,
    Decode,
}
impl From<modelos_core::Phase> for Phase {
    fn from(phase: modelos_core::Phase) -> Self {
        match phase {
            modelos_core::Phase::Prefill => Self::Prefill,
            modelos_core::Phase::Decode => Self::Decode,
        }
    }
}

/// The Expert stage's CPU Op: which kernel, which arguments, and the
/// rendezvous with the GPU program that produced its routing.
///
/// The walk reads what its layer's recurrence wrote, so it is a CPU Op that
/// waits on the producer's flag (`producer`) and publishes its own
/// (`release`). On a device the walk runs on a worker core
/// (`flash::cpu_layer`); the routing it reads is the device's.
#[derive(Clone, Copy, Debug)]
pub struct Expert {
    /// The CPU kernel the owner resolves for this walk.
    pub kernel: u64,
    /// The walk's arguments, resolved from current Instance state.
    pub args: u64,
    /// The producer flag this walk waits on, in the same Program.
    pub producer: Producer,
    /// The flag this walk publishes when its output is visible.
    pub release: Release,
}

impl Expert {
    /// The zero walk: no kernel, no arguments, no flags. A slot that builds
    /// its own round starts from these and fills the ones its routing names.
    pub const EMPTY: Self = Self {
        kernel: 0,
        args: 0,
        producer: Producer::NONE,
        release: Release::NONE,
    };
}

/// One round's forward: the stage list, the program ordinals per kind, and
/// the Expert walks' kernels.
///
/// A stage of kind `Expert` has no GPU program of its own; it runs the
/// layer's walk on a worker core after the program named by `Expert`.
#[derive(Clone, Copy)]
pub struct Forward<'a> {
    geometry: Geometry,
    stages: &'a [Stage],
    /// The CPU kernel for each Expert stage, in stage order.
    experts: &'a [Expert],
    phase: Phase,
    /// The batch rows this round covers.
    first: u32,
    count: u32,
}

/// The OS round schema this model answers. It carries the round's own
/// stages and Expert walks by reference; the OS copies this value on queue
/// and never owns an allocated Step or transport.
pub struct FlashRound;
impl modelos_core::model::RoundSchema for FlashRound {
    type Data<'a> = Forward<'a>;
}

impl<'a> Forward<'a> {
    /// # Safety of use, not memory: `stages` must be a list `prompt_step::stages`
    /// produced for `geometry`, and `experts` must have one entry per
    /// `Layer::Expert` in it, in order. The forward names programs by the
    /// ordinals in them.
    pub fn new(
        geometry: Geometry,
        stages: &'a [Stage],
        experts: &'a [Expert],
        phase: Phase,
        rows: Rows,
    ) -> Result<Self> {
        if stages.is_empty() || rows.count == 0 {
            return Err(Error::Invalid);
        }
        let walks = stages.iter().filter(|s| s.kind == Layer::Expert).count();
        if walks != experts.len() {
            return Err(Error::Invalid);
        }
        Ok(Self {
            geometry,
            stages,
            experts,
            phase,
            first: rows.first,
            count: rows.count,
        })
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// How many Ops `build` will emit: one per GPU stage plus one CPU walk
    /// per Expert stage.
    pub fn ops(&self) -> usize {
        self.stages.len()
    }

    /// Emit the round's Ops, in the order the stage list places them.
    ///
    /// The order matters and the list gives it: a layer's recurrence writes
    /// the routing its Expert walk reads, so the walk follows that layer's
    /// recurrence. The sink is the owner's: it appends to the open Step.
    pub fn build(&self, mut sink: impl FnMut(Op<'_>) -> Result<()>) -> Result<usize> {
        let mut walks = self.experts.iter();
        let mut emitted = 0;
        for stage in self.stages {
            let op = match stage.kind {
                Layer::Expert => {
                    let walk = walks.next().ok_or(Error::Invalid)?;
                    Op::Cpu {
                        kernel: walk.kernel,
                        args: walk.args,
                        rows: self.rows(),
                        // The recurrence that wrote the routing this walk
                        // reads is the stage before it in the list, and its
                        // flag is what the worker waits on.
                        producer: walk.producer,
                        release: walk.release,
                    }
                }
                _ => Op::Gpu {
                    program: stage.program,
                    segment: 0,
                    bindings: 0,
                },
            };
            sink(op)?;
            emitted += 1;
        }
        if walks.next().is_some() {
            return Err(Error::Invalid);
        }
        Ok(emitted)
    }
}

impl Forward<'_> {
    /// The batch rows this round covers, as the owner partitioned them. The
    /// caller sets them because the owner owns the batch: a prompt pass and
    /// a decode round differ only in which rows it hands over.
    pub fn rows(&self) -> Rows {
        Rows {
            first: self.first,
            count: self.count,
        }
    }
}

/// The stage list and the Expert kernels for one geometry, in one call.
///
/// A caller that has the geometry and the walk kernels gets a `Forward`
/// without assembling the list by hand, which is where a plan could drift
/// from the engine's.
pub fn forward<'a>(
    geometry: Geometry,
    stages: &'a mut [Stage],
    experts: &'a [Expert],
    phase: Phase,
    rows: Rows,
) -> Result<(usize, Forward<'a>)> {
    let count = prompt_step::stages(&geometry, 1, stages)?;
    let forward = Forward::new(geometry, &stages[..count], experts, phase, rows)?;
    Ok((count, forward))
}
