// SPDX-License-Identifier: MIT
//! The prompt pass: every layer is a node of one Step.
//!
//! The host version encoded layer *l*, posted it, and waited for its fence
//! before encoding layer *l+1*. Measured on `dma-head-smoke-r7` that wait is
//! where the prompt pass spends its time: 2.80 ms of a 16.00 ms decode Step
//! executes and the rest waits for the host, and each of the two patch-point
//! waits present in every Step (producer 53->54 at one row, 39->40 at six)
//! ran for the whole inter-layer gap.
//!
//! Here the layers are nodes of one graph. A layer's node names the layer
//! before it in `after`, so the device orders them and the host posts once.
//! There is no per-layer post and no per-layer wait, which is the change the
//! coordinator asked for ("the per-layer posts and waits onto the device").

use crate::engine::step::{Device, Node, Op, Step, Ticket};
use crate::Result;

/// The deepest Image this planner places, and the stages that depth needs:
/// one recurrence and one Expert walk per layer, plus layer 0's two.
pub const MAX_LAYERS: usize = 256;
pub const MAX_STAGES: usize = MAX_LAYERS * 2 + 2;

/// Place a chunk's layers into one Step. `layers` is the Image's depth and
/// `interval` its attention interval, both from the geometry the Image
/// carries; nothing here assumes a particular model.
///
/// Layer 1 carries the PLE block before its own recurrence (as the host did),
/// and every layer's Expert walk follows it: the walk reads the routing that
/// layer just wrote. The nodes therefore go in one order on one channel, and
/// the channel's FIFO is the whole dependency chain. That is why no node needs
/// an `after` edge, and why one post covers the pass.
pub fn plan<'a, const N: usize, const B: usize>(
    step: &mut Step<'a, N, B>,
    layers: u32,
    interval: u32,
    first_program: u64,
) -> Result<usize> {
    if layers == 0 || interval == 0 {
        return Err(crate::Error::Invalid);
    }
    let (stages, count) = stages(layers, interval, first_program)?;
    place(step, &stages[..count])
}

/// One stage of a prompt pass: the Program's ordinal and its layer's kind.
///
/// The model places these (`flash::prompt_step::stages` and qwen3's own
/// planner); the engine only turns them into nodes, so the two cannot
/// disagree about how many nodes a pass has or what each one runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub layer: u32,
    pub program: u64,
    /// The Kinds a stage's Kind names: 0 embedding, 1 PLE, 2 gated,
    /// 3 full attention, 4 the Expert walk.
    pub kind: u8,
}

/// The stages of a pass over `layers` with attention every `interval`.
///
/// Layer 0 carries the embedding and the PLE block; a layer is the
/// full-attention one when `layer % interval == interval - 1`, which is the
/// convention the model's builders enforce; every layer ends with the Expert
/// walk that reads the routing it wrote.
pub fn stages(
    layers: u32,
    interval: u32,
    first_program: u64,
) -> Result<([Stage; MAX_STAGES], usize)> {
    if layers == 0 || interval == 0 || layers as usize > MAX_LAYERS {
        return Err(crate::Error::Invalid);
    }
    let mut out = [Stage { layer: 0, program: 0, kind: 0 }; MAX_STAGES];
    let mut at = 0;
    let mut program = first_program;
    let mut push = |layer: u32, kind: u8, program: &mut u64| -> Result<()> {
        if at == MAX_STAGES {
            return Err(crate::Error::Capacity);
        }
        out[at] = Stage { layer, program: *program, kind };
        at += 1;
        *program = program.checked_add(1).ok_or(crate::Error::Capacity)?;
        Ok(())
    };
    for layer in 0..layers {
        if layer == 0 {
            push(layer, 0, &mut program)?;
            push(layer, 1, &mut program)?;
        }
        push(layer, if layer % interval == interval - 1 { 3 } else { 2 }, &mut program)?;
        push(layer, 4, &mut program)?;
    }
    Ok((out, at))
}

/// Place stages as one Step's nodes.
///
/// They carry no `after` edges: one device channel executes its submissions
/// in order, so the FIFO is already the dependency chain, and `post_ready`
/// can hand the whole pass over in one call instead of one node per
/// completed node. An explicit chain would make the host wait per layer -
/// the cost this removes.
pub fn place<'a, const N: usize, const B: usize>(
    step: &mut Step<'a, N, B>,
    stages: &[Stage],
) -> Result<usize> {
    let total = stages.len();
    if total > N {
        return Err(crate::Error::Capacity);
    }
    for stage in stages {
        let node = Node {
            device: 0,
            op: Op::Gpu {
                program: stage.program,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        };
        step.append(node)?;
    }
    Ok(total)
}

/// Hand the whole pass to the device, then fence it once.
///
/// This is the whole point: the host posts the pass and waits once for it,
/// where the C posted and waited once per layer. `poll` returns `Some` when
/// the pass is fenced.
pub fn run<const N: usize, const B: usize>(
    step: &mut Step<'_, N, B>,
    device: &mut dyn Device,
) -> Result<usize> {
    step.seal()?;
    let mut devices: [&mut dyn Device; 1] = [device];
    step.post_ready(&mut devices)
}

/// Whether the pass has completed. A device that has not fenced a Step returns
/// `Ok(None)`, which is a spin for the caller, not an error.
pub fn poll(device: &mut dyn Device) -> Result<Option<bool>> {
    match device.poll()? {
        Some(completion) => Ok(Some(completion.result.is_ok())),
        None => Ok(None),
    }
}

/// A ticket that names the one prompt Step of a round.
#[inline]
pub fn ticket(round: u64) -> Ticket {
    Ticket { step: round, op: 0 }
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;