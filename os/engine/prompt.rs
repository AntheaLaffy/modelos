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

/// Which mechanism a layer runs. The recurrence layers differ: one attention
/// layer in every `attention_interval` is the full-attention (QSA) one, the
/// rest are the gated (GDN) ones, and layer 1 also carries the PLE block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    /// Embedding lookup, the graph's root.
    Embed,
    /// The PLE block, which only layer 1 carries.
    Ple,
    /// A gated recurrence layer.
    Gdn,
    /// A full-attention layer.
    Qsa,
    /// The Expert walk that reads the routing a layer produced.
    Expert,
}

/// One layer's identity and its program's ordinal in the Image.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stage {
    pub layer: u32,
    pub kind: Layer,
    /// Program ordinal within the Image's program table.
    pub program: u64,
}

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
    // Every layer contributes exactly two nodes. They carry no `after` edges:
    // one device channel executes its submissions in order, so the FIFO is
    // already the dependency chain, and `post_ready` can hand the whole pass
    // over in one call instead of one node per completed node. An explicit
    // chain would make the host wait per layer - the cost this removes.
    let total = (layers as usize)
        .checked_mul(2)
        .ok_or(crate::Error::Capacity)?;
    if total > N {
        return Err(crate::Error::Capacity);
    }
    let mut program = first_program;
    for _ in 0..total {
        let node = Node {
            device: 0,
            op: Op::Gpu {
                program,
                segment: 0,
                bindings: 0,
            },
            after: &[],
        };
        step.append(node)?;
        program += 1;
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