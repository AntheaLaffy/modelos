// SPDX-License-Identifier: MIT
//! The RM controls a channel's schedule needs, encoded as their exact words.
//!
//! Provisioning gives the owner four channels and nothing about how they share
//! the device. Which one runs first, and whether a running one may be
//! interrupted, are RM controls the producer sends while it provisions
//! (`kernels/capture/environment/README.md`); until the owner sends them, `Runlists` is only the
//! owner's own idea of priority, and the device schedules by arrival.
//!
//! Three controls, all from the pinned `nvidia-capture` headers:
//!
//! - **`NV2080_CTRL_CMD_FIFO_RUNLIST_SET_SCHED_POLICY`** (`0x20801115`): the
//!   runlist interleaves channels rather than draining one, which is what
//!   makes a priority mean anything at all.
//! - **`NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL`** (`0xa06c0107`): this
//!   channel-group's share of the runlist — `LOW` appears once, `HIGH`
//!   `(M + 1) * L` times, per the header's own rule.
//! - **`NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE`** (`0x20801210`): the
//!   compute preemption granularity. `COMPUTE_CTA` takes the SM back between
//!   CTAs, which is what the producer requests for both compute contexts.
//!
//! The producer set these and then reverted CILP: `COMPUTE_CILP` returned
//! success on both channels but no request completed without the five
//! preemption buffers bound first (`results/index.jsonl`, the
//! `result1-models-together` rows). So `COMPUTE_CTA` is what this asks for,
//! and CILP is a value the caller may choose, not the default.
//!
//! Encoders only: these produce the words a control's payload is, and the
//! transport that posts them is the GSP ring (`gsp::Ring::post`).

use super::{Error, Result};

/// `NV2080_CTRL_CMD_FIFO_RUNLIST_SET_SCHED_POLICY`.
pub const CMD_FIFO_RUNLIST_SET_SCHED_POLICY: u32 = 0x2080_1115;
/// `NV2080_CTRL_FIFO_RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED`.
pub const RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED: u32 = 0x1;

/// `NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL`.
pub const CMD_SET_INTERLEAVE_LEVEL: u32 = 0xa06c_0107;
/// The interleave levels, as the header states them.
pub const INTERLEAVE_LEVEL_LOW: u32 = 0x0;
pub const INTERLEAVE_LEVEL_MEDIUM: u32 = 0x1;
pub const INTERLEAVE_LEVEL_HIGH: u32 = 0x2;

/// `NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE`.
pub const CMD_GR_SET_CTXSW_PREEMPTION_MODE: u32 = 0x2080_1210;
/// `NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET`.
pub const PREEMPTION_FLAGS_CILP_SET: u32 = 0x1;
/// The compute preemption modes the control accepts.
pub const COMPUTE_WFI: u32 = 0x0;
pub const COMPUTE_CTA: u32 = 0x1;
pub const COMPUTE_CILP: u32 = 0x2;

/// `NV2080_CTRL_FIFO_RUNLIST_SET_SCHED_POLICY_PARAMS`: flags, then policy.
pub const SCHED_POLICY_BYTES: usize = 8;

/// `NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS`: one word.
pub const INTERLEAVE_LEVEL_BYTES: usize = 4;

/// `NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS`.
///
/// `flags` and `hChannel` occupy the first eight bytes, the two mode words
/// the next eight, and `grRouteInfo` is a `NvU32` followed by a padded
/// `NvU64` — 16 bytes, so the struct is 32 in total with its 8-byte
/// alignment.
pub const PREEMPTION_MODE_BYTES: usize = 32;

/// The runlist's scheduling policy: channels interleave.
///
/// # Safety
/// `out` is the caller's own buffer; these are plain words.
pub unsafe fn runlist_schedule_policy(out: &mut [u8]) -> Result<()> {
    if out.len() < SCHED_POLICY_BYTES {
        return Err(Error::Bounds);
    }
    out[..4].copy_from_slice(&0u32.to_le_bytes());
    out[4..8].copy_from_slice(&RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED.to_le_bytes());
    Ok(())
}

/// One channel-group's interleave level.
///
/// # Safety
/// `out` is the caller's own buffer; these are plain words.
pub unsafe fn interleave_level(level: u32, out: &mut [u8]) -> Result<()> {
    if !matches!(
        level,
        INTERLEAVE_LEVEL_LOW | INTERLEAVE_LEVEL_MEDIUM | INTERLEAVE_LEVEL_HIGH
    ) {
        return Err(Error::Invalid);
    }
    if out.len() < INTERLEAVE_LEVEL_BYTES {
        return Err(Error::Bounds);
    }
    out[..4].copy_from_slice(&level.to_le_bytes());
    Ok(())
}

/// The compute preemption mode for one channel.
///
/// `route` is `grRouteInfo.route`; a zero `flags` means the route is unused,
/// which is the single-GR case the owner inherits.
///
/// # Safety
/// `out` is the caller's own buffer; these are plain words.
pub unsafe fn compute_preemption(
    channel: u32,
    mode: u32,
    route: u64,
    out: &mut [u8],
) -> Result<()> {
    if !matches!(mode, COMPUTE_WFI | COMPUTE_CTA | COMPUTE_CILP) {
        return Err(Error::Invalid);
    }
    if out.len() < PREEMPTION_MODE_BYTES {
        return Err(Error::Bounds);
    }
    let flags = PREEMPTION_FLAGS_CILP_SET;
    out[..4].copy_from_slice(&flags.to_le_bytes());
    out[4..8].copy_from_slice(&channel.to_le_bytes());
    // `gfxpPreemptMode` stays zero: this context is compute, not graphics.
    out[8..12].copy_from_slice(&0u32.to_le_bytes());
    out[12..16].copy_from_slice(&mode.to_le_bytes());
    out[16..20].copy_from_slice(&0u32.to_le_bytes());
    out[24..32].copy_from_slice(&route.to_le_bytes());
    Ok(())
}

/// The four controls one provisioned channel set needs, in the order the
/// producer sent them: the runlist interleaves once, then each channel group
/// takes its level and each channel its preemption mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Control {
    /// Global: the runlist interleaves rather than drains.
    RunlistPolicy,
    /// Per group: this group's share of the runlist. `at` is the runlist
    /// index the control belongs to, so a caller can name that group and not
    /// the one that happens to sit at the same offset in this list.
    Interleave { at: usize, level: u32 },
    /// Per channel: its compute preemption granularity, for the runlist at
    /// `at`, naming `channel`'s RM handle.
    Preemption { at: usize, channel: u32, mode: u32 },
}

/// The command number a control carries.
pub fn command(control: Control) -> u32 {
    match control {
        Control::RunlistPolicy => CMD_FIFO_RUNLIST_SET_SCHED_POLICY,
        Control::Interleave { .. } => CMD_SET_INTERLEAVE_LEVEL,
        Control::Preemption { .. } => CMD_GR_SET_CTXSW_PREEMPTION_MODE,
    }
}

/// The payload length a control carries, which the RPC's own length field
/// states.
pub fn payload_bytes(control: Control) -> usize {
    match control {
        Control::RunlistPolicy => SCHED_POLICY_BYTES,
        Control::Interleave { .. } => INTERLEAVE_LEVEL_BYTES,
        Control::Preemption { .. } => PREEMPTION_MODE_BYTES,
    }
}

/// Encode one control's payload.
///
/// # Safety
/// `out` is the caller's own buffer; these are plain words.
pub unsafe fn encode(control: Control, route: u64, out: &mut [u8]) -> Result<()> {
    match control {
        Control::RunlistPolicy => runlist_schedule_policy(out),
        Control::Interleave { level, .. } => interleave_level(level, out),
        Control::Preemption { channel, mode, .. } => compute_preemption(channel, mode, route, out),
    }
}

/// `NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL`: the function number inside the
/// message (`nvrm/rpcfn.h`, `X(GSP, GSP_RM_CONTROL) //76`).
pub const FUNCTION_RM_CONTROL: u32 = 76;

/// The function's own header: `rpc_gsp_rm_control_v03_00` — two handles,
/// the command, the status the firmware fills, the declared working-set size
/// and the flags — followed by the parameters.
///
/// The tree's own trace of a real frame fixes the offsets
/// (`bootstrap/domain.rs`): `cmd` at 40, `status` at 44, `paramsSize` at 48,
/// `flags` at 52, parameters at 72. The gap is the message header's
/// `rpc_result`/`sequence`/`spare` words, which are published as they are
/// rather than being repacked.
pub const CONTROL_HEAD: usize = 72;

/// Bytes one control RPC occupies before padding: the message header, the
/// control header, and the control's own parameters.
pub fn control_rpc_bytes(control: Control) -> usize {
    CONTROL_HEAD + payload_bytes(control)
}

/// Write `rpc_gsp_rm_control_v03_00` and its parameters into `out`.
///
/// `client` and `object` are the RM handles the control acts on — the
/// channel's group for an interleave level, the subdevice for the other two.
/// The caller supplies the sequence number, because the count belongs to the
/// live ring and not to an encoder.
///
/// # Safety
/// `out` is the caller's own buffer; these are plain words.
pub unsafe fn control_params(
    client: u32,
    object: u32,
    control: Control,
    sequence: u32,
    route: u64,
    out: &mut [u8],
) -> Result<usize> {
    let bytes = control_rpc_bytes(control);
    if out.len() < bytes {
        return Err(Error::Bounds);
    }
    out[..bytes].fill(0);
    let put = |out: &mut [u8], at: usize, value: u32| {
        out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };
    // rpc_message_header_v03_00 / rpc_headers.h in the pinned RM source.
    // The transport only supplies MCTP framing; it does not fill this header.
    put(out, 0, 0x0300_0000);
    put(out, 4, 0x4350_5256);
    put(out, 8, bytes as u32);
    put(out, 12, FUNCTION_RM_CONTROL);
    put(out, 16, u32::MAX);
    put(out, 20, u32::MAX);
    put(out, 24, sequence);
    put(out, 28, 0);
    put(out, 32, client);
    put(out, 36, object);
    put(out, 40, command(control));
    put(out, 44, 0);
    put(out, 48, payload_bytes(control) as u32);
    encode(control, route, &mut out[CONTROL_HEAD..bytes])?;
    Ok(bytes)
}

#[cfg(test)]
#[path = "rm_tests.rs"]
mod tests;
