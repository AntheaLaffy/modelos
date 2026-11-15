// SPDX-License-Identifier: MIT
//! The four controls: their command numbers, their lengths, their words.
extern crate std;

use super::*;

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn the_command_numbers_are_the_headers_own() {
    // From ctrl2080fifo.h, ctrla06c.h and ctrl2080gr.h in the pinned source.
    assert_eq!(command(Control::RunlistPolicy), 0x2080_1115);
    assert_eq!(command(Control::Interleave { level: INTERLEAVE_LEVEL_LOW }), 0xa06c_0107);
    assert_eq!(
        command(Control::Preemption { channel: 1, mode: COMPUTE_CTA }),
        0x2080_1210
    );
}

#[test]
fn each_control_states_the_payload_length_the_rpc_will_carry() {
    assert_eq!(payload_bytes(Control::RunlistPolicy), 4);
    assert_eq!(payload_bytes(Control::Interleave { level: INTERLEAVE_LEVEL_HIGH }), 4);
    assert_eq!(
        payload_bytes(Control::Preemption { channel: 1, mode: COMPUTE_CTA }),
        32
    );
}

#[test]
fn the_runlist_interleaves_rather_than_draining_one_channel() {
    let mut out = [0u8; 4];
    unsafe { runlist_schedule_policy(&mut out) }.unwrap();
    assert_eq!(word(&out, 0), RUNLIST_SCHED_POLICY_CHANNEL_INTERLEAVED);
}

#[test]
fn the_two_compute_groups_take_low_then_high() {
    // The producer's own loop: group i takes LOW for i == 0 and HIGH after.
    let mut out = [0xffu8; 4];
    unsafe { interleave_level(INTERLEAVE_LEVEL_LOW, &mut out) }.unwrap();
    assert_eq!(word(&out, 0), 0, "LOW is zero, and it is written, not left");
    unsafe { interleave_level(INTERLEAVE_LEVEL_HIGH, &mut out) }.unwrap();
    assert_eq!(word(&out, 0), 2);
    // A level the control does not define is refused rather than clamped.
    assert_eq!(unsafe { interleave_level(3, &mut out) }, Err(Error::Invalid));
}

#[test]
fn the_preemption_mode_states_its_channel_and_granularity() {
    let mut out = [0u8; 32];
    unsafe { compute_preemption(0x42, COMPUTE_CTA, 0, &mut out) }.unwrap();
    assert_eq!(word(&out, 0), PREEMPTION_FLAGS_CILP_SET, "CILP is what is being set");
    assert_eq!(word(&out, 4), 0x42, "the channel the mode belongs to");
    assert_eq!(word(&out, 8), 0, "gfxpPreemptMode: this is not a graphics context");
    assert_eq!(word(&out, 12), COMPUTE_CTA);
    assert_eq!(word(&out, 16), 0, "grRouteInfo.flags: one GR, no route");
    assert_eq!(word(&out, 24), 0, "grRouteInfo.route");
}

#[test]
fn a_graphics_mode_is_not_accepted_as_a_compute_one() {
    let mut out = [0u8; 32];
    assert_eq!(unsafe { compute_preemption(1, 3, 0, &mut out) }, Err(Error::Invalid));
}

#[test]
fn a_short_buffer_is_refused_before_it_is_written() {
    let mut short = [0xccu8; 3];
    assert_eq!(unsafe { runlist_schedule_policy(&mut short) }, Err(Error::Bounds));
    assert_eq!(short, [0xcc, 0xcc, 0xcc], "a refused encode writes nothing");
    let mut small = [0xccu8; 31];
    assert_eq!(
        unsafe { compute_preemption(1, COMPUTE_CTA, 0, &mut small) },
        Err(Error::Bounds)
    );
}

#[test]
fn encode_dispatches_on_the_control() {
    let mut out = [0u8; 32];
    let control = Control::Preemption { channel: 7, mode: COMPUTE_CTA };
    assert_eq!(payload_bytes(control), PREEMPTION_MODE_BYTES);
    unsafe { encode(control, 0, &mut out) }.unwrap();
    assert_eq!(word(&out, 4), 7);
}