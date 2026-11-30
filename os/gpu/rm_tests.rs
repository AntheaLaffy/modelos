// SPDX-License-Identifier: MIT
//! The four controls: their command numbers, their lengths, their words.
extern crate std;

use super::*;

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn the_control_rpc_names_its_function_client_and_object() {
    // Offsets from the tree's own trace of a real frame
    // (`bootstrap/domain.rs`: cmd 40, paramsSize 48, flags 52, params 72).
    let mut out = [0u8; 80];
    let bytes = unsafe {
        control_params(
            0x1d,
            0x2e,
            Control::Interleave {
                at: 1,
                level: INTERLEAVE_LEVEL_HIGH,
            },
            7,
            0,
            &mut out,
        )
    }
    .unwrap();
    assert_eq!(bytes, CONTROL_HEAD + 4);
    assert_eq!(word(&out, 12), FUNCTION_RM_CONTROL);
    assert_eq!(
        word(&out, 24),
        7,
        "the caller's sequence, not one chosen here"
    );
    assert_eq!(word(&out, 32), 0x1d, "hClient");
    assert_eq!(
        word(&out, 36),
        0x2e,
        "hObject: the group, for an interleave"
    );
    assert_eq!(word(&out, 40), CMD_SET_INTERLEAVE_LEVEL);
    assert_eq!(word(&out, 44), 0, "status is the firmware's to write");
    assert_eq!(word(&out, 48), 4, "paramsSize is the control's own length");
    assert_eq!(word(&out, 52), 0, "no control flag is set");
    assert_eq!(word(&out, CONTROL_HEAD), INTERLEAVE_LEVEL_HIGH);
}

#[test]
fn the_preemption_control_carries_its_whole_struct_after_the_header() {
    let mut out = [0u8; 128];
    let bytes = unsafe {
        control_params(
            1,
            2,
            Control::Preemption {
                at: 0,
                channel: 0x42,
                mode: COMPUTE_CTA,
            },
            9,
            0,
            &mut out,
        )
    }
    .unwrap();
    assert_eq!(bytes, CONTROL_HEAD + PREEMPTION_MODE_BYTES);
    assert_eq!(word(&out, 48), 32);
    let params = &out[CONTROL_HEAD..bytes];
    assert_eq!(word(params, 4), 0x42);
    assert_eq!(word(params, 12), COMPUTE_CTA);
    // Padding past the declared params is zero, so a short-frame bug shows.
    assert_eq!(out[bytes], 0);
}
