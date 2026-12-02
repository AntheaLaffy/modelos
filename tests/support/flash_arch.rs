// SPDX-License-Identifier: MIT
//! Current graph declarations over an unchanged archived opaque host fixture.
extern crate std;
use std::{string::String, vec::Vec};
pub fn declare(data: &mut Vec<u8>, parts: &std::path::Path) {
    let output = std::process::Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .args(["-c", "import sys; from tests.support.flash_image import architecture_footer; sys.stdout.buffer.write(architecture_footer(sys.argv[1]))"])
        .arg(parts)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let prefix = u64::from_le_bytes(output.stdout[..8].try_into().unwrap()) as usize;
    data.truncate(prefix);
    data.extend_from_slice(&output.stdout[8..]);
}
