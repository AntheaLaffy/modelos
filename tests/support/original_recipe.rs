// SPDX-License-Identifier: MIT
//! Run the publisher's original-bank decoder through the production Recipe evaluator.
#[allow(dead_code)]
#[path = "../../tools/arch/recipe.rs"]
pub mod compiler;
use modelos_core::gpu::{program::{Launch, Recipe}, Result};

pub fn launch(kind: u32, raw: &[u8], addresses: &[u64]) -> Result<Launch> {
    let original = compiler::hybrid::original(kind, raw)?;
    let frame = original.frame.words();
    // A single entry and frame, using the publisher's complete frame encoding.
    let mut words = vec![0x5253_4f4d, 0x3130_5043, 1, 1, 0, 7 + frame.len() as u32, 0];
    words.extend(frame);
    words.extend([4, 0, 0, 0]);
    words[6] = words.len() as u32;
    words.push(0);
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let args: Vec<_> = original.patches.iter().map(|(operand, addend)| (addresses[*operand] + addend) as i64).collect();
    Recipe::parse(&bytes)?.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(0, &args, &[])
}
