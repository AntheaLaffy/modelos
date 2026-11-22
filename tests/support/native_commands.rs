// SPDX-License-Identifier: MIT
//! Snapshot the original native invocations before recording scratch is reused.
use modelos_models::qwen3::native::model::Op;
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Copy(u64, u64, u32),
    Write(u64, Vec<u8>),
    Kernel {
        role: u32,
        parameters: Vec<u8>,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    },
}
pub fn own(op: &Op<'_>) -> Event {
    match op {
        Op::Copy {
            source,
            destination,
            bytes,
        } => Event::Copy(*source, *destination, *bytes),
        Op::Write { destination, bytes } => Event::Write(*destination, bytes.to_vec()),
        Op::Kernel(k) => Event::Kernel {
            role: k.role as u32,
            parameters: k.parameters.to_vec(),
            grid: k.grid,
            block: k.block,
            shared: k.shared,
        },
    }
}
