// SPDX-License-Identifier: MIT
//! Own command arguments so independent recording walks can be compared.
use modelos_models::qwen3_5::commands::Command;
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Copy(u64, u64, u32),
    Kernel {
        program: u32,
        op: u32,
        parameters: Vec<u8>,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    },
}
pub fn own(command: &Command<'_>) -> Event {
    match command {
        Command::Copy {
            source,
            destination,
            bytes,
        } => Event::Copy(*source, *destination, *bytes),
        Command::Kernel(k) => Event::Kernel {
            program: k.program,
            op: k.op as u32,
            parameters: k.parameters.to_vec(),
            grid: k.grid,
            block: k.block,
            shared: k.shared,
        },
    }
}
