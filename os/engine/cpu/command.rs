// SPDX-License-Identifier: MIT
//! Expert callback for the platform's existing fixed-core function mailbox.
use super::{Expert, Format, Kernel, ProductionKernels};
use crate::{engine::worker::CpuKernels, step::Rows, Error, Result};
use core::{ffi::c_void, slice};

/// One owner-retained CPU buffer. Length is bytes, including for float buffers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Buffer { pub address: *mut c_void, pub bytes: usize }
/// The function mailbox retains this descriptor through its completion fence.
#[repr(C)]
pub struct Command {
    pub input_width: usize,
    pub hidden_width: usize,
    pub gate_up_type: u32,
    pub down_type: u32,
    pub blob: Buffer,
    pub input: Buffer,
    pub output: Buffer,
    pub activation: Buffer,
    pub hidden_quantized: Buffer,
    pub hidden: Buffer,
    /// Zero on successful arithmetic; negative failure code otherwise.
    pub result: i32,
}
impl Buffer {
    fn check<T>(self) -> Result<()> {
        if self.address.is_null() || self.bytes > isize::MAX as usize
            || self.address as usize % align_of::<T>() != 0 || self.bytes % size_of::<T>() != 0 {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    unsafe fn read<'a, T>(self) -> &'a [T] { slice::from_raw_parts(self.address.cast(), self.bytes / size_of::<T>()) }
    unsafe fn write<'a, T>(self) -> &'a mut [T] { slice::from_raw_parts_mut(self.address.cast(), self.bytes / size_of::<T>()) }
}

/// Run one Expert through the same registered backend as a CPU Op.
///
/// # Safety
/// A live, exclusive Command at `argument`, retained until the platform mailbox
/// completes. Each buffer must be CPU-mapped for its entire length; outputs
/// and scratch are exclusive, initialized and disjoint from every input,
/// descriptor and other writable buffer. The core owns enabled FPU/YMM state.
/// The caller uses the existing mailbox completion to publish and read result.
#[no_mangle]
pub unsafe extern "C" fn mos_cpu_expert(argument: *mut c_void) {
    let command = &mut *argument.cast::<Command>();
    let run = || -> Result<()> {
        command.blob.check::<u8>()?;
        command.input.check::<f32>()?;
        command.output.check::<f32>()?;
        command.activation.check::<u8>()?;
        command.hidden_quantized.check::<u8>()?;
        command.hidden.check::<f32>()?;
        let format = Format { input: command.input_width, hidden: command.hidden_width,
            gate_up: command.gate_up_type, down: command.down_type };
        let expert = Expert::new(format, command.blob.read(), command.input.read(),
            command.output.write(), command.activation.write(), command.hidden_quantized.write(), command.hidden.write())?;
        let tokens = u32::try_from(expert.tokens).map_err(|_| Error::Invalid)?;
        let mut table = [expert];
        ProductionKernels::new(&mut table).run(Kernel::Expert as u64, 0, Rows { first: 0, count: tokens })
    };
    command.result = match run() { Ok(()) => 0, Err(Error::Invalid) => -22, Err(_) => -5 };
}
