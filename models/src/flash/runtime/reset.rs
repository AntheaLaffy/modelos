// SPDX-License-Identifier: MIT
//! Image initialization supplies reset data before any running-state writer.
use super::*;
pub(super) const ZERO_BYTES: u64 = 2 << 20;

/// A captured bank's zero ranges and immutable table payload, in declaration order.
pub(super) fn reset_spans(model: &Model<'_>, bank: u32,
    mut emit: impl FnMut(u64, u64, Option<&[u8]>) -> Result<()>) -> Result<()> {
    use modelos_core::image::Initialization;
    model.visit_state_ranges(bank, |canonical, selected, bytes| {
        for at in (0..bytes).step_by(ZERO_BYTES as usize) {
            emit(selected + at, (bytes - at).min(ZERO_BYTES), None)?;
        }
        let tensors = &model.image().tensors;
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
            let base = tensors.alias(bank.alias).map_err(|_| Error::Invalid)?.va;
            for s in bank.first..bank.first + bank.count {
                let span = tensors.initialization(s).map_err(|_| Error::Invalid)?;
                let Initialization::Payload(source) = span.source else { continue };
                let lo = canonical.max(base + span.offset);
                let hi = (canonical + bytes).min(base + span.offset + span.bytes);
                if lo < hi {
                    let source = (source + lo - base - span.offset) as usize;
                    let data = model.image().input().get(source..source + (hi - lo) as usize)
                        .ok_or(Error::Invalid)?;
                    emit(selected + lo - canonical, hi - lo, Some(data))?;
                }
            }
        }
        Ok(())
    })
}

impl NativeExecutionFrame<'_> {
    /// Both producers enumerate the complete reset once into charged Step storage.
    pub(super) fn reset_copies(&self, model: &Model<'_>, bank: u32,
        out: &mut [CopyOperands]) -> Result<usize> {
        if let Some(state) = model.native_state() {
            let mut count = 0;
            for copy in state.reset(bank) {
                out[count] = copy?;
                count += 1;
            }
            return Ok(count);
        }
        let base = self.host.address() + self.layout().reset.offset;
        let (mut count, mut at) = (0, ZERO_BYTES);
        reset_spans(model, bank, |destination, bytes, data| {
            out[count] = CopyOperands {
                source: base + if data.is_some() { at } else { 0 }, destination,
                bytes: u32::try_from(bytes).map_err(|_| Error::Capacity)?,
            };
            count += 1;
            if data.is_some() { at += bytes; }
            Ok(())
        })?;
        Ok(count)
    }
}
