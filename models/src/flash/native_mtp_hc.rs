// SPDX-License-Identifier: MIT
//! Drafter HC tensor bindings for the original fused down/up kernels.
use super::{
    native_hc::{self, ReadBuffers, Tensors},
    program::{Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    memory::state::transfer::MappedRange,
    Work,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Attention,
    Ffn,
    Output,
}

#[derive(Clone, Copy)]
pub struct Buffers<'a> {
    pub phase: Phase,
    pub read: ReadBuffers<'a>,
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_mtp_hc<'a>(
        &'a self,
        p: &Buffers<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.read.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_mtp_hc_calls(p, &private, operands, sink)
        })
    }
    pub(in crate::flash) fn native_mtp_hc_calls(
        &self,
        p: &Buffers<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::mtp::tensor as W;
        let w = self.prompt().weights();
        let (norm, down, up, inject) = match p.phase {
            Phase::Attention => (W::HC_NORM, W::HC_DOWN, W::HC_UP, Some(W::ATTENTION_INJECT)),
            Phase::Ffn => (W::FFN_NORM, W::FFN_DOWN, W::FFN_UP, Some(W::FFN_INJECT)),
            Phase::Output => (W::MIXER_NORM, W::MIXER_DOWN, W::MIXER_UP, None),
        };
        let tensor = |r| w.draft_tensor(r).map_err(|_| Error::Invalid);
        let tensors = Tensors {
            norm: tensor(norm)?,
            down: tensor(down)?,
            up: tensor(up)?,
            inject: inject.map(tensor).transpose()?,
        };
        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let roles = [
            role(native_hc::down_key(p.read.rows)?)?,
            role(native_hc::up_key(p.read.rows)?)?,
        ];
        self.native_hc_bound_calls(&p.read, tensors, roles, private, operands, sink)
    }
}
#[cfg(test)]
#[path = "native_mtp_hc_tests.rs"]
mod tests;
