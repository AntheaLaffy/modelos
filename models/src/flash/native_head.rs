// SPDX-License-Identifier: MIT
//! Original verifier/drafter greedy picker. Logits and vocabulary are supplied
//! by the head; sampling arithmetic stays in Strata's unchanged device module.
use super::{
    program::{Arguments, Call, Program, Registry},
    Model,
};
use modelos_core::{
    gpu::{execution::Key, page_tables::Mapping, program::Storage, Error, Result},
    memory::state::transfer::MappedRange,
    Work,
};

pub const GREEDY_KEY: &str = "29sampler_greedy_cluster_kernelEPKfiPi";

pub struct Parameters(Arguments);
impl Parameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Greedy {
    pub logits: u64,
    pub vocabulary: u32,
    pub ids: u64,
}
impl Greedy {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        a.wide(self.logits);
        a.word(self.vocabulary);
        a.wide(self.ids);
        Parameters(a)
    }
}

/// A contiguous FP32 logit row per query, producing one int32 ID per row.
/// `vocabulary` is the head's actual width, including a draft subset width;
/// mapping subset IDs to tokens is a separate original operation.
pub struct Pick<'a> {
    pub rows: u32,
    pub vocabulary: u32,
    pub logits: MappedRange<'a>,
    pub ids: MappedRange<'a>,
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub fn compile_native_greedy<'a>(
        &'a self,
        p: &Pick<'a>,
        registry: Registry<'a>,
        storage: Storage<'a>,
        key: Key,
        batch: &'a [Work],
        operands: &'a [&'a Mapping],
    ) -> Result<Program<'a, 'image>> {
        if self.validate_work(batch)? != p.rows {
            return Err(Error::Invalid);
        }
        let private = [storage.descriptors, storage.push, storage.signal];
        self.record(registry, storage, key, batch, operands, |sink| {
            self.native_greedy_calls(p, &private, operands, sink)
        })
    }

    /// Architecture stages append this call to their existing recorder.
    pub(in crate::flash) fn native_greedy_calls(
        &self,
        p: &Pick<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        // sample_greedy_cluster's CUDA wrapper accepts these row bounds.
        if p.rows == 0 || p.rows > 65535 || p.vocabulary == 0 || p.vocabulary > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        let logits = super::mtp::view(p.logits, u64::from(p.rows) * u64::from(p.vocabulary) * 4)?;
        let ids = super::mtp::view(p.ids, u64::from(p.rows) * 4)?;
        if (logits.address() | ids.address()) & 3 != 0 {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&[logits], &[ids], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(GREEDY_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = Greedy {
            logits: logits.address(),
            vocabulary: p.vocabulary,
            ids: ids.address(),
        }
        .parameters();
        sink(Call {
            index: role,
            parameters: args.bytes(),
            grid: [8, p.rows, 1],
            block: [1024, 1, 1],
            shared: 0,
            cluster: Some(modelos_core::gpu::launch::Cluster {
                dimensions: [8, 1, 1],
            }),
        })
    }
}

#[cfg(test)]
#[path = "native_head_tests.rs"]
mod tests;
