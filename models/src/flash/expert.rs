// SPDX-License-Identifier: MIT
//! CPU Expert input readback and retained worker rendezvous ports.
use super::{product, Model};
use modelos_core::{
    gpu::{self, program::{CoherentFlag, Sequence}},
    memory::state::transfer::MappedRange,
};
type Result<T> = gpu::Result<T>;


/// The owner supplies the CPU half before routing/grouping. These are the
/// coherent input-ready and source-ready ports retained by the enclosing Step.
#[derive(Clone, Copy)]
pub struct CpuExchange<'f, 'a> {
    pub input: MappedRange<'a>,
    /// Published once the layer's routing and expert input are visible.
    pub h: &'f CoherentFlag<'a>,
    /// Waited before the routed groups: the worker wrote their tables.
    pub tables: &'f CoherentFlag<'a>,
    /// Waited before the combine: the worker's CPU share is in place.
    pub x: &'f CoherentFlag<'a>,
}
impl<'image> Model<'image> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exchange_input_download(
        &self,
        rows: u32,
        source: MappedRange<'_>,
        cpu: &CpuExchange<'_, '_>,
        sequence: &mut Sequence<'_>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let bytes = product(&[u64::from(rows), u64::from(g.n), 4])?;

        sequence.copy(
            source.address(),
            cpu.input.address(),
            u32::try_from(bytes).map_err(|_| gpu::Error::Bounds)?,
            Some(cpu.h), None,
        )?;
        Ok(())
    }

}
