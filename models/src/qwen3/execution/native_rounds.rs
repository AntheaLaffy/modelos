// SPDX-License-Identifier: MIT
//! Live round data for the original native compiler, using the one owner.
//! Stable external records hold arguments only, never Work or compiled Steps.
use super::*;
use qwen3::native::{
    model::{Forward, Layer},
    workspace::{self, WorkspaceLayout},
};

/// Charged workspace/layer/last-row/Forward records retained by activation.
/// Mutation is private to Native::prepare while no accepted reader exists.
#[derive(Clone, Copy)]
pub struct NativeRounds<'a> {
    model: &'a qwen3::Model<'a>,
    workspace: MappedRange<'a>,
    layout: WorkspaceLayout,
    layers: &'a [Layer],
    inputs: &'a NativeInputs<'a>,
    forward: *mut Option<Forward<'a>>,
    last: *mut u32,
    count: usize,
    kv_slots: u32,
    compute_units: u32,
    norm_abi: u32,
}
impl<'a> NativeRounds<'a> {
    /// Bind actual model scratch and immovable private CPU argument records.
    /// # Safety
    /// The workspace Mapping's MMU fence has completed. Every layer weight/KV
    /// address refers to this model's initialized, retained Objects. Forward
    /// kernels overwrite scratch before reading it; no other writer/move may
    /// touch it through drainage. slot/last are pinned external charged storage
    /// and this Instance alone may write them between accepted Steps. In
    /// particular no observer retains references across the next prepare.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_mapping(
        model: &'a qwen3::Model<'a>,
        registry: Registry<'a>,
        workspace: MappedRange<'a>,
        layers: &'a [Layer],
        inputs: &'a NativeInputs<'a>,
        slot: &'a UnsafeCell<Option<Forward<'a>>>,
        last: &'a mut [u32],
        kv_slots: u32,
        compute_units: u32,
    ) -> Result<Self> {
        let layout = WorkspaceLayout::for_model(model).map_err(|_| Error::Invalid)?;
        if workspace.bytes() < layout.bytes
            || workspace.address() & 255 != 0
            || layers.len() != model.facts().layers as usize
            || last.len() < model.facts().batch as usize
            || kv_slots == 0
            || kv_slots > model.facts().kv_slots
            || compute_units == 0
            || (&*slot.get()).is_some()
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            model,
            workspace,
            layout,
            layers,
            inputs,
            forward: slot.get(),
            last: last.as_mut_ptr(),
            count: last.len(),
            kv_slots,
            compute_units,
            norm_abi: workspace::norm_abi(registry).map_err(|_| Error::Invalid)?,
        })
    }
    pub(super) fn checkpoint<'r>(
        &'r self,
        reservation: &'r modelos_core::memory::KvReservation,
        live: &'r [&'r Mapping],
        copy: modelos_core::model::runtime::StateCopy,
        prompt: &[u32],
    ) -> Result<qwen3::checkpoint::KvCheckpoint<'r>> {
        let facts = self.model.facts();
        qwen3::checkpoint::KvCheckpoint::new(
            qwen3::checkpoint::mapping(live, reservation)?,
            self.layers,
            facts.kv_heads,
            facts.head_dim,
            reservation,
            copy,
            prompt,
        )
    }
    // No public round callback. Only the same idle Native owner may update
    // these records after its previous current Program has actually drained.
    pub(super) unsafe fn prepare(
        &self,
        c: &Compiler<'a>,
        phase: Phase,
        work: &'a [Work],
    ) -> Result<Round<'a>> {
        if !c.model.same_qwen(self.model) || work.is_empty() || work.len() > self.count {
            return Err(Error::Invalid);
        }
        let mut leading = 0;
        let mut extend = false;
        let mut sample = false;
        for w in work {
            c.inputs.validate_work(*w)?;
            let decode = w.position as usize >= c.inputs.prompt(*w)?.len();
            if decode {
                if extend {
                    return Err(Error::Invalid);
                }
                leading += 1;
            } else {
                extend = true;
            }
            sample |= c.inputs.needs_sample(*w)?;
        }
        if (phase == Phase::Prefill) != extend {
            return Err(Error::Invalid);
        }
        let last = core::slice::from_raw_parts_mut(self.last, work.len());
        let forward = self
            .layout
            .forward(
                self.model,
                self.layers,
                work,
                self.workspace.address(),
                c.readback.range.address(),
                u32::from(phase == Phase::Decode),
                if extend { leading } else { 0 },
                self.kv_slots,
                self.compute_units,
                self.norm_abi,
                last,
            )
            .map_err(|_| Error::Invalid)?;
        self.forward.write(Some(forward));
        let forward: &'a Forward<'a> = (&*self.forward).as_ref().ok_or(Error::State)?;
        Ok(Round {
            phase,
            work,
            plan: Plan {
                forward,
                last_rows: core::slice::from_raw_parts(self.last, work.len()),
                sample,
                inputs: self.inputs,
            },
        })
    }
}
impl<'a> Binding<'a> {
    /// Add the native live-data port before the same Instance becomes Ready.
    /// Refusal returns this exact Binding and its original resource owners.
    pub fn with_native_rounds(
        mut self,
        rounds: NativeRounds<'a>,
    ) -> core::result::Result<Self, (Error, Self)> {
        let result = (|| {
            if self.compiler.automatic.is_some()
                || self.compiler.hybrid.is_some()
                || !self.compiler.model.same_qwen(rounds.model)
            {
                return Err(Error::State);
            }
            self.compiler.validate_input_range(rounds.workspace)?;
            self.compiler.validate_input_range(rounds.inputs.range())?;
            self.compiler
                .validate_input_range(rounds.inputs.source_range())?;
            Ok(())
        })();
        if let Err(e) = result {
            return Err((e, self));
        }
        self.compiler.automatic = Some(rounds);
        Ok(self)
    }
}
