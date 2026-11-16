// SPDX-License-Identifier: MIT
//! Live paged Qwen arguments on the existing idle compiler owner.
//! These are retained data ports, not a new loop, codec, allocator or transport.
use super::*;
use core::{
    alloc::Layout as CpuLayout,
    marker::PhantomData,
    mem::{align_of, size_of},
};
use qwen3::native::{
    greedy::Greedy, paged_attention::Shape, paged_ops as forward, paged_workspace,
};

/// CPU argument records and original device staging/scratch requirements.
#[derive(Clone, Copy)]
pub struct ExecutionLayout {
    pub frame: CpuLayout,
    pub staging: modelos_core::gpu::program::StagingLayout,
    pub workspace_bytes: u64,
    layers: usize,
    forward: usize,
    greedy: usize,
    runtime: usize,
    count: usize,
}
fn append(at: &mut usize, count: usize, size: usize, alignment: usize) -> Result<usize> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    *at = count
        .checked_mul(size)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok(start)
}
impl ExecutionLayout {
    pub fn for_model(model: &qwen3::Model<'_>, registry: Registry<'_>) -> Result<Self> {
        let layout = paged_workspace::Layout::for_model(model).map_err(|_| Error::Invalid)?;
        let staging = model
            .paged_staging_layout(registry)
            .map_err(|_| Error::Invalid)?;
        let count = model.facts().layers as usize;
        let mut at = 0;
        let layers = append(
            &mut at,
            count,
            size_of::<forward::Layer>(),
            align_of::<forward::Layer>(),
        )?;
        let forward = append(
            &mut at,
            1,
            size_of::<Option<forward::Forward>>(),
            align_of::<Option<forward::Forward>>(),
        )?;
        let greedy = append(
            &mut at,
            1,
            size_of::<Option<Greedy>>(),
            align_of::<Option<Greedy>>(),
        )?;
        let runtime = append(
            &mut at,
            1,
            size_of::<Option<super::RuntimeSlot>>(),
            align_of::<Option<super::RuntimeSlot>>(),
        )?;
        let frame = CpuLayout::from_size_align(
            at,
            align_of::<forward::Layer>()
                .max(align_of::<Option<forward::Forward>>())
                .max(align_of::<Option<Greedy>>())
                .max(align_of::<Option<super::RuntimeSlot>>()),
        )
        .map_err(|_| Error::Capacity)?;
        Ok(Self {
            frame,
            staging,
            workspace_bytes: layout.bytes,
            layers,
            forward,
            greedy,
            runtime,
            count,
        })
    }
    /// Initialize only the caller's pinned fresh argument frame.
    /// # Safety
    /// Same fresh charged-frame and actual KV Mapping/MMU/exclusion contract as
    /// the native argument port. No observer may read uninitialized layer slots.
    pub unsafe fn initialize<'a>(
        &self,
        model: &qwen3::Model<'_>,
        frame: &'a mut [u8],
        kv: MappedRange<'a>,
        stride: u64,
    ) -> Result<Arguments<'a>> {
        let bytes = stride.checked_mul(2).ok_or(Error::Capacity)?;
        if model.facts().family != 1
            || self.count != model.facts().layers as usize
            || frame.len() < self.frame.size()
            || frame.as_ptr() as usize & (self.frame.align() - 1) != 0
            || kv.address() & 255 != 0
            || bytes == 0
            || bytes
                .checked_mul(self.count as u64)
                .is_none_or(|n| n > kv.bytes())
        {
            return Err(Error::Invalid);
        }
        let p = frame.as_mut_ptr();
        let forward = p.add(self.forward).cast::<Option<forward::Forward<'a>>>();
        forward.write(None);
        let greedy = p.add(self.greedy).cast::<Option<Greedy>>();
        greedy.write(None);
        let runtime = p.add(self.runtime).cast::<Option<super::RuntimeSlot<'a>>>();
        runtime.write(None);
        Ok(Arguments {
            runtime,
            layers: p.add(self.layers).cast(),
            forward,
            greedy,
            kv,
            cache_bytes: bytes,
            _exclusive: PhantomData,
        })
    }
}
/// Views into the same original charged frame; no owned allocation or Step.
pub struct Arguments<'a> {
    pub(crate) runtime: *mut Option<super::RuntimeSlot<'a>>,
    layers: *mut forward::Layer,
    forward: *mut Option<forward::Forward<'a>>,
    greedy: *mut Option<Greedy>,
    kv: MappedRange<'a>,
    cache_bytes: u64,
    _exclusive: PhantomData<&'a mut [u8]>,
}
impl<'a> Arguments<'a> {
    /// # Safety
    /// Every operand is fenced/retained and only the idle Native owner may
    /// mutate these records; scratch/KV/input mappings cannot move until drain.
    pub unsafe fn rounds(
        self,
        model: &'a qwen3::Model<'a>,
        workspace: MappedRange<'a>,
        inputs: &'a PagedInputs<'a>,
        compute_units: u32,
    ) -> Result<PagedRounds<'a>> {
        let layout = paged_workspace::Layout::for_model(model).map_err(|_| Error::Invalid)?;
        let f = model.facts();
        let page_bytes = u64::from(f.kv_heads)
            .checked_mul(u64::from(f.head_dim))
            .and_then(|n| n.checked_mul(4 * 16))
            .ok_or(Error::Capacity)?;
        if page_bytes == 0
            || self.cache_bytes % page_bytes != 0
            || workspace.bytes() < layout.bytes
            || workspace.address() & 255 != 0
            || !inputs.automatic()
            || !core::ptr::eq(inputs.pool(), self.kv.mapping())
            || self.kv.address() != self.kv.mapping().virtual_address()
            || (Shape::Decode { sequences: 1 })
                .plan(compute_units)
                .is_err()
        {
            return Err(Error::Invalid);
        }
        let cache_blocks =
            u32::try_from(self.cache_bytes / page_bytes).map_err(|_| Error::Capacity)?;
        if cache_blocks == 0 || cache_blocks.checked_mul(16).is_none_or(|n| n >= f.kv_slots) {
            return Err(Error::Invalid);
        }
        Ok(PagedRounds {
            model,
            workspace,
            layout,
            inputs,
            layers: self.layers,
            forward: self.forward,
            greedy: self.greedy,
            kv: self.kv,
            cache_bytes: self.cache_bytes,
            cache_blocks,
            compute_units,
        })
    }
}
/// Current Work determines the fresh original shape; no precompiled/cached Step.
#[derive(Clone, Copy)]
pub struct PagedRounds<'a> {
    model: &'a qwen3::Model<'a>,
    workspace: MappedRange<'a>,
    layout: paged_workspace::Layout,
    inputs: &'a PagedInputs<'a>,
    layers: *mut forward::Layer,
    forward: *mut Option<forward::Forward<'a>>,
    greedy: *mut Option<Greedy>,
    kv: MappedRange<'a>,
    cache_bytes: u64,
    cache_blocks: u32,
    compute_units: u32,
}
impl<'a> PagedRounds<'a> {
    pub(super) unsafe fn prepare(
        &self,
        c: &Compiler<'a>,
        phase: Phase,
        work: &'a [Work],
    ) -> Result<Round<'a>> {
        if !core::ptr::eq(c.model, self.model) || work.len() != 1 {
            return Err(Error::Invalid);
        }
        let w = work[0];
        c.inputs.validate_work(w)?;
        let decode = w.position as usize >= c.inputs.prompt(w)?.len();
        if (phase == Phase::Decode) != decode || decode && w.count != 1 {
            return Err(Error::Invalid);
        }
        let shape = if decode {
            Shape::Decode { sequences: 1 }
        } else if w.position == 0 {
            Shape::Prefill { tokens: w.count }
        } else {
            Shape::ChunkedPrefill { tokens: w.count }
        };
        let (forward, greedy) = self
            .layout
            .forward(
                c.model,
                self.layers,
                shape,
                self.workspace.address(),
                self.kv.address(),
                self.cache_bytes,
                self.cache_blocks,
                self.inputs.range().address(),
                self.inputs.scales(),
                self.inputs.counter_zero(),
                c.readback.range.address(),
                self.compute_units,
            )
            .map_err(|_| Error::Invalid)?;
        self.forward.write(Some(forward));
        self.greedy.write(Some(greedy));
        Ok(Round {
            phase,
            work,
            plan: Plan::Paged {
                forward: (&*self.forward).as_ref().ok_or(Error::State)?,
                greedy: if c.inputs.needs_sample(w)? {
                    (&*self.greedy).as_ref()
                } else {
                    None
                },
                packed: None,
                inputs: self.inputs,
            },
        })
    }
}
impl<'a> Binding<'a> {
    /// Attach live paged arguments to this same binding before Ready.
    /// Refusal returns its original resource/device owner unchanged.
    pub fn with_paged_rounds(
        mut self,
        rounds: PagedRounds<'a>,
    ) -> core::result::Result<Self, (Error, Self)> {
        let result = (|| {
            if self.compiler.automatic.is_some()
                || !core::ptr::eq(rounds.model, self.compiler.model)
                || self.compiler.model.facts().family != 1
            {
                return Err(Error::State);
            }
            self.compiler.validate_input_range(rounds.workspace)?;
            self.compiler.validate_input_range(rounds.inputs.range())?;
            self.compiler.validate_input_range(rounds.kv)?;
            Ok(())
        })();
        if let Err(e) = result {
            return Err((e, self));
        }
        self.compiler.automatic = Some(Automatic::Paged(rounds));
        Ok(self)
    }
}
