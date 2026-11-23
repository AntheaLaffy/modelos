// SPDX-License-Identifier: MIT
//! Verifier::init's coherent window ports, in existing activation storage.
//! No allocation, mapping, transfer or publication of running state occurs here.
use super::{Live, Plan, Ports, Residency, Role};
use crate::flash::WeightGeometry;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{memory::state::transfer::MappedRange, Error, Result};

#[derive(Clone, Copy, Default)]
struct Span {
    at: usize,
    bytes: usize,
}
fn array<T>(n: u64) -> Result<Layout> {
    Layout::array::<T>(usize::try_from(n).map_err(|_| Error::Capacity)?)
        .map_err(|_| Error::Capacity)
}
fn append(layout: &mut Layout, field: Layout) -> Result<Span> {
    let (next, at) = layout.extend(field).map_err(|_| Error::Capacity)?;
    *layout = next;
    Ok(Span {
        at,
        bytes: field.size(),
    })
}

#[derive(Clone, Copy)]
pub struct WindowPortsLayout {
    pub storage: Layout,
    pub capacity: u32,
    pub pairs: u32,
    pub staging_slots: u32,
    layers: u32,
    experts: u32,
    roles: [Span; 18],
    plan: [Span; 8],
    residency: Span,
    record: Span,
}
impl WindowPortsLayout {
    /// Source verify.cpp:728-776: all extents depend on geometry/capacity,
    /// independently of the old ports' virtual addresses or captured bytes.
    /// `batch_slots` is absent for the source's solo verifier; Some(1) still
    /// represents an explicit init_slots call and carries its commit port.
    pub fn new(
        g: WeightGeometry,
        capacity: u32,
        staging_slots: u32,
        batch_slots: Option<u32>,
    ) -> Result<Self> {
        if capacity == 0
            || capacity > 8
            || staging_slots == 0
            || batch_slots == Some(0)
            || g.n == 0
            || g.layers == 0
            || g.experts == 0
            || g.top_k == 0
            || g.top_k > g.experts
        {
            return Err(Error::Invalid);
        }
        let pairs = capacity.checked_mul(g.top_k).ok_or(Error::Capacity)?;
        let t = u64::from(capacity);
        let n = u64::from(g.n);
        let cap = u64::from(pairs);
        let heads = u64::from(g.heads) + u64::from(g.kv_heads) + u64::from(g.idx_heads);
        let mut plan_layout = Layout::new::<[u64; 0]>();
        let mut plan = [Span::default(); 8];
        for (span, field) in plan.iter_mut().take(7).zip([
            array::<i32>(4)?,
            array::<i32>(cap + 1)?,
            array::<i32>(cap)?,
            array::<i32>(cap)?,
            array::<u64>(cap)?,
            array::<u64>(cap)?,
            array::<i32>(cap + 1)?,
        ]) {
            *span = append(&mut plan_layout, field)?;
        }
        // The source keeps one i32 before aligning its final u64 array.
        append(&mut plan_layout, Layout::new::<i32>())?;
        plan[7] = append(&mut plan_layout, array::<u64>(u64::from(staging_slots))?)?;
        let plan_bytes = plan_layout
            .size()
            .checked_mul(2)
            .and_then(|n| n.checked_add(64))
            .ok_or(Error::Capacity)?;
        let mut storage = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        let mut roles = [Span::default(); 18];
        for (span, field) in roles.iter_mut().zip([
            array::<i32>(t)?,
            array::<i32>(t * 4)?,
            array::<i32>(t * heads)?,
            array::<i32>(t + 6)?,
            array::<f32>(t * n)?,
            array::<i32>(t + 4)?,
            // verify_kernels.hpp: kVerifyMaxT=8, kNonfiniteBlocks=16.
            array::<u32>(8 * 16)?,
            array::<f32>(t * n)?,
            array::<i32>(cap)?,
            array::<f32>(cap)?,
            array::<u8>(64)?,
            array::<u8>(64)?,
            array::<u8>(64)?,
            array::<u8>(64)?,
            array::<u8>(64)?,
            array::<f32>(cap.checked_mul(n).ok_or(Error::Capacity)?)?,
            array::<u8>(plan_bytes as u64)?,
            // init_slots: S records of (2+max_t) words, plus 16 bytes.
            array::<i32>(batch_slots.map_or(0, |slots| u64::from(slots) * (t + 2) + 4))?,
        ]) {
            *span = append(
                &mut storage,
                field.align_to(64).map_err(|_| Error::Capacity)?,
            )?;
        }
        let residency = append(
            &mut storage,
            array::<i32>(u64::from(g.layers) * u64::from(g.experts))?
                .align_to(64)
                .map_err(|_| Error::Capacity)?,
        )?;
        // Model's effective Live borrows a stable record in this same Object,
        // never a temporary value or a lifetime-invariant Cell<Frame<'a>>.
        let record = append(&mut storage, Layout::new::<Live>())?;
        Ok(Self {
            storage: storage.pad_to_align(),
            capacity,
            pairs,
            staging_slots,
            layers: g.layers,
            experts: g.experts,
            roles,
            plan,
            residency,
            record,
        })
    }
    /// Initialize CPU port records, not a state bank or a completed device Op.
    /// # Safety
    /// CPU and mapped are the same charged coherent RAM Object, MMU-fenced
    /// and exclusive. Earlier users drained. Retain it through all consumers.
    /// This is the unmodified layout returned for these declared capacities.
    /// `initial` is disjoint, immutable placement metadata whose filled slots
    /// the activation separately transfers before publishing residency.
    pub unsafe fn initialize<'a>(
        self,
        cpu: &'a mut [u8],
        mapped: MappedRange<'a>,
        initial: &[i32],
    ) -> Result<WindowPorts<'a>> {
        if initial.len() != self.residency.bytes / 4 {
            return Err(Error::Invalid);
        }
        self.initialize_with(cpu, mapped, |layer, expert| {
            Ok(initial[layer as usize * self.experts as usize + expert as usize])
        })
    }
    /// As initialize, with placement streamed from the admitted Expert
    /// directory directly into charged records; no temporary table is needed.
    /// # Safety
    /// The same alias/lifetime/exclusion contract as initialize applies.
    /// The callback borrows immutable placement and does not alias this frame.
    pub unsafe fn initialize_with<'a>(
        self,
        cpu: &'a mut [u8],
        mapped: MappedRange<'a>,
        mut initial: impl FnMut(u32, u32) -> Result<i32>,
    ) -> Result<WindowPorts<'a>> {
        if cpu.len() != self.storage.size()
            || cpu.as_ptr() as usize % self.storage.align() != 0
            || mapped.bytes() < self.storage.size() as u64
        {
            return Err(Error::Invalid);
        }
        let mapped = MappedRange::new(
            mapped.mapping(),
            mapped.address() - mapped.mapping().virtual_address(),
            self.storage.size() as u64,
        )
        .map_err(|_| Error::Invalid)?;
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, cpu.len());
        let table = cpu.as_mut_ptr().add(self.residency.at).cast::<i32>();
        for layer in 0..self.layers {
            for expert in 0..self.experts {
                table
                    .add(layer as usize * self.experts as usize + expert as usize)
                    .write(initial(layer, expert)?);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(WindowPorts {
            layout: self,
            cpu: core::slice::from_raw_parts(cpu.as_ptr().cast(), cpu.len()),
            mapped,
        })
    }
}

#[derive(Clone, Copy)]
pub struct WindowPorts<'a> {
    layout: WindowPortsLayout,
    cpu: &'a [UnsafeCell<u8>],
    mapped: MappedRange<'a>,
}
impl<'a> WindowPorts<'a> {
    /// Retain effective main-verifier roles in this frame's stable Live record.
    /// The drafter has its own charged native frame; its declared geometry and
    /// optional immutable protocol extensions remain the admitted template's.
    /// # Safety
    /// This is the exact template/geometry used to charge this layout. No
    /// previous Live-record reader exists; exclude writers through retirement.
    /// All port/cache/staging mappings remain retained by the activation, which
    /// fences actual Expert transfers before exposing residency as filled.
    /// `plan` is the unmodified result of this frame's plan method.
    pub unsafe fn bind_live(&self, template: &Live, plan: Plan) -> Result<&'a Live> {
        if template.max_tokens != self.layout.capacity
            || template.top_k.checked_mul(template.max_tokens) != Some(self.layout.pairs)
        {
            return Err(Error::Invalid);
        }
        let roles = self.roles();
        let mut live = *template;
        live.roles = roles;
        live.plan = plan;
        live.residency = self.residency();
        live.slots.port_va = roles.commit_b.va;
        live.slots.port_bytes = roles.commit_b.bytes;
        let record = self
            .cpu
            .as_ptr()
            .cast::<u8>()
            .cast_mut()
            .add(self.layout.record.at)
            .cast::<Live>();
        record.write(live);
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        Ok(&*record)
    }
    fn role(&self, span: Span) -> Role {
        Role {
            va: self.mapped.address() + span.at as u64,
            bytes: span.bytes as u64,
        }
    }
    pub fn mapped(&self) -> MappedRange<'a> {
        self.mapped
    }
    pub fn roles(&self) -> Ports {
        let r = self.layout.roles.map(|s| self.role(s));
        Ports {
            tok: r[0],
            step: r[1],
            pos: r[2],
            commit: r[3],
            ple: r[4],
            out: r[5],
            nf: r[6],
            x: r[7],
            ids: r[8],
            w: r[9],
            seq: r[10],
            flag: r[11],
            flag_a: r[12],
            flag_b: r[13],
            plan_err: r[14],
            ymiss: r[15],
            plan: r[16],
            commit_b: if r[17].bytes == 0 {
                Role { va: 0, bytes: 0 }
            } else {
                r[17]
            },
        }
    }
    pub fn residency(&self) -> Residency {
        let r = self.role(self.layout.residency);
        Residency {
            va: r.va,
            bytes: r.bytes,
            layers: self.layout.layers,
            experts: self.layout.experts,
        }
    }
    /// The packed cache remains the common activation's descriptor: individual
    /// Expert views retain/check its actual chunks, not one arena-wide lease.
    /// Staging is the exact retained range, shared only after prior users drain.
    pub fn plan(
        &self,
        cache: modelos_core::model::Cache,
        staging: MappedRange<'a>,
        pcie_mode: u32,
        pcie_num: u32,
    ) -> Result<Plan> {
        if cache.blob == 0
            || u64::from(self.layout.staging_slots)
                .checked_mul(cache.blob)
                .is_none_or(|n| n > staging.bytes())
            || !matches!(pcie_mode, 1 | 2)
        {
            return Err(Error::Invalid);
        }
        let base = self.roles().plan.va;
        Ok(Plan {
            arrays: self.layout.plan.map(|s| base + s.at as u64),
            sizes: self.layout.plan.map(|s| s.bytes as u64),
            staging: staging.address(),
            cache_base: cache.va,
            cache_blob: cache.blob,
            staging_cap: self.layout.staging_slots,
            cap: self.layout.pairs,
            pcie_mode,
            pcie_num,
        })
    }
    /// The same coherent alias for an already admitted role, without reading
    /// Tensor-directory addresses or deriving a CPU pointer from a GPU VA.
    pub fn host(&self, role: Role) -> Result<*mut u8> {
        let at = role
            .va
            .checked_sub(self.mapped.address())
            .ok_or(Error::Invalid)?;
        if at > self.cpu.len() as u64 || role.bytes > self.cpu.len() as u64 - at {
            return Err(Error::Invalid);
        }
        Ok(unsafe { self.cpu.as_ptr().cast::<u8>().cast_mut().add(at as usize) })
    }
}

#[cfg(test)]
mod tests;
