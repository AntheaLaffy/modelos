// SPDX-License-Identifier: MIT
//! Flash's per-layer CPU walk: the host half of a window step, as the original
//! Verifier and its Expert pool run it (`src/core/verify.cpp`,
//! `src/core/expert_source.cpp`).
//!
//! The round's CPU Op for step k waits (its producer) until the GPU's doorbell
//! has published layer k's routing (`seq` reaches k + 1). The walk then writes
//! the layer's plan into the Live `plan` arrays, in the pool's own layout
//! (`counts | start | dst | tok | ptr | ptr2 | start2 | dst2`): the VRAM-resident
//! Experts the routing names, as groups of entries in routing order, each
//! group's blob its residency slot in the VRAM cache. It raises flagA (plan
//! published) and flagB (CPU share done); the Op's own release raises `flag`.
//!
//! Not yet: the CPU share of missed Experts (their blobs stream from the weight
//! source disk) and the PCIe share. A missed Expert contributes nothing this
//! round; its `ymiss` rows stay as `stage_inputs` cleared them.
//!
//! The resident Experts are the cache slots the activation filled from the
//! weight source disk (`Model::cache`), a RAM cache the GPU reads in place at
//! `plan.cache_base`. The Image's residency table names 12,317 slots (the
//! capturing 5090's 30.5 GiB); `bind` rewrites those past what was filled as
//! misses, and with none filled every Expert is a miss.
use modelos_core::{engine::worker::CpuKernels, gpu::page_tables::Mapping, resources::Rows, Error, Result};
use core::sync::atomic::{fence, AtomicU32, Ordering};

/// The walk's kernel id in its own CPU ring.
pub const WALK: u64 = 0x464c_5357;

pub struct Walk {
    ids: *const i32,
    residency: *const i32,
    counts: *mut i32,
    start: *mut i32,
    dst: *mut i32,
    tok: *mut i32,
    ptr: *mut u64,
    start2: *mut i32,
    flag_a: *const AtomicU32,
    flag_b: *const AtomicU32,
    top_k: u32,
    experts: u32,
    layers: u32,
    cap: u32,
    cache_base: u64,
    cache_blob: u64,
    /// Whether the VRAM Expert cache the residency table names exists.
    cache: bool,
}

impl Walk {
    /// The walk over the Live ports of `model`, each a RAM bank the
    /// activation mapped in place (`mappings`).
    /// `filled` cache slots hold their Experts (the activation read them from
    /// the weight source disk); the residency table's larger slots are
    /// rewritten as misses, in its RAM bank, before the first round.
    pub fn bind(model: &super::Model<'_>, mappings: &[&Mapping], filled: u32) -> Result<Self> {
        let live = model.live();
        let roles = &live.roles;
        let plan = &live.plan;
        let residency = &live.residency;
        let cap = plan.cap;
        if cap == 0 || live.top_k == 0 || residency.experts == 0 || residency.layers == 0
            || residency.bytes < u64::from(residency.layers) * u64::from(residency.experts) * 4
        {
            return Err(Error::Invalid);
        }
        let view = |va: u64, bytes: u64| super::runtime::ram_view(mappings, va, bytes);
        let array = |i: usize| view(plan.arrays[i], plan.sizes[i]);
        let table = view(residency.va, residency.bytes)?.cast::<i32>();
        for entry in 0..(residency.layers * residency.experts) as usize {
            unsafe {
                if table.add(entry).read_volatile() >= filled as i32 {
                    table.add(entry).write_volatile(-1);
                }
            }
        }
        Ok(Self {
            ids: view(roles.ids.va, u64::from(cap) * 4)?.cast(),
            residency: view(residency.va, residency.bytes)?.cast(),
            counts: array(0)?.cast(),
            start: array(1)?.cast(),
            dst: array(2)?.cast(),
            tok: array(3)?.cast(),
            ptr: array(4)?.cast(),
            start2: array(6)?.cast(),
            flag_a: view(roles.flag_a.va, 4)?.cast(),
            flag_b: view(roles.flag_b.va, 4)?.cast(),
            top_k: live.top_k,
            experts: residency.experts,
            layers: residency.layers,
            cap,
            cache_base: plan.cache_base,
            cache_blob: plan.cache_blob,
            cache: filled != 0,
        })
    }
}

impl CpuKernels for Walk {
    /// `args` is the step (the MoE layer), `rows.count` the window's tokens.
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> Result<()> {
        if kernel != WALK {
            return Err(Error::Invalid);
        }
        let step = u32::try_from(args).map_err(|_| Error::Invalid)?;
        if step >= self.layers {
            return Err(Error::Invalid);
        }
        let n = rows.count.checked_mul(self.top_k).ok_or(Error::Capacity)?;
        if n > self.cap {
            return Err(Error::Capacity);
        }
        let n = n as usize;
        let id = |i: usize| unsafe { self.ids.add(i).read_volatile() };
        let (mut groups, mut entries) = (0usize, 0usize);
        for first in 0..n {
            let expert = id(first);
            if expert < 0 || expert as u32 >= self.experts || (0..first).any(|j| id(j) == expert) {
                continue;
            }
            let at = step as usize * self.experts as usize + expert as usize;
            let slot = unsafe { self.residency.add(at).read_volatile() };
            if slot < 0 || !self.cache {
                continue; // a miss: the CPU share, not computed yet
            }
            unsafe {
                self.ptr.add(groups).write_volatile(self.cache_base + slot as u64 * self.cache_blob);
                self.start.add(groups).write_volatile(entries as i32);
                for i in first..n {
                    if id(i) == expert {
                        self.dst.add(entries).write_volatile(i as i32);
                        self.tok.add(entries).write_volatile((i / self.top_k as usize) as i32);
                        entries += 1;
                    }
                }
            }
            groups += 1;
        }
        unsafe {
            self.start.add(groups).write_volatile(entries as i32);
            self.start2.write_volatile(entries as i32);
            self.counts.write_volatile(groups as i32);
            self.counts.add(1).write_volatile(entries as i32);
            self.counts.add(2).write_volatile(0);
        }
        fence(Ordering::SeqCst);
        unsafe {
            (*self.flag_a).store(step + 1, Ordering::Release);
            (*self.flag_b).store(step + 1, Ordering::Release);
        }
        Ok(())
    }
}
