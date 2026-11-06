// SPDX-License-Identifier: MIT
//! Current-round original attention planning and launch composition. The
//! owner retains all mapped objects and publishes only a completely built Step.
use crate::{
    flashinfer::{self, Bindings, Kind, Launch},
    flashinfer_plan::{self, Plan, Resources},
    model::{Forward, Kernel, Layer, Op, Role},
    Error, Result,
};

/// Owner CPU inputs and GPU metadata/scratch bindings. KV lengths mean the
/// retained prefix for prefill, and the complete causal sequence for decode.
/// Integer plan objects each own64KiB; floating partials reuse Forward.partial
/// (128MiB) only after the preceding Op's actual GPU completion.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttentionStep {
    pub kv_lengths: [u32; 64],
    pub decode_blocks_per_sm: u32,
    pub merge_blocks_per_sm: u32,
    pub integer: u64,
    pub prefix_integer: u64,
    pub qo: u64,
    pub indices: u64,
    pub last: u64,
    pub prefix_output: u64,
    pub new_lse: u64,
    pub prefix_lse: u64,
}

pub struct Prepared {
    main: Plan,
    prefix: Option<Plan>,
}
fn write(destination: u64, data: &[u8], sink: &mut impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
    if destination == 0
        || destination % 4 != 0
        || destination >= 1 << 57
        || data.len() as u64 > (1 << 57) - destination
    {
        return Err(Error::Invalid);
    }
    for (i, bytes) in data.chunks(1024).enumerate() {
        sink(Op::Write {
            destination: destination + i as u64 * 1024,
            bytes,
        })?;
    }
    Ok(())
}
fn stage(plan: &Plan, destination: u64, sink: &mut impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
    if destination % 16 != 0 || plan.integer_bytes() > 65536 || plan.floating_bytes() > 128 << 20 {
        return Err(Error::Bounds);
    }
    let mut data = [0u8; 65536];
    plan.materialize(&mut data, 128 << 20)?;
    write(destination, &data[..plan.integer_bytes()], sink)
}
fn emit(l: Launch, sink: &mut impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
    let role = match l.kind {
        Kind::Ragged16 => Role::FiRagged16,
        Kind::Ragged64 => Role::FiRagged64,
        Kind::Ragged128 => Role::FiRagged128,
        Kind::Paged16 => Role::FiPaged16,
        Kind::Paged64 => Role::FiPaged64,
        Kind::Paged128 => Role::FiPaged128,
        Kind::Decode => Role::FiDecode,
        Kind::Reduce => Role::FiReduce,
        Kind::Merge => Role::FiMerge,
    };
    sink(Op::Kernel(Kernel {
        role,
        parameters: l.arguments(),
        grid: l.grid,
        block: l.block,
        shared: l.dynamic_shared,
    }))
}
impl Prepared {
    pub fn build(
        f: &Forward,
        last: &[u32],
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<Self> {
        let count = f.outputs as usize;
        if count == 0
            || count > 64
            || last.len() != count
            || f.flashinfer.merge_blocks_per_sm == 0
            || f.flashinfer.merge_blocks_per_sm > 32
        {
            return Err(Error::Invalid);
        }
        let resources = Resources {
            multiprocessors: f.device_cores,
            decode_blocks_per_sm: f.flashinfer.decode_blocks_per_sm,
        };
        let mut q = [0u32; 64];
        let mut qo = [0u8; 260];
        let mut end = 0;
        for (i, &row) in last.iter().enumerate() {
            let next = row.checked_add(1).ok_or(Error::Bounds)?;
            if next <= end || next > f.rows {
                return Err(Error::Invalid);
            }
            q[i] = next - end;
            end = next;
            qo[(i + 1) * 4..(i + 2) * 4].copy_from_slice(&end.to_le_bytes());
        }
        if end != f.rows || f.phase == 1 && q[..count].iter().any(|&n| n != 1) {
            return Err(Error::Invalid);
        }
        let lengths = &f.flashinfer.kv_lengths[..count];
        let main = if f.phase == 1 {
            flashinfer_plan::decode_plan(lengths, resources)?
        } else {
            flashinfer_plan::prefill_plan(&q[..count], &q[..count], resources)?
        };
        let prefix = if f.phase == 0 && lengths.iter().any(|&n| n != 0) {
            Some(flashinfer_plan::prefill_plan(
                &q[..count],
                lengths,
                resources,
            )?)
        } else {
            None
        };
        // All range/capacity validation precedes the first staged write. A callback
        // error still requires discarding the whole unpublished round.
        for (plan, destination) in [
            Some((&main, f.flashinfer.integer)),
            prefix.as_ref().map(|p| (p, f.flashinfer.prefix_integer)),
        ]
        .into_iter()
        .flatten()
        {
            if destination == 0
                || destination % 16 != 0
                || destination >= 1 << 57
                || 65536 > (1 << 57) - destination
                || plan.integer_bytes() > 65536
                || plan.floating_bytes() > 128 << 20
            {
                return Err(Error::Bounds);
            }
        }
        for (address, bytes) in [
            (f.flashinfer.qo, (count + 1) * 4),
            (f.flashinfer.last, count * 4),
        ] {
            if address == 0
                || address % 4 != 0
                || address >= 1 << 57
                || bytes as u64 > (1 << 57) - address
            {
                return Err(Error::Bounds);
            }
        }
        stage(&main, f.flashinfer.integer, sink)?;
        if let Some(p) = &prefix {
            stage(p, f.flashinfer.prefix_integer, sink)?;
        }
        write(f.flashinfer.qo, &qo[..(count + 1) * 4], sink)?;
        let mut ones = [0u8; 256];
        for row in ones[..count * 4].chunks_exact_mut(4) {
            row.copy_from_slice(&1u32.to_le_bytes());
        }
        write(f.flashinfer.last, &ones[..count * 4], sink)?;
        Ok(Self { main, prefix })
    }
    pub fn layer(
        &self,
        f: &Forward,
        l: &Layer,
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let s = &f.flashinfer;
        let mut b = Bindings {
            q: f.qkv,
            k: l.k,
            v: l.v,
            qo: s.qo,
            indptr: f.indptr,
            indices: s.indices,
            last: s.last,
            output: f.attention,
            lse: if self.prefix.is_some() { s.new_lse } else { 0 },
            integer: s.integer,
            floating: f.partial,
            q_stride: 4096,
            kv_stride: 1024,
        };
        if f.phase == 1 {
            emit(b.decode(&self.main)?, sink)?;
        } else {
            b.k = f.qkv.checked_add(4096).ok_or(Error::Bounds)?;
            b.v = f.qkv.checked_add(6144).ok_or(Error::Bounds)?;
            b.indptr = s.qo;
            b.kv_stride = 4096;
            emit(b.ragged(&self.main)?, sink)?;
        }
        if self.main.split_kv() {
            emit(
                b.reduction(&self.main, f.device_cores, s.merge_blocks_per_sm)?,
                sink,
            )?;
        }
        if let Some(prefix) = &self.prefix {
            let p = Bindings {
                k: l.k,
                v: l.v,
                indptr: f.indptr,
                output: s.prefix_output,
                lse: s.prefix_lse,
                integer: s.prefix_integer,
                kv_stride: 1024,
                ..b
            };
            emit(p.paged(prefix)?, sink)?;
            if prefix.split_kv() {
                emit(
                    p.reduction(prefix, f.device_cores, s.merge_blocks_per_sm)?,
                    sink,
                )?;
            }
            emit(
                flashinfer::merge(
                    f.rows,
                    f.attention,
                    s.new_lse,
                    s.prefix_output,
                    s.prefix_lse,
                    f.attention,
                    0,
                )?,
                sink,
            )?;
        }
        Ok(())
    }
}
