// SPDX-License-Identifier: MIT
//! Original FlashInfer0.7.2 Qwen BF16 FA2 launch ABIs. Factories compose
//! current pointers and owner CPU plans; no recorded argument blob, device
//! address, graph, QMD or launch is a runtime input. Numerical kernels remain
//! the original compiled programs. Offsets are independently checked against
//! the original generated C++ structs and actual driver arguments.
use crate::models::qwen3::native::{flashinfer_plan::Plan, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ragged16,
    Ragged64,
    Ragged128,
    Paged16,
    Paged64,
    Paged128,
    Decode,
    Reduce,
    Merge,
}

pub struct Launch {
    pub kind: Kind,
    pub parameters: [u8; 384],
    pub parameter_bytes: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl Launch {
    fn new(
        kind: Kind,
        parameter_bytes: usize,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Self {
        Self {
            kind,
            parameters: [0; 384],
            parameter_bytes,
            grid,
            block,
            dynamic_shared: shared,
        }
    }
    pub fn arguments(&self) -> &[u8] {
        &self.parameters[..self.parameter_bytes]
    }
    fn u32(&mut self, at: usize, value: u32) {
        self.parameters[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, at: usize, value: u64) {
        self.parameters[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn fastdiv(&mut self, at: usize, divisor: u32) {
        // cuda::fast_mod_div<uint32_t> (CUDA13 CCCL), plus uint_fastdiv.d_.
        // Both model divisors (page1, GQA2) are powers of two: multiplier/add
        // are zero; the quotient is a right shift by ilog2(divisor).
        self.u32(at, divisor);
        self.u32(at + 12, divisor.ilog2());
        self.u32(at + 16, divisor);
    }
    fn scalars(&mut self, at: usize) {
        // No soft-cap, internal rotary or positional bias. The model's RoPE
        // is already a distinct Op. These are the original wrapper defaults.
        self.u64(at, 0f64.to_bits());
        self.u64(at + 8, 0.08838834764831845f64.to_bits()); // 128^-0.5
        self.u64(at + 16, 1f64.to_bits());
        self.u64(at + 24, 0.0001f64.to_bits());
    }
}
fn pointer(address: u64, alignment: u64, bytes: u64) -> Result<()> {
    if address == 0 || address % alignment != 0 || address >= 1 << 57 || bytes > (1 << 57) - address
    {
        return Err(Error::Invalid);
    }
    Ok(())
}
fn optional(address: u64, alignment: u64, bytes: u64) -> Result<()> {
    if address != 0 {
        pointer(address, alignment, bytes)?;
    }
    Ok(())
}

/// Owner-owned bindings: int and float storage are distinct, mapped objects;
/// the owner validates their full extents, stages Plan::materialize, and holds
/// every input/output lease until the attention and reduction fences complete.
/// `qo`, `indptr`, `indices` and `last` are int32 arrays (page size1).
#[derive(Clone, Copy)]
pub struct Bindings {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub qo: u64,
    pub indptr: u64,
    pub indices: u64,
    pub last: u64,
    pub output: u64,
    pub lse: u64,
    pub integer: u64,
    pub floating: u64,
    pub q_stride: u32,
    pub kv_stride: u32,
}
impl Bindings {
    fn validate(&self, plan: &Plan, paged: bool) -> Result<()> {
        if self.q_stride < 2048
            || self.q_stride % 128 != 0
            || self.q_stride > i32::MAX as u32 / 8192
            || self.kv_stride < 1024
            || self.kv_stride % 128 != 0
            || self.kv_stride > i32::MAX as u32 / 8192
        {
            return Err(Error::Invalid);
        }
        pointer(
            self.q,
            16,
            u64::from(plan.rows()) * u64::from(self.q_stride) * 2,
        )?;
        for address in [self.k, self.v, self.output] {
            pointer(address, 16, 16)?;
        }
        pointer(self.indptr, 4, u64::from(plan.requests() + 1) * 4)?;
        pointer(self.integer, 16, plan.integer_bytes() as u64)?;
        optional(self.lse, 4, u64::from(plan.rows()) * 16 * 4)?;
        if !plan.is_decode() {
            pointer(self.qo, 4, u64::from(plan.requests() + 1) * 4)?;
        }
        if paged {
            pointer(self.indices, 4, 4)?;
            pointer(self.last, 4, u64::from(plan.requests()) * 4)?;
            // ModelOS's page1 KV objects have contiguous128-wide heads.
            if self.kv_stride != 1024 {
                return Err(Error::Invalid);
            }
        }
        if plan.split_kv() {
            pointer(self.floating, 16, plan.floating_bytes() as u64)?;
        }
        Ok(())
    }
    fn outputs(&self, plan: &Plan) -> (u64, u64) {
        if !plan.split_kv() {
            return (self.output, self.lse);
        }
        let info = plan.info();
        if plan.is_decode() {
            (self.floating + info[1], self.floating + info[2])
        } else {
            (self.floating + info[10], self.floating + info[11])
        }
    }
    fn paged_cache(&self, launch: &mut Launch, plan: &Plan) {
        launch.fastdiv(8, 1);
        for (at, value) in [
            (28, 8),
            (32, 128),
            (36, plan.requests()),
            (40, 1024),
            (44, 1024),
            (48, 128),
            (52, 1024),
            (56, 1024),
            (60, 128),
        ] {
            launch.u32(at, value);
        }
        for (at, address) in [
            (64, self.k),
            (72, self.v),
            (80, self.indices),
            (88, self.indptr),
            (96, self.last),
        ] {
            launch.u64(at, address);
        }
    }
    pub fn ragged(&self, plan: &Plan) -> Result<Launch> {
        if plan.is_decode() {
            return Err(Error::Invalid);
        }
        self.validate(plan, false)?;
        let (kind, block, smem) = match plan.tile_q() {
            16 => (Kind::Ragged16, [32, 1, 4], 36864),
            64 => (Kind::Ragged64, [32, 4, 1], 49152),
            128 => (Kind::Ragged128, [32, 4, 1], 49152),
            _ => return Err(Error::Unsupported),
        };
        let mut l = Launch::new(kind, 328, [plan.jobs(), 1, 8], block, smem);
        let (out, lse) = self.outputs(plan);
        for (at, address) in [
            (0, self.q),
            (8, self.k),
            (16, self.v),
            (24, self.qo),
            (32, self.indptr),
            (40, out),
            (48, lse),
        ] {
            l.u64(at, address);
        }
        l.fastdiv(56, 2);
        l.scalars(144);
        for (at, value) in [
            (184, 16),
            (188, 8),
            (192, self.q_stride),
            (196, 128),
            (200, self.kv_stride),
            (204, 128),
            (208, self.kv_stride),
            (212, 128),
            (240, u32::MAX),
        ] {
            l.u32(at, value);
        }
        let a = plan.info();
        for (at, index) in [(248, 4), (256, 5), (264, 6), (280, 8), (288, 9)] {
            l.u64(at, self.integer + a[index]);
        }
        if plan.split_kv() {
            l.u64(272, self.integer + a[7]);
        }
        l.u32(304, plan.rows());
        l.u32(320, plan.jobs());
        l.parameters[324] = u8::from(plan.split_kv());
        Ok(l)
    }
    pub fn paged(&self, plan: &Plan) -> Result<Launch> {
        if plan.is_decode() {
            return Err(Error::Invalid);
        }
        self.validate(plan, true)?;
        let (kind, block, smem) = match plan.tile_q() {
            16 => (Kind::Paged16, [32, 1, 4], 36864),
            64 => (Kind::Paged64, [32, 4, 1], 49152),
            128 => (Kind::Paged128, [32, 4, 1], 49152),
            _ => return Err(Error::Unsupported),
        };
        let mut l = Launch::new(kind, 384, [plan.jobs(), 1, 8], block, smem);
        self.paged_cache(&mut l, plan);
        let (out, lse) = self.outputs(plan);
        for (at, address) in [(0, self.q), (112, self.qo), (120, out), (128, lse)] {
            l.u64(at, address);
        }
        l.fastdiv(136, 2);
        l.scalars(224);
        for (at, value) in [(264, 16), (268, self.q_stride), (272, 128), (300, u32::MAX)] {
            l.u32(at, value);
        }
        let a = plan.info();
        for (at, index) in [(304, 4), (312, 5), (320, 6), (336, 8), (352, 9)] {
            l.u64(at, self.integer + a[index]);
        }
        if plan.split_kv() {
            l.u64(328, self.integer + a[7]);
        }
        l.u32(360, plan.rows());
        l.u32(376, plan.jobs());
        l.parameters[380] = u8::from(plan.split_kv());
        Ok(l)
    }
    pub fn decode(&self, plan: &Plan) -> Result<Launch> {
        if !plan.is_decode() {
            return Err(Error::Invalid);
        }
        self.validate(plan, true)?;
        let mut l = Launch::new(Kind::Decode, 240, [plan.jobs(), 8, 1], [16, 2, 4], 9216);
        self.paged_cache(&mut l, plan);
        let (out, lse) = self.outputs(plan);
        for (at, address) in [(0, self.q), (112, out), (120, lse)] {
            l.u64(at, address);
        }
        l.scalars(136);
        for (at, value) in [
            (168, plan.jobs()),
            (172, 16),
            (176, self.q_stride),
            (180, 128),
            (184, u32::MAX),
        ] {
            l.u32(at, value);
        }
        let a = plan.info();
        for (at, index) in [(192, 3), (200, 4), (208, 5), (216, 7)] {
            l.u64(at, self.integer + a[index]);
        }
        l.parameters[232] = u8::from(plan.split_kv());
        // No PDL or CUDA-graph block mask. The owner orders these launches
        // through its explicit fences; the kernel has no padded idle CTAs.
        Ok(l)
    }
    /// Original persistent split-KV reduction. `blocks_per_sm` is the
    /// admitted reduction entry's occupancy, not the attention occupancy.
    pub fn reduction(
        &self,
        plan: &Plan,
        multiprocessors: u32,
        blocks_per_sm: u32,
    ) -> Result<Launch> {
        if !plan.split_kv()
            || multiprocessors == 0
            || multiprocessors > 1024
            || blocks_per_sm == 0
            || blocks_per_sm > 32
        {
            return Err(Error::Invalid);
        }
        // Paged/ragged input validation is already done by the attention
        // factory; reduction itself only consumes plan workspaces and output.
        pointer(self.integer, 16, plan.integer_bytes() as u64)?;
        pointer(self.floating, 16, plan.floating_bytes() as u64)?;
        pointer(self.output, 16, u64::from(plan.rows()) * 4096)?;
        optional(self.lse, 4, u64::from(plan.rows()) * 64)?;
        let work = plan.rows() * 16;
        let blocks = blocks_per_sm.min(work.div_ceil(multiprocessors));
        let mut l = Launch::new(
            Kind::Reduce,
            60,
            [multiprocessors * blocks, 1, 1],
            [16, 8, 1],
            8704,
        );
        let (v, s) = self.outputs(plan);
        let a = plan.info();
        let indptr = self.integer + a[if plan.is_decode() { 5 } else { 7 }];
        for (at, address) in [
            (0, v),
            (8, s),
            (16, indptr),
            (24, self.output),
            (32, self.lse),
        ] {
            l.u64(at, address);
        }
        l.u32(40, plan.rows());
        l.u32(56, 16);
        Ok(l)
    }
}

/// Original two-state cascade combines paged prefix and causal new attention.
/// LSE inputs use the original base2 convention. All ranges are caller-owned.
pub fn merge(rows: u32, a: u64, sa: u64, b: u64, sb: u64, out: u64, lse: u64) -> Result<Launch> {
    if rows == 0 || rows > 8192 {
        return Err(Error::Invalid);
    }
    for address in [a, b, out] {
        pointer(address, 16, u64::from(rows) * 4096)?;
    }
    for address in [sa, sb] {
        pointer(address, 4, u64::from(rows) * 64)?;
    }
    optional(lse, 4, u64::from(rows) * 64)?;
    let mut l = Launch::new(Kind::Merge, 56, [rows, 1, 1], [16, 16, 1], 0);
    for (at, address) in [(0, a), (8, sa), (16, b), (24, sb), (32, out), (40, lse)] {
        l.u64(at, address);
    }
    l.u32(48, 16);
    l.u32(52, 128);
    Ok(l)
}
