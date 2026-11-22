// SPDX-License-Identifier: MIT
//! Original BF16-to-NVFP4 and fused SiLU/mul-to-NVFP4 entry ABIs.
//! Scaling and activation arithmetic stay in the production kernels. These
//! serializers describe their input/output spans over owner-retained mappings.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

fn view(v: MappedRange<'_>, bytes: u64, alignment: u64) -> Result<u64> {
    if bytes == 0 || v.bytes() < bytes || v.address() % alignment != 0 {
        return Err(Error::Bounds);
    }
    Ok(v.address())
}
fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Bounds)
}
fn padded(value: u64, alignment: u64) -> Result<u64> {
    value
        .checked_add(alignment - 1)
        .map(|n| n / alignment * alignment)
        .ok_or(Error::Bounds)
}
fn dimension(value: u32) -> Result<u64> {
    if value == 0 || value > i32::MAX as u32 {
        Err(Error::Invalid)
    } else {
        Ok(value as u64)
    }
}
/// Original launch policy is selected by the Image from shape/device facts.
/// Both kernels iterate their work with a grid stride, rather than requiring
/// one block per row or one physical launch per Request.
#[derive(Clone, Copy)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
}
impl Launch {
    fn call(self, op: Op, used: usize) -> Result<Invocation> {
        if self.grid[0] == 0
            || self.block[0] == 0
            || self.grid[1..] != [1, 1]
            || self.block[1..] != [1, 1]
            || self.block[0] > 512
        {
            return Err(Error::Invalid);
        }
        Ok(Invocation {
            op,
            grid: self.grid,
            block: self.block,
            shared: 0,
            data: [0; 96],
            used,
        })
    }
}
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum ScaleLayout {
    Swizzled128x4 = 0,
    Swizzled8x4 = 1,
    Linear = 2,
}
pub struct Quantization {
    pub batches: u32,
    pub rows: u32,
    pub columns: u32,
    pub padded_columns: u32,
    pub layout: ScaleLayout,
    pub launch: Launch,
}
impl Quantization {
    /// BF16, 16 values per E4M3 scale, no row-wise or inverse scale. The
    /// selected entry supplies that specialization; a null scale means one.
    pub fn build(
        &self,
        input: MappedRange<'_>,
        scale: Option<MappedRange<'_>>,
        output: MappedRange<'_>,
        scales: MappedRange<'_>,
    ) -> Result<Invocation> {
        let b = dimension(self.batches)?;
        let m = dimension(self.rows)?;
        let k = dimension(self.columns)?;
        let pk = dimension(self.padded_columns)?;
        if k % 16 != 0 || pk < k || pk % 16 != 0 {
            return Err(Error::Invalid);
        }
        let bm = product(b, m)?;
        // The source computes batchIdx*numRows+rowIdx as signed int32.
        if bm > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let (sf_m, sf_k) = match self.layout {
            ScaleLayout::Swizzled128x4 => (padded(m, 128)?, padded(pk, 64)? / 16),
            ScaleLayout::Swizzled8x4 => (padded(m, 8)?, padded(pk, 64)? / 16),
            ScaleLayout::Linear => (m, pk / 16),
        };
        let x = view(input, product(product(bm, k)?, 2)?, 16)?;
        let scale = match scale {
            Some(s) => view(s, 4, 4)?,
            None => 0,
        };
        let y = view(output, product(bm, pk)? / 2, 4)?;
        let sf = view(scales, product(product(b, sf_m)?, sf_k)?, 4)?;
        let mut call = self.launch.call(Op::Fp4Quant, 52)?;
        for (at, v) in [
            (0, self.batches),
            (4, self.rows),
            (8, self.columns),
            (12, self.padded_columns),
            (48, self.layout as u32),
        ] {
            call.word(at, v);
        }
        for (at, v) in [(16, x), (24, scale), (32, y), (40, sf)] {
            call.wide(at, v);
        }
        Ok(call)
    }
}
pub struct SiluQuantization {
    pub rows: u32,
    pub columns: u32,
    pub experts: u32,
    pub silu: bool,
    pub launch: Launch,
}
impl SiluQuantization {
    /// Rows are flattened across experts. The mask is one retained int32 per
    /// expert; dense MLPs stage their row count there, as the source does.
    /// The source consumes a global scale per expert, without inverting it.
    pub fn build(
        &self,
        input: MappedRange<'_>,
        scale: Option<MappedRange<'_>>,
        output: MappedRange<'_>,
        scales: MappedRange<'_>,
        mask: MappedRange<'_>,
    ) -> Result<Invocation> {
        let m = dimension(self.rows)?;
        let k = dimension(self.columns)?;
        let e = dimension(self.experts)?;
        if m % e != 0 || k % 16 != 0 {
            return Err(Error::Invalid);
        }
        // Index arithmetic preceding the source's int64 offsets is int32.
        if product(product(m, k / 8)?, if self.silu { 2 } else { 1 })? > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        let sf = product(product(e, padded(m / e, 128)?)?, padded(k, 64)? / 16)?;
        let x = view(
            input,
            product(product(m, k)?, if self.silu { 4 } else { 2 })?,
            16,
        )?;
        let scale = match scale {
            Some(s) => view(s, product(e, 4)?, 4)?,
            None => 0,
        };
        let y = view(output, product(m, k)? / 2, 4)?;
        let sf = view(scales, sf, 4)?;
        let mask = view(mask, product(e, 4)?, 4)?;
        let mut call = self.launch.call(Op::Fp4SiluQuant, 56)?;
        // Every expert needs at least one thread; the source divides by its
        // per-expert stride before testing the mask or loading any tensor.
        let threads = self.launch.grid[0] as u64 * self.launch.block[0] as u64;
        if threads < e || threads > i32::MAX as u64 {
            return Err(Error::Bounds);
        }
        call.word(0, self.rows);
        call.word(4, self.columns);
        for (at, v) in [(8, x), (16, scale), (24, y), (32, sf), (40, mask)] {
            call.wide(at, v);
        }
        call.data[48] = u8::from(self.silu);
        call.word(52, self.experts);
        Ok(call)
    }
}

/// Exact original large-row BF16/E4M3 TMA shape. Geometry comes from the
/// original encoder's opaque descriptor; only its witnessed address field
/// changes. This does not interpolate a new CUDA tensor-map geometry.
#[derive(Clone, Copy)]
pub struct TmaTemplate<'a> {
    data: &'a [u8],
    pub rows: u32,
    pub columns: u32,
    pub padded_columns: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
impl<'a> TmaTemplate<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        fn word(p: &[u8], at: usize) -> Result<u32> {
            Ok(u32::from_le_bytes(
                p.get(at..at + 4)
                    .ok_or(Error::Bounds)?
                    .try_into()
                    .map_err(|_| Error::Bounds)?,
            ))
        }
        if data.len() != 320
            || data.get(..8) != Some(b"MOSTMQ01")
            || word(data, 8)? != 1
            || word(data, 12)? != 320
            || word(data, 56)? != 256
            || word(data, 60)? != 1
        {
            return Err(Error::Invalid);
        }
        let t = Self {
            data,
            rows: word(data, 16)?,
            columns: word(data, 20)?,
            padded_columns: word(data, 24)?,
            shared: word(data, 28)?,
            grid: [word(data, 32)?, word(data, 36)?, word(data, 40)?],
            block: [word(data, 44)?, word(data, 48)?, word(data, 52)?],
        };
        if t.rows != 2048
            || ![5120, 17408].contains(&t.columns)
            || t.padded_columns != t.columns
            || t.grid != [128, 1, 1]
            || t.block != [288, 1, 1]
            || t.shared != 66560
        {
            return Err(Error::Unsupported);
        }
        let p = &data[64..];
        if [word(p, 0)?, word(p, 4)?, word(p, 8)?, word(p, 12)?]
            != [1, t.rows, t.columns, t.padded_columns]
            || word(p, 48)? != 0
            || p[52..128] != [0; 76]
        {
            return Err(Error::Invalid);
        }
        for at in [16, 24, 32, 40, 128] {
            if p[at..at + 8] != [0; 8] {
                return Err(Error::Invalid);
            }
        }
        Ok(t)
    }
    /// Same owner's BF16 input, original input-scale inverse, packed FP4
    /// output and swizzled E4M3 scales. CB0's parameter-start pointer is
    /// supplied by the common binder, as the original SASS requires.
    pub fn build(&self, views: [MappedRange<'_>; 4]) -> Result<Invocation<256>> {
        let (m, k, pk) = (
            self.rows as u64,
            self.columns as u64,
            self.padded_columns as u64,
        );
        let sizes = [m * k * 2, 4, m * pk / 2, m * pk / 16];
        let mut addresses = [0; 4];
        for (i, ((v, bytes), alignment)) in views.iter().zip(sizes).zip([16, 4, 4, 4]).enumerate() {
            addresses[i] = view(*v, bytes, alignment)?;
        }
        let mut call = Invocation {
            op: Op::Fp4QuantTma,
            grid: self.grid,
            block: self.block,
            shared: self.shared,
            data: [0; 256],
            used: 256,
        };
        call.data.copy_from_slice(&self.data[64..]);
        for (i, address) in addresses.into_iter().enumerate() {
            call.wide(16 + i * 8, address);
        }
        call.wide(128, addresses[0]);
        Ok(call)
    }
}
