// SPDX-License-Identifier: MIT
//! Original BF16-to-NVFP4 and fused SiLU/mul-to-NVFP4 entry ABIs.
//! Scaling and activation arithmetic stay in the production kernels. These
//! serializers describe their input/output spans over owner-retained mappings.
use super::{gate::frame_at, image::word, Invocation, Op};
use modelos_core::gpu::{program::Recipe, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

#[derive(Clone, Copy)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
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
        recipe: &Recipe<'_>,
        input: MappedRange<'_>,
        scale: Option<MappedRange<'_>>,
        output: MappedRange<'_>,
        scales: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let args = [self.batches, self.rows, self.columns, self.padded_columns, self.layout as u32].map(i64::from);
        let addresses = [input.address(), scale.map_or(0, |s| s.address()), output.address(), scales.address()];
        frame_at(recipe, b"fp4_quant", Op::Fp4Quant, &args, &addresses, (self.launch.grid, self.launch.block, 0))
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
        recipe: &Recipe<'_>,
        input: MappedRange<'_>,
        scale: Option<MappedRange<'_>>,
        output: MappedRange<'_>,
        scales: MappedRange<'_>,
        mask: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let args = [self.rows, self.columns, u32::from(self.silu), self.experts].map(i64::from);
        let addresses = [input.address(), scale.map_or(0, |s| s.address()), output.address(), scales.address(), mask.address()];
        frame_at(recipe, b"fp4_silu_quant", Op::Fp4SiluQuant, &args, &addresses, (self.launch.grid, self.launch.block, 0))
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
        if data.len() != 320 || data.get(..8) != Some(b"MOSTMQ01") || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        Ok(Self {
            data,
            rows: word(data, 16)?,
            columns: word(data, 20)?,
            padded_columns: word(data, 24)?,
            shared: word(data, 28)?,
            grid: [word(data, 32)?, word(data, 36)?, word(data, 40)?],
            block: [word(data, 44)?, word(data, 48)?, word(data, 52)?],
        })
    }
    /// Same owner's BF16 input, original input-scale inverse, packed FP4
    /// output and swizzled E4M3 scales. CB0's parameter-start pointer is
    /// supplied by the common binder, as the original SASS requires.
    pub fn build(&self, views: [MappedRange<'_>; 4]) -> Result<Invocation<256, Op>> {
        let mut addresses = [0; 4];
        for (i, v) in views.iter().enumerate() {
            addresses[i] = (*v).address();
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

#[cfg(test)]
mod tests {
    use super::TmaTemplate;
    use modelos_core::gpu::Error;

    fn frame() -> [u8; 320] {
        let mut f = [0u8; 320];
        f[..8].copy_from_slice(b"MOSTMQ01");
        f[8..12].copy_from_slice(&1u32.to_le_bytes());
        for (i, v) in (100..114u32).enumerate() {
            let at = 16 + i * 4;
            f[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        f
    }

    #[test]
    fn tma_template_reads_its_fields_at_fixed_offsets() {
        let f = frame();
        let t = TmaTemplate::parse(&f).unwrap();
        assert_eq!((t.rows, t.columns, t.padded_columns, t.shared), (100, 101, 102, 103));
        assert_eq!(t.grid, [104, 105, 106]);
        assert_eq!(t.block, [107, 108, 109]);
    }

    #[test]
    fn tma_template_rejects_wrong_length_magic_or_version() {
        let f = frame();
        assert!(matches!(TmaTemplate::parse(&f[..319]), Err(Error::Invalid)));
        let mut long = f.to_vec();
        long.push(0);
        assert!(matches!(TmaTemplate::parse(&long), Err(Error::Invalid)));
        let mut bad_magic = f;
        bad_magic[7] = b'2';
        assert!(matches!(TmaTemplate::parse(&bad_magic), Err(Error::Invalid)));
        let mut bad_version = f;
        bad_version[8] = 2;
        assert!(matches!(TmaTemplate::parse(&bad_version), Err(Error::Invalid)));
    }
}
