// SPDX-License-Identifier: MIT
//! Original SGLang greedy-chain acceptance, recorded into the owner's Program.
use crate::{gpu::{self, program::Sequence}, image::modules::Registry,
    memory::state::transfer::MappedRange};
/// Storage consists of two int64 output tables and four original ID tables.
pub struct Greedy { pub batch: usize, pub width: usize, pub wide: bool }
impl Greedy {
    pub const fn cells(&self) -> usize {
        let n = self.batch * self.width;
        2 * n + 4 * if self.wide { n } else { n.div_ceil(2) }
    }
    /// The Step owns this aligned CPU alias and its matching GPU range.
    /// Tokens and row lengths are the owner's frozen target input snapshot.
    pub unsafe fn stage(&self, cpu: *mut u8, lengths: &[u32], tokens: &[u32]) {
        let n = self.batch * self.width;
        let table = if self.wide { n * 8 } else { n.div_ceil(2) * 8 };
        let mut row = 0;
        for (i, &len) in lengths.iter().enumerate() {
            for j in 0..self.width {
                let live = j < len as usize;
                let values = [if live { i64::from(tokens[row + j]) } else { 0 },
                    if live { (row + j) as i64 } else { -1 },
                    if j + 1 < len as usize { (j + 1) as i64 } else { -1 }, -1];
                for (k, value) in values.into_iter().enumerate() {
                    let at = cpu.add(2 * n * 8 + k * table + (i * self.width + j) * if self.wide { 8 } else { 4 });
                    if self.wide { at.cast::<i64>().write(value); }
                    else { at.cast::<i32>().write(value as i32); }
                }
            }
            row += len as usize;
        }
    }
    /// Counts exclude the mandatory first input; Commit consumes count + 1.
    pub fn record(&self, registry: Registry<'_>, sequence: &mut Sequence<'_>,
        arena: MappedRange<'_>, targets: MappedRange<'_>, counts: MappedRange<'_>, batch: usize) -> gpu::Result<()> {
        let n = (self.batch * self.width * 8) as u64;
        let table = if self.wide { n } else { (self.batch * self.width).div_ceil(2) as u64 * 8 };
        let a = arena.address();
        let pointers = [a, a + n, counts.address(), a + 2*n, a + 2*n + table,
            a + 2*n + 2*table, a + 2*n + 3*table, targets.address()];
        let mut args = [0u8; 76];
        for (chunk, address) in args[..64].chunks_exact_mut(8).zip(pointers) { chunk.copy_from_slice(&address.to_le_bytes()); }
        for (chunk, value) in args[64..].chunks_exact_mut(4).zip([batch as u32, self.width as u32, self.width as u32]) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        let name: &[u8] = if self.wide {
            b"_ZN6sglang11speculative16VerifyTreeGreedyIllEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj"
        } else { b"_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj" };
        let entry = registry.entries.iter().find(|entry| entry.source().entry == name).ok_or(gpu::Error::Missing)?;
        sequence.kernel(entry.resources(), entry.template(), &args, [batch as u32, 1, 1], [1, 1, 1], 0, None, entry.vendor)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_chains_keep_packed_target_rows_and_original_id_widths() {
        for wide in [false, true] {
            let g = Greedy { batch: 3, width: 3, wide };
            let mut arena = [0u64; 54];
            unsafe { g.stage(arena.as_mut_ptr().cast(), &[1,3,2], &[1,100,101,102,70001,70002]); }
            let table = if wide { 9*8 } else { 5*8 };
            for (k, expected) in [[1,0,0,100,101,102,70001,70002,0],
                [0,-1,-1,1,2,3,4,5,-1], [-1,-1,-1,1,2,-1,1,-1,-1], [-1;9]].iter().enumerate() {
                for (j,&value) in expected.iter().enumerate() {
                    let at = unsafe { arena.as_ptr().cast::<u8>().add(18*8+k*table+j*if wide {8}else{4}) };
                    let actual = unsafe { if wide { at.cast::<i64>().read() } else { i64::from(at.cast::<i32>().read()) } };
                    assert_eq!(actual,value);
                }
            }
            assert_eq!(g.cells(), if wide {54}else{38});
        }
    }
}
