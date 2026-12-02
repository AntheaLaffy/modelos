// SPDX-License-Identifier: MIT
//! Original Image argument recipes and launch geometry for uploaded entries.
/// Original by-value arguments and launch geometry, tagged by their vocabulary.
pub struct Invocation<const N: usize, O> {
    pub op: O,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub data: [u8; N],
    pub used: usize,
}
impl<const N: usize, O> Invocation<N, O> {
    pub fn parameters(&self) -> &[u8] {
        &self.data[..self.used]
    }
    pub fn wide(&mut self, at: usize, value: u64) {
        self.data[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub fn word(&mut self, at: usize, value: u32) {
        self.data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}
