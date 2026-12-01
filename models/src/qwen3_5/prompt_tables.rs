// SPDX-License-Identifier: MIT
//! Original variable-length GDN tables over the sole owner's retained rows.
//! This is staging, not Request admission, a state lease or Version publication.
use super::prefill::Shape;
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub slot: u32,
    pub tokens: u32,
    pub has_initial: bool,
}
pub struct Tables<'a> {
    pub indices: &'a mut [i32],
    pub has_initial: &'a mut [u8],
    pub indptr: &'a mut [i32],
    pub chunk_indices: &'a mut [i32],
    pub chunk_offsets: &'a mut [i64],
}
#[derive(Clone, Copy)]
pub struct Plan {
    requests: [Request; 16],
    chunk: u32,
    shape: Shape,
}
impl Plan {
    pub fn new(requests: &[Request], chunk: u32) -> Self {
        let (mut tokens, mut chunks, mut maximum) = (0u32, 0u32, 0u32);
        for r in requests {
            tokens += r.tokens;
            chunks += r.tokens.div_ceil(chunk);
            maximum = maximum.max(r.tokens);
        }
        let mut retained = [Request::default(); 16];
        retained[..requests.len()].copy_from_slice(requests);
        Self {
            requests: retained,
            chunk,
            shape: Shape {
                tokens,
                sequences: requests.len() as u32,
                chunks,
                maximum,
            },
        }
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    pub fn chunk(&self) -> u32 {
        self.chunk
    }
    pub fn last_row(&self, index: u32) -> u32 {
        self.requests[..=index as usize]
            .iter()
            .map(|r| r.tokens)
            .sum::<u32>()
            - 1
    }
    /// CPU tables stay unpublished until their owner's metadata copy and consuming Step fence.
    pub fn write(&self, t: Tables<'_>) {
        let b = self.shape.sequences as usize;
        t.indptr[0] = 0;
        t.chunk_offsets[0] = 0;
        let (mut tokens, mut chunk) = (0usize, 0usize);
        for (i, r) in self.requests[..b].iter().enumerate() {
            t.indices[i] = r.slot as i32;
            t.has_initial[i] = u8::from(r.has_initial);
            for j in 0..r.tokens.div_ceil(self.chunk) {
                t.chunk_indices[chunk * 2] = i as i32;
                t.chunk_indices[chunk * 2 + 1] = j as i32;
                chunk += 1;
            }
            tokens += r.tokens as usize;
            t.indptr[i + 1] = tokens as i32;
            t.chunk_offsets[i + 1] = chunk as i64;
        }
    }
}
